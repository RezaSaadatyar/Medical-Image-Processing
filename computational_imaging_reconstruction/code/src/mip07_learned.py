# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Physics-informed MRI layers, fixed-point inference and Gaussian inversion."""
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch import nn
from mip07_mri import fft2,ifft2


# =============================== 01. Torch Fft ===============================
def torch_fft(x):
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(x,dim=(-2,-1)),norm='ortho'),dim=(-2,-1))


# ============================== 02. Torch Ifft ===============================
def torch_ifft(x):
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(x,dim=(-2,-1)),norm='ortho'),dim=(-2,-1))


# ================================ 03. Encode =================================
def encode(x,s,m): return m*torch_fft(x[:,None]*s)
# ================================ 04. Adjoint ================================
def adjoint(y,s,m): return (s.conj()*torch_ifft(y*m)).sum(1)


# =============================== 05. Channels ================================
def channels(x): return torch.stack([x.real,x.imag],dim=1)
# ============================= 06. Complex Image =============================
def complex_image(x): return torch.complex(x[:,0],x[:,1])


# ============================== 07. Unrolledmri ==============================
class UnrolledMRI(nn.Module):
    """Finite-depth learned prior and explicit gradient data step; not DEQ."""
    def __init__(self,steps=4,width=12):
        super().__init__(); self.steps=steps
        self.prior=nn.ModuleList([nn.Sequential(nn.Conv2d(2,width,3,padding=1),nn.ReLU(),nn.Conv2d(width,2,3,padding=1)) for _ in range(steps)])
        self.step_logits=nn.Parameter(torch.zeros(steps))
    def forward(self,y,s,m):
        x=adjoint(y,s,m)
        for i,net in enumerate(self.prior):
            x=x-torch.sigmoid(self.step_logits[i])*adjoint(encode(x,s,m)-y,s,m)
            x=x+0.1*complex_image(net(channels(x)))
        return x


# ================================== 08. Pnp ==================================
def pnp(op,y,step=.7,sigma=.65,iterations=30):
    x=op.AH(y); logs=[]
    for i in range(iterations):
        z=x-step*op.AH(op.A(x)-y)
        q=gaussian_filter(z.real,sigma,mode='wrap')+1j*gaussian_filter(z.imag,sigma,mode='wrap') if np.iscomplexobj(z) else gaussian_filter(z,sigma,mode='wrap')
        logs.append(dict(iteration=i+1,fixed_point_change=float(np.linalg.norm(q-x)),residual=float(np.linalg.norm(op.A(q)-y))))
        x=q
    return x,logs


# ============================== 09. Fixed Point ==============================
def fixed_point(mapping,x,tol=1e-6,max_iterations=100):
    """Solve x=f(x) to a relative tolerance, report actual termination."""
    log=[]
    for i in range(max_iterations):
        q=mapping(x)
        error=float(np.linalg.norm(q-x)/max(np.linalg.norm(x),1e-12))
        log.append(error)
        if not np.isfinite(error): return x,log,'nonfinite'
        if error<=tol: return q,log,'converged'
        x=q
    return x,log,'iteration_limit'


# ======================== 10. Contractiveequilibrium =========================
class ContractiveEquilibrium(nn.Module):
    """A small trainable equilibrium prior with an exact linear fixed point.

    Teaching architecture: f(z,b)=a*G(z)+(1-a)*b, ||G||<=1 (periodic average).
    Trainable a in (0,0.9); implicit solution is diagonal in the Fourier basis.
    The differentiable exact solution avoids pretending finite unrolling is DEQ.
    """
    def __init__(self):
        super().__init__(); self.logit=nn.Parameter(torch.tensor(0.))
    def coefficient(self): return .9*torch.sigmoid(self.logit)
    def forward(self,b):
        a=self.coefficient(); ny,nx=b.shape[-2:]
        ky=2*torch.pi*torch.fft.fftfreq(ny,device=b.device)[:,None]
        kx=2*torch.pi*torch.fft.fftfreq(nx,device=b.device)[None,:]
        eig=(1+2*torch.cos(ky)+2*torch.cos(kx))/5
        return torch.fft.ifft2((1-a)*torch.fft.fft2(b)/(1-a*eig))


# ========================== 11. Gaussian Posterior ===========================
def gaussian_posterior(matrix,y,noise_std,prior_std,draws=128,seed=0):
    """Exact small real linear-Gaussian posterior (zero-mean prior)."""
    a=np.asarray(matrix,float); y=np.asarray(y,float)
    if noise_std<=0 or prior_std<=0: raise ValueError('Positive standard deviations required')
    precision=a.T@a/noise_std**2+np.eye(a.shape[1])/prior_std**2
    cov=np.linalg.solve(precision,np.eye(a.shape[1])); mean=np.linalg.solve(precision,a.T@y/noise_std**2)
    samples=np.random.default_rng(seed).multivariate_normal(mean,cov,draws)
    return mean,cov,samples


# ============================= 12. Fit Unrolled ==============================
def fit_unrolled(model,train,val,epochs=5,device='cpu',seed=2026,self_supervised=False):
    import copy
    model.to(device); optimizer=torch.optim.Adam(model.parameters(),lr=.001); best=float('inf'); state=None; log=[]
    generator=np.random.default_rng(seed)
    def loss(item):
        y,s,m,target,held_y,held_m=[t.to(device) for t in item]
        x=model(y[None],s[None],m[None])[0]
        if self_supervised:
            if torch.any(m & held_m): raise ValueError('Measurement partition overlap')
            delta=encode(x[None],s[None],held_m[None])[0]-held_y
            return (delta.abs()**2).sum()/(held_m.sum()*s.shape[0]).clamp_min(1)
        return ((x-target).abs()**2).mean()
    for epoch in range(epochs):
        model.train(); train_losses=[]
        for i in generator.permutation(len(train)):
            optimizer.zero_grad(); l=loss(train[i]); l.backward(); optimizer.step(); train_losses.append(float(l.detach()))
        model.eval()
        with torch.no_grad(): score=np.mean([float(loss(v)) for v in val])
        log.append(dict(epoch=epoch+1,train_loss=float(np.mean(train_losses)),validation_loss=float(score)))
        if score<best: best=score; state=copy.deepcopy(model.state_dict())
    if state is None: raise RuntimeError('No finite checkpoint')
    model.load_state_dict(state); return log


# ======================== 13. Implicitmriequilibrium =========================
class ImplicitMRIEquilibrium(nn.Module):
    """Contractive nonlinear, data-informed equilibrium with implicit VJP.

    Assumes unitary encoding and pointwise normalised coil maps. For 0 < rho
    < 0.8, gradient step size <= 1 and non-expansive component-wise tanh,
    the mapping is contractive. Small scalar learned prior, not VarNet/RED.
    """
    def __init__(self,tolerance=1e-6,max_iterations=80):
        super().__init__()
        self.logit=nn.Parameter(torch.tensor(0.))
        self.tolerance=tolerance; self.max_iterations=max_iterations
        self.last_forward=[]; self.last_backward=[]

    def mapping(self,z,y,s,m,b):
        rho=.8*torch.sigmoid(self.logit)
        q=z-.8*adjoint(encode(z,s,m)-y,s,m)
        nonlinear=complex_image(torch.tanh(channels(q)))
        return (1-rho)*b+rho*nonlinear

    def _solve(self,y,s,m,b):
        z=b; self.last_forward=[]
        for i in range(self.max_iterations):
            q=self.mapping(z,y,s,m,b)
            err=float((q-z).norm()/z.norm().clamp_min(1e-8))
            self.last_forward.append(err); z=q
            if err<=self.tolerance: return z
        raise RuntimeError('Equilibrium forward solver did not meet tolerance')

    def forward(self,y,s,m):
        power=s.abs().square().sum(1)
        if not torch.allclose(power,torch.ones_like(power),atol=1e-5,rtol=1e-5):
            raise ValueError('Equilibrium requires normalised coil maps')
        b=adjoint(y,s,m)
        with torch.no_grad(): zstar=self._solve(y,s,m,b)
        if not torch.is_grad_enabled(): return zstar
        z=zstar.detach().requires_grad_(True)
        f=self.mapping(z,y,s,m,b)
        out=f+(zstar-f).detach()
        def implicit_vjp(g):
            # Solve v = g + J_f^H v. Complex PyTorch VJP follows the real loss.
            v=g; self.last_backward=[]
            for _ in range(self.max_iterations):
                jv,=torch.autograd.grad(f,z,v,retain_graph=True)
                q=g+jv; err=float((q-v).norm()/v.norm().clamp_min(1e-8))
                self.last_backward.append(err); v=q
                if err<=self.tolerance: return v
            raise RuntimeError('Equilibrium backward solver did not meet tolerance')
        out.register_hook(implicit_vjp)
        return out
