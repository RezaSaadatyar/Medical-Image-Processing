# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Physics-informed MRI layers, fixed-point inference and Gaussian inversion."""
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch import nn
from mip07_mri import fft2,ifft2
from mip07_training import fit_task, optimizer_for, metric_names, image_metrics, average, preview_image, conv_layers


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
    def __init__(self,steps=4,width=12,channels=None,normalization="none",dropout=0.,prior_scale=.1):
        super().__init__(); self.steps=steps;self.prior_scale=prior_scale
        self.prior=nn.ModuleList([conv_layers(2,2,channels or [width],normalization=normalization,dropout=dropout) for _ in range(steps)])
        self.step_logits=nn.Parameter(torch.zeros(steps))
    def extra_repr(self):
        return f"steps={self.steps}, prior_scale={self.prior_scale}"

    def forward(self,y,s,m):
        x=adjoint(y,s,m)
        for i,net in enumerate(self.prior):
            x=x-torch.sigmoid(self.step_logits[i])*adjoint(encode(x,s,m)-y,s,m)
            x=x+self.prior_scale*complex_image(net(channels(x)))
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
    def __init__(self,max_coefficient=.9):
        super().__init__();
        if not 0<max_coefficient<1:raise ValueError("Coefficient must be contractive")
        self.max_coefficient=max_coefficient; self.logit=nn.Parameter(torch.tensor(0.))
    def extra_repr(self):
        return f"max_coefficient={self.max_coefficient}"

    def coefficient(self): return self.max_coefficient*torch.sigmoid(self.logit)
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
def validate_acquired_split(input_mask, held_mask):
    """Require two nonempty, disjoint measurement masks for SSDU monitoring."""
    if (input_mask.dtype != torch.bool or held_mask.dtype != torch.bool
            or input_mask.ndim != 2 or input_mask.shape != held_mask.shape):
        raise ValueError("Expected aligned two-dimensional Boolean acquisition masks.")
    if not input_mask.any() or not held_mask.any():
        raise ValueError("SSDU requires nonempty input and held-out measurements.")
    if (input_mask & held_mask).any():
        raise ValueError("Measurement partition overlap.")


def unrolled_evaluator(model, device, *, self_supervised=False, loss_name="mse"):
    """Construct the case objective and reduction shared by development and Test."""
    def input_measurements(item):
        y, s, m = [t.to(device) for t in item[:3]]
        if self_supervised:
            y = y.masked_fill(~m, 0)
        return y, s, m

    def evaluate_item(item):
        y, s, m = input_measurements(item)
        x=model(y[None],s[None],m[None])[0]
        if self_supervised:
            held_y, held_m = [t.to(device) for t in item[4:]]
            delta = (encode(x[None], s[None], held_m[None])[0] - held_y).masked_fill(~held_m, 0)
            loss = delta.abs().square().sum() / (held_m.sum() * s.shape[0])
        else:
            error = (x - item[3].to(device)).abs()
            loss=error.square().mean() if loss_name=="mse" else error.mean()
        return loss,x
    def evaluate(items):
        logs=[];losses=[]
        for item in items:
            loss,x=evaluate_item(item);losses.append(float(loss))
            y, s, m = input_measurements(item)
            res=(encode(x[None],s[None],m[None])[0]-y).norm()/y.norm().clamp_min(1e-12)
            row={"heldout_mse":float(loss)} if self_supervised else image_metrics(item[3].cpu().numpy(),x.cpu().numpy())
            logs.append(dict(row,measurement_residual=float(res)))
        return np.mean(losses),average(logs)
    return input_measurements, evaluate_item, evaluate


def fit_unrolled(model,train,val,epochs=5,device="cpu",seed=2026,self_supervised=False,*,options=None,checkpoint=None,output_dir=None,tag="05_unrolled"):
    if not train or not val:
        raise ValueError("Nonempty Training and Validation data are required.")
    if self_supervised:
        for item in (*train, *val):
            validate_acquired_split(item[2], item[5])
    cfg=dict(options or {});model.to(device);opt=optimizer_for(model.parameters(),cfg)
    if cfg.get("loss","mse") not in (("mse",) if self_supervised else ("mse","mae")):raise ValueError("Unsupported objective for reconstruction protocol")
    allowed=("heldout_mse","measurement_residual") if self_supervised else ("rmse","nmse","psnr","ssim","gradient_rmse","measurement_residual")
    names=metric_names(cfg,allowed,"heldout_mse" if self_supervised else "rmse")
    input_measurements, evaluate_item, evaluate_items = unrolled_evaluator(
        model, device, self_supervised=self_supervised, loss_name=cfg.get("loss", "mse"),
    )
    def train_epoch(update,epoch,rng):return np.mean([update(lambda:evaluate_item(train[i])[0]) for i in rng.permutation(len(train))])
    def evaluate(split):
        return evaluate_items(train if split == "train" else val)
    from core.training_config import preview_examples, preview_path
    preview_selection, figure_dir = preview_examples(len(val), cfg, output_dir)
    def preview(m, epoch):
        for index in preview_selection:
            figure_path = preview_path(figure_dir, tag, epoch, index=index if len(preview_selection)>1 else None)
            m.eval();item=val[index];y,s,mask=input_measurements(item)
            with torch.no_grad():_,x=evaluate_item(item);base=adjoint(y[None],s[None],mask[None])[0]
            panels=[base.cpu().numpy(),x.cpu().numpy()];labels=["Acquired adjoint","Prediction"]
            if not self_supervised:panels.insert(1,item[3].cpu().numpy());labels.insert(1,"Reference")
            preview_image(panels,labels,figure_path,
                epoch=epoch, figsize=cfg.get("preview_figsize"))
    return fit_task(model,opt,cfg,train_epoch=train_epoch,evaluate=evaluate,identity=[[[t for j,t in enumerate(item) if j!=3] for item in group] for group in (train,val)] if self_supervised else [train,val],names=names,epochs=epochs,seed=seed,device=device,checkpoint=checkpoint,preview=preview,amp_safe=False)

def fit_equilibrium(model,train,val,device="cpu",epochs=15,seed=2026,*,options=None,checkpoint=None,output_dir=None):
    cfg=dict(options or {});model.to(device);opt=optimizer_for(model.parameters(),cfg,.02)
    names=metric_names(cfg,("rmse","nmse","psnr","ssim","gradient_rmse"),"rmse")
    def objective(items):
        return sum((model(b.to(device))-target.to(device)).abs().square().mean() for b,target in items)/len(items)
    def train_epoch(update,epoch,rng):return update(lambda:objective(train))
    def evaluate(split):
        items=train if split=="train" else val
        return float(objective(items)),average([image_metrics(t.cpu().numpy(),model(b.to(device)).cpu().numpy()) for b,t in items])
    from core.training_config import preview_examples, preview_path
    preview_selection, figure_dir = preview_examples(len(val), cfg, output_dir)
    def preview(m, epoch):
        for index in preview_selection:
            figure_path = preview_path(figure_dir, "05_equilibrium", epoch, index=index if len(preview_selection)>1 else None)
            b,t=val[index];m.eval()
            with torch.no_grad():p=m(b.to(device)).cpu().numpy()
            preview_image([b.cpu().numpy(),t.cpu().numpy(),p],["Adjoint","Reference","Equilibrium"],figure_path,
                epoch=epoch, figsize=cfg.get("preview_figsize"))
    return fit_task(model,opt,cfg,train_epoch=train_epoch,evaluate=evaluate,identity=[train,val],names=names,epochs=epochs,seed=seed,device=device,checkpoint=checkpoint,preview=preview,fixed_budget=True,amp_safe=False)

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

    def extra_repr(self):
        return f"tolerance={self.tolerance}, max_iterations={self.max_iterations}"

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

