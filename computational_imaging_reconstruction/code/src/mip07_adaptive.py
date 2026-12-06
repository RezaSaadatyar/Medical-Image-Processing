# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Offline, bounded acquisition simulator; policies receive observed state only."""
import numpy as np
from mip07_mri import fft2,ifft2


# ============================= 01. Linesimulator =============================
class LineSimulator:
    """Each action costs one previously unacquired k-space row."""
    def __init__(self,full,initial,budget):
        full=np.asarray(full); initial=np.asarray(initial,bool)
        if full.ndim!=2 or initial.shape!=(full.shape[0],) or not initial.any() or not initial.sum()<=budget<=len(initial): raise ValueError('Invalid simulator')
        self._full=full.copy(); self.mask=initial.copy(); self.budget=int(budget); self.trace=[]
    def state(self):
        observed=np.where(self.mask[:,None],self._full,0)
        return observed.copy(),self.mask.copy(),self.budget-int(self.mask.sum())
    def acquire(self,action):
        if not isinstance(action,(int,np.integer)) or not 0<=action<len(self.mask) or self.mask[action] or self.mask.sum()>=self.budget: raise ValueError('Infeasible acquisition')
        self.mask[action]=True; self.trace.append(dict(action=int(action),cost=int(self.mask.sum())))
    def evaluate(self,estimate):
        k=fft2(estimate); acquired=self.mask[:,None]; held=~acquired
        return dict(acquired_residual=float(np.linalg.norm((k-self._full)*acquired)),held_out_residual=float(np.linalg.norm((k-self._full)*held)))


# ============================== 02. Line Policy ==============================
def line_policy(observed,mask,remaining,kind,rng):
    candidates=np.flatnonzero(~mask)
    if remaining<=0 or not len(candidates): return None
    if kind=='random': return int(rng.choice(candidates))
    if kind=='uniform': return int(candidates[np.argmax(np.min(abs(candidates[:,None]-np.flatnonzero(mask)[None,:]),axis=1))])
    if kind=='adaptive':
        # Prioritise neighbours of acquired high-energy rows using observed data only.
        energy=np.linalg.norm(observed,axis=1); known=np.flatnonzero(mask)
        scores=(energy[known][None,:]/(1+abs(candidates[:,None]-known[None,:]))**2).sum(1)
        return int(candidates[np.argmax(scores)])
    raise ValueError('Unknown policy')


# =============================== 03. Run Lines ===============================
def run_lines(full,initial,budget,kind,seed=0):
    sim=LineSimulator(full,initial,budget); rng=np.random.default_rng(seed)
    while True:
        action=line_policy(*sim.state(),kind,rng)
        if action is None: break
        sim.acquire(action)
    observed,mask,remaining=sim.state(); return ifft2(observed),sim.trace,mask


# ============================== 04. Tile Policy ==============================
def tile_policy(low_resolution,tissue,budget,kind,seed=0):
    """Rank tile-level low-resolution observations; never see fine labels."""
    low=np.asarray(low_resolution,float); eligible=np.flatnonzero(np.asarray(tissue,bool).ravel())
    if not 0<=budget<=len(eligible) or low.shape!=np.shape(tissue): raise ValueError('Invalid tile budget')
    if kind=='random': return np.random.default_rng(seed).choice(eligible,budget,replace=False)
    if kind=='uniform': return eligible[np.floor(np.arange(budget)*len(eligible)/max(budget,1)).astype(int)]
    if kind=='adaptive': return eligible[np.argsort(-low.ravel()[eligible],kind='stable')[:budget]]
    raise ValueError('Unknown tile policy')


# ============================ 05. Bounded Solver =============================
def bounded_solver(op,y,steps=24,tolerance=1e-5):
    """Bounded offline gradient solver, fallback to adjoint if update fails."""
    x=op.AH(y); fallback=x.copy(); log=[]
    for i in range(steps):
        residual=op.A(x)-y; g=op.AH(residual); old=np.linalg.norm(residual)
        if old<=tolerance: return x,log,'stop'
        accepted=False
        for step in (.8,.4,.2,.1,.05):
            q=x-step*g; new=np.linalg.norm(op.A(q)-y)
            if np.isfinite(new) and new<=old:
                x=q; log.append(dict(iteration=i+1,action='gradient',step=step,residual=float(new),cost=i+1)); accepted=True; break
        if not accepted: return fallback,log,'fallback'
    return x,log,'budget_limit'


# ========================== 06. Sparse Slice Policy ==========================
def sparse_slice_policy(visible,observed,budget,kind,seed=0):
    """Select additional SAX planes from observed volume slices only."""
    rows=np.flatnonzero(observed); candidates=np.flatnonzero(~observed)
    if not len(rows) or not len(candidates) or budget<=0: return None
    if kind=='random': return int(np.random.default_rng(seed).choice(candidates))
    distance=abs(candidates[:,None]-rows[None,:]); nearest=distance.argmin(1)
    scores=distance.min(1).astype(float)
    if kind=='adaptive':
        area=visible[rows].sum((1,2)); scores*=1+area[nearest]/max(area.max(),1)
    elif kind!='uniform': raise ValueError('Unknown policy')
    return int(candidates[np.argmax(scores)])


# =========================== 07. Run Sparse Views ============================
def run_sparse_views(volume,budget,kind,seed=0):
    n=volume.shape[0]
    if not 2<=budget<=n: raise ValueError('Invalid view budget')
    selected=np.zeros(n,bool); selected[[0,n-1]]=True; trace=[]
    while selected.sum()<budget:
        visible=np.where(selected[:,None,None],volume,0)
        action=sparse_slice_policy(visible,selected,budget-selected.sum(),kind,seed+len(trace))
        if action is None or selected[action]: raise RuntimeError('Infeasible view')
        selected[action]=True; trace.append(dict(view_index=action,cost=int(selected.sum())))
    visible=np.where(selected[:,None,None],volume,0)
    from mip07_geometry import interpolation_baseline
    observed=np.broadcast_to(selected[:,None,None],volume.shape).copy()
    estimate=interpolation_baseline(visible[None].astype(bool),observed[None])[0]
    return estimate,observed,trace
