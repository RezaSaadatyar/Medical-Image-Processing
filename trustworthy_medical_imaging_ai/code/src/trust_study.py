"""Independent teaching benchmarks and task-specific reliability calculations.

All default images are generated phantoms, not patient data. Fitting happens
only through explicit calls. Probability columns use the declared class order.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, distance_transform_edt, label
from scipy.optimize import minimize_scalar
from scipy.special import softmax, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             roc_auc_score)
from sklearn.isotonic import IsotonicRegression

SCHEMA = 'mip12.synthetic.v1'
ROLES = ('train', 'selection', 'probability_calibration',
         'policy', 'conformal_calibration', 'test')
CLASS_ORDER = np.array([0, 1])


# ========================= 01. Reference and Protocol =========================
def phantom_images(y, nuisance, noise, size=28):
    """N,H,W float images; anatomy (central disk) and corner marker separate."""
    y, nuisance, noise = np.asarray(y), np.asarray(nuisance), np.asarray(noise)
    yy, xx = np.mgrid[:size, :size]
    radius = np.where(y == 1, size * .25, size * .15)
    anatomy = ((yy - size / 2)**2 + (xx - size / 2)**2
               <= radius[:, None, None]**2)
    marker = (yy < size // 5) & (xx < size // 5)
    x = .12 + .40 * anatomy + .55 * nuisance[:, None, None] * marker + noise
    return np.clip(x, 0, 1).astype('float32'), anatomy, marker


def generate_cases(n, seed, correlation=.8, prefix='reference'):
    """One independently generated phantom per synthetic subject."""
    if n < 2 or not 0 <= correlation <= 1:
        raise ValueError('Require at least two cases and a valid probability')
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    nuisance = np.where(rng.random(n) < correlation, y, 1-y)
    noise = rng.normal(0, .12, (n, 28, 28)).astype('float32')
    x, anatomy, marker = phantom_images(y, nuisance, noise)
    ids = np.array([f'{prefix}-{i:05d}' for i in range(n)])
    return dict(x=x, y=y, nuisance=nuisance, noise=noise, ids=ids,
                groups=ids.copy(), anatomy=anatomy, marker=marker)


def reference(seed=731, sizes=(400, 120, 120, 120, 150, 240)):
    """Disjoint roles; class/role labels are never model inputs."""
    pieces = [generate_cases(n, seed+i, .8, role)
              for i, (role, n) in enumerate(zip(ROLES, sizes, strict=True))]
    data = {k: np.concatenate([p[k] for p in pieces])
            for k in ('x', 'y', 'nuisance', 'noise', 'ids', 'groups', 'anatomy')}
    data['role'] = np.concatenate([np.repeat(r, n)
                                   for r, n in zip(ROLES, sizes)])
    data['schema'] = np.array(SCHEMA)
    data['class_order'] = CLASS_ORDER.copy()
    validate_reference(data)
    return data


def validate_reference(d):
    """Check ordered identity, shapes, class semantics and group separation."""
    n = len(d['ids'])
    if (str(d['schema']) != SCHEMA or
            not np.array_equal(d['class_order'], CLASS_ORDER)):
        raise ValueError('Incompatible benchmark or class mapping')
    for key in ('ids', 'groups', 'role', 'y', 'nuisance'):
        if d[key].shape != (n,):
            raise ValueError(f'Misaligned {key}')
    if (len(np.unique(d['ids'])) != n or d['x'].shape != (n, 28, 28)
            or d['noise'].shape != d['x'].shape or d['anatomy'].shape != d['x'].shape):
        raise ValueError('Duplicate IDs or invalid image shape')
    for key in ('ids', 'groups', 'role'):
        if d[key].dtype.kind != 'U' or np.any(d[key] == ''):
            raise ValueError(f'Missing or invalid {key}')
    if not np.isfinite(d['noise']).all() or d['anatomy'].dtype.kind != 'b':
        raise ValueError('Invalid paired noise or anatomical mask')
    for key in ('y', 'nuisance'):
        if d[key].dtype.kind not in 'iu' or not np.isin(d[key], CLASS_ORDER).all():
            raise ValueError(f'Expected binary integer {key}')
    if not np.isfinite(d['x']).all() or np.any((d['x'] < 0)|(d['x'] > 1)):
        raise ValueError('Invalid intensity domain')
    if set(np.unique(d['role'])) != set(ROLES):
        raise ValueError('Missing or unknown protocol role')
    roles = pd.DataFrame({'group': d['groups'], 'role': d['role']})
    if roles.groupby('group').role.nunique().max() != 1:
        raise ValueError('A subject crosses protocol roles')
    if len(np.unique(d['groups'])) != n:
        raise ValueError('The default conformal reference requires one image per synthetic group')
    for role in ROLES:
        if set(d['y'][d['role'] == role]) != set(CLASS_ORDER):
            raise ValueError(f'Absent class in {role}; revise design before fit')
    if 'logits' in d and (d['logits'].shape != (n, 2) or
                          not np.isfinite(d['logits']).all()):
        raise ValueError('Invalid logits')


def grid(x):
    """Legacy E10 2 by 2 pooling of 28 by 28 images, 196 features."""
    x = np.asarray(x)
    if x.ndim != 3 or x.shape[1:] != (28, 28):
        raise ValueError('Expected N x 28 x 28 images')
    return x.reshape(-1,14,2,14,2).mean(axis=(2,4)).reshape(-1,196)


def fit_reference(d, candidates=(.01,.1,1.), max_iter=800, *, checkpoint_dir=None, resume=False):
    """Selection among fixed C values on selection only; no test refitting."""
    validate_reference(d)
    tr, va = d['role'] == 'train', d['role'] == 'selection'
    choices = []
    if not candidates or min(candidates)<=0 or max_iter<1:raise ValueError("Positive reference candidate configuration required.")
    for c in candidates:
        def fit():
            return make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=max_iter)).fit(grid(d["x"][tr]),d["y"][tr])
        if checkpoint_dir is None:model=fit()
        else:
            from trust_training import completed_fit
            model=completed_fit(Path(checkpoint_dir)/f"logistic_{c}.joblib",dict(C=c,max_iter=max_iter),
                                (d["x"][tr],d["y"][tr],d["ids"][tr]),fit,resume=resume)
        choices.append((scores(model.predict_proba(grid(d['x'][va])),
                               d['y'][va])['nll'], c, model))
    _, c, model = min(choices, key=lambda row: (row[0], row[1]))
    if not np.array_equal(model.classes_, CLASS_ORDER):
        raise ValueError('Unexpected classifier column order')
    scale, lr = model.steps[0][1], model.steps[1][1]
    fitted = dict(mean=scale.mean_, scale=scale.scale_, weight=lr.coef_[0],
                  intercept=lr.intercept_[0], selected_c=np.array(c))
    fitted['logits'] = fixed_logits(d['x'], fitted)
    if not np.allclose(model.decision_function(grid(d['x'])),
                       fitted['logits'][:,1], atol=1e-4):
        raise ValueError('Exported pooled model differs from the fitted estimator')
    return fitted, [
                    {'C': row[1], 'selection_nll': row[0], 'train_nll': scores(row[2].predict_proba(grid(d['x'][tr])),d['y'][tr])['nll']} for row in choices]


def fixed_logits(x, d):
    z = ((grid(x)-d['mean'])/d['scale']) @ d['weight'] + d['intercept']
    return np.column_stack([np.zeros_like(z), z])


def read_reference(path):
    with np.load(path, allow_pickle=False) as data:
        d = {k: data[k] for k in data.files}
    validate_reference(d)
    if not {'logits','mean','scale','weight','intercept','revision'}.issubset(d):
        raise ValueError('Missing Stage 01 model contract')
    if (d['mean'].shape != (196,) or d['scale'].shape != (196,)
            or d['weight'].shape != (196,) or np.any(d['scale'] <= 0)):
        raise ValueError('Invalid pooled reference parameters')
    if not np.allclose(fixed_logits(d['x'], d), d['logits'], atol=1e-6):
        raise ValueError('Stored model and logits disagree')
    return d


def legacy_images(split, root, *, foreign=False, seed=731):
    """Optional runtime-only MedMNIST proxy; IDs are split-local crops.

    Caller must first verify current source licence and access. No patient
    independence is inferred from row IDs. Not used by the default workflow.
    """
    from medmnist import OrganAMNIST, PneumoniaMNIST
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    ds = (PneumoniaMNIST if foreign else OrganAMNIST)(
        split=split, download=True, root=str(root))
    y = ds.labels.ravel()
    rng = np.random.default_rng(seed)
    cap = 160 if split == 'train' else 80
    idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c),
                   min(cap, sum(y == c)), replace=False) for c in np.unique(y)]))
    return ds.imgs[idx].astype('float32')/255, y[idx], idx


# ======================== 02. Task Metrics and Statistics =====================
def _labels(p, y):
    p, y = np.asarray(p, dtype=float), np.asarray(y)
    if (p.ndim != 2 or p.shape[1] < 2 or y.ndim != 1 or y.size == 0
            or len(y) != len(p) or not np.issubdtype(y.dtype, np.integer)
            or np.any((y < 0)|(y >= p.shape[1])) or not np.isfinite(p).all()
            or np.any((p < 0)|(p > 1)) or not np.allclose(p.sum(1), 1)):
        raise ValueError('Invalid ordered probability/label array')
    return p, y


def divide(a, b):
    return a/b if b else float('nan')


def classification_metrics(p, y):
    p, y = _labels(p, y)
    cm = confusion_matrix(y, p.argmax(1), labels=np.arange(p.shape[1]))
    rows = []
    for k in range(len(cm)):
        tp, fn, fp = cm[k,k], cm[k].sum()-cm[k,k], cm[:,k].sum()-cm[k,k]
        tn = cm.sum()-tp-fn-fp
        b = y == k
        rows.append(dict(label=k, support=int(b.sum()),
                         sensitivity=divide(tp,tp+fn),
                         specificity=divide(tn,tn+fp),
                         precision=divide(tp,tp+fp),
                         f1=divide(2*tp,2*tp+fp+fn),
                         auroc=roc_auc_score(b,p[:,k]) if 0<b.sum()<len(b) else np.nan,
                         ap=average_precision_score(b,p[:,k]) if 0<b.sum()<len(b) else np.nan))
    return cm, pd.DataFrame(rows)


def dice_iou(a, b):
    a,b = np.asarray(a,bool),np.asarray(b,bool)
    if a.shape != b.shape:
        raise ValueError('Mask geometry differs')
    overlap = np.count_nonzero(a & b)
    return (divide(2*overlap,a.sum()+b.sum()), divide(overlap,(a|b).sum()))


def surface_distance(a, b, spacing):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    spacing = np.asarray(spacing, dtype=float)
    if (a.shape != b.shape or spacing.shape != (a.ndim,)
            or not np.isfinite(spacing).all() or np.any(spacing <= 0)):
        raise ValueError('Invalid common geometry')
    if not a.any() or not b.any():
        return dict(assd=np.nan, hd95=np.nan)
    sa,sb = a ^ binary_erosion(a),b ^ binary_erosion(b)
    ab=distance_transform_edt(~sb,sampling=spacing)[sa]
    ba=distance_transform_edt(~sa,sampling=spacing)[sb]
    return dict(assd=np.concatenate([ab,ba]).mean(),
                hd95=np.quantile(np.r_[ab,ba],.95))


def lesion_audit(ref,pred):
    """Connected components; any overlap detection, not instance matching."""
    ref,pred=np.asarray(ref,bool),np.asarray(pred,bool)
    if ref.shape!=pred.shape:
        raise ValueError('Mask shape mismatch')
    r,nr=label(ref); p,npred=label(pred)
    detected=sum(bool(pred[r==k].any()) for k in range(1,nr+1))
    false=sum(not ref[p==k].any() for k in range(1,npred+1))
    return dict(reference_lesions=nr, detected=detected, false_components=false,
                lesion_sensitivity=divide(detected,nr))


def paired_bootstrap(delta, groups, *, draws=500, seed=731):
    """Group-balanced mean; resample all observations of each subject together."""
    delta,groups=np.asarray(delta,float),np.asarray(groups)
    if (delta.ndim != 1 or groups.shape != delta.shape or not len(delta)
            or not np.isfinite(delta).all() or pd.isna(groups).any()
            or not isinstance(draws, (int, np.integer)) or draws < 1):
        raise ValueError('Aligned finite paired differences required')
    means=np.array([delta[groups==g].mean() for g in np.unique(groups)])
    if len(means)<2:
        return dict(estimate=means.mean(),lower=np.nan,upper=np.nan,groups=len(means))
    rng=np.random.default_rng(seed)
    rep=means[rng.integers(len(means),size=(draws,len(means)))].mean(1)
    lo,hi=np.quantile(rep,[.025,.975])
    return dict(estimate=means.mean(),lower=lo,upper=hi,groups=len(means))


def holm(p):
    p=np.asarray(p,float)
    if p.ndim!=1 or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('Finite p-values in [0,1] required')
    order=np.argsort(p); out=np.empty_like(p)
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return out


# ======================= 03. Calibration and Selection ========================
def bins(p,y,n=10):
    p,y=_labels(p,y)
    if n<1:
        raise ValueError('Positive bin count required')
    conf=p.max(1); hit=p.argmax(1)==y
    idx=np.minimum((n*conf).astype(int),n-1)
    return [(k,int(sum(idx==k)),conf[idx==k].mean(),hit[idx==k].mean())
            for k in range(n) if np.any(idx==k)]


def scores(p,y):
    p,y=_labels(p,y)
    return dict(n=len(y),accuracy=(p.argmax(1)==y).mean(),
                nll=-np.log(np.clip(p[np.arange(len(y)),y],1e-15,1)).mean(),
                brier=((p-np.eye(p.shape[1])[y])**2).sum(1).mean(),
                ece=sum(n*abs(c-a) for _,n,c,a in bins(p,y))/len(y))


def classwise_ece(p,y,n=10):
    p,y=_labels(p,y); values=[]
    for k in range(p.shape[1]):
        q=p[:,k]; b=(y==k); idx=np.minimum((n*q).astype(int),n-1)
        values.append(sum(m.mean()*abs(q[m].mean()-b[m].mean())
                          for j in range(n) if (m:=idx==j).any()))
    return np.asarray(values)


def temperature(z,y,log_bounds=(-3,3)):
    z,y=np.asarray(z,float),np.asarray(y)
    _labels(softmax(z,axis=1),y)
    def loss(log_t):
        s=z/np.exp(log_t)
        return (logsumexp(s,axis=1)-s[np.arange(len(y)),y]).mean()
    result=minimize_scalar(loss,bounds=log_bounds,method='bounded')
    if not result.success:
        raise RuntimeError('Temperature optimisation failed')
    return float(np.exp(result.x))


def _binary_margin(z, y):
    z=np.asarray(z); y=np.asarray(y)
    if z.shape!=(len(y),2) or set(y)!={0,1}:
        raise ValueError('Two ordered logits and both binary classes required')
    return z[:,1] - z[:,0], y


def platt_calibrator(z, y, C=1000, max_iter=1000):
    """Fit binary logistic calibration on the ordered positive-class margin."""
    margin, labels = _binary_margin(z, y)
    return LogisticRegression(C=C, max_iter=max_iter).fit(margin[:, None], labels)


def isotonic_calibrator(z, y):
    """Fit monotone binary calibration on the same margin."""
    margin, labels = _binary_margin(z, y)
    return IsotonicRegression(out_of_bounds='clip').fit(margin, labels)


def binary_calibrators(z,y,C=1000,max_iter=1000):
    """Fit both calibrators for callers using the paired interface."""
    return platt_calibrator(z, y, C, max_iter), isotonic_calibrator(z, y)


def policy(p,y,threshold):
    p,y=_labels(p,y)
    accepted=p.max(1)>=threshold; wrong=p.argmax(1)!=y
    return dict(coverage=accepted.mean(),review=int(sum(~accepted)),
                accepted_errors=int(sum(wrong&accepted)),
                risk=wrong[accepted].mean() if accepted.any() else np.nan)


def risk_curve(p,y):
    """Ties accepted as a block; right-endpoint step AURC on [0,1]."""
    p,y=_labels(p,y)
    q=p.max(1); order=np.argsort(-q,kind='stable'); q=q[order]
    wrong=(p.argmax(1)!=y)[order].cumsum()
    end=np.r_[np.flatnonzero(np.diff(q)!=0),len(q)-1]
    coverage=(end+1)/len(q); risk=wrong[end]/(end+1)
    return pd.DataFrame({'threshold':q[end],'coverage':coverage,'risk':risk}), float(np.sum(np.diff(np.r_[0,coverage])*risk))


def entropy(p):
    p=np.asarray(p,float)
    return -(p*np.log(np.clip(p,1e-15,1))).sum(-1)


# ======================== 04. Conformal Uncertainty ===========================
def finite_quantile(scores_,alpha):
    """Conservative split-conformal order statistic; +inf if rank > n."""
    s=np.asarray(scores_,float)
    if s.ndim!=1 or not len(s) or not np.isfinite(s).all() or not 0<alpha<1:
        raise ValueError('Finite nonempty scores and alpha in (0,1) required')
    rank=int(np.ceil((len(s)+1)*(1-alpha)))
    return float(np.sort(s)[rank-1]) if rank<=len(s) else float('inf')


def class_nonconformity(p,method='lac',lam=.01,kreg=1):
    """Deterministic inclusive cumulative APS/RAPS; fixed class-index ties."""
    p=np.asarray(p,float)
    if p.ndim != 2:
        raise ValueError('Expected a case-by-class probability matrix')
    _labels(p,np.zeros(p.shape[0],dtype=int))
    if method=='lac':
        return 1-p
    if method not in ('aps','raps') or not np.isfinite([lam, kreg]).all() or lam<0 or kreg<0:
        raise ValueError('Unknown conformal score or invalid regularisation')
    order=np.argsort(-p,axis=1,kind='stable')
    v=np.take_along_axis(p,order,axis=1).cumsum(1)
    if method=='raps':
        v+=lam*np.maximum(np.arange(1,p.shape[1]+1)-kreg,0)
    out=np.empty_like(v); np.put_along_axis(out,order,v,axis=1)
    return out


def conformal_set(p_cal,y_cal,p_test,alpha=.1,method='lac',**kwargs):
    p_cal,y_cal=_labels(p_cal,y_cal)
    p_test = np.asarray(p_test, dtype=float)
    if p_test.ndim != 2 or p_cal.shape[1] != p_test.shape[1]:
        raise ValueError('Class order/width mismatch')
    s=class_nonconformity(p_cal,method,**kwargs)[np.arange(len(y_cal)),y_cal]
    q=finite_quantile(s,alpha)
    return class_nonconformity(p_test,method,**kwargs)<=q,q,s


def set_metrics(sets,y):
    sets, y = np.asarray(sets), np.asarray(y)
    if (sets.ndim != 2 or sets.shape[1] < 2 or y.ndim != 1 or y.size == 0
            or len(sets) != len(y) or not np.issubdtype(y.dtype, np.integer)
            or np.any((y < 0) | (y >= sets.shape[1]))
            or not np.isin(sets, [0, 1]).all()):
        raise ValueError('Invalid set/label alignment')
    sets = sets.astype(bool, copy=False)
    size=sets.sum(1); hit=sets[np.arange(len(y)),y]
    return dict(n=len(y),coverage=hit.mean(),mean_size=size.mean(),
                empty=(size==0).mean(),full=(size==sets.shape[1]).mean(),
                singleton_accuracy=hit[size==1].mean() if (size==1).any() else np.nan)


def _interval_inputs(lo, hi, y, alpha, *, allow_unbounded=False):
    lo, hi, y = map(lambda x: np.asarray(x, dtype=float), (lo, hi, y))
    if (y.ndim != 1 or y.size == 0 or lo.shape != y.shape or hi.shape != y.shape
            or not 0 < alpha < 1 or not np.isfinite(y).all()):
        raise ValueError('Expected aligned intervals, finite references and alpha in (0,1)')
    if allow_unbounded:
        bounds_valid = (~np.isnan(lo) & ~np.isposinf(lo) & ~np.isnan(hi) & ~np.isneginf(hi)).all()
    else:
        bounds_valid = np.isfinite(lo).all() and np.isfinite(hi).all()
    if not bounds_valid or np.any(lo > hi):
        raise ValueError('Invalid interval bounds')
    return lo, hi, y


def interval_calibrate(lo,hi,y,alpha=.1):
    lo, hi, y = _interval_inputs(lo, hi, y, alpha)
    # Nonnegative CQR scores yield expansion only, conservative relative to CQR.
    s=np.maximum.reduce([lo-y,y-hi,np.zeros_like(y)])
    return finite_quantile(s,alpha),s


def interval_metrics(lo,hi,y,alpha=.1):
    lo, hi, y = _interval_inputs(lo, hi, y, alpha, allow_unbounded=True)
    width=hi-lo
    penalty=np.where(y<lo,lo-y,0)+np.where(y>hi,y-hi,0)
    return dict(coverage=np.mean((lo<=y)&(y<=hi)),width=width.mean(),
                interval_score=np.mean(width+2/alpha*penalty))


def uncertainty_components(draws):
    """M,N,K categorical probability samples; entropy and disagreement proxy."""
    p=np.asarray(draws,float)
    if p.ndim!=3 or len(p)<1:
        raise ValueError('Expected M,N,K draws')
    for v in p:
        _labels(v,np.zeros(len(v),dtype=int))
    mean=p.mean(0); expected=entropy(p).mean(0)
    return mean,entropy(mean),expected,np.maximum(entropy(mean)-expected,0),p.var(0)


# ======================= 05. Shift and Failure Analysis =======================
def ood_metrics(id_scores,ood_scores,threshold):
    a,b=map(lambda s:np.asarray(s,float),(id_scores,ood_scores))
    if not len(a) or not len(b):
        raise ValueError('Both source groups required')
    label_=np.r_[np.zeros(len(a)),np.ones(len(b))]; s=np.r_[a,b]
    return dict(id_count=len(a),ood_count=len(b),auroc=roc_auc_score(label_,s),
                ap=average_precision_score(label_,s),threshold=threshold,
                false_alarm=np.mean(a>=threshold),detection=np.mean(b>=threshold))


def lesion_phantom(seed):
    rng=np.random.default_rng(seed); yy,xx=np.mgrid[:64,:64]
    organ=(yy-31)**2+(xx-30)**2<=18**2
    tiny=(yy-10)**2+(xx-52)**2<=rng.integers(2,4)**2
    ref=organ|tiny
    return ref,organ,tiny


def group_audit(p,y,groups,threshold):
    rows=[]
    for g in np.unique(groups):
        m=groups==g
        rows.append(dict(group=str(g),**scores(p[m],y[m]),**policy(p[m],y[m],threshold)))
    return pd.DataFrame(rows)


# ====================== 06. Fidelity and Evidence Contracts ===================
def fidelity(ref,pred,data_range=1.):
    from skimage.metrics import structural_similarity
    a,b=np.asarray(ref,float),np.asarray(pred,float)
    if a.shape!=b.shape or a.ndim!=2 or data_range<=0:
        raise ValueError('Aligned 2D images and explicit positive range required')
    mse=np.mean((a-b)**2)
    return dict(mse=mse,psnr=np.inf if mse==0 else 10*np.log10(data_range**2/mse),
                ssim=structural_similarity(a,b,data_range=data_range))


def repeatability(a,b):
    """Paired measurements; ICC(A,1), two-way absolute agreement, single."""
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.shape!=b.shape or a.ndim!=1 or len(a)<2:
        raise ValueError('Two aligned repeated measurements required')
    x=np.column_stack([a,b]); n,k=x.shape; grand=x.mean()
    msr=k*np.sum((x.mean(1)-grand)**2)/(n-1)
    msc=n*np.sum((x.mean(0)-grand)**2)/(k-1)
    mse=np.sum((x-x.mean(1)[:,None]-x.mean(0)+grand)**2)/((n-1)*(k-1))
    d=b-a; sd=d.std(ddof=1)
    return dict(bias=d.mean(),lower_loa=d.mean()-1.96*sd,
                upper_loa=d.mean()+1.96*sd,within_sd=sd/np.sqrt(2),
                mdc95=1.96*sd,icc_a1=divide(msr-mse,msr+(k-1)*mse+k*(msc-mse)/n))


def evidence_rows(table, *, task, metric, dataset, reference, revision, stage,
                  unit, direction, limitation, split='test', value=None):
    """Long-form task-specific evidence; no cross-task composite score."""
    if metric not in table:
        raise ValueError(f'Missing metric {metric}')
    rows=[]
    for i,row in table.reset_index(drop=True).iterrows():
        v=float(row[metric]); condition='; '.join(f'{k}={row[k]}' for k in
                ('method','group','model','condition','severity','rule','domain') if k in row)
        rows.append(dict(schema='mip12.evidence.v1',stage=int(stage),task=task,
                         dataset=dataset,split=split,independent_unit=unit,
                         reference=reference,model_revision=str(revision),
                         metric=metric,direction=direction,condition=condition or str(i),
                         value=v,status='observed_synthetic' if np.isfinite(v) else 'undefined_or_unbounded',
                         limitation=limitation,
                         support=row.get('n',row.get('groups',np.nan)),
                         uncertainty_lower=row.get('lower',np.nan) if metric in ('estimate','accuracy','accuracy_drop','coverage') else np.nan,
                         uncertainty_upper=row.get('upper',np.nan) if metric in ('estimate','accuracy','accuracy_drop','coverage') else np.nan,
                         uncertainty_kind='group percentile CI' if metric in ('estimate','accuracy','accuracy_drop','coverage') and 'lower' in row and 'upper' in row else 'not estimated'))
    return pd.DataFrame(rows)


def reference_identity(d):
    """Hash the actual ordered reference and fitted model, not the code revision alone."""
    from hashlib import sha256
    h=sha256()
    for key in ("ids","groups","role","y","x","nuisance","noise","anatomy","mean","scale","weight","intercept","class_order"):
        a=np.ascontiguousarray(d[key])
        h.update(key.encode());h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
    return h.hexdigest()


def combine_evidence(folder,revision,reference_id=None):
    """Read explicit stage-owned summaries, marking missing/incompatible evidence."""
    frames=[]
    for stage in range(1,6):
        path=Path(folder)/f'{stage:02d}_evidence.csv'
        if not path.is_file():
            frames.append(pd.DataFrame([dict(schema='mip12.evidence.v1',stage=stage,
                    status='pending',limitation='Run or restore the named stage output')]))
            continue
        table=pd.read_csv(path)
        needed={'schema','stage','task','dataset','split','independent_unit','reference',
                'model_revision','metric','direction','condition','value','status','limitation'}
        if (not needed.issubset(table) or table.empty or
            not table.schema.eq('mip12.evidence.v1').all() or
            not table.stage.eq(stage).all() or table.model_revision.isna().any()):
            raise ValueError(f'Incompatible evidence: {path}; inspect provenance')
        try:
            values = pd.to_numeric(table.value, errors='raise')
        except ValueError as exc:
            raise ValueError(f'Non-numeric evidence: {path}') from exc
        expected_status = np.where(np.isfinite(values), 'observed_synthetic', 'undefined_or_unbounded')
        if not table.status.eq(expected_status).all():
            raise ValueError(f'Evidence status disagrees with its recorded values: {path}')
        if not table.model_revision.eq(str(revision)).all():
            table = table.assign(status='review_required',
                                 limitation=table.limitation.astype(str) + '; different code revision; review before comparison')
        if reference_id is not None:
            shared=table.dataset.eq("synthetic-reference-v1")
            mismatch=shared if "reference_identity" not in table else shared & ~table.reference_identity.eq(reference_id)
            if mismatch.any():
                table.loc[mismatch,"status"]="review_required"
                table.loc[mismatch,"limitation"]=table.loc[mismatch,"limitation"].astype(str)+"; reference identity missing or different"
        frames.append(table)
    return pd.concat(frames,ignore_index=True,sort=False)


# ======================= 07. Optional Prediction Interface ====================
def validate_prediction_table(table, *, class_order, dataset, model_revision,
                              target_definition, independent_unit,
                              reference_definition):
    """Check an explicitly supplied permitted single-label prediction table.

    This validates declared metadata and row alignment, not the truth of the
    reference or real patient independence. The caller must establish source
    permissions, actual grouping, prediction-time boundary and selection history.
    It never reads or imports private data automatically.
    """
    if len(class_order) < 2 or len(set(class_order)) != len(class_order):
        raise ValueError('Unique declared class labels required')
    columns = [f'p_{i}' for i in range(len(class_order))]
    required = {'ids','group','role','target','dataset','model_revision',
                'target_definition','independent_unit','reference_definition', *columns}
    if not required.issubset(table.columns) or table.empty:
        raise ValueError('Prediction interface columns missing')
    if table[list(required)].isna().any().any() or not table.ids.is_unique:
        raise ValueError('Missing metadata or duplicate IDs')
    for name,value in [('dataset',dataset),('model_revision',model_revision),
                       ('target_definition',target_definition),
                       ('independent_unit',independent_unit),
                       ('reference_definition',reference_definition)]:
        if not value or not table[name].eq(value).all():
            raise ValueError(f'Incompatible {name}')
    if not set(table.role).issubset(ROLES):
        raise ValueError('Unrecognised data role')
    if table.groupby('group').role.nunique().max() != 1:
        raise ValueError('Group crosses data roles')
    mapping = {c:i for i,c in enumerate(class_order)}
    index = table.target.map(mapping)
    if index.isna().any():
        raise ValueError('Unknown reference class')
    _labels(table[columns].to_numpy(float),index.to_numpy(int))
    return table.copy(), mapping

