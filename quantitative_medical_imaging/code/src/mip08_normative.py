# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Conditional normative references, repeated-measure agreement and uncertainty."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from scipy.stats import norm
from mip08_common import finite


# ========================== 01. Reference Modelling ==========================
def synthetic_population(rng,n):
    age=rng.uniform(20,80,n); size=rng.uniform(1.35,2.0,n); site=rng.integers(0,3,n)
    mean=110*size**1.3 - .022*(age-48)**2 + 3*site
    sd=3+.065*(age-20)
    y=mean+rng.normal(0,sd)
    return np.column_stack((age,size,site)),y,mean,sd


def allometry(size,y):
    x,z=finite(size),finite(y)
    if x.shape!=z.shape or np.any(x<=0) or np.any(z<=0):
        raise ValueError('Positive matched sizes and measurements required.')
    model=LinearRegression().fit(np.log(x[:,None]),np.log(z))
    return model,float(model.coef_[0])


def spline_mean(n_knots=5,degree=3,alpha=2.):
    """Additive cubic spline ridge model, no interactions."""
    return make_pipeline(SplineTransformer(n_knots=n_knots,degree=degree,include_bias=False),
                         StandardScaler(),Ridge(alpha=alpha))


def fit_location_scale(x_train,y_train,x_scale,y_scale,*,mean_options=None,scale_options=None):
    """Two-stage educational location/scale approximation, not full GAMLSS.

    Independent development subset fits log absolute residuals. For a normal
    residual E[log |Z|] = -(gamma + log(2))/2; correct log scale accordingly.
    """
    mean=spline_mean(**(mean_options or {})).fit(x_train,y_train)
    residual=np.abs(y_scale-mean.predict(x_scale))
    if not np.isfinite(residual).all(): raise ValueError('Invalid scale residual.')
    log_scale=np.log(np.maximum(residual,1e-4))+(np.euler_gamma+np.log(2))/2
    scale=spline_mean(**(scale_options or {})).fit(x_scale,log_scale)
    return mean,scale


def location_scale_predict(mean,scale,x):
    return mean.predict(x),np.exp(scale.predict(x))


def gp_model(x_train,y_train,*,constant=1.,length_scale=1.,noise=.1,normalize_y=True,random_state=2026,n_restarts_optimizer=0):
    scaler=StandardScaler().fit(x_train)
    model=GaussianProcessRegressor(kernel=ConstantKernel(constant,(1e-2,1e2))*RBF(length_scale,(.1,10.))+
                                   WhiteKernel(noise,(1e-4,2.)),normalize_y=normalize_y,random_state=random_state,n_restarts_optimizer=n_restarts_optimizer)
    model.fit(scaler.transform(x_train),y_train)
    return scaler,model


def gaussian_site_posterior(residual,site,prior_sd=5.,noise_sd=6.):
    """Conjugate Gaussian random-intercept posterior with fixed known variances.

    This is exact conditional Bayesian inference, not a full hierarchical model
    with hyperparameter posterior or MCMC. Unseen sites retain the prior.
    """
    r=finite(residual); site=np.asarray(site)
    if r.shape!=site.shape or min(prior_sd,noise_sd)<=0:
        raise ValueError('Aligned residuals and positive variances required.')
    out={}
    for k in np.unique(site):
        q=r[site==k]; var=1/(1/prior_sd**2+len(q)/noise_sd**2)
        out[int(k)]=(float(var*q.sum()/noise_sd**2),float(var))
    return out


def conditional_intervals(y,mu,sd,level=.95):
    y,mu,sd=map(finite,(y,mu,sd))
    if y.shape!=mu.shape or y.shape!=sd.shape or np.any(sd<=0) or not 0<level<1:
        raise ValueError('Aligned positive predictive scale required.')
    q=norm.ppf((1+level)/2); lo,hi=mu-q*sd,mu+q*sd
    return dict(z=(y-mu)/sd,lower=lo,upper=hi,covered=(y>=lo)&(y<=hi))


def support_flag(reference,x):
    r,x=finite(reference),finite(x)
    if r.ndim!=2 or x.ndim!=2 or r.shape[1]!=x.shape[1]: raise ValueError('Covariate dimensions differ.')
    return np.any((x<r.min(axis=0))|(x>r.max(axis=0)),axis=1) | ~np.isin(x[:,-1],np.unique(r[:,-1]))


# ========================= 02. Repeated Measurements =========================
def agreement(a,b):
    a,b=finite(a),finite(b)
    if a.shape!=b.shape or a.ndim!=1 or len(a)<3: raise ValueError('Matched independent pairs required.')
    d=b-a; sd=d.std(ddof=1)
    return dict(bias=float(d.mean()),rmse=float(np.sqrt(np.mean(d*d))),
                loa_lower=float(d.mean()-1.96*sd),loa_upper=float(d.mean()+1.96*sd),
                within_subject_sd=float(sd/np.sqrt(2)),mdc95=float(1.96*sd))


def icc_absolute_single(repeats):
    """ICC(A,1), two-way absolute agreement, single measurement, balanced data."""
    x=finite(repeats)
    if x.ndim!=2 or min(x.shape)<2: raise ValueError('Subject-by-occasion matrix required.')
    n,k=x.shape; grand=x.mean(); a=x.mean(1); b=x.mean(0)
    msr=k*np.sum((a-grand)**2)/(n-1); msc=n*np.sum((b-grand)**2)/(k-1)
    mse=np.sum((x-a[:,None]-b+grand)**2)/((n-1)*(k-1))
    denom=msr+(k-1)*mse+k*(msc-mse)/n
    return float((msr-mse)/denom) if denom>0 else np.nan


def subject_slope(time_years,values):
    t,y=finite(time_years),finite(values)
    if t.shape!=y.shape or t.ndim!=1 or len(t)<3 or np.any(np.diff(t)<=0):
        raise ValueError('At least three ordered distinct visits required.')
    design=np.column_stack([np.ones_like(t),t]); beta=np.linalg.lstsq(design,y,rcond=None)[0]
    mse=np.sum((y-design@beta)**2)/(len(t)-2)
    sd=np.sqrt(mse/np.sum((t-t.mean())**2))
    return float(beta[1]),float(sd)

