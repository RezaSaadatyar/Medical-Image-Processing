"""Focused synthetic checks: no notebook execution, training or downloads."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'python_modules'))
from mip07_common import phantom, independent_ids, fidelity, relative_residual
from mip07_operators import (blur_operator, adjoint_error, gradient_error,
                             nonlinear_counts, count_gradient, poisson_nll,
                             solve_quadratic, fista_tv)
from mip07_mri import (fft2, ifft2, coil_maps, cartesian_mask, mri_operator,
                       sense_cg, acquired_partition)
from mip07_tomography import (parallel_projector,fbp,sirt,mlem,material_decompose,
                              phase_contrast,phase_recovery)
from mip07_restoration import degrade,interpolate,RestorationNet,wiener_periodic
from mip07_learned import (encode,adjoint,UnrolledMRI,pnp,fixed_point,
                           ContractiveEquilibrium,gaussian_posterior,validate_acquired_split)
from mip07_generative import VAE,GAN,DDPM,RectifiedFlow,generation_statistics
from mip07_geometry import (heart_proxy,sparse_views,interpolation_baseline,
                            signed_distance,mesh,geometry_metrics,CompletionNet,
                            ConditionalShapeVAE,world_vertices)
from mip07_adaptive import LineSimulator,line_policy,run_lines,tile_policy,bounded_solver
import torch


def test_independent_groups_and_metrics():
    groups=independent_ids(20)
    assert not set(groups['train']) & set(groups['validation'])
    assert not set(groups['train']) & set(groups['test'])
    assert not set(groups['validation']) & set(groups['test'])
    x,mask=phantom(32,0)
    result=fidelity(x,x,mask)
    assert result['rmse']==0 and result['ssim']==pytest.approx(1)
    assert np.isinf(result['psnr'])
    assert np.isnan(relative_residual(np.zeros(2),np.zeros(2)))
    with pytest.raises(ValueError): fidelity(x,x[:2])


def test_ssdu_requires_two_disjoint_nonempty_masks():
    received = torch.tensor([[True, False], [False, False]])
    held = torch.tensor([[False, True], [False, False]])
    validate_acquired_split(received, held)
    with pytest.raises(ValueError, match="nonempty"):
        validate_acquired_split(received, torch.zeros_like(held))
    with pytest.raises(ValueError, match="overlap"):
        validate_acquired_split(received, held | received)


def test_resume_architecture_includes_non_parameter_settings():
    assert repr(UnrolledMRI(prior_scale=.1)) != repr(UnrolledMRI(prior_scale=.2))
    assert repr(ContractiveEquilibrium(max_coefficient=.8)) != repr(ContractiveEquilibrium(max_coefficient=.9))
    assert repr(VAE(kl_weight=.1)) != repr(VAE(kl_weight=.2))
    assert repr(DDPM(steps=16)) != repr(DDPM(steps=32))
    assert repr(ConditionalShapeVAE(kl_weight=.01)) != repr(ConditionalShapeVAE(kl_weight=.02))


def test_linear_and_nonlinear_operator_checks():
    a=blur_operator((16,16),1.1); rng=np.random.default_rng(1)
    x=rng.normal(.2,.01,a.input_shape); y=a.A(x)+rng.normal(0,.01,x.shape)
    assert adjoint_error(a)<1e-10
    assert gradient_error(a,x,y)<1e-7
    impulse=np.zeros(x.shape); impulse[0,0]=1
    assert a.A(impulse).sum()==pytest.approx(1.)
    counts=rng.poisson(nonlinear_counts(a.A(x))); d=rng.normal(size=x.shape); d/=np.linalg.norm(d)
    f=lambda z:poisson_nll(nonlinear_counts(a.A(z)),counts)
    eps=1e-4
    fd=(f(x+eps*d)-f(x-eps*d))/(2*eps)
    assert fd==pytest.approx(np.vdot(count_gradient(a,x,counts),d),rel=1e-5,abs=1e-4)
    estimate,log=solve_quadratic(a,y,iterations=15)
    assert log[-1]['objective']<log[0]['objective']
    tv,_=fista_tv(a,y,iterations=4); assert np.isfinite(tv).all()


def test_mri_encoding_and_partition():
    rng=np.random.default_rng(0); n=16; x=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)); s=coil_maps(n,3)
    assert np.allclose(ifft2(fft2(x)),x)
    assert np.allclose(np.sum(abs(s)**2,axis=0),1)
    m=cartesian_mask(n,4,4,0); a=mri_operator(s,m)
    assert m.sum()==4*n and adjoint_error(a,complex_domain=True)<1e-10
    first,held=acquired_partition(m); assert not (first&held).any() and np.array_equal(first|held,m)
    y=a.A(x); assert np.all(y[:,~m]==0)
    estimate,_,_=sense_cg(a,y,.01,12); assert np.linalg.norm(a.A(estimate)-y)<np.linalg.norm(y)
    # PyTorch and NumPy implement the same complex forward/adjoint.
    xt=torch.tensor(x)[None]; st=torch.tensor(s)[None]; mt=torch.tensor(m)[None]
    assert np.allclose(encode(xt,st,mt)[0].numpy(),y)
    assert np.allclose(adjoint(torch.tensor(y)[None],st,mt)[0].numpy(),a.AH(y))


def test_tomography_material_and_phase():
    n=12; a,_=parallel_projector(n,np.arange(0,180,15),1.2)
    assert adjoint_error(a)<1e-10
    x=np.zeros((n,n)); x[3:9,4:8]=.02
    y=a.A(x); assert y.min()>=0
    rec,log=sirt(a,y,20); assert log[-1]<log[0]
    rng=np.random.default_rng(2); counts=rng.poisson(a.A(x*100)+.5)
    pet,nll=mlem(a,counts,12,.5)
    assert pet.min()>=0 and nll[-1]<=nll[0]+1e-6
    mats=np.stack([x,x*.3]); basis=np.array([[.02,.07],[.016,.035],[.012,.022]])
    line=np.stack([a.A(v) for v in mats]); dec,counts,mean=material_decompose(line,basis,1e9,rng)
    assert np.all(counts>=0) and np.all(mean>0)
    assert np.sqrt(np.mean((dec-line)**2))<.01
    phi=x-x.mean(); assert np.allclose(phase_recovery(phase_contrast(phi)),phi,atol=1e-10)


@pytest.mark.parametrize("size", (39, 40))
def test_fbp_preserves_asymmetric_target_location(size):
    reference = np.zeros((size, size))
    target = (size // 6, size * 2 // 3)
    reference[target] = 1
    angles = np.arange(0, 180, 2)
    projector, _ = parallel_projector(size, angles, spacing=1.2)
    sinogram = projector.A(reference)
    reconstruction = fbp(sinogram, angles, size, spacing=1.2)
    assert np.unravel_index(reconstruction.argmax(), reference.shape) == target
    assert np.allclose(fbp(sinogram[:, ::-1], angles[::-1], size, 1.2), reconstruction)


def test_restoration_forward_shapes_and_constant():
    rng=np.random.default_rng(3); x=np.ones((32,32),np.float32)*.4
    for kind in ('gaussian','poisson','rician'):
        low=degrade(x,rng,scale=2,kind=kind); assert low.shape==(16,16)
        assert np.isfinite(low).all() and interpolate(low,x.shape).shape==x.shape
    assert np.allclose(interpolate(x[::2,::2],x.shape),x,atol=1e-6)
    assert np.allclose(wiener_periodic(x,lam=.01),x/1.01,atol=1e-6)
    model=RestorationNet(); output=model(torch.zeros(2,1,32,32)); assert output.shape==(2,1,32,32)
    assert model(torch.zeros(2, 1, 31, 33)).shape == (2, 1, 31, 33)


def test_learned_inverse_forward_and_equilibrium_gradient():
    n=8;s=coil_maps(n,2);m=cartesian_mask(n,2,2); x=np.ones((n,n),complex)*.3; a=mri_operator(s,m); y=a.A(x)
    y_t=torch.tensor(y,dtype=torch.complex64)[None]; s_t=torch.tensor(s,dtype=torch.complex64)[None]; m_t=torch.tensor(m)[None]
    net=UnrolledMRI(steps=2); pred=net(y_t,s_t,m_t)
    assert pred.shape==(1,n,n) and torch.isfinite(pred).all()
    prior,log=pnp(a,y,iterations=3); assert np.isfinite(prior).all() and len(log)==3
    z,log,status=fixed_point(lambda v:.5*v+1,np.zeros(4)); assert status=='converged' and np.allclose(z,2,atol=1e-5)
    _,_,status=fixed_point(lambda v:v+1,np.zeros(4),max_iterations=2); assert status=='iteration_limit'
    eq=ContractiveEquilibrium(); b=torch.tensor(np.arange(n*n).reshape(n,n)/100.,dtype=torch.complex64)
    result=eq(b); alpha=eq.coefficient()
    average=(result+torch.roll(result,1,-1)+torch.roll(result,-1,-1)+torch.roll(result,1,-2)+torch.roll(result,-1,-2))/5
    assert torch.allclose(result,alpha*average+(1-alpha)*b,atol=1e-6)
    loss=result.abs().square().mean(); grad,=torch.autograd.grad(loss,eq.logit)
    with torch.no_grad():
        p=eq.logit.clone(); eps=.001; eq.logit.copy_(p+eps); hi=eq(b).abs().square().mean(); eq.logit.copy_(p-eps); lo=eq(b).abs().square().mean(); eq.logit.copy_(p)
    assert grad.item()==pytest.approx(((hi-lo)/(2*eps)).item(),abs=1e-4)
    mean,cov,draws=gaussian_posterior(np.eye(3),np.ones(3),1.,1.,draws=10)
    assert np.allclose(mean,.5) and np.allclose(cov,np.eye(3)*.5) and draws.shape==(10,3)


def test_generative_forward_loss_and_sampling():
    torch.manual_seed(1); x=torch.rand(2,1,8,8); c=torch.eye(2)
    vae=VAE(8); gan=GAN(8); ddpm=DDPM(steps=4); flow=RectifiedFlow()
    assert torch.isfinite(vae.loss(x,c)); assert vae(x,c)[0].shape==x.shape
    fake=gan.generate(torch.randn(2,12),c); assert fake.shape==x.shape and gan.logits(fake,c).shape==(2,1)
    assert torch.isfinite(ddpm.loss(x,c)) and torch.isfinite(flow.loss(x,c))
    assert torch.isfinite(ddpm.sample(c,8)).all()
    generated=flow.sample(c,8,steps=3); assert generated.shape==x.shape and torch.isfinite(generated).all()
    assert generation_statistics(generated,x)['pixel_diversity']>=0


def test_geometry_and_conditioning():
    d,p,a=heart_proxy(16,4,seed=0); s,o=sparse_views(d)
    assert d.shape==(4,16,16,16) and p[0]==0 and p[-1]<1
    interpolated=interpolation_baseline(s,o); assert np.array_equal(interpolated[o],s[o])
    sdf=signed_distance(d[0],(2.,2.,2.)); assert (sdf[d[0]]<0).all() and (sdf[~d[0]]>0).all()
    v,f=mesh(d[0],a); assert v.shape[1]==3 and f.shape[1]==3
    assert np.allclose(world_vertices(np.array([[1,2,3]]),a),[[2,4,6]])
    rows=geometry_metrics(d,d,o,a); assert all(r['dice']==1 and r['hd95_mm']==0 and r['ref_ml']==r['pred_ml'] for r in rows)
    st,ot,dt=[torch.tensor(z,dtype=torch.float32)[:,None] for z in (s,o,d)]; pt=torch.tensor(p,dtype=torch.float32)
    model=CompletionNet(); assert model(st,ot,pt).shape==st.shape
    gen=ConditionalShapeVAE(); assert torch.isfinite(gen.loss(st,ot,pt,dt))
    sample=gen.sample(st,ot,pt); assert torch.equal(sample[ot.bool()],st[ot.bool()])


def test_shape_vae_shares_the_training_latent_across_phases():
    model = ConditionalShapeVAE()
    dense, phase, _ = heart_proxy(12, 4, seed=5)
    sparse, observed = sparse_views(dense)
    inputs = [torch.as_tensor(x[:, None], dtype=torch.float32)
              for x in (sparse, observed, dense)]
    phase = torch.as_tensor(phase, dtype=torch.float32)
    captured = []
    with torch.no_grad():
        hook = model.decoder.register_forward_pre_hook(lambda _, args: captured.append(args[3]))
        try:
            loss = model.loss(*inputs[:2], phase, inputs[2], shared_sequence=True)
            sample = model.sample(*inputs[:2], phase, shared_sequence=True)
        finally:
            hook.remove()
    assert torch.isfinite(loss)
    for latent in captured:
        assert torch.equal(latent, latent[0].expand_as(latent))
    assert torch.equal(sample[inputs[1].bool()], inputs[0][inputs[1].bool()])


def test_bounded_policies_and_unseen_measurements():
    rng=np.random.default_rng(1); full=rng.normal(size=(16,16))+1j*rng.normal(size=(16,16)); initial=np.zeros(16,bool); initial[7:9]=True
    sim=LineSimulator(full,initial,6); obs,mask,budget=sim.state(); assert np.all(obs[~initial]==0) and budget==4
    modified=full.copy(); modified[~initial]+=1000
    obs2,mask2,budget2=LineSimulator(modified,initial,6).state()
    assert np.array_equal(obs,obs2)
    assert line_policy(obs,mask,budget,'adaptive',rng)==line_policy(obs2,mask2,budget2,'adaptive',rng)
    with pytest.raises(ValueError): sim.acquire(7)
    for policy in ('uniform','random','adaptive'):
        image,trace,m=run_lines(full,initial,6,policy); assert m.sum()==6 and len(trace)==4 and np.isfinite(image).all()
        ids=tile_policy(np.ones((4,4)),np.ones((4,4),bool),5,policy); assert len(set(ids))==5
    op=blur_operator((12,12)); y=np.ones((12,12)); x,trace,status=bounded_solver(op,y,steps=3)
    assert status=='stop' and np.allclose(x,y)


def test_haar_and_wavelet_prox():
    from mip07_operators import haar2,ihaar2,wavelet_prox,wavelet_cs
    x=np.random.default_rng(0).normal(size=(8,8))+1j*np.random.default_rng(1).normal(size=(8,8)); w=haar2(x)
    assert np.allclose(ihaar2(w),x) and np.isclose(np.linalg.norm(w),np.linalg.norm(x))
    assert np.allclose(wavelet_prox(np.ones((8,8)),.1,True),1)
    op=blur_operator((8,8)); estimate,log=wavelet_cs(op,op.A(x),iterations=4)
    assert np.isfinite(estimate).all() and len(log)==4


def test_nonlinear_equilibrium_implicit_vjp():
    from mip07_learned import ImplicitMRIEquilibrium
    n=8;s=torch.tensor(coil_maps(n,2),dtype=torch.complex128)[None];m=torch.tensor(cartesian_mask(n,2,2))[None]; x=torch.full((1,n,n),.3,dtype=torch.complex128); y=encode(x,s,m)
    model=ImplicitMRIEquilibrium(tolerance=1e-10).double()
    out=model(y,s,m); loss=out.abs().square().mean(); grad,=torch.autograd.grad(loss,model.logit)
    assert model.last_forward[-1]<=model.tolerance and model.last_backward[-1]<=model.tolerance
    with torch.no_grad():
        p=model.logit.clone(); eps=1e-4; model.logit.copy_(p+eps); hi=model(y,s,m).abs().square().mean(); model.logit.copy_(p-eps); lo=model(y,s,m).abs().square().mean(); model.logit.copy_(p)
    assert grad.item()==pytest.approx(((hi-lo)/(2*eps)).item(),abs=1e-6)


def test_motion_and_active_views():
    from mip07_geometry import radial_motion,warp_mask_scaling
    from mip07_adaptive import run_sparse_views,sparse_slice_policy
    d,p,a=heart_proxy(16,4,seed=2)
    disp,jac=radial_motion(d[0].shape,(2.,2.,2.),0.,.5); _,inverse=radial_motion(d[0].shape,(2.,2.,2.),.5,0.)
    assert disp.shape==(16,16,16,3) and jac*inverse==pytest.approx(1)
    assert np.array_equal(warp_mask_scaling(d[0],0.,1.),d[0])
    for policy in ('uniform','random','adaptive'):
        est,obs,trace=run_sparse_views(d[0],5,policy); assert obs[:,0,0].sum()==5 and np.array_equal(est[obs],d[0][obs]) and len(trace)==3


def test_stage_output_replacement_and_provenance(tmp_path):
    import json
    import pandas as pd
    from mip07_common import write_table,write_metadata
    write_table(tmp_path,'01_metrics.csv',[dict(case_id=0,value=.4),dict(case_id=1,value=.8)])
    write_table(tmp_path,'01_metrics.csv',[dict(case_id=2,value=.6)])
    saved=pd.read_csv(tmp_path/'01_metrics.csv'); assert saved.case_id.tolist()==[2]
    write_metadata(tmp_path,'01_contract.json',seed=2026,units='dimensionless',axes=['y','x'])
    meta=json.loads((tmp_path/'01_contract.json').read_text())
    assert meta['source']=='synthetic' and meta['clinical_validation'] is False and meta['schema_version']=='1.0'
    assert meta['units']=='dimensionless' and 'numpy' in meta['package_versions']
    assert not list(tmp_path.glob('*.tmp'))



def test_configurable_reconstruction_contracts():
    from mip07_training import metric_names, image_metrics
    assert metric_names({"metrics":[]}, ("rmse","ssim"), "rmse")==["rmse"]
    with pytest.raises(ValueError): metric_names({"metrics":["accuracy"]}, ("rmse",), "rmse")
    assert image_metrics(np.ones((8,8)), -np.ones((8,8)))["rmse"]==2
    model=RestorationNet(width=8,depth=3,normalization="group",dropout=.1)
    assert model(torch.zeros(2,1,32,32)).shape==(2,1,32,32)
