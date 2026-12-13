"""Independent, small numerical checks; no notebook execution or model training."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code' / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python_modules'))

from mip08_common import (biomarker, validate_registry, write_registry, read_authorised_npz,
    frame_average, bounded_fit, error_summary, FIELDS, SCHEMA)
from mip08_radiomics import (phantom, voxel_volume, physical_roi, to_hu,
    density_from_calibration, cross_section, glcm_features, run_length_features,
    block_resample)
from mip08_qmri import (relax, rf_x, inversion_recovery, echo_decay,
    fit_relaxation, fingerprint, sequence, dictionary, match_dictionary,
    fit_fingerprint, inverse_network)
from mip08_diffusion import (gradients, tensor_signal, tensor_fit,
    rotate_gradients, mixture, fit_mixture, discrete_fod, endpoint_graph)
from mip08_pet import (suv_bw, suvr, one_tissue, two_tissue, arterial_input,
    fit_one, mix_tracers, poisson_nll, fit_one_counts)
from mip08_perfusion import (asl_factor, asl_cbf, dsc_delta_r2, dsc_forward,
    dsc_deconvolution, tofts, fit_tofts, spgr_signal, dce_concentration,
    cvr_fit, delayed_stimulus)
from mip08_vascular import (oct_thickness, vessel_features, tortuosity,
    mammographic_density, spectral_unmix, track_pair, calibre_response)
from mip08_normative import (allometry, agreement, icc_absolute_single,
    subject_slope, conditional_intervals, gaussian_site_posterior,
    synthetic_population, fit_location_scale, location_scale_predict, support_flag)
from mip08_training import validate_fingerprints
from core.training_config import retain_epoch_previews


def test_inverse_rejects_misaligned_and_unrepresentable_targets():
    lower, upper = np.array([.4, .03]), np.array([2.3, .22])
    signals = np.ones((2, 4))
    targets = np.array([[1., .1], [1.5, .15]])
    validate_fingerprints((signals, targets), lower, upper, "Validation", feature_count=4)
    with pytest.raises(ValueError, match="matching parameter targets"):
        validate_fingerprints((signals, targets[:1]), lower, upper, "Validation")
    with pytest.raises(ValueError, match="outside"):
        validate_fingerprints((signals, targets + 3), lower, upper, "Training")


def test_extending_run_keeps_only_current_endpoint_previews(tmp_path):
    for name in ("02_inverse_preview_001.png", "02_inverse_preview_004.png", "02_inverse_preview_004_002.png",
                 "02_inverse_preview_008.png", "02_inverse_preview_008_002.png",
                 "02_inverse_preview_archive.png"):
        (tmp_path / name).touch()
    retain_epoch_previews(tmp_path, "02_inverse", {1, 8})
    assert {path.name for path in tmp_path.iterdir()} == {
        "02_inverse_preview_001.png", "02_inverse_preview_008.png", "02_inverse_preview_archive.png",
    }


def test_affine_volume_roi_and_calibration():
    image, mask, affine = phantom(7)
    affine[0,1] = .2  # Sheared but nonsingular physical coordinate map.
    assert voxel_volume(affine) == pytest.approx(1.28)
    assert physical_roi(image,mask,affine)['volume_mm3'] == pytest.approx(5120)
    assert cross_section(mask,affine,10) == pytest.approx(400*np.linalg.norm(np.cross(affine[:3,1],affine[:3,2])))
    assert np.allclose(to_hu([1024, 1124], 1., -1024.), [0,100])
    assert density_from_calibration([0],[-100,100],[.9,1.1])[0] == pytest.approx(1.)
    with pytest.raises(ValueError): density_from_calibration([200],[-100,100],[.9,1.1])
    with pytest.raises(ValueError): physical_roi(image,np.zeros_like(mask),affine)


def test_texture_and_resampling():
    x=np.full((4,4,4), 20.); m=np.ones_like(x,bool)
    f,p=glcm_features(x,m); assert f['contrast']==0 and f['joint_energy']==1
    r,_=run_length_features(x,m); assert r['short_run_emphasis']==pytest.approx(1/16)
    assert r['long_run_emphasis']==pytest.approx(16)
    a=np.diag([2.,.8,.8,1.]); coarse,mask,new,occ=block_resample(x,m,a)
    assert np.allclose(coarse,20) and mask.all() and np.allclose(occ,1)
    assert voxel_volume(new)*mask.sum()==pytest.approx(voxel_volume(a)*m.sum())
    assert np.allclose(new[:3,3],a[:3,:3]@np.full(3,.5))


def test_frame_and_rank():
    t=np.array([0.,1.,3.,5.]); assert np.allclose(frame_average(t,2*t+1,[0.,2.,5.]),[3,8])
    with pytest.raises(ValueError):frame_average(t,t,[-1,2])
    x=np.arange(5.)
    f=bounded_fit(lambda p:(p[0]+p[1])*x,3*x,[1,1],[0,0],[5,5])
    assert f['rank']==1 and f['qc']=='rank_deficient' and np.isnan(f['sd']).all()
    assert error_summary([1,2],[1,np.nan])['n_valid']==1


def test_bloch_relaxation_and_mapping():
    m=rf_x(np.array([0.,0.,1.]),np.pi/2)
    assert np.linalg.norm(m)==pytest.approx(1.)
    out=relax([1,0,0],.1,1.,.1,off_hz=2.5)
    assert out[0]==pytest.approx(0.,abs=1e-12)
    assert out[1]==pytest.approx(np.exp(-1))
    assert out[2]==pytest.approx(1-np.exp(-.1))
    ti=np.linspace(.05,3,20); te=np.linspace(.01,.2,20)
    a,b=fit_relaxation(ti,inversion_recovery(ti,1.2),te,echo_decay(te,.08))
    assert a['theta'][0]==pytest.approx(1.2,rel=1e-5)
    assert b['theta'][0]==pytest.approx(.08,rel=1e-5)


def test_fingerprint_inverse_and_forward_shape():
    protocol=sequence(11,48); params,signals=dictionary(protocol,n1=7,n2=7)
    q=params[10]; obs=fingerprint(q,*protocol)
    assert np.allclose(match_dictionary(obs,params,signals),q)
    f=fit_fingerprint(obs,protocol); assert np.allclose(f['theta'],q,rtol=1e-4)
    torch=pytest.importorskip('torch'); model=inverse_network(48)
    y=model(torch.zeros(3,48)); assert y.shape==(3,2) and torch.isfinite(y).all()
    assert (y>=0).all() and (y<=1).all()


def test_diffusion_tensor_and_rotation():
    b,g=gradients(); d=np.diag([.0017,.0003,.0003]); y=tensor_signal(b,g,d)
    f=tensor_fit(b,g,y); assert f['qc']=='valid'
    assert np.allclose(f['tensor'],d,atol=1e-10)
    assert f['ad']==pytest.approx(.0017) and f['rd']==pytest.approx(.0003)
    iso=tensor_fit(b,g,tensor_signal(b,g,np.eye(3)*.001)); assert iso['fa']==pytest.approx(0.,abs=1e-10)
    rot=np.array([[0.,-1,0],[1,0,0],[0,0,1]])
    assert np.allclose(y,tensor_signal(b,rotate_gradients(g,rot),rot@d@rot.T))
    with pytest.raises(ValueError):tensor_fit(b,np.vstack([np.zeros((2,3)),np.tile([1,0,0],(len(b)-2,1))]),y)


def test_compartment_orientation_and_graph():
    b=np.linspace(0,2500,24); q=[.0005,.0018,.55]
    f=fit_mixture(b,mixture(b,*q)); assert np.allclose(f['theta'],q,rtol=1e-3)
    b,g=gradients(); axes=np.eye(3); d1=np.diag([.0017,.0003,.0003]); d2=np.diag([.0003,.0017,.0003])
    w,e=discrete_fod(b,g,.4*tensor_signal(b,g,d1)+.6*tensor_signal(b,g,d2),axes)
    assert np.allclose(w,[.4,.6,0],atol=1e-6) and e<1e-7
    lab=np.zeros((5,3,3),int); lab[0]=1;lab[4]=2
    graph,lengths,dropped=endpoint_graph([np.array([[0,1,1],[4,1,1]])],lab,np.eye(4))
    assert graph[0,1]==graph[1,0]==1 and lengths[0]==4 and dropped==0


def test_pet_units_and_compartments():
    assert suv_bw(5000,200e6,70,decay_aligned=True)==pytest.approx(1.75)
    with pytest.raises(ValueError):suv_bw(5000,200e6,70,decay_aligned=False)
    assert suvr(6.,3.)==2
    t=np.linspace(0,20,401); cp=np.ones_like(t)*2
    exact=.25*2/.3*(1-np.exp(-.3*t))
    assert np.allclose(one_tissue(t,cp,.25,.3),exact)
    assert np.allclose(two_tissue(t,cp,.25,.3,0,.1),exact,atol=1e-9)
    cp=arterial_input(t); edges=np.linspace(0,20,21); q=np.array([.25,.27,.05]); y=frame_average(t,one_tissue(t,cp,*q),edges)
    f=fit_one(t,cp,edges,y); assert np.allclose(f['theta'],q,rtol=1e-4)
    same,_,_=mix_tracers(t,cp,cp,edges,[.1,.3,.25,.25]); other,_,_=mix_tracers(t,cp,cp,edges,[.2,.2,.25,.25]); assert np.allclose(same,other)
    with pytest.raises(ValueError):poisson_nll([1.5],[2.])


def test_count_fit_separate_measurement_domain():
    t=np.linspace(0,12,241); cp=arterial_input(t); edges=np.linspace(0,12,25)
    q=np.array([.25,.27,.05]); exposure=np.full(24,1e5); bg=np.ones(24)
    y=np.rint(exposure*frame_average(t,one_tissue(t,cp,*q),edges)+bg)
    fit=fit_one_counts(t,cp,edges,y,exposure,bg)
    assert np.allclose(fit['theta'],q,rtol=.02)


def test_asl_dsc_and_dce():
    factor=asl_factor(1000.,1.8); assert asl_cbf(50/factor,1000.,1.8,1.3)==pytest.approx(50)
    with pytest.raises(ValueError):asl_cbf(50/factor,1000.,1.8,2.5)
    c=np.linspace(0,4,8); assert np.allclose(dsc_delta_r2(1000*np.exp(-.03*c),1000,.03),c)
    t=np.linspace(0,8,81); cp=arterial_input(t); q=[.24,.32,.045]; ct=tofts(t,cp,*q)
    s=spgr_signal(1/1.2+4.5*ct,.005,15,1000)
    assert np.allclose(dce_concentration(s,.005,15,1000,1.2,4.5),ct,atol=1e-10)
    fit=fit_tofts(t,cp,ct); assert np.allclose(fit['theta'],q,rtol=1e-4)
    a = np.ones_like(t)
    y = dsc_forward(t, a, flow=.7, mtt=2)
    assert y[0] == 0
    assert y[-1] == pytest.approx(.7 * 2 * (1 - np.exp(-4)), rel=3e-4)
    deconv = dsc_deconvolution(t, a, y, regularisation=1e-8)
    assert deconv['rmse'] < 1e-6
    assert deconv['volume_proxy'] == pytest.approx(y[-1], abs=1e-6)


def test_cvr_known_lag_and_missing_stimulus():
    t=np.arange(120.); s=((t>20)&(t<40)).astype(float)+((t>70)&(t<95))
    y=1.5*delayed_stimulus(t,s,7)+.02*t
    fit,_=cvr_fit(t,s,y,np.arange(15)); assert fit['lag_s']==7 and fit['slope']==pytest.approx(1.5)
    with pytest.raises(ValueError):cvr_fit(t,np.zeros_like(t),y,np.arange(15))


def test_retinal_vessel_and_density_geometry():
    assert np.allclose(oct_thickness([2,3],[5,7],3.5),[10.5,14])
    with pytest.raises(ValueError):oct_thickness([5],[2],3.5)
    mask=np.zeros((7,7),bool);mask[3,1:6]=True; roi=np.ones_like(mask)
    f=vessel_features(mask,roi,[.1,.2]); assert f['area_fraction']==pytest.approx(5/49)
    assert f['length_density_mm_inv']==pytest.approx(.8/(49*.02))
    assert tortuosity([[0,0],[1,0],[2,0]])==1
    assert np.isnan(tortuosity([[0,0],[1,0],[0,0]]))
    assert mammographic_density(roi,mask)==pytest.approx(500/49)
    with pytest.raises(ValueError):mammographic_density(mask,roi)


def test_spectral_dynamic_and_tracking():
    a=np.array([[1.,.3],[.7,.8],[.1,1.1]]); truth=np.array([.3,.2]); dark=np.ones(3)*5; white=np.ones(3)*200
    signal=dark+(white-dark)*np.exp(-1.5*a@truth)
    got,res,_=spectral_unmix(signal,dark,white,a,1.5); assert np.allclose(got,truth) and res<1e-9
    with pytest.raises(ValueError):spectral_unmix(signal,dark,white,np.ones((3,2)),1.5)
    i,j,v=track_pair([[0,0],[10,10]],[[10,11],[0,1],[100,100]],[.1,.1],.1,2.)
    assert np.array_equal(j,[1,0]) and np.allclose(v,[[0,1],[0,1]])
    t=np.arange(0,12.); d=np.ones_like(t)*.1; d[4:8]=.11
    _,out=calibre_response(t,d,4,7); assert out['peak_percent']==pytest.approx(10.)


def test_tracking_maximises_feasible_matches_and_accepts_an_empty_frame():
    first = np.array([[0.], [.9]])
    second = np.array([[0.], [-.9]])
    i, j, velocity = track_pair(first, second, 1., 1., 1.)
    assert i.tolist() == [0, 1] and j.tolist() == [1, 0]
    assert np.allclose(velocity, -.9)
    i, j, velocity = track_pair(first, np.empty((0, 1)), 1., 1., 1.)
    assert not len(i) and not len(j) and velocity.shape == (0, 1)


def test_normative_agreement_and_support():
    sizes=np.linspace(1,2,50); model,exponent=allometry(sizes,3*sizes**1.4)
    assert exponent==pytest.approx(1.4)
    x=np.linspace(20,60,20); assert icc_absolute_single(np.column_stack([x,x]))==pytest.approx(1.)
    assert agreement(x,x+2)['bias']==pytest.approx(2.)
    assert subject_slope([0,1,3,5],[10,12,16,20])[0]==pytest.approx(2.)
    t=conditional_intervals([0,3],[0,0],[1,1]); assert np.array_equal(t['covered'],[True,False])
    posterior=gaussian_site_posterior([2.,2.],[0,0],prior_sd=1.,noise_sd=1.)
    assert posterior[0][0]==pytest.approx(4/3) and posterior[0][1]==pytest.approx(1/3)
    assert support_flag([[20,1.5,0],[80,2,1]],[[50,1.8,3]])[0]


def test_registry_replace_and_authorised_input(tmp_path):
    row=biomarker('s','CT','ROI','volume','mask count times voxel volume','mm3',5.,reference=5.,qc='valid',protocol='test',estimator='test')
    table=write_registry(tmp_path,1,[row]); assert tuple(table.columns)==FIELDS and table.schema.iloc[0]==SCHEMA
    row['value']=6.; write_registry(tmp_path,1,[row]); assert pd.read_csv(tmp_path/'01_biomarkers.csv').value.tolist()==[6.]
    with pytest.raises(ValueError):write_registry(tmp_path,1,[row,row])
    with pytest.raises(FileNotFoundError):read_authorised_npz(tmp_path/'absent.npz',('x',))
    np.savez(tmp_path/'input.npz',x=[1,2]); assert np.array_equal(read_authorised_npz(tmp_path/'input.npz',('x',))['x'],[1,2])
    with pytest.raises(ValueError):read_authorised_npz(tmp_path/'input.npz',('missing',))


def test_restored_registry_rejects_invalid_provenance_and_uncertainty():
    row = biomarker('case', 'CT', 'ROI', 'volume', 'known ROI', 'mm3', 5.,
                    qc='valid', protocol='reference', estimator='count')
    table = pd.DataFrame([row], columns=FIELDS)
    validate_registry(table)
    for invalid in (table.assign(source='unknown'), table.assign(status='synthetic_other'),
                    table.assign(uncertainty_sd=-1.), table.assign(value=np.nan)):
        with pytest.raises(ValueError):
            validate_registry(invalid)



def test_configurable_inverse_and_physical_metric_contract():
    from mip08_training import parameter_metrics, selected_errors
    torch=pytest.importorskip("torch")
    model=inverse_network(48,hidden=(16,8,4),normalization="layer",dropout=.1,activation="silu")
    prediction=model(torch.zeros(3,48))
    assert prediction.shape==(3,2) and torch.all((prediction>=0)&(prediction<=1))
    metrics=parameter_metrics(["mae"],[.4,.03],[2.3,.22])
    y=np.zeros((3,2)); z=np.ones((3,2))
    assert list(metrics)==["T1_mae_s","T2_mae_s"]
    assert metrics["T1_mae_s"](y,z)==pytest.approx(1.9)
    assert metrics["T2_mae_s"](y,z)==pytest.approx(.19)
    assert selected_errors([1,2],[1,np.nan],["rmse"])==dict(n=2,n_valid=1,rmse=0.)
    with pytest.raises(ValueError):parameter_metrics(["accuracy"],[.4,.03],[2.3,.22])


def test_completed_estimator_identity(tmp_path):
    from mip08_training import completed_fit
    path=tmp_path/"fit.joblib"
    calls=[]
    def fit():
        calls.append(1)
        return {"value":7}
    assert completed_fit(path,{"seed":1},np.arange(4),fit)=={"value":7}
    assert completed_fit(path,{"seed":1},np.arange(4),fit,resume=True)=={"value":7}
    assert len(calls)==1
    with pytest.raises(ValueError):completed_fit(path,{"seed":2},np.arange(4),fit,resume=True)
