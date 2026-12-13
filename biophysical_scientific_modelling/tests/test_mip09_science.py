"""Independent small numerical and interface tests; no full notebook or model training."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'python_modules'))
from mip09_common import field_errors, observed_order, save_arrays, save_json, save_table, physics_record
from mip09_numerics import integrate_ode, poisson_dirichlet, poisson_mixed, heat_1d, advection_periodic, solver_family
from mip09_geometry import ellipsoid_landmarks, rigid_align, shape_atlas, mask_surface, surface_topology, structured_tetrahedra, tetra_quality
from mip09_mechanics import elasticity_matrix, tetra_element, axial_benchmark, bar_1d, graded_bar, nonlinear_bar, synthetic_modulus, solve_elasticity
from mip09_flow import tube_reference, tube_fv, channel_steady, unsteady_channel, vessel_radius_profile, doppler_projection
from mip09_radiotherapy import dose_grid, check_ct_frame, rasterise_contours, resample_dose, weighted_dvh, dosiomics
from mip09_inverse import logistic, reaction_diffusion, observation_operator, direct_fit, forward_grid, grid_posterior, posterior_predictive, local_sensitivity


def test_surrogates_require_distinct_in_range_case_indices():
    pytest.importorskip("torch")
    from mip09_surrogates import validate_case_splits

    train, held = validate_case_splits([0, 2], [1], 3)
    assert train.tolist() == [0, 2] and held.tolist() == [1]
    with pytest.raises(ValueError, match="overlap"):
        validate_case_splits([0, 2], [2], 3)
    with pytest.raises(ValueError, match="in-range"):
        validate_case_splits([-1], [2], 3)
    with pytest.raises(ValueError, match="repeated"):
        validate_case_splits([0, 0], [2], 3)


def test_ode_convergence_and_undefined_relative_error():
    errors={}
    for method in ('euler','rk4'):
        error=[]
        for n in (20,40,80):
            t=np.linspace(0,1,n+1); u=integrate_ode(lambda t,y:-2*y,[1.],t,method)[:,0]
            error.append(field_errors(u,np.exp(-2*t))['rmse'])
        errors[method]=observed_order(error,[1/20,1/40,1/80])[-1]
    assert .9<errors['euler']<1.2 and 3.8<errors['rk4']<4.3
    assert np.isnan(field_errors([1.],[0.])['relative_l2'])


def test_poisson_manufactured_and_mixed():
    errors=[]; mixed=[]
    for n in (16,32,64):
        x=np.linspace(0,1,n+1); exact=np.sin(np.pi*x)+.1*x; s=np.pi**2*np.sin(np.pi*x)
        u,r=poisson_dirichlet(x,s,right=.1); v,rr=poisson_mixed(x,s,right_gradient=-np.pi+.1)
        assert r<1e-10 and rr<1e-10 and u[0]==0 and u[-1]==.1
        errors.append(field_errors(u,exact)['rmse']); mixed.append(field_errors(v,exact)['rmse'])
    assert 1.8<observed_order(errors,[1/16,1/32,1/64])[-1]<2.2
    assert 1.7<observed_order(mixed,[1/16,1/32,1/64])[-1]<2.3


def test_heat_and_periodic_mass():
    x=np.linspace(0,1,33); initial=np.sin(np.pi*x); k=.1; duration=.1; h=x[1]-x[0]
    semi=initial*np.exp(-4*k*np.sin(np.pi*h/2)**2*duration/h**2)
    for method in ('explicit','implicit'):
        a,_=heat_1d(x,initial,k,duration,64,method); b,_=heat_1d(x,initial,k,duration,128,method)
        assert np.linalg.norm(b-semi)<np.linalg.norm(a-semi) and np.allclose(b[[0,-1]],0)
    with pytest.raises(ValueError): heat_1d(x,initial,k,duration,1)
    p=np.arange(50,dtype=float); q=advection_periodic(p,.4,.02,.01,5)
    assert np.isclose(q.sum(),p.sum())


def test_train_only_shape_and_rigid_alignment():
    ref=ellipsoid_landmarks([.02,.01,.03],6,12); rotated=ref@np.array([[0,1,0],[-1,0,0],[0,0,1]])+1
    assert np.allclose(rigid_align(rotated,ref),ref,atol=1e-12)
    cov=np.linspace(0,1,8); shapes=np.stack([ellipsoid_landmarks([.02+.002*v,.01,.03],6,12) for v in cov]); tr=np.arange(5); held=np.arange(5,8)
    a=shape_atlas(shapes,cov,tr,held,2); shapes[held]*=3; b=shape_atlas(shapes,cov,tr,held,2)
    assert np.allclose(a['mean'],b['mean']) and np.allclose(a['basis'],b['basis'])
    assert not a['conditional_supported'][held].any()
    with pytest.raises(ValueError): shape_atlas(shapes,cov,tr,np.array([3,5]))


def test_mesh_orientation_volume_and_tags():
    v,t,b,tags=structured_tetrahedra((.04,.02,.01),(3,2,1)); q=tetra_quality(v,t)
    assert np.isclose(q['signed_volume_m3'].sum(),.04*.02*.01)
    assert (q['mean_ratio']>0).all() and (q['mean_ratio']<=1+1e-12).all()
    assert set(tags)=={'xmin','xmax','ymin','ymax','zmin','zmax'}
    assert surface_topology(v,b)['watertight_edge_test']
    # Outward orientation relative to the solid centre.
    normal=np.cross(v[b[:,1]]-v[b[:,0]],v[b[:,2]]-v[b[:,0]])
    assert np.all(np.einsum('ij,ij->i',normal,v[b].mean(1)-v.mean(0))>0)
    bad=t.copy(); bad[0,[1,2]]=bad[0,[2,1]]
    with pytest.raises(ValueError): tetra_quality(v,bad)


def test_staged_mesh_requires_complete_exterior_faces_with_correct_labels():
    from mip09_geometry import validate_rectangular_mesh
    lengths = (.04, .02, .01)
    v, t, boundary, tags = structured_tetrahedra(lengths, (2, 2, 2))
    validate_rectangular_mesh(v, t, boundary, tags, lengths)
    for faces, labels in ((boundary[:-1], tags[:-1]),
                          (boundary, np.roll(tags, 1))):
        with pytest.raises(ValueError):
            validate_rectangular_mesh(v, t, faces, labels, lengths)


def test_mask_physical_volume_and_surface():
    mask=np.zeros((9,9,9),bool); mask[2:7,2:7,2:7]=True; v,f,vol=mask_surface(mask,np.diag([2.,3.,4.,1.]))
    assert np.isclose(vol,125*24*1e-9) and surface_topology(v,f)['watertight_edge_test']
    assert np.allclose(v.min(0),[.003,.0045,.006])
    mask[0,3,3]=True
    with pytest.raises(ValueError): mask_surface(mask,np.eye(4))


def test_tetra_stiffness_patch_and_equilibrium():
    v,t,b,tags=structured_tetrahedra((.04,.02,.02),(2,1,1)); k,_,_,_=tetra_element(v[t[0]],2e8,.25)
    assert np.allclose(k,k.T,rtol=1e-10,atol=1e-8)
    result=axial_benchmark(v,t,b,tags)
    assert np.allclose(result['displacement_m'],result['exact_displacement_m'],rtol=1e-7,atol=1e-11)
    assert np.linalg.norm(result['balance_n'])<1e-7 and result['free_residual_n']<1e-7
    assert np.isclose(result['work_j'],2*result['energy_j'],rtol=1e-8)
    assert np.allclose(result['stress_pa'][:,0],1e5,rtol=1e-8) and np.allclose(result['stress_pa'][:,1:],0,atol=1e-6)
    with pytest.raises(ValueError): elasticity_matrix(1.,.5)
    with pytest.raises(ValueError): solve_elasticity(v,t,2e8,.25,np.zeros_like(v),[0])


def test_bar_and_material_nonlinearity():
    x,u,r=bar_1d(.04,.0004,2e8,40.,8)
    assert np.allclose(u,x*40/(.0004*2e8)) and abs(r.sum()+40)<1e-8
    errors=[]
    for n in (4,8,16):
        _,u,ref=graded_bar(.04,.0004,2e8,1.,40.,n); errors.append(field_errors(u,ref)['rmse'])
    assert observed_order(errors,[.01,.005,.0025])[-1]>1.7
    value,hist=nonlinear_bar(400.,.0004,.04,2e8,5e12)
    assert 0<value<400*.04/(.0004*2e8) and abs(hist[-1]['residual_n'])<1e-6
    rho,mod=synthetic_modulus([0,1000]); assert rho[1]>rho[0] and mod[1]>mod[0]
    with pytest.raises(ValueError): synthetic_modulus([-1])


def test_flow_poisseuille_refinement_and_wall_flux():
    a=tube_fv(cells=8); b=tube_fv(cells=32)
    assert b['rmse']<a['rmse']/8 and b['residual']<1e-10
    assert abs(b['flow_m3_s']-b['flow_reference_m3_s'])<abs(a['flow_m3_s']-a['flow_reference_m3_s'])
    assert np.isclose(b['wall_shear_pa'],b['wall_shear_reference_pa'],rtol=1e-8)
    assert b['inlet_outlet_imbalance_m3_s']==0


def test_unsteady_flow_and_doppler():
    y,u,ref,res=channel_steady(.003,500.,.0035,33)
    assert np.allclose(u,ref,atol=1e-10) and res<1e-10 and u[0]==0 and u[-1]==0
    y,u,ref,_=unsteady_channel(.003,.0035,1060.,500.,65,.15,8); _,v,_,_=unsteady_channel(.003,.0035,1060.,500.,65,.15,64)
    assert np.linalg.norm(v-ref)<np.linalg.norm(u-ref)
    vel=np.array([[2.,0,0],[1.,2.,0]]); beam=np.array([[.6,.8,0],[1.,0,0]])
    projected=doppler_projection(vel,beam,[True,False]); assert np.isclose(projected[0],1.2) and np.isnan(projected[1])
    with pytest.raises(ValueError): doppler_projection(vel,beam*2,[True,False])
    radii,centres=vessel_radius_profile(np.ones((4,3,3),bool),[.001,.001,.001]); assert np.allclose(radii,np.sqrt(9e-6/np.pi))


def test_independent_solver_reference_and_surrogate_contract():
    from mip09_surrogates import validate_family
    f=solver_family(points=33,n_train=5,n_validation=2,n_test=2,n_ood=2); f.pop('metrics'); split=validate_family(f)
    assert sum(map(len,split.values()))==len(f['case_id']) and np.max(np.abs(f['targets']-f['analytic']))<.02
    bad=dict(f,case_id=np.repeat(f['case_id'][0],len(f['case_id'])))
    with pytest.raises(ValueError): validate_family(bad)
    corrupted = f['targets'].copy()
    corrupted[0, 5] += 1e-4
    with pytest.raises(ValueError, match='discrete forcing'):
        validate_family(dict(f, targets=corrupted))


def test_torch_operator_shapes_finite_gradients_and_checkpoint(tmp_path):
    import torch
    from mip09_surrogates import PointMLP,ConvBaseline,FNO1d,DeepONet,ChainGraph,ParametricPINN,pinn_residual
    from mip09_common import save_checkpoint
    torch.manual_seed(902); x=torch.randn(2,17,5)
    for factory in (PointMLP,ConvBaseline,FNO1d,DeepONet,ChainGraph):
        model=factory(); y=model(x); assert y.shape==(2,17) and torch.isfinite(y).all()
        # A small backward pass checks complex spectral/autograd paths, without optimisation.
        y.square().mean().backward(); assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        path=tmp_path/'05_checkpoint.pt'; save_checkpoint(path,model,{'model':factory.__name__}); clone=factory(); clone.load_state_dict(torch.load(path,weights_only=True)['state_dict']); assert torch.allclose(y,clone(x))
    p=torch.tensor([[1.,.7,.2,.1,-.1],[.8,.5,.1,0.,.2]],dtype=torch.float64); grid=torch.linspace(0,1,17,dtype=torch.float64).expand(2,-1)
    class Exact(torch.nn.Module):
        def forward(self,p,x): return p[:,1,None]*torch.sin(torch.pi*x)+p[:,2,None]*torch.sin(2*torch.pi*x)+p[:,3,None]*(1-x)+p[:,4,None]*x
    _,r=pinn_residual(Exact(),p,grid); assert r.abs().max()<1e-10
    model=ParametricPINN().double(); u,r=pinn_residual(model,p,grid); assert torch.allclose(u[:,0],p[:,3]) and torch.allclose(u[:,-1],p[:,4]); (r.square().mean()+u.square().mean()).backward(); assert all(torch.isfinite(q.grad).all() for q in model.parameters() if q.grad is not None)


def test_gp_uncertainty_small_independent_fit():
    # This is a closed-form GP calculation, not neural network training.
    from mip09_surrogates import gp_baseline
    f=solver_family(points=17,n_train=5,n_validation=2,n_test=2,n_ood=2)
    m,s,_,_=gp_baseline(f['parameters'],f['targets'],np.arange(5),np.array([7,8]))
    assert m.shape==(2,17) and s.shape==(2,17) and np.isfinite(s).all() and (s>=0).all()


def fixture_dose():
    return SimpleNamespace(Modality='RTDOSE',DoseUnits='GY',DoseType='PHYSICAL',FrameOfReferenceUID='dummy',DoseSummationType='PLAN',ImagePositionPatient=[10.,20.,30.],ImageOrientationPatient=[1.,0.,0.,0.,1.,0.],PixelSpacing=[2.,3.],GridFrameOffsetVector=[0.,4.,8.],Rows=6,Columns=7,DoseGridScaling=.01,pixel_array=np.full((3,6,7),700,dtype=np.uint16))


def test_dose_scaling_geometry_and_contours():
    rt=fixture_dose(); result=dose_grid(rt,'dummy'); a=result['affine_kji_lps_mm']; assert np.allclose(result['dose_gy'],7.) and np.isclose(result['voxel_volume_mm3'],24)
    assert np.allclose(a@np.array([1,2,3,1]),[19,24,34,1]); assert np.allclose(resample_dose(result,(3,6,7),a,'dummy'),7.)
    idx=np.array([[1,.5,.5],[1,3.5,.5],[1,3.5,4.5],[1,.5,4.5]]); p=idx@a[:3,:3].T+a[:3,3]; m=rasterise_contours([p],(3,6,7),a); assert m.sum()==12
    with pytest.raises(ValueError): dose_grid(rt,'wrong')
    with pytest.raises(ValueError): resample_dose(result,(3,6,7),a,'wrong')
    rt.DoseUnits='RELATIVE'
    with pytest.raises(ValueError): dose_grid(rt)
    ct=[SimpleNamespace(FrameOfReferenceUID='dummy',SOPInstanceUID='ct1')]; struct=SimpleNamespace(ReferencedFrameOfReferenceSequence=[SimpleNamespace(FrameOfReferenceUID='dummy')],ROIContourSequence=[SimpleNamespace(ContourSequence=[SimpleNamespace(ContourImageSequence=[SimpleNamespace(ReferencedSOPInstanceUID='ct1')])])]); assert check_ct_frame(ct,struct,result)
    struct.ReferencedFrameOfReferenceSequence[0].FrameOfReferenceUID='wrong'
    with pytest.raises(ValueError): check_ct_frame(ct,struct,result)


def test_dose_coverage_and_boundary_are_geometric():
    rt = fixture_dose()
    dose = dose_grid(rt)
    affine = dose['affine_kji_lps_mm']
    indices = np.array([[1, 1, 1], [1, 3, 1], [1, 3, 4], [1, 1, 4]])
    points = indices @ affine[:3, :3].T + affine[:3, 3]
    mask = rasterise_contours([points], (3, 6, 7), affine)
    assert mask.sum() == 12
    assert np.array_equal(mask, rasterise_contours([points[::-1]], mask.shape, affine))
    shifted = affine.copy()
    shifted[:3, 3] += affine[:3, 2] * 2e-5
    assert np.isnan(resample_dose(dose, mask.shape, shifted, dose['frame'])[:, :, -1]).all()


def test_dvh_conventions_and_partial_volume():
    d=np.array([2.,4.,6.,8.]); w=np.array([1.,1.,.5,.5]); v=weighted_dvh(d,w,2.,[0.,3.,5.,7.,9.])
    assert np.isclose(v['volume_cm3'],.006) and np.isclose(v['mean_gy'],13/3)
    assert v['d95_gy']==2 and v['d50_gy']==4 and v['d02_gy']==8
    assert np.all(np.diff(v['cumulative_fraction'])<=0) and np.isclose(v['differential_fraction'].sum(),1)
    m=np.ones((2,3,4),bool); v=weighted_dvh(np.full(m.shape,7.),m,8.); assert v['d95_gy']==7 and v['mean_gy']==7
    assert dosiomics(np.full(m.shape,7.),m,[1,1,1])['mean_abs_axis_gradient_gy_mm']==0
    with pytest.raises(ValueError): weighted_dvh([np.nan],[1.],2.)


def test_reaction_diffusion_mass_positivity_and_logistic():
    t=np.array([0.,1.,2.,4.]); u=np.full(20,.2); v=reaction_diffusion(u,.3,.2,1.,1.,t,max_dt=.01)
    assert np.max(np.abs(v[:,0]-logistic(t,.2,.2,1.)))<.0003
    p=.1+.2*np.exp(-((np.arange(20)-10)/3)**2); z=reaction_diffusion(p,.4,0.,1.,1.,t)
    assert np.allclose(z.sum(1),p.sum()) and np.all((z>=0)&(z<=1))
    perturb=reaction_diffusion(p,.4,.2,1.,1.,t,discrepancy=.05); clean=reaction_diffusion(p,.4,.2,1.,1.,t)
    assert np.max(perturb-clean)>0
    with pytest.raises(ValueError): reaction_diffusion(p,-1,.2,1.,1.,t)


def test_inverse_recovery_prior_prediction_and_grid():
    t=np.array([1.,2.,4.,6.]); x=np.arange(18.); initial=.1+.3*np.exp(-((x-8)/3)**2)
    def forward(p): return observation_operator(reaction_diffusion(initial,*p,1.,1.,t,max_dt=.1),[3,8,14])
    truth=np.array([.3,.2]); obs=forward(truth); recovered,info=direct_fit(forward,obs,.01,([.1,.1],[.5,.3]),[[.15,.15],[.45,.25]])
    assert np.allclose(recovered,truth,atol=1e-5) and info['jacobian_singular_values'][-1]>0
    p,z,surrogate=forward_grid(forward,([.1,.3,.5],[.1,.2,.3])); assert np.allclose(surrogate(truth),obs)
    w=grid_posterior(p,z,obs,.01); assert np.isclose(w.sum(),1) and np.allclose(p[w.argmax()],truth)
    with pytest.raises(ValueError, match='Cartesian'):
        grid_posterior(p[:-1], z[:-1], obs, .01)
    with pytest.raises(ValueError, match='aligned'):
        direct_fit(lambda theta: obs[None, :], obs, .01, ([.1, .1], [.5, .3]), [[.2, .2]])
    rng=np.random.default_rng(902); pred=posterior_predictive(p,z,w,.01,rng,draws=300)
    assert pred['predictive_interval'].shape==(2,len(obs)) and np.isfinite(pred['parameter_mean']).all()
    j=local_sensitivity(forward,truth); assert j.shape==(len(obs),2) and np.linalg.matrix_rank(j)==2


def test_current_outputs_and_provenance(tmp_path):
    path=tmp_path/'01_values.npz'; save_arrays(path,x=np.arange(3)); save_arrays(path,x=np.arange(2))
    with np.load(path,allow_pickle=False) as f: assert f['x'].shape==(2,)
    path=tmp_path/'01_records.csv'; save_table(path,[{'a':1},{'a':2}]); save_table(path,[{'a':3}]); assert len(path.read_text().splitlines())==2
    rec=physics_record('synthetic','flow',2.,'m^3/s',frame='axisymmetric',reference='analytic',method='FV',qc='test'); assert rec['status']=='simulated' and rec['uncertainty_sd'] is None
    save_json(tmp_path/'01_record.json',rec)
    with pytest.raises(ValueError): physics_record('synthetic','flow',2.,'m^3/s',frame='axisymmetric',reference='analytic',method='FV',qc='test',uncertainty=-1)


def test_mip05_surface_contract(tmp_path):
    import json
    from mip09_geometry import read_mip05_surface
    v,t,f,tags=structured_tetrahedra(cells=(2,1,1))
    metadata={'schema':'MIP05.mesh.v1','physical_frame':'LPS','units':'mm','case_id':'synthetic','region':'fixed','boundary_contact':False,'source':'analytic','method_version':'V9','qc_status':'synthetic','voxel_xyz_to_lps_mm':np.eye(4).tolist()}
    path=tmp_path/'mesh.npz'; np.savez_compressed(path,vertices_xyz_mm=v*1000,faces=f,metadata_json=np.array(json.dumps(metadata)))
    vertices,faces,_,quality=read_mip05_surface(path,expected_case='synthetic',expected_region='fixed'); assert np.allclose(vertices,v) and np.array_equal(faces,f) and quality['watertight_edge_test']
    with pytest.raises(ValueError): read_mip05_surface(path,expected_case='other',expected_region='fixed')


def test_planning_ct_and_referenced_roi():
    from mip09_radiotherapy import ct_grid, roi_contours
    ct=[SimpleNamespace(Modality='CT',FrameOfReferenceUID='dummy',SeriesInstanceUID='series',SOPInstanceUID=f'ct{i}',Rows=6,Columns=7,ImageOrientationPatient=[1.,0.,0.,0.,1.,0.],PixelSpacing=[2.,3.],ImagePositionPatient=[10.,20.,30.+4*i]) for i in (2,0,1)]
    g=ct_grid(ct,'dummy'); assert g['sop_to_slice']=={'ct0':0,'ct1':1,'ct2':2} and np.isclose(g['voxel_volume_mm3'],24)
    idx=np.array([[1,.5,.5],[1,3.5,.5],[1,3.5,4.5],[1,.5,4.5]]); a=g['affine_kji_lps_mm']; p=idx@a[:3,:3].T+a[:3,3]
    c=SimpleNamespace(ContourGeometricType='CLOSED_PLANAR',ContourImageSequence=[SimpleNamespace(ReferencedSOPInstanceUID='ct1')],ContourData=p.ravel(),NumberOfContourPoints=4)
    rt=SimpleNamespace(StructureSetROISequence=[SimpleNamespace(ROINumber=1,ReferencedFrameOfReferenceUID='dummy')],ROIContourSequence=[SimpleNamespace(ReferencedROINumber=1,ContourSequence=[c])]); contours=roi_contours(rt,1,g)
    assert rasterise_contours(contours,g['shape'],a).sum()==12
    c.ContourImageSequence[0].ReferencedSOPInstanceUID='ct0'
    with pytest.raises(ValueError): roi_contours(rt,1,g)


def test_field_metrics_with_solver_reference():
    from mip09_surrogates import evaluate_field, validate_family
    f=solver_family(points=33,n_train=5,n_validation=2,n_test=2,n_ood=2); roles=validate_family(f); ix=roles['test']
    rows=evaluate_field(f['targets'][ix],f['targets'][ix],f['analytic'][ix],f['inputs'][ix],f['case_id'][ix],f['split'][ix],'reference')
    assert all(r['rmse']==0 and r['integral_error']==0 and r['residual_rmse']<1e-9 and r['bc_max_error']<1e-12 for r in rows)


 
 
def test_configurable_surrogate_and_metric_contracts():
    torch=pytest.importorskip("torch")
    from mip09_surrogates import PointMLP,ConvBaseline,FNO1d,DeepONet,ChainGraph,ParametricPINN
    from mip09_training import field_metrics,metric_names
    field=torch.zeros(2,17,5)
    for model in (PointMLP(width=8,depth=3,normalization="layer"),ConvBaseline(width=8,depth=3,kernel_size=3,normalization="batch"),
                  FNO1d(width=8,modes=5,depth=2,normalization="group"),DeepONet(sensors=7,width=8,depth=2),ChainGraph(width=8,depth=2)):
        assert model(field).shape==(2,17)
    with pytest.raises(ValueError):ParametricPINN(activation="relu")
    params=torch.tensor([[1.,1.,.1,.2,.3]])
    pred=ParametricPINN(width=8,depth=3)(params,torch.linspace(0,1,17)[None])
    assert torch.allclose(pred[:,[0,-1]],params[:,3:5])
    raw=np.zeros((2,17,5));raw[:,:,4]=np.linspace(0,1,17);raw[:,:,1]=1.
    assert field_metrics(np.ones((2,17)),np.zeros((2,17)),raw,["rmse","linf"])=={"rmse":1.,"linf":1.}
    with pytest.raises(ValueError):metric_names(["accuracy"])
