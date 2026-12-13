# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Physical correspondence, statistical shapes and structured tetrahedra."""
from __future__ import annotations

from collections import Counter
from itertools import combinations, permutations

import numpy as np
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge


# ========================= 01. Shape Representations =========================
def ellipsoid_landmarks(axes, n_lat=12, n_lon=24):
    """Corresponded latitude/longitude points, including the two poles (metres)."""
    a=np.asarray(axes,float)
    if a.shape!=(3,) or np.any(a<=0) or not np.isfinite(a).all() or n_lat<3 or n_lon<4:
        raise ValueError('Three positive semi-axes and valid angular sampling required.')
    t,p=np.meshgrid(np.linspace(0,np.pi,n_lat+1)[1:-1], np.linspace(0,2*np.pi,n_lon,endpoint=False),indexing='ij')
    unit=np.stack([np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)],-1).reshape(-1,3)
    return np.vstack([[0,0,1],unit,[0,0,-1]])*a


def rigid_align(points, reference):
    """Proper rotation + translation, preserving physical scale and correspondence."""
    p,q=np.asarray(points,float),np.asarray(reference,float)
    if p.shape!=q.shape or p.ndim!=2 or p.shape[1]!=3 or not np.isfinite([p,q]).all():
        raise ValueError('Aligned finite landmark matrices required.')
    pc,qc=p.mean(0),q.mean(0)
    u,_,vt=np.linalg.svd((p-pc).T@(q-qc))
    correction=np.eye(3); correction[-1,-1]=np.linalg.det(u@vt)
    r=u@correction@vt
    return (p-pc)@r+qc


def shape_atlas(shapes, covariates, train_indices, held_indices, n_components=4, *, ridge_alpha=1e-3, alignment_iterations=50, alignment_tolerance=1e-10):
    """Fit generalised rigid Procrustes, PCA and conditional ridge on train only."""
    shapes,cov=np.asarray(shapes,float),np.asarray(covariates,float).reshape(-1,1)
    tr,te=np.asarray(train_indices,int),np.asarray(held_indices,int)
    if shapes.ndim!=3 or shapes.shape[-1]!=3 or len(cov)!=len(shapes) or not np.isfinite(shapes).all() or not np.isfinite(cov).all():
        raise ValueError('Invalid shape/cohort arrays.')
    if len(tr)<3 or not len(te) or len(set(tr))!=len(tr) or len(set(te))!=len(te) or set(tr)&set(te) or min(*tr,*te)<0 or max(*tr,*te)>=len(shapes):
        raise ValueError('Unique independent shape cases required.')
    ref=shapes[tr[0]]-shapes[tr[0]].mean(0)
    if min(n_components,alignment_iterations)<1 or ridge_alpha<0 or alignment_tolerance<=0:raise ValueError("Invalid atlas configuration.")
    for _ in range(alignment_iterations):
        aligned=np.stack([rigid_align(shapes[i],ref) for i in tr])
        updated=aligned.mean(0)
        if np.linalg.norm(updated-ref)<alignment_tolerance:
            ref=updated; break
        ref=updated
    aligned=np.stack([rigid_align(s,ref) for s in shapes])
    flat=aligned.reshape(len(aligned),-1)
    pca=PCA(n_components=min(n_components,len(tr)-1,flat.shape[1]),svd_solver='full').fit(flat[tr])
    scores=pca.transform(flat)
    reconstructed=pca.inverse_transform(scores).reshape(aligned.shape)
    conditional=Ridge(alpha=ridge_alpha).fit(cov[tr],scores[tr])
    supported=(cov[:,0]>=cov[tr,0].min())&(cov[:,0]<=cov[tr,0].max())
    conditioned=np.full_like(aligned,np.nan)
    conditioned[supported]=pca.inverse_transform(conditional.predict(cov[supported])).reshape(-1,*aligned.shape[1:])
    return {'aligned':aligned,'mean':pca.mean_.reshape(-1,3),'basis':pca.components_,
            'variance_ratio':pca.explained_variance_ratio_,'scores':scores,'reconstruction':reconstructed,
            'conditional':conditioned,'conditional_supported':supported,'train':tr,'held':te}


def surface_errors(points, reference):
    """Symmetric sampled surface distance and matched landmark RMS (metres)."""
    p,q=np.asarray(points,float),np.asarray(reference,float)
    d1=cKDTree(q).query(p)[0]; d2=cKDTree(p).query(q)[0]
    return {'symmetric_mean_m':float((d1.mean()+d2.mean())/2),
            'sampled_hd95_m':float(max(np.quantile(d1,.95),np.quantile(d2,.95))),
            'landmark_rmse_m':float(np.sqrt(np.mean(np.sum((p-q)**2,axis=1)))) if p.shape==q.shape else np.nan}


# ======================= 02. Physical Geometry and Mesh ======================
def mask_surface(mask, affine_mm):
    """Extract a closed labelled mask surface in metres from an explicit mm affine."""
    from skimage.measure import marching_cubes
    m=np.asarray(mask,bool); a=np.asarray(affine_mm,float)
    if m.ndim!=3 or not m.any() or m.all() or a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1]) or abs(np.linalg.det(a[:3,:3]))<1e-12:
        raise ValueError('Nontrivial 3D mask and valid voxel-to-world mm affine required.')
    # Padding closes surfaces touching the acquisition grid; flag this upstream.
    if any(np.take(m,i,axis=ax).any() for ax in range(3) for i in (0,-1)):
        raise ValueError('Mask touches the field of view; closed anatomy is not established.')
    v,f,_,_=marching_cubes(m.astype(float),level=.5)
    world=(v@a[:3,:3].T+a[:3,3])/1000
    if np.linalg.det(a[:3,:3])<0: f=f[:,[0,2,1]]
    return world,f,abs(np.linalg.det(a[:3,:3]))*m.sum()/1e9


def surface_topology(vertices, faces):
    v,f=np.asarray(vertices,float),np.asarray(faces,int)
    if f.ndim!=2 or f.shape[1]!=3 or not len(f) or np.any(f<0) or np.any(f>=len(v)):
        raise ValueError('Valid triangular connectivity required.')
    counts=Counter(tuple(sorted(e)) for tri in f for e in combinations(tri,2))
    areas=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)/2
    return {'boundary_edges':sum(n==1 for n in counts.values()),'nonmanifold_edges':sum(n>2 for n in counts.values()),
            'degenerate_faces':int(np.sum(areas<=np.finfo(float).tiny)),
            'watertight_edge_test':all(n==2 for n in counts.values())}


def structured_tetrahedra(lengths=(.04,.02,.02), cells=(4,2,2)):
    """Conforming six-tet Freudenthal decomposition per rectangular cell (SI)."""
    lengths=np.asarray(lengths,float); cells=np.asarray(cells,int)
    if lengths.shape!=(3,) or cells.shape!=(3,) or np.any(lengths<=0) or np.any(cells<1) or not np.isfinite(lengths).all():
        raise ValueError('Positive physical dimensions and cell counts required.')
    dims=tuple(cells+1)
    points=np.stack(np.meshgrid(*[np.linspace(0,l,n+1) for l,n in zip(lengths,cells)],indexing='ij'),-1).reshape(-1,3)
    index=np.arange(len(points)).reshape(dims); tets=[]
    for base in np.ndindex(*cells):
        for perm in permutations(range(3)):
            p=np.array(base); path=[index[tuple(p)]]
            for axis in perm:
                p=p.copy(); p[axis]+=1; path.append(index[tuple(p)])
            if np.linalg.det(points[path[1:]]-points[path[0]])<0:
                path[1],path[2]=path[2],path[1]
            tets.append(path)
    tets=np.asarray(tets,int)
    faces=Counter(tuple(sorted(face)) for tet in tets for face in combinations(tet,3))
    boundary=np.array([face for face,count in faces.items() if count==1],int)
    centres=points[boundary].mean(1); tags=np.full(len(boundary),'',dtype='U8')
    for a,axis in enumerate('xyz'):
        tags[np.isclose(centres[:,a],0,atol=1e-12,rtol=0)]=axis+'min'
        tags[np.isclose(centres[:,a],lengths[a],atol=1e-12,rtol=0)]=axis+'max'
    if np.any(tags=='') or any(n>2 for n in faces.values()): raise ValueError('Unexpected boundary topology.')
    # Orient each exterior face away from its unique owning tetrahedron.
    owners={tuple(sorted(face)):tet for tet in tets for face in combinations(tet,3) if faces[tuple(sorted(face))]==1}
    for i,face in enumerate(boundary):
        tet=owners[tuple(face)]; opposite=next(p for p in tet if p not in face)
        a,b,c=points[face]
        if np.dot(np.cross(b-a,c-a),points[opposite]-a)>0: boundary[i,[1,2]]=boundary[i,[2,1]]
    return points,tets,boundary,tags


def tetra_quality(vertices,tets):
    v,t=np.asarray(vertices,float),np.asarray(tets,int)
    if t.ndim!=2 or t.shape[1]!=4 or not len(t) or np.any(t<0) or np.any(t>=len(v)) or not np.isfinite(v).all():
        raise ValueError('Invalid tetrahedral geometry.')
    p=v[t]; jac=np.linalg.det(p[:,1:]-p[:,:1]); vol=jac/6
    if np.any(vol<=0): raise ValueError('Inverted or degenerate tetrahedra.')
    sum_edge2=sum(np.sum((p[:,i]-p[:,j])**2,axis=1) for i,j in combinations(range(4),2))
    quality=12*(3*vol)**(2/3)/sum_edge2
    return {'signed_volume_m3':vol,'jacobian_m3':jac,'mean_ratio':quality}


def validate_rectangular_mesh(vertices, tets, boundary, tags, lengths):
    """Check a staged SI mesh before applying loads to its labelled faces."""
    v, t, b, labels, dims = map(np.asarray, (vertices, tets, boundary, tags, lengths))
    if (v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all()
            or dims.shape != (3,) or not np.isfinite(dims).all() or np.any(dims <= 0)
            or t.dtype.kind not in 'iu' or b.dtype.kind not in 'iu'
            or b.ndim != 2 or b.shape[1] != 3 or labels.shape != (len(b),)
            or np.any(v < -1e-12) or np.any(v > dims + 1e-12)):
        raise ValueError('Invalid rectangular mesh arrays or coordinate extent.')
    quality = tetra_quality(v, t)
    face_counts = Counter(tuple(sorted(face)) for tet in t for face in combinations(tet, 3))
    exterior = {face for face, count in face_counts.items() if count == 1}
    supplied = {tuple(sorted(face)) for face in b}
    if supplied != exterior or len(supplied) != len(b) or max(face_counts.values()) > 2:
        raise ValueError('Boundary triangles must match the unique exterior faces.')
    names = {f'{axis}{side}' for axis in 'xyz' for side in ('min', 'max')}
    if set(labels) != names:
        raise ValueError('All six rectangular boundary labels are required.')
    for axis, name in enumerate('xyz'):
        for side, position in (('min', 0.0), ('max', dims[axis])):
            points = v[b[labels == f'{name}{side}'], axis]
            if not np.allclose(points, position, atol=1e-12, rtol=0):
                raise ValueError(f'Mislabeled mesh boundary: {name}{side}.')
    if not np.isclose(quality['signed_volume_m3'].sum(), dims.prod(), rtol=1e-10, atol=0):
        raise ValueError('Mesh domain volume mismatch.')
    return quality


# ============================ 03. MIP05 Interface ============================
def read_mip05_surface(path, *, expected_case, expected_region):
    """Read the documented MIP05.mesh.v1 surface NPZ, not a volume mesh.

    The caller is responsible for access rights and matching study/visit. No
    clinical geometry is read by default, and these files are not published.
    """
    import json
    with np.load(path,allow_pickle=False) as f:
        meta=json.loads(str(f['metadata_json'])); v=np.asarray(f['vertices_xyz_mm'],float); faces=np.asarray(f['faces'])
    if (meta.get('schema')!='MIP05.mesh.v1' or meta.get('physical_frame')!='LPS' or meta.get('units')!='mm' or
        meta.get('case_id')!=expected_case or meta.get('region')!=expected_region or meta.get('boundary_contact') is not False or
        not meta.get('source') or not meta.get('method_version') or not meta.get('qc_status')):
        raise ValueError('Incompatible MIP05 geometry, identity, source or boundary status.')
    affine=np.asarray(meta.get('voxel_xyz_to_lps_mm'),float)
    if affine.shape!=(4,4) or not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3,:3]))<1e-12 or v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or not np.issubdtype(faces.dtype,np.integer):
        raise ValueError('Invalid physical geometry or integer surface connectivity.')
    v=v/1000; qc=surface_topology(v,faces)
    if not qc['watertight_edge_test'] or qc['degenerate_faces'] or qc['nonmanifold_edges']:
        raise ValueError('Geometry is not a closed nondegenerate surface.')
    return v,faces,meta,qc

