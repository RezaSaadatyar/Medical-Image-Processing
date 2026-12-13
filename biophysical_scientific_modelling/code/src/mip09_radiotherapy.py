# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Dose geometry, DVH and restricted DICOM-RT handling for educational research."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from matplotlib.path import Path as PolygonPath


# =========================== 01. Dose Grid Geometry ==========================
def dose_grid(dataset, expected_frame=None):
    """Decode uniform relative-offset multi-frame physical dose (Gy).

    DICOM array axes are frame, row, column; direction cosines are LPS.
    Reject relative dose, nonuniform offsets and alternative absolute-z encoding
    rather than silently interpreting them as a regular affine grid.
    """
    if str(getattr(dataset,'Modality',''))!='RTDOSE' or str(dataset.DoseUnits)!='GY' or str(dataset.DoseType)!='PHYSICAL':
        raise ValueError('Expected physical RTDOSE in Gy.')
    frame=str(dataset.FrameOfReferenceUID)
    if not frame or expected_frame is not None and frame!=str(expected_frame): raise ValueError('Frame-of-reference mismatch.')
    if str(dataset.DoseSummationType) not in {'PLAN','FRACTION','BEAM','MULTI_PLAN'}: raise ValueError('Unsupported dose summation type.')
    pos=np.asarray(dataset.ImagePositionPatient,float); ori=np.asarray(dataset.ImageOrientationPatient,float); spacing=np.asarray(dataset.PixelSpacing,float); offsets=np.asarray(dataset.GridFrameOffsetVector,float)
    if pos.shape!=(3,) or ori.shape!=(6,) or spacing.shape!=(2,) or np.any(spacing<=0) or len(offsets)<2 or not np.isfinite(np.r_[pos,ori,spacing,offsets]).all() or not np.isclose(offsets[0],0,atol=1e-7):
        raise ValueError('Unsupported or invalid DICOM dose geometry.')
    row_direction,col_direction=ori[:3],ori[3:]; normal=np.cross(row_direction,col_direction)
    if not np.allclose([np.linalg.norm(row_direction),np.linalg.norm(col_direction),np.linalg.norm(normal)],[1,1,1],atol=1e-5) or abs(row_direction@col_direction)>1e-5: raise ValueError('Nonorthonormal DICOM orientation.')
    dz=offsets[1]-offsets[0]
    if dz==0 or not np.allclose(np.diff(offsets),dz): raise ValueError('Nonuniform dose offsets require dedicated interpolation.')
    scale=float(dataset.DoseGridScaling); pixels=np.asarray(dataset.pixel_array,float)
    if not np.isfinite(scale) or scale<=0 or pixels.ndim!=3 or pixels.shape!=(len(offsets),int(dataset.Rows),int(dataset.Columns)) or np.any(pixels<0) or not np.isfinite(pixels).all(): raise ValueError('Invalid dose pixels or scaling.')
    affine=np.eye(4); affine[:3,:3]=np.column_stack([normal*dz,col_direction*spacing[0],row_direction*spacing[1]]); affine[:3,3]=pos
    return {'dose_gy':pixels*scale,'affine_kji_lps_mm':affine,'frame':frame,'summation':str(dataset.DoseSummationType),'voxel_volume_mm3':abs(float(np.linalg.det(affine[:3,:3])))}


def check_ct_frame(ct_slices, rtstruct, dose):
    """Inspect CT/structure/dose reference-frame and referenced CT SOP identity."""
    if not ct_slices: raise ValueError('Planning CT references required.')
    frames={str(s.FrameOfReferenceUID) for s in ct_slices}; sop={str(s.SOPInstanceUID) for s in ct_slices}
    if frames!={dose['frame']} or len(sop)!=len(ct_slices): raise ValueError('Inconsistent CT frame or duplicate SOP instances.')
    referenced={str(s.FrameOfReferenceUID) for s in rtstruct.ReferencedFrameOfReferenceSequence}
    if referenced!={dose['frame']}: raise ValueError('RTSTRUCT and dose frames differ.')
    for roi in rtstruct.ROIContourSequence:
        for contour in getattr(roi,'ContourSequence',[]):
            refs={str(s.ReferencedSOPInstanceUID) for s in getattr(contour,'ContourImageSequence',[])}
            if not refs or not refs.issubset(sop): raise ValueError('Contour is not explicitly referenced to a supplied CT slice.')
    return True


def rasterise_contours(contours_lps_mm, shape, affine_kji, plane_tolerance=.05):
    """Rasterise single simple closed planar contour per slice on its own grid.

    A restricted educational reader: multiple polygons/holes, XOR semantics,
    oblique unmatched planes and partial volume require an extended protocol.
    """
    shape=tuple(shape); a=np.asarray(affine_kji,float)
    if len(shape)!=3 or min(shape)<1 or a.shape!=(4,4) or not np.isfinite(a).all() or abs(np.linalg.det(a[:3,:3]))<1e-12: raise ValueError('Invalid target grid.')
    mask=np.zeros(shape,bool); seen=set(); inv=np.linalg.inv(a)
    rr,cc=np.indices(shape[1:]); centres=np.column_stack([cc.ravel(),rr.ravel()])
    for polygon in contours_lps_mm:
        p=np.asarray(polygon,float)
        if p.ndim!=2 or p.shape[1]!=3 or len(p)<3 or not np.isfinite(p).all(): raise ValueError('Invalid contour.')
        ijk=(p@inv[:3,:3].T+inv[:3,3]); k=int(np.rint(ijk[:,0].mean()))
        if not 0<=k<shape[0] or np.max(np.abs(ijk[:,0]-k))>plane_tolerance or k in seen: raise ValueError('Non-matching or multiple contour planes; restricted rasteriser cannot proceed.')
        if np.any(ijk[:,1:]<-.5) or np.any(ijk[:,1:]>np.array(shape[1:])-.5): raise ValueError('Contour extends outside target grid.')
        pts = ijk[:, [2, 1]]
        next_pts = np.roll(pts, -1, axis=0)
        area = np.sum(pts[:, 0] * next_pts[:, 1] - pts[:, 1] * next_pts[:, 0])
        if np.isclose(area, 0.0, atol=1e-12, rtol=0.0):
            raise ValueError('Degenerate contour area.')
        # Enforce consistent winding before the small closed-boundary tolerance.
        if area < 0:
            pts = pts[::-1]
        seen.add(k)
        polygon = PolygonPath(np.vstack((pts, pts[0])), closed=True)
        mask[k] = polygon.contains_points(centres, radius=1e-8).reshape(shape[1:])
    if not mask.any(): raise ValueError('Empty rasterised structure.')
    return mask


def resample_dose(dose, target_shape, target_affine_kji, target_frame):
    """Trilinear interpolation in physical LPS; undefined outside coverage."""
    if dose['frame']!=str(target_frame): raise ValueError('Frame mismatch; validated transform required.')
    target=np.asarray(target_affine_kji,float)
    if target.shape!=(4,4) or not np.isfinite(target).all() or abs(np.linalg.det(target[:3,:3]))<1e-12: raise ValueError('Invalid target affine.')
    inv=np.linalg.inv(dose['affine_kji_lps_mm']); data=dose['dose_gy']; points=np.indices(target_shape).reshape(3,-1).T; world=points@target[:3,:3].T+target[:3,3]; src=world@inv[:3,:3].T+inv[:3,3]
    # Round numerical boundary deviations only, never extrapolate beyond support.
    src=np.where(np.isclose(src,0,atol=1e-8,rtol=0),0,src)
    for j,n in enumerate(data.shape):
        src[:,j]=np.where(np.isclose(src[:,j],n-1,atol=1e-8,rtol=0),n-1,src[:,j])
    f=RegularGridInterpolator(tuple(np.arange(n) for n in data.shape),data,bounds_error=False,fill_value=np.nan)
    return f(src).reshape(target_shape)


# =============================== 02. Dosimetry ===============================
def weighted_dvh(dose_gy, mask_weights, voxel_mm3, thresholds=None):
    """Physical volume weighted cumulative and differential DVH.

    Dxx is the largest observed dose received by at least xx percent of volume.
    Vxx is the fraction receiving at least xx Gy, no clinical thresholds implied.
    """
    d,w=np.asarray(dose_gy,float),np.asarray(mask_weights,float)
    if d.shape!=w.shape or voxel_mm3<=0 or not np.isfinite(voxel_mm3) or not np.isfinite(w).all() or np.any((w<0)|(w>1)) or not np.any(w>0): raise ValueError('Valid matching mask fractions and voxel volumes required.')
    selected=w>0; values=d[selected]; weights=w[selected]*voxel_mm3
    if not np.isfinite(values).all() or np.any(values<0): raise ValueError('Missing/negative physical dose in structure.')
    order=np.argsort(values)[::-1]; sorted_d=values[order]; cum=np.cumsum(weights[order])/weights.sum()
    def dxx(percent): return float(sorted_d[min(np.searchsorted(cum,percent/100,side='left'),len(sorted_d)-1)])
    thresholds=np.linspace(0,max(float(values.max()),1.)*1.001,101) if thresholds is None else np.asarray(thresholds,float)
    if thresholds.ndim!=1 or len(thresholds)<2 or not np.isfinite(thresholds).all() or np.any(np.diff(thresholds)<=0): raise ValueError('Strictly increasing DVH thresholds required.')
    cumulative=np.array([weights[values>=t].sum()/weights.sum() for t in thresholds]); differential=np.array([weights[(values>=lo)&(values<hi)].sum()/weights.sum() for lo,hi in zip(thresholds[:-1],thresholds[1:])])
    return {'thresholds_gy':thresholds,'cumulative_fraction':cumulative,'differential_fraction':differential,
            'underflow_fraction':float(weights[values<thresholds[0]].sum()/weights.sum()),'overflow_fraction':float(weights[values>=thresholds[-1]].sum()/weights.sum()),
            'volume_cm3':float(weights.sum()/1000),'mean_gy':float(np.average(values,weights=weights)),'d95_gy':dxx(95),'d50_gy':dxx(50),'d02_gy':dxx(2),
            'v10_fraction':float(weights[values>=10].sum()/weights.sum())}


def dosiomics(dose,mask,spacing_mm,bin_width_gy=1.):
    """Selected first-order dose dispersion, fixed-bin entropy and local gradients."""
    d,m=np.asarray(dose,float),np.asarray(mask,bool); s=np.asarray(spacing_mm,float)
    if d.ndim!=3 or m.shape!=d.shape or not m.any() or s.shape!=(3,) or np.any(s<=0) or bin_width_gy<=0 or not np.isfinite(d[m]).all() or np.any(d[m]<0): raise ValueError('Invalid dosiomics input.')
    vals=d[m]; _,counts=np.unique(np.floor(vals/bin_width_gy).astype(int),return_counts=True); p=counts/counts.sum()
    # Compute gradients only on edges with two in-structure voxels.
    gradients=[]
    for axis,step in enumerate(s):
        lo=[slice(None)]*3; hi=lo.copy(); lo[axis]=slice(None,-1); hi[axis]=slice(1,None); pair=m[tuple(lo)]&m[tuple(hi)]; gradients.extend(np.abs(np.diff(d,axis=axis)[pair])/step)
    return {'dose_std_gy':float(vals.std()),'fixed_bin_entropy_bits':float(-np.sum(p*np.log2(p))),
            'mean_abs_axis_gradient_gy_mm':float(np.mean(gradients)) if gradients else np.nan}


# ===================== 03. Restricted Planning CT Reader =====================
def ct_grid(ct_slices, expected_frame):
    """Sort compatible single-frame CT slices and construct their kji LPS affine."""
    if len(ct_slices)<2: raise ValueError('At least two CT planes required.')
    first=ct_slices[0]; ori=np.asarray(first.ImageOrientationPatient,float); spacing=np.asarray(first.PixelSpacing,float)
    if ori.shape!=(6,) or spacing.shape!=(2,) or np.any(spacing<=0) or not np.isfinite(np.r_[ori,spacing]).all(): raise ValueError('Invalid CT orientation/spacing.')
    row,col=ori[:3],ori[3:]; normal=np.cross(row,col)
    if not np.allclose([np.linalg.norm(row),np.linalg.norm(col),np.linalg.norm(normal)],[1.,1.,1.],atol=1e-5) or abs(row@col)>1e-5: raise ValueError('Invalid CT direction cosines.')
    records=[]; sop=set()
    for d in ct_slices:
        if str(d.Modality)!='CT' or str(d.FrameOfReferenceUID)!=str(expected_frame) or str(d.SeriesInstanceUID)!=str(first.SeriesInstanceUID) or str(d.SOPInstanceUID) in sop or (int(d.Rows),int(d.Columns))!=(int(first.Rows),int(first.Columns)) or not np.allclose(np.asarray(d.ImageOrientationPatient,float),ori) or not np.allclose(np.asarray(d.PixelSpacing,float),spacing): raise ValueError('Incompatible CT series/frame or duplicate slice.')
        p=np.asarray(d.ImagePositionPatient,float)
        if p.shape!=(3,) or not np.isfinite(p).all(): raise ValueError('Invalid CT plane position.')
        records.append((float(p@normal),p,str(d.SOPInstanceUID))); sop.add(str(d.SOPInstanceUID))
    records.sort(key=lambda r:r[0]); pos=np.stack([r[1] for r in records]); dz=records[1][0]-records[0][0]
    if dz<=0 or not np.allclose(np.diff(pos,axis=0),normal*dz,atol=1e-4,rtol=1e-5): raise ValueError('Nonuniform, tilted or sheared CT stack unsupported.')
    affine=np.eye(4); affine[:3,:3]=np.column_stack([normal*dz,col*spacing[0],row*spacing[1]]); affine[:3,3]=pos[0]
    return {'shape':(len(records),int(first.Rows),int(first.Columns)),'affine_kji_lps_mm':affine,'frame':str(expected_frame),'sop_to_slice':{r[2]:i for i,r in enumerate(records)},'voxel_volume_mm3':abs(float(np.linalg.det(affine[:3,:3])))}


def roi_contours(rtstruct, roi_number, geometry, plane_tolerance=.05):
    """Extract simple CLOSED_PLANAR ROI contours on explicitly referenced CT planes."""
    definitions=[r for r in rtstruct.StructureSetROISequence if int(r.ROINumber)==int(roi_number)]
    if len(definitions)!=1 or str(definitions[0].ReferencedFrameOfReferenceUID)!=geometry['frame']: raise ValueError('ROI definition/frame mismatch.')
    rois=[r for r in rtstruct.ROIContourSequence if int(r.ReferencedROINumber)==int(roi_number)]
    if len(rois)!=1: raise ValueError('Unique ROI contour group required.')
    inv=np.linalg.inv(geometry['affine_kji_lps_mm']); contours=[]
    for c in rois[0].ContourSequence:
        if str(c.ContourGeometricType)!='CLOSED_PLANAR': raise ValueError('Only simple CLOSED_PLANAR contours supported.')
        refs=[str(r.ReferencedSOPInstanceUID) for r in c.ContourImageSequence]
        if len(refs)!=1 or refs[0] not in geometry['sop_to_slice']: raise ValueError('Explicit matching CT plane required.')
        data=np.asarray(c.ContourData,float)
        if data.size!=3*int(c.NumberOfContourPoints) or data.size<9 or not np.isfinite(data).all(): raise ValueError('Malformed contour coordinates.')
        p=data.reshape(-1,3); k=(p@inv[:3,:3].T+inv[:3,3])[:,0]
        if np.max(np.abs(k-geometry['sop_to_slice'][refs[0]]))>plane_tolerance: raise ValueError('Contour does not lie on its referenced CT plane.')
        contours.append(p)
    if not contours: raise ValueError('No contours for this ROI.')
    return contours


def read_permitted_rt(ct_paths, structure_path, dose_path, roi_number, *, source, case_id):
    """Optional local-file reader; caller must establish permissions and identity.

    Header/geometry validation is intentionally restrictive; no patient data or
    identifiers are written by this function. Does not download anything.
    """
    import pydicom
    if not all(isinstance(v,str) and v.strip() for v in (source,case_id)): raise ValueError('Explicit permitted source and pseudonymous case required.')
    ct=[pydicom.dcmread(str(p),stop_before_pixels=True) for p in ct_paths]
    structure=pydicom.dcmread(str(structure_path),stop_before_pixels=True)
    dose=dose_grid(pydicom.dcmread(str(dose_path)))
    if str(structure.Modality)!='RTSTRUCT': raise ValueError('Expected RTSTRUCT.')
    check_ct_frame(ct,structure,dose); geometry=ct_grid(ct,dose['frame']); contours=roi_contours(structure,roi_number,geometry)
    mask=rasterise_contours(contours,geometry['shape'],geometry['affine_kji_lps_mm']); aligned=resample_dose(dose,geometry['shape'],geometry['affine_kji_lps_mm'],geometry['frame'])
    if not np.isfinite(aligned[mask]).all(): raise ValueError('Dose does not cover the selected structure.')
    return {'mask':mask,'dose_gy':aligned,'affine_kji_lps_mm':geometry['affine_kji_lps_mm'],'voxel_volume_mm3':geometry['voxel_volume_mm3'],'dose_summation':dose['summation'],'source':source,'case_id':case_id,'physical_frame':'LPS','units':'mm/Gy'}
