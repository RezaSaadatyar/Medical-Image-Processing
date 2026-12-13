# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Independent 2D and 3D localisation methods; arrays are yx or zyx."""

from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, maximum_filter
from skimage.feature import match_template
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from hashlib import sha256
from core.epoch_session import EpochSession
from core.callbacks import PredictionVisualizer
from detection_reporting import optimizer_for, optimizer_configuration, scientific_training_settings
import matplotlib.pyplot as plt


# ========================= 01. Coordinate Foundations ========================
def gaussian_heatmaps(points, shape, sigma=1.5):
    """Return [K,*shape] Gaussians; points/sigma use xyz, shape uses zyx/yx."""
    shape = tuple(map(int, shape))
    points = np.asarray(points, float).reshape(-1, len(shape))
    sigma = np.broadcast_to(np.asarray(sigma, float), (len(shape),))
    if min(shape) <= 0 or np.any(sigma <= 0) or not np.isfinite(points).all():
        raise ValueError("Invalid heatmap geometry.")
    if np.any(points < 0) or np.any(points > np.array(shape[::-1])-1):
        raise ValueError("Point lies outside the index grid.")
    grid = np.ogrid[tuple(slice(0, n) for n in shape)]
    result = np.empty((len(points), *shape), np.float32)
    for i, point in enumerate(points):
        d2 = sum(((g-p)/s)**2 for g, p, s in
                 zip(grid, point[::-1], sigma[::-1]))
        result[i] = np.exp(-0.5*d2)
    return result


def voxel_to_world(points_xyz, affine):
    """Map voxel-centre indices (x,y,z) to the affine's physical frame."""
    points = np.asarray(points_xyz, float).reshape(-1, 3)
    affine = np.asarray(affine, float)
    if (affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[3], [0, 0, 0, 1])
            or abs(np.linalg.det(affine[:3, :3])) < 1e-12):
        raise ValueError("Expected an invertible homogeneous 3D affine.")
    return points @ affine[:3, :3].T + affine[:3, 3]


def support_boxes(points, shape, radius=2.):
    """Fixed-radius support boxes in xyzxyz voxel-index coordinates."""
    points = np.asarray(points, float).reshape(-1, 3)
    radius = np.broadcast_to(np.asarray(radius, float), (3,))
    if np.any(radius <= 0):
        raise ValueError("Support radii must be positive.")
    # Continuous boundaries lie half a voxel outside the centre grid.
    return np.c_[np.maximum(points-radius, -.5),
                 np.minimum(points+radius, np.asarray(shape[::-1])-.5)]


def iou3d(box, other):
    a, b = np.asarray(box, float), np.asarray(other, float)
    inter = np.maximum(0, np.minimum(a[3:], b[3:])-np.maximum(a[:3], b[:3])).prod()
    union = np.prod(a[3:]-a[:3])+np.prod(b[3:]-b[:3])-inter
    return float(inter/union) if union > 0 else np.nan


def local_spread(heatmap, point, radius=3, affine=None):
    """Local weighted RMS spread; not a calibrated confidence region."""
    hm = np.asarray(heatmap, float)
    centre = np.rint(point).astype(int)[::-1]
    starts = np.maximum(centre-radius, 0)
    stops = np.minimum(centre+radius+1, hm.shape)
    crop = hm[tuple(slice(a, b) for a, b in zip(starts, stops))]
    coords = np.indices(crop.shape).reshape(hm.ndim, -1).T + starts
    coords = coords[:, ::-1]
    weights = np.maximum(crop.ravel()-crop.min(), 0)
    if weights.sum() <= 0:
        return np.nan
    mean = np.average(coords, axis=0, weights=weights)
    delta = coords-mean
    if affine is not None:
        delta = delta @ np.asarray(affine)[:3, :3].T
    return float(np.sqrt(np.average((delta**2).sum(1), weights=weights)))


def decode_landmarks(maps):
    """Decode [N,K,H,W] maps by peak; return xy, peak score and pixel spread."""
    maps = np.asarray(maps, float)
    if maps.ndim != 4:
        raise ValueError("Expected [N,K,H,W].")
    points = np.empty((*maps.shape[:2], 2), float)
    confidence = np.empty(maps.shape[:2], float)
    spread = np.empty_like(confidence)
    for i, sample in enumerate(maps):
        for j, hm in enumerate(sample):
            y, x = np.unravel_index(hm.argmax(), hm.shape)
            points[i, j] = [x, y]
            confidence[i, j] = hm[y, x]
            spread[i, j] = local_spread(hm, [x, y])
    return points, confidence, spread


# ======================= 02. Controlled Phantom Sources =====================
def landmark_phantoms(n, seed, shape=(48, 48)):
    """Two ordered point targets with distinct image signatures; no patient data."""
    rng = np.random.default_rng(seed)
    images, points, maps = [], [], []
    for _ in range(n):
        # Distinct bright/dark structures are separated spatially.
        first = rng.integers([6, 6], [shape[1]//2-3, shape[0]-6])
        second = rng.integers([shape[1]//2+3, 6], [shape[1]-6, shape[0]-6])
        xy = np.stack([first, second])
        target = gaussian_heatmaps(xy, shape, sigma=1.5)
        broad = gaussian_heatmaps(xy, shape, sigma=3.)
        image = .5 + .35*broad[0] - .35*broad[1] + rng.normal(0, .08, shape)
        images.append(np.clip(image, 0, 1)[None])
        points.append(xy)
        maps.append(target)
    return (np.asarray(images, np.float32), np.asarray(points, np.float32),
            np.asarray(maps, np.float32))


def missing_wedge_proxy(volume, max_tilt=60.):
    """Symmetric Fourier wedge mask around the kx axis; not a cryo-ET solver."""
    kz = np.fft.fftfreq(volume.shape[0])[:, None, None]
    kx = np.fft.fftfreq(volume.shape[2])[None, None, :]
    keep = np.abs(kz) <= np.tan(np.deg2rad(max_tilt))*np.abs(kx)+1e-12
    return np.fft.ifftn(np.fft.fftn(volume)*keep).real.astype(np.float32)


def volume_phantoms(n, seed, kind, shape=(24, 32, 32)):
    """Separate anisotropic mm and rare-particle angstrom teaching tasks."""
    if kind not in {"anatomical", "rare_particle"}:
        raise ValueError(kind)
    rng = np.random.default_rng(seed)
    images, references, maps = [], [], []
    spacing = (0.8, 0.8, 2.0) if kind == "anatomical" else (8., 8., 8.)
    affine = np.diag([*spacing, 1.])
    for _ in range(n):
        count = 2 if kind == "anatomical" else rng.choice([0, 1, 2], p=[.4, .45, .15])
        xyz = []
        while len(xyz) < count:
            candidate = rng.integers([5, 5, 5], np.array(shape[::-1])-5)
            if all(np.linalg.norm(candidate-p) >= 8 for p in xyz):
                xyz.append(candidate)
        xyz = np.asarray(xyz, float).reshape(-1, 3)
        hms = gaussian_heatmaps(xyz, shape, sigma=1.5)
        target = hms.max(0) if len(hms) else np.zeros(shape, np.float32)
        broad = gaussian_heatmaps(xyz, shape, sigma=2.)
        signal = broad.max(0) if len(broad) else np.zeros(shape, np.float32)
        if kind == "rare_particle":
            signal = missing_wedge_proxy(signal)
        distractor = gaussian_filter(rng.normal(0, 1, shape), 1.5)
        image = signal + .6*distractor + rng.normal(0, .12, shape)
        images.append(image[None])
        references.append(xyz)
        maps.append(target[None])
    return np.asarray(images, np.float32), references, np.asarray(maps, np.float32), affine


# ===================== 03. Trainable PyTorch Baselines =======================
from python_modules.models.spatial import HeatmapNet, CoordinateNet


def heatmap_loss(logits, target, foreground_weight=15.):
    """Weighted soft-target BCE emphasises sparse foreground; logits as input."""
    weights = 1 + foreground_weight*target
    return nn.functional.binary_cross_entropy_with_logits(logits, target, weight=weights)


def spatial_values(logits,target,kind,shape,names):
    """Coordinate/pixel error for 2D points; voxel overlap for multi-object maps."""
    if kind=="coordinate":
        scale=torch.tensor(shape[::-1],device=target.device,dtype=target.dtype)-1
        d=torch.linalg.vector_norm((logits-target)*scale,dim=-1)
        return {"mean_error_px":float(d.mean()),"pck_3":float((d<=3).float().mean())}
    logits=logits[:,:target.shape[1]]
    if kind=="gaze": logits=logits[:,:1];target=target[:,:1]
    prob=logits.sigmoid()
    if kind in {"heatmap2d","gaze"}:
        pred=prob.flatten(2).argmax(-1); truth=target.flatten(2).argmax(-1)
        w=shape[-1]
        d=((pred%w-truth%w).float().square()+(pred//w-truth//w).float().square()).sqrt()
        return {"mean_error_px":float(d.mean()),"pck_3":float((d<=3).float().mean())}
    a=prob>=.5;b=target>=.5
    dims=tuple(range(1,a.ndim))
    intersection=(a&b).sum(dims).float();denom=a.sum(dims)+b.sum(dims)
    union=(a|b).sum(dims)
    return {"voxel_dice":float((2*intersection/denom.clamp_min(1)).mean()),
            "voxel_iou":float((intersection/union.clamp_min(1)).mean())}

def preview_spatial(model, x, y, device, kind, epoch, path=None, title=None, *,
                    figsize=(10, 3)):
    model.eval()
    with torch.no_grad():
        z=model(torch.as_tensor(x[:1]).float().to(device)).cpu().numpy()[0]
    image=np.asarray(x[0,0]);truth=np.asarray(y[0])
    fig, axes = plt.subplots(1, 3, figsize=figsize, layout="constrained")
    if kind=="coordinate":
        for ax in axes: ax.imshow(image,cmap="gray")
        scale=np.asarray(image.shape[::-1])-1
        axes[1].scatter(*(truth*scale).T,c="lime")
        axes[2].scatter(*(z*scale).T,c="cyan")
    else:
        pred=1/(1+np.exp(-np.clip(z,-60,60)))
        # Gaze is an auxiliary training signal; display the primary target only.
        if kind == "gaze":
            truth, pred = truth[0], pred[0]
        else:
            truth, pred = truth.max(0), pred[:y.shape[1]].max(0)
        if image.ndim==3: image=image.max(0);truth=truth.max(0);pred=pred.max(0)
        for ax,v in zip(axes,[image,truth,pred]):ax.imshow(v,cmap="gray",vmin=0,vmax=1)
    for ax,label in zip(axes,["Input","Reference","Prediction"]):ax.set_title(label);ax.axis("off")
    fig.suptitle(f"{title or kind} | Epoch {epoch}")
    if path:fig.savefig(path,bbox_inches="tight")
    plt.show();plt.close(fig)

def spatial_evaluation(model, items, loss, device, kind, names):
    model.eval(); totals={n:0. for n in names};total=seen=0
    with torch.no_grad():
        for x,y in items:
            x,y=x.to(device),y.to(device);z=model(x)
            total+=float(loss(z,y))*len(x);seen+=len(x)
            values=spatial_values(z,y,kind,tuple(x.shape[2:]),names)
            for n in names:totals[n]+=values[n]*len(x)
    return total/seen,{n:v/seen for n,v in totals.items()}

def held_out_spatial_metrics(model, history, test_x, test_y, loss, device, *, kind, batch, name):
    """Apply the exact Validation objective and metrics to independent inputs."""
    from torch.utils.data import DataLoader, TensorDataset
    from python_modules.core.test_metric_reporting import history_metric_names, test_metric_rows

    names = history_metric_names(history)
    loader = DataLoader(TensorDataset(torch.as_tensor(test_x).float(), torch.as_tensor(test_y).float()),
                        batch_size=batch)
    loss_value, scores = spatial_evaluation(model, loader, loss, device, kind,
                                            [metric for metric in names if metric != "loss"])
    return test_metric_rows(names, dict(scores, loss=loss_value), model=name)


def fit_spatial(model, train_x, train_y, val_x, val_y, loss, device,
                epochs=12, batch=8, seed=17, *, options=None, tag="spatial", checkpoint_dir=None,
                output_dir=None, stage=4, kind=None, loss_id=None, optimizer=None):
    """Independent spatial task; validation loss selects best, never Test."""
    cfg=dict(options or {})
    epochs=cfg.get("epochs",epochs);batch=cfg.get("batch",batch);seed=cfg.get("seed",seed)
    kind=kind or ("coordinate" if train_y.ndim==3 else "heatmap2d" if train_x.ndim==4 else "heatmap3d")
    allowed=("mean_error_px","pck_3") if kind!="heatmap3d" else ("voxel_dice","voxel_iou")
    names=list(cfg.get("spatial_metrics",{}).get(kind,allowed))
    if len(names)!=len(set(names)) or set(names)-set(allowed):raise ValueError("Unknown spatial metric.")
    loader=DataLoader(TensorDataset(torch.as_tensor(train_x).float(),torch.as_tensor(train_y).float()),
        batch_size=batch,shuffle=True,generator=torch.Generator().manual_seed(seed))
    train_eval=DataLoader(loader.dataset,batch_size=batch)
    val=DataLoader(TensorDataset(torch.as_tensor(val_x).float(),torch.as_tensor(val_y).float()),batch_size=batch)
    model.to(device)
    opt=optimizer_for(model,name=cfg.get("optimizer","adamw"),lr=cfg.get("lr",.002),
                      weight_decay=cfg.get("weight_decay",1e-4),kwargs=cfg.get("optimizer_kwargs")) if optimizer is None else optimizer
    optimizer_settings = optimizer_configuration(opt, model)
    amp=bool(cfg.get("mixed_precision",False) and torch.device(device).type=="cuda")
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    callbacks=list(cfg.get("callbacks",[]))
    from core.training_config import preview_examples, preview_path, retain_epoch_previews
    indices, figure_dir = preview_examples(len(val_x), cfg, output_dir)
    preview_stem = f"{stage:02d}_{tag}"
    displayed_epochs = []
    if indices:
        def preview(candidate, epoch):
            for index in indices:
                path = preview_path(figure_dir, preview_stem, epoch,
                                    index=index if len(indices) > 1 else None)
                preview_spatial(candidate, val_x[index:index+1], val_y[index:index+1],
                                device, kind, epoch, path, tag,
                                figsize=cfg.get("preview_figsize", (10, 3)))
            displayed_epochs.append(epoch)

        callbacks.append(PredictionVisualizer(preview, epochs=cfg.get("preview_epochs", "first_last")))
    def fingerprint(a):
        a=np.ascontiguousarray(a);return (list(a.shape),str(a.dtype),sha256(a.tobytes()).hexdigest())
    config=dict(tag=tag,kind=kind,model=type(model).__name__,architecture=model.configuration,
                data=[fingerprint(a) for a in (train_x,train_y,val_x,val_y)],loss=loss_id or getattr(loss,"__name__",repr(loss)),
                batch=batch,seed=seed,device=str(device),torch=str(torch.__version__),metrics=names,
                options=scientific_training_settings(cfg), optimizer=optimizer_settings)
    path=Path(checkpoint_dir)/f"{tag}.latest.pt" if checkpoint_dir is not None else None
    session=EpochSession(model,opt,np.random.default_rng(seed),path,config,monitor="val_loss",mode="min",
        log_keys={"train_loss","val_loss",*["train_"+n for n in names],*["val_"+n for n in names]},
        resume=cfg.get("resume_training",False),callbacks=callbacks,early_stopping=cfg.get("early_stopping"),
        reduce_lr=cfg.get("reduce_lr"),save_every=cfg.get("checkpoint_every",1),keep=cfg.get("checkpoint_keep",1),
        scaler=scaler,verbose=cfg.get("verbose",True),loaders=(loader,train_eval,val), csv_logger=cfg.get("csv_logger", True), experiment_name=tag, settings=cfg)
    for epoch in session.epochs(epochs):
        model.train();total=0.
        for x,y in loader:
            x,y=x.to(device),y.to(device);opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=torch.device(device).type,enabled=amp):
                value=loss(model(x),y)
            if not torch.isfinite(value):raise ValueError("Non-finite spatial loss.")
            scaler.scale(value).backward()
            if cfg.get("max_grad_norm") is not None:
                scaler.unscale_(opt);nn.utils.clip_grad_norm_(model.parameters(),cfg["max_grad_norm"])
            scaler.step(opt);scaler.update();total+=float(value.detach())*len(x)
        _,tr=spatial_evaluation(model, train_eval, loss, device, kind, names);vl,va=spatial_evaluation(model, val, loss, device, kind, names)
        session.record(dict(epoch=epoch,train_loss=total/len(train_x),val_loss=vl,validation_loss=vl,
            **{"train_"+n:v for n,v in tr.items()},**{"val_"+n:v for n,v in va.items()}),epochs)
        if session.stop_training:break
    selected_epoch = session.finish()
    if not cfg.get("resume_training") or session.first_epoch <= len(session.history):
        retain_epoch_previews(figure_dir, preview_stem, displayed_epochs,
                              indices=indices if len(indices) > 1 else (None,), output_dir=output_dir)
    history = pd.DataFrame(session.history)
    history.attrs["selected_epoch"] = selected_epoch
    history.attrs["optimizer"] = optimizer_settings
    history.attrs["callbacks"] = [(type(c).__qualname__, c.configuration()) for c in session.callbacks]
    return history


@torch.inference_mode()
def predict_spatial(model, x, device, batch=8, heatmap=True):
    model.to(device).eval()
    outputs = []
    for start in range(0, len(x), batch):
        y = model(torch.as_tensor(x[start:start+batch]).float().to(device))
        outputs.append((y.sigmoid() if heatmap else y).cpu().numpy())
    return np.concatenate(outputs)


# ======================= 04. Volumetric Detection Metrics ===================
def template_response(volume, sigma=2.):
    """Normalised 3D template correlation, scaled from [-1,1] to [0,1]."""
    size = int(np.ceil(3*sigma))*2+1
    size = min(size, min(volume.shape)//2*2-1)
    if size < 3:
        raise ValueError("Volume too small for a 3D template.")
    template = gaussian_heatmaps([[size//2]*3], (size,)*3, sigma)[0]
    return np.clip((match_template(volume, template, pad_input=True)+1)/2, 0, 1)


def peak_candidates(heatmap, threshold=0., min_distance=4, maximum=30):
    """3D local maxima, greedy voxel-distance suppression, descending scores."""
    hm = np.asarray(heatmap, float)
    if hm.ndim != 3 or not np.isfinite(hm).all():
        raise ValueError("Expected a finite 3D heatmap.")
    local = (hm == maximum_filter(hm, size=2*min_distance+1)) & (hm >= threshold)
    indices = np.argwhere(local)
    values = hm[tuple(indices.T)] if len(indices) else np.array([])
    order = np.argsort(-values, kind="stable")
    points, scores = [], []
    for i in order:
        point = indices[i, ::-1]
        if all(np.linalg.norm(point-p) >= min_distance for p in points):
            points.append(point)
            scores.append(values[i])
            if len(points) >= maximum:
                break
    return np.asarray(points, float).reshape(-1, 3), np.asarray(scores, float)


def point_evidence(refs, maps, affines, threshold, tolerance, unit, radius=2.):
    """Confidence-ranked physical-distance matching, including negative scans."""
    if not len(refs) == len(maps) == len(affines) or not len(refs):
        raise ValueError("Aligned non-empty scan collection required.")
    rr, pp = [], []
    for scan, (gt, hm, affine) in enumerate(zip(refs, maps, affines)):
        gt = np.asarray(gt, float).reshape(-1, 3)
        points, scores = peak_candidates(hm, threshold=threshold)
        gw, pw = voxel_to_world(gt, affine), voxel_to_world(points, affine)
        gb = support_boxes(gt, hm.shape, radius)
        pb = support_boxes(points, hm.shape, radius)
        used = {}
        for k, (point, score) in enumerate(zip(points, scores)):
            distance = np.linalg.norm(gw-pw[k], axis=1)
            options = [int(j) for j in np.argsort(distance, kind="stable")
                       if j not in used and distance[j] <= tolerance]
            j = options[0] if options else -1
            error = float(distance[j]) if j >= 0 else np.nan
            overlap = iou3d(gb[j], pb[k]) if j >= 0 else np.nan
            if j >= 0:
                used[j] = (error, overlap)
            pp.append({"scan": scan, "prediction_index": k, "reference_index": j,
                       "x": point[0], "y": point[1], "z": point[2],
                       "physical_x": pw[k, 0], "physical_y": pw[k, 1],
                       "physical_z": pw[k, 2], "unit": unit, "score": score,
                       "matched": j >= 0, "distance": error,
                       "support_iou3d": overlap,
                       "spread": local_spread(hm, point, affine=affine),
                       **{name: value for name, value in zip(
                           ("x1", "y1", "z1", "x2", "y2", "z2"), pb[k])}})
        for j, point in enumerate(gt):
            rr.append({"scan": scan, "reference_index": j, "x": point[0],
                       "y": point[1], "z": point[2], "physical_x": gw[j, 0],
                       "physical_y": gw[j, 1], "physical_z": gw[j, 2], "unit": unit,
                       "detected": j in used, "distance": used.get(j, (np.nan,))[0]})
    tp = sum(r["detected"] for r in rr)
    fp, fn = len(pp)-tp, len(rr)-tp
    errors = [r["distance"] for r in rr if r["detected"]]
    summary = {"unit": unit, "tolerance": tolerance, "threshold": threshold,
               "scans": len(refs), "negative_scans": sum(len(r) == 0 for r in refs),
               "references": len(rr), "tp": tp, "fp": fp, "fn": fn,
               "sensitivity": tp/len(rr) if rr else np.nan,
               "precision": tp/len(pp) if pp else np.nan,
               "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan,
               "fp_per_scan": fp/len(refs),
               "mean_matched_distance": np.mean(errors) if errors else np.nan,
               "median_matched_distance": np.median(errors) if errors else np.nan}
    return summary, rr, pp


def select_spatial_threshold(refs, maps, affines, tolerance, unit):
    """Select by Validation point F1, breaking ties toward higher threshold."""
    grid = (1.01, .95, .9, .8, .7, .6, .5, .4, .3, .2, .1)
    curve = pd.DataFrame([point_evidence(refs, maps, affines, t, tolerance, unit)[0]
                          for t in grid])
    if not curve.f1.notna().any():
        raise ValueError("No defined Validation F1; inspect reference support.")
    best = curve.sort_values(["f1", "threshold"], ascending=False).iloc[0]
    return float(best.threshold), curve


# ===================== 05. Permitted Real Volume Adapters ====================
def read_external_case(row, max_voxels=128**3):
    """Read a matched VerSe CT/mask or cryo-ET cropped array/point JSONL.

    Manifest paths refer to authorised local data. Crops must be selected
    independently of reference targets. No source data are downloaded here.
    """
    kind = row["kind"]
    if kind == "verse":
        import nibabel as nib

        image = nib.load(row["volume_path"])
        mask = nib.load(row["annotation_path"])
        if (len(image.shape) != 3 or image.shape != mask.shape
                or not np.allclose(image.affine, mask.affine, atol=1e-5)
                or image.header.get_xyzt_units()[0] != "mm"):
            raise ValueError("VerSe requires aligned 3D image/mask with mm geometry.")
        if np.prod(image.shape) > max_voxels:
            raise MemoryError("Supply a documented, aligned permitted subvolume.")
        image_data, mask_data = image.get_fdata(dtype=np.float32), np.asanyarray(mask.dataobj)
        if not np.isfinite(mask_data).all() or not np.equal(mask_data, np.floor(mask_data)).all():
            raise ValueError("Invalid vertebral label map.")
        labels = np.unique(mask_data)
        points = np.asarray([np.argwhere(mask_data == v).mean(0)
                             for v in labels if v > 0]).reshape(-1, 3)
        volume = (np.clip(image_data, -1000, 1500)+1000)/2500
        return volume.transpose(2, 1, 0), points, image.affine, "mm"
    if kind == "cryoet":
        volume = np.load(row["volume_path"], mmap_mode="r", allow_pickle=False)
        if volume.ndim != 3 or volume.size > max_voxels:
            raise MemoryError("Supply a documented zyx crop within the voxel limit.")
        spacing = np.asarray(row["spacing_xyz_angstrom"], float)
        origin = np.asarray(row["crop_origin_xyz"], float)
        if spacing.shape != (3,) or origin.shape != (3,) or np.any(spacing <= 0):
            raise ValueError("Require positive xyz spacing in angstrom and crop origin.")
        points = []
        for line in Path(row["annotation_path"]).read_text().splitlines():
            item = json.loads(line)
            if item["type"] not in {"point", "orientedPoint"}:
                raise ValueError("Use one verified target's point annotations only.")
            p = np.array([item["location"][k] for k in ("x", "y", "z")], float)-origin
            if np.all(p >= 0) and np.all(p <= np.asarray(volume.shape[::-1])-1):
                points.append(p)
        affine = np.diag([*spacing, 1.])
        affine[:3, 3] = origin*spacing
        volume = np.asarray(volume, np.float32)
        if not np.isfinite(volume).all() or volume.std() == 0:
            raise ValueError("Invalid cryo-ET crop intensities.")
        return (volume-volume.mean())/volume.std(), np.asarray(points).reshape(-1, 3), affine, "angstrom"
    raise ValueError(f"Unsupported source kind: {kind}")



def landmark_evidence(model, splits, device, *, method, norm_xy, predictions=None):
    """Evaluate one fitted landmark model on Validation and held-out phantoms."""
    landmarks, pose, evaluated = [], [], {}
    for split in ("val", "test"):
        images, references, reference_maps = splits[split]
        if method == "heatmap":
            maps = predict_spatial(model, images, device) if predictions is None else predictions[split]
            if maps.shape != reference_maps.shape:
                raise ValueError('Heatmap predictions differ from the reference grid.')
            points, confidence, spread = decode_landmarks(maps)
        elif method == "coordinate":
            maps = None
            points = (predict_spatial(model, images, device, heatmap=False) * norm_xy
                      if predictions is None else predictions[split])
            if points.shape != references.shape:
                raise ValueError('Coordinate predictions differ from the reference points.')
            confidence = spread = np.full(references.shape[:2], np.nan)
        else:
            raise ValueError(f"Unknown landmark method: {method}")
        evaluated[split] = (images, references, reference_maps, maps, points)
        errors = np.linalg.norm(points - references, axis=-1)
        for i in range(len(images)):
            case_id = f"lm-{split}-{i:04d}"
            for j in range(references.shape[1]):
                landmarks.append({
                    "split": split, "model": method, "case_id": case_id, "landmark": j,
                    "unit": "pixel", "reference_x": references[i, j, 0],
                    "reference_y": references[i, j, 1], "predicted_x": points[i, j, 0],
                    "predicted_y": points[i, j, 1], "error_px": errors[i, j],
                    "peak_score": confidence[i, j], "spread_px": spread[i, j],
                })
            v, w = references[i, 1] - references[i, 0], points[i, 1] - points[i, 0]
            delta = np.arctan2(w[1], w[0]) - np.arctan2(v[1], v[0])
            angle = (abs(np.arctan2(np.sin(delta), np.cos(delta))) * 180 / np.pi
                     if np.linalg.norm(w) > 1e-6 else np.nan)
            pose.append({"split": split, "model": method, "case_id": case_id,
                         "orientation_error_degrees": angle})
    return landmarks, pose, evaluated


def volume_candidate_evidence(kind, method, collection, spec, maps):
    """Freeze one method's Validation threshold and calculate Test diagnostics."""
    _, val_refs, _, affine = collection["val"]
    _, test_refs, _, _ = collection["test"]
    val_maps, test_maps = maps["val"], maps["test"]
    tolerance, unit = spec["tolerance"], spec["unit"]
    threshold, val_curve = select_spatial_threshold(
        val_refs, val_maps, [affine] * len(val_refs), tolerance, unit)
    affines = [affine] * len(test_refs)
    summary, refs, preds = point_evidence(test_refs, test_maps, affines, threshold, tolerance, unit)
    ref_rows = [dict(row, method=method, case_id=f"{kind}-test-{row['scan']:04d}") for row in refs]
    pred_rows = [dict(row, method=method, case_id=f"{kind}-test-{row['scan']:04d}") for row in preds]
    curves = (
        val_curve.assign(method=method, split="val"),
        pd.DataFrame([point_evidence(test_refs, test_maps, affines, t, tolerance, unit)[0]
                      for t in val_curve.threshold]).assign(method=method, split="test"),
    )
    return {"task": kind, "method": method, **summary}, ref_rows, pred_rows, curves


def gaze_targets(points, shape):
    """Create the common 2D primary or auxiliary gaze heatmaps."""
    return np.stack([gaussian_heatmaps(sample, shape, sigma=2.0) for sample in points])


def gaze_objective(logits, target, auxiliary_weight=.25, foreground_weight=15.):
    """Keep the primary target fixed and add the auxiliary loss when supplied."""
    primary = heatmap_loss(logits[:, :1], target[:, :1], foreground_weight)
    if target.shape[1] == 2:
        primary = primary + auxiliary_weight * heatmap_loss(logits[:, 1:2], target[:, 1:2], foreground_weight)
    return primary


# ==================== 06. Current Spatial Prediction Evidence ===================
def save_spatial_result(path, arrays, *, cohort, configuration, checkpoint=None):
    """Save current numerical synthetic predictions, not raw medical data.

    The small NPZ carries only predicted maps/points and JSON metadata.
    A selected checkpoint, when present, must match the prediction producer.
    """
    import json
    from uuid import uuid4
    from core.checkpoint import checkpoint_digest

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(cohort=cohort, configuration=configuration)
    if checkpoint is not None:
        with Path(checkpoint).open("rb") as stream:
            metadata["checkpoint"] = checkpoint_digest(stream)
    temporary = path.with_name(f".{path.stem}.{uuid4().hex}.npz")
    try:
        np.savez_compressed(temporary, metadata=json.dumps(metadata), **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_spatial_result(path, *, cohort, checkpoint=None):
    """Reload the completed predictions for this synthetic cohort and fit."""
    import json
    from core.checkpoint import checkpoint_digest

    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata"]))
        if metadata["cohort"] != json.loads(json.dumps(cohort)):
            raise ValueError("Spatial prediction cohort differs.")
        if checkpoint is not None:
            with Path(checkpoint).open("rb") as stream:
                if metadata.get("checkpoint") != checkpoint_digest(stream):
                    raise ValueError("Spatial predictions and fitted weights differ.")
        arrays = {key: saved[key].copy() for key in saved.files if key != "metadata"}
    return arrays, metadata["configuration"]


def preview_points(image, reference, points, *, title, figsize=(12, 3.5)):
    """Show input, reference and predicted point locations on the same grid.

    image is H,W or D,H,W. For a volume display its maximum projection
    along depth; projected points retain x,y, while evaluation uses full xyz.
    This display is illustrative and is not the physical-distance metric.
    """
    image, reference, points = map(np.asarray, (image, reference, points))
    volume = image.ndim == 3
    if volume:
        image = image.max(0)
    fig, axes = plt.subplots(1, 3, figsize=figsize, layout="constrained")
    for ax, label in zip(axes, ("Input", "Reference points", "Predicted points")):
        ax.imshow(image, cmap="gray")
        ax.set_title(label)
        ax.axis("off")
    if len(reference):
        axes[1].scatter(reference[:, 0], reference[:, 1], c="lime", marker="+")
    if len(points):
        axes[2].scatter(points[:, 0], points[:, 1], c="cyan", marker="x")
    fig.suptitle(title + (" | xy maximum projection" if volume else ""))
    plt.show()
    plt.close(fig)


def spatial_score_table(model, images, targets, loss, device, *, kind, batch, names):
    """Evaluate the selected model using the same full-set monitoring metrics."""
    loader = DataLoader(TensorDataset(torch.as_tensor(images).float(),
                                     torch.as_tensor(targets).float()), batch_size=batch)
    value, scores = spatial_evaluation(model, loader, loss, device, kind, names)
    return dict(loss=value, **scores)
