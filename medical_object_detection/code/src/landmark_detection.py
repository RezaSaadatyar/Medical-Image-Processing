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
class HeatmapNet(nn.Module):
    """Same-resolution local heatmap logits; [N,C,*spatial] tensors."""
    def __init__(self, ndim=2, outputs=2):
        super().__init__()
        conv = nn.Conv2d if ndim == 2 else nn.Conv3d
        if ndim not in (2, 3):
            raise ValueError("Use 2D or 3D convolutions.")
        self.net = nn.Sequential(conv(1, 8, 3, padding=1), nn.ReLU(),
                                 conv(8, 12, 3, padding=1), nn.ReLU(),
                                 conv(12, 12, 3, padding=1), nn.ReLU(),
                                 conv(12, outputs, 1))

    def forward(self, x):
        return self.net(x)


class CoordinateNet(nn.Module):
    """Direct normalised xy regression retaining coarse spatial features."""
    def __init__(self, landmarks=2):
        super().__init__()
        self.landmarks = landmarks
        self.net = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
                                 nn.MaxPool2d(2), nn.Conv2d(8, 16, 3, padding=1),
                                 nn.ReLU(), nn.AdaptiveAvgPool2d((6, 6)), nn.Flatten(),
                                 nn.Linear(16*36, 64), nn.ReLU(),
                                 nn.Linear(64, landmarks*2), nn.Sigmoid())

    def forward(self, x):
        return self.net(x).reshape(-1, self.landmarks, 2)


def heatmap_loss(logits, target):
    """Weighted soft-target BCE emphasises sparse foreground; logits as input."""
    weights = 1 + 15*target
    return nn.functional.binary_cross_entropy_with_logits(logits, target, weight=weights)


def fit_spatial(model, train_x, train_y, val_x, val_y, loss, device,
                epochs=12, batch=8, seed=17):
    """Train on supplied Training arrays, select first minimum Validation loss."""
    loader = DataLoader(TensorDataset(torch.as_tensor(train_x).float(),
                                     torch.as_tensor(train_y).float()),
                        batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    val = DataLoader(TensorDataset(torch.as_tensor(val_x).float(),
                                  torch.as_tensor(val_y).float()), batch_size=batch)
    model.to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=1e-4)
    best, state, history = float("inf"), None, []
    for epoch in range(1, epochs+1):
        model.train()
        train_total = 0.
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimiser.zero_grad(set_to_none=True)
            value = loss(model(x), y)
            if not torch.isfinite(value):
                raise ValueError("Non-finite spatial training loss.")
            value.backward()
            optimiser.step()
            train_total += value.item()*len(x)
        model.eval()
        with torch.inference_mode():
            val_total = sum(loss(model(x.to(device)), y.to(device)).item()*len(x)
                            for x, y in val)
        value = val_total/len(val_x)
        history.append({"epoch": epoch, "train_loss": train_total/len(train_x),
                        "validation_loss": value})
        if value < best:
            best = value
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if state is None:
        raise RuntimeError("No finite Validation-selected spatial checkpoint.")
    model.load_state_dict(state)
    return pd.DataFrame(history)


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
