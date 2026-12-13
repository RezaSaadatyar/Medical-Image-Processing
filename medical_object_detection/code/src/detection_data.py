# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Download and audit the official Kvasir-SEG boxes; prepare matched image splits."""

from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile
import shutil

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import yaml

from core.stage_outputs import ensure_stage_inputs
from detection_config import SIZE, SEED, SOURCE_URL, protocol
from detection_geometry import mask_to_boxes, scale_boxes

# ================= 01. Acquisition and Annotation Validation =================
def download_file(url, target):
    """Reuse a complete local file; write new downloads atomically."""
    target = Path(target)
    if target.is_file() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    request = Request(url, headers={"User-Agent": "MedicalImagingResearch/1.0"})
    try:
        with urlopen(request, timeout=90) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if not tmp.stat().st_size:
            raise IOError("Downloaded file is empty.")
        tmp.replace(target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target

def read_boxes(entry, width, height):
    """Use the supplied xyxy coordinates as continuous box edges."""
    if int(entry["width"]) != width or int(entry["height"]) != height:
        raise ValueError("Annotation and decoded image dimensions differ.")
    boxes = []
    for box in entry["bbox"]:
        if str(box["label"]).lower() != "polyp":
            raise ValueError("Unexpected category in source bounding boxes.")
        x1, y1, x2, y2 = [float(box[k]) for k in ("xmin", "ymin", "xmax", "ymax")]
        if not np.isfinite([x1, y1, x2, y2]).all() or not (
                0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Invalid source bounding box: {box}")
        boxes.append([x1, y1, x2, y2])
    if not boxes:
        raise ValueError("An annotated polyp frame has no boxes.")
    return boxes

# ===================== 02. Grouped Image-Level Partition =====================
def partition_groups(groups, seed=SEED):
    """Keep identical decoded RGB images together; no patient grouping claim."""
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    n = len(keys)
    a, b = int(n * .70), int(n * .85)
    if not 0 < a < b < n:
        raise ValueError("Insufficient distinct image groups.")
    return {key: split for split, subset in (
        ("train", keys[:a]), ("val", keys[a:b]), ("test", keys[b:]))
        for key in subset}

def prepare_source(cache, output_dir):
    archive = download_file(SOURCE_URL, cache / "kvasir-seg.zip")
    rows, groups = [], defaultdict(list)
    with ZipFile(archive) as z:
        json_names = [n for n in z.namelist()
                      if Path(n).name.lower() in {"kavsir_bboxes.json",
                                                  "kvasir_bboxes.json"}]
        if len(json_names) != 1:
            raise ValueError("Expected exactly one official bounding-box JSON.")
        annotations = json.loads(z.read(json_names[0]))
        if not isinstance(annotations, dict):
            raise ValueError("Unexpected annotation schema.")
        images = {}
        for name in z.namelist():
            path = Path(name)
            if path.parent.name.lower() == "images" and path.suffix.lower() in {
                    ".jpg", ".jpeg", ".png"}:
                if path.stem in images:
                    raise ValueError("Duplicate source filename.")
                images[path.stem] = name
        masks = {}
        for name in z.namelist():
            path = Path(name)
            if path.parent.name.lower() == "masks" and path.suffix.lower() in {
                    ".jpg", ".jpeg", ".png"}:
                if path.stem in masks:
                    raise ValueError("Duplicate source mask filename.")
                masks[path.stem] = name
        if set(masks) != set(images):
            raise ValueError("Image and mask identities differ in the official archive.")
        records = {Path(k).stem: v for k, v in annotations.items()}
        if len(records) != len(annotations) or set(images) != set(records):
            raise ValueError("Image and official annotation identities differ.")
        for i, key in enumerate(sorted(images), start=1):
            with Image.open(BytesIO(z.read(images[key]))) as raw:
                rgb = raw.convert("RGB")
                width, height = rgb.size
                digest = sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            boxes = read_boxes(records[key], width, height)
            scaled = scale_boxes(boxes, (height, width), (SIZE, SIZE)).tolist()
            with Image.open(BytesIO(z.read(masks[key]))) as raw_mask:
                mask = np.asarray(raw_mask.convert("L"))
            if mask.shape != (height, width):
                raise ValueError(f"Image and mask dimensions differ: {key}")
            foreground = mask >= 128
            mask_union = mask_to_boxes(foreground).tolist()
            mask_components = mask_to_boxes(foreground, components=True).tolist()
            row = {"image_id": i, "source_id": key, "width": width,
                   "height": height, "boxes_original": boxes, "boxes": scaled,
                   "exact_group": digest,
                   "annotation_source": "official_supplied_boxes",
                   "annotation_completeness": "not_independently_established",
                   "mask_threshold": 128, "mask_union_original": mask_union,
                   "mask_components_original": mask_components}
            rows.append(row)
            groups[digest].append(i)
        assignment = partition_groups(groups)
        for row in rows:
            split = assignment[row["exact_group"]]
            row["split"] = split
            stem = f'{row["image_id"]:06d}'
            row["file"] = f"images/{split}/{stem}.png"
            path = cache / row["file"]
            path.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(BytesIO(z.read(images[row["source_id"]]))) as raw:
                raw.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR).save(path)
            # YOLO reads the same resized pixels as the other candidates.
            label_path = cache / "labels" / split / f"{stem}.txt"
            label_path.parent.mkdir(parents=True, exist_ok=True)
            lines = []
            for x1, y1, x2, y2 in row["boxes"]:
                values = [(x1+x2)/(2*SIZE), (y1+y2)/(2*SIZE),
                          (x2-x1)/SIZE, (y2-y1)/SIZE]
                lines.append("0 " + " ".join(f"{v:.10f}" for v in values))
            label_path.write_text("\n".join(lines)+"\n", encoding="utf-8")
    # Explicit manifests for YOLO avoid including stale files in directories.
    for split in ("train", "val"):
        paths = [str((cache / r["file"]).resolve()) for r in rows if r["split"] == split]
        (cache / f"{split}.txt").write_text("\n".join(paths)+"\n", encoding="utf-8")
    yolo_config = {"path": str(cache.resolve()), "train": "train.txt",
                   "val": "val.txt", "names": {0: "polyp"}}
    (cache / "yolo_data.yaml").write_text(yaml.safe_dump(yolo_config), encoding="utf-8")
    manifest = {"protocol": protocol(), "rows": rows}
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = output_dir / "01_manifest.tmp"
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(output_dir / "01_manifest.json")
    return rows

# =================== 03. Reuse the Named Current Manifest ====================
def load_manifest(cache, output_dir, *, upload_dir="/content"):
    """Read the current manifest or restore it from the Notebook 01 stage ZIP."""
    [path] = ensure_stage_inputs(output_dir, 1, ("01_manifest.json",), upload_dir=upload_dir)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["protocol"] != protocol():
        raise ValueError("Notebook 01 protocol differs from the current configuration.")
    rows = manifest["rows"]
    ids = [r["image_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated image IDs.")
    grouped = defaultdict(set)
    for row in rows:
        grouped[row["exact_group"]].add(row["split"])
        if not (cache / row["file"]).is_file():
            raise FileNotFoundError(
                f"Prepared image missing: {cache / row['file']}. Restore the matching "
                "runtime cache or rerun the data preparation cells in Notebook 01."
            )
    if set(r["split"] for r in rows) != {"train", "val", "test"} or any(
            len(s) != 1 for s in grouped.values()):
        raise ValueError("Invalid partition or exact duplicate crossing a split.")
    return rows

def select_split(rows, split):
    return [r for r in rows if r["split"] == split]

def read_image(cache, row, corruption=None):
    from PIL import ImageEnhance, ImageFilter
    with Image.open(cache / row["file"]) as f:
        image = f.convert("RGB")
    if image.size != (SIZE, SIZE):
        raise ValueError("Prepared image grid differs from the protocol.")
    if corruption == "brightness_0.65":
        return ImageEnhance.Brightness(image).enhance(.65)
    if corruption == "blur_2":
        return image.filter(ImageFilter.GaussianBlur(2))
    if corruption is not None:
        raise ValueError(f"Unknown perturbation: {corruption}")
    return image

class DetectionImages(Dataset):
    def __init__(self, cache, rows, corruption=None):
        self.cache, self.rows, self.corruption = cache, rows, corruption

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        image = read_image(self.cache, row, self.corruption)
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float()/255
        target = {"boxes": torch.tensor(row["boxes"], dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.ones(len(row["boxes"]), dtype=torch.int64),
                  "image_id": torch.tensor(row["image_id"], dtype=torch.int64)}
        return pixels, target

def collate(batch):
    return tuple(zip(*batch))

def make_loader(cache, rows, batch, shuffle=False, corruption=None, seed=SEED):
    return DataLoader(DetectionImages(cache, rows, corruption),
                      batch_size=batch, shuffle=shuffle, collate_fn=collate,
                      num_workers=0, generator=torch.Generator().manual_seed(seed))

