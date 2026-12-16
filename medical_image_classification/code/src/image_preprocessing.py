# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Define fixed RGB preprocessing and controlled image perturbations."""

from functools import partial

from PIL import ImageEnhance, ImageFilter
from torchvision import transforms

# ========================= 01. Image Transformations =========================
def apply_corruption(image, corruption):
    if corruption is None:
        return image
    if corruption == "brightness_0.65":
        return ImageEnhance.Brightness(image).enhance(0.65)
    if corruption == "blur_1.5":
        return image.filter(ImageFilter.GaussianBlur(radius=1.5))
    raise ValueError(f"Unknown corruption: {corruption}")


def _to_rgb(image):
    return image.convert("RGB")


def image_transform(size, augment=False, corruption=None):
    # Spawned DataLoader workers need picklable transforms.
    steps = [_to_rgb]
    if corruption is not None:
        steps.append(partial(apply_corruption, corruption=corruption))
    steps.append(transforms.Resize((size, size), antialias=True))
    if augment:
        steps.append(transforms.RandomHorizontalFlip())
    steps += [transforms.ToTensor(),
              transforms.Normalize((0.485, 0.456, 0.406),
                                   (0.229, 0.224, 0.225))]
    return transforms.Compose(steps)
