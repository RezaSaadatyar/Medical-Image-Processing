# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Define fixed RGB preprocessing and controlled image perturbations."""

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

def image_transform(size, augment=False, corruption=None):
    steps = [transforms.Lambda(lambda image: image.convert("RGB"))]
    if corruption is not None:
        steps.append(transforms.Lambda(
            lambda image: apply_corruption(image, corruption)))
    steps.append(transforms.Resize((size, size), antialias=True))
    if augment:
        steps.append(transforms.RandomHorizontalFlip())
    steps += [transforms.ToTensor(),
              transforms.Normalize((0.485, 0.456, 0.406),
                                   (0.229, 0.224, 0.225))]
    return transforms.Compose(steps)
