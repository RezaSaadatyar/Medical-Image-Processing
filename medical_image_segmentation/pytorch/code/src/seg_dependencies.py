"""Choose a sliding-window implementation compatible with the installed PyTorch."""

from importlib.metadata import PackageNotFoundError, version
from packaging.version import Version


def ensure_monai():
    """Keep the existing PyTorch/CUDA build and avoid stale imports after upgrades."""
    import subprocess
    import sys

    modern = Version(version("torch")).release[:2] >= (2, 8)
    minimum = Version("1.6.2" if modern else "1.4")
    requirement = "monai>=1.6.2,<1.7" if modern else "monai>=1.4,<1.6"
    try:
        installed = Version(version("monai"))
    except PackageNotFoundError:
        installed = None
    if installed is None or installed < minimum:
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", requirement],
                       check=True)
    loaded = sys.modules.get("monai")
    if loaded is not None and Version(loaded.__version__) < minimum:
        raise RuntimeError("MONAI was upgraded. Restart the kernel and rerun setup.")
