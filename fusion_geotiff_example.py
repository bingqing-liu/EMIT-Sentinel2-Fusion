"""Dependencies and PSRT adapter for the HyperCoast GeoTIFF notebook."""
from pathlib import Path
import hashlib
from importlib.util import find_spec
import json
import os
import shutil
import subprocess
import sys
import zipfile
from urllib.request import urlopen

HYPERCOAST = "https://github.com/bingqing-liu/HyperCoast.git"
HYPERCOAST_SHA = "69b22d67aa484aa96e0094afb1db9fe8ca88b334"
PSRT = "https://github.com/Mugunthan98/EMIT_S2_fusion.git"
PSRT_SHA = "e8345c97f819f2f0467a99bfc377fe47007ac01b"
ASSET = "https://github.com/bingqing-liu/EMIT-Sentinel2-Fusion/releases/download/matagorda-hypercoast-v1/Matagorda_HyperCoast_Input.zip"


def _pinned_checkout(url, commit, folder):
    if not folder.exists():
        subprocess.run(["git", "init", "-q", str(folder)], check=True)
        subprocess.run(["git", "-C", str(folder), "fetch", "-q", "--depth", "1", url, commit], check=True)
        subprocess.run(["git", "-C", str(folder), "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
    head = subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"], text=True).strip()
    if head != commit:
        raise ValueError(f"Expected pinned source {commit}, got {head} in {folder}.")


def prepare_example(sha256="aac78058befb280cb074ff29549c7afbdff2a921a8bd22964c0af6ed8367eed9"):
    """Fetch the fixed public inputs, HyperCoast preview, and original model code."""
    work = Path("example/matagorda").resolve()
    work.mkdir(parents=True, exist_ok=True)
    archive = work / "Matagorda_HyperCoast_Input.zip"
    if not archive.exists():
        print("Downloading the two aligned Matagorda Bay GeoTIFFs and pretrained weights...", flush=True)
        tmp = archive.with_suffix(".part")
        with urlopen(ASSET, timeout=120) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        with tmp.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != sha256:
                tmp.unlink(missing_ok=True)
                raise ValueError("Downloaded asset checksum mismatch.")
        tmp.replace(archive)
    with archive.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != sha256:
            raise ValueError("Cached asset checksum mismatch; remove the cached ZIP and rerun.")
    with zipfile.ZipFile(archive) as bundle:
        for local, name in zip(
            ("EMIT.tif", "Sentinel2.tif", "author-input/best.pth.tar", "author-input/norm_stats.json"),
            ("Matagorda_EMIT_60m_51bands.tif", "Matagorda_Sentinel2_20m_7bands.tif",
             "best.pth.tar", "norm_stats.json"),
        ):
            m = next(i for i in bundle.infolist() if Path(i.filename).name == name and not i.is_dir())
            path = work / local
            path.parent.mkdir(exist_ok=True)
            with bundle.open(m) as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)

    _pinned_checkout(HYPERCOAST, HYPERCOAST_SHA, work / "hypercoast-preview")
    _pinned_checkout(PSRT, PSRT_SHA, work / "upstream")
    # Install missing library dependencies, without changing a working environment.
    imports = {
        "rasterio": "rasterio", "torch": "torch>=2.6", "numpy": "numpy",
        "matplotlib": "matplotlib", "scipy": "scipy", "terrio": "terrio>=0.11.0",
        "xarray": "xarray", "pandas": "pandas", "affine": "affine",
        "requests": "requests",
    }
    needed = [package for module, package in imports.items() if find_spec(module) is None]
    if needed:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *needed], check=True)
    deps = work / ".deps"
    if not all((deps / m).is_dir() for m in ("timm", "einops")):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                        "--target", str(deps), "timm==1.0.27", "einops==0.8.2"], check=True)
    preview = str(work / "hypercoast-preview")
    if preview not in sys.path:
        sys.path.insert(0, preview)
    import hypercoast
    if not hasattr(hypercoast, "fuse_aligned_rasters"):
        raise RuntimeError("Restart the kernel and run the setup before importing HyperCoast.")
    print("HyperCoast fusion preview ready. Inputs are GeoTIFFs (no HDF5).")
    return work


from pathlib import Path
from contextlib import contextmanager
import json
import os
import sys
import types



@contextmanager
def _author_imports(project):
    """Expose the reviewed PSRT source and only the timm helpers it imports."""
    levels = ("timm", "timm.layers", "timm.models", "timm.models.layers",
              "model", "model.model_SR")
    saved = {k: sys.modules.get(k) for k in levels}
    original_path = sys.path[:]
    sys.path[:0] = [str(project / ".deps"), str(project / "upstream" / "Models" / "PSRT")]
    try:
        for name in levels:
            sys.modules.pop(name, None)
        timm = project / ".deps" / "timm"
        for name, directory in (("timm", timm), ("timm.layers", timm / "layers"), ("timm.models", timm / "models")):
            package = types.ModuleType(name)
            package.__path__ = [str(directory)]
            sys.modules[name] = package
        from timm.layers.drop import DropPath
        from timm.layers.helpers import to_2tuple
        from timm.layers.weight_init import trunc_normal_
        shim = types.ModuleType("timm.models.layers")
        shim.DropPath, shim.to_2tuple, shim.trunc_normal_ = DropPath, to_2tuple, trunc_normal_
        sys.modules[shim.__name__] = shim
        yield
    finally:
        sys.path[:] = original_path
        for name in levels:
            if saved[name] is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = saved[name]


def load_psrt_predictor(author_project, *, device="cpu"):
    """Load a pinned, trained PSRT and return a NumPy callback for HyperCoast."""
    import numpy as np
    import torch
    from torch.nn.functional import interpolate

    project = Path(author_project).resolve()
    inputs = project / "author-input"
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    checkpoint = torch.load(inputs / "best.pth.tar", map_location="cpu", weights_only=True)
    args = types.SimpleNamespace(**{k: checkpoint["args"][k] for k in ("n_bands", "msi_bands", "image_size")})
    with _author_imports(project):
        from model.model_SR import PSRTnet
        model = PSRTnet(args)
    model.load_state_dict({k.removeprefix("model."): v for k, v in checkpoint["state_dict"].items()}, strict=True)
    model.to(device).eval()
    stats = json.loads((inputs / "norm_stats.json").read_text(encoding="utf-8"))
    mean, std = (np.asarray(stats["emit"][k], dtype="float32")[:, None, None] for k in ("mean", "std"))
    s2_mean, s2_std = (np.asarray(stats["s2"][k], dtype="float32")[:, None, None] for k in ("mean", "std"))
    if not np.isfinite(std).all() or not np.isfinite(s2_std).all() or np.any(std <= 0) or np.any(s2_std <= 0):
        raise ValueError("Invalid normalization statistics.")

    def normalize(array, mu, sigma):
        z = (array - mu) / sigma
        z[~np.isfinite(z)] = 0
        return torch.from_numpy(z)[None].to(device)

    def predict(low, high):
        if low.shape != (51, 96, 96) or high.shape != (7, 288, 288):
            raise ValueError("This PSRT checkpoint expects 51×96×96 EMIT and 7×288×288 Sentinel-2.")
        with torch.inference_mode():
            spectral = interpolate(normalize(low, mean, std), size=(288, 288),
                                   mode="bicubic", align_corners=False)
            estimate = model(normalize(high, s2_mean, s2_std), spectral)[0].cpu().numpy()
        return estimate * std + mean

    print(f"PSRT checkpoint epoch {checkpoint['epoch']} loaded with all parameters matched.")
    return predict



def show_fusion(emit_file, s2_file, fused_file, preview_file):
    """Draw the input comparison and predicted true-color composite."""
    import matplotlib.pyplot as plt
    import numpy as np
    import rasterio as rio
    from rasterio.enums import Resampling

    def rgb(path,bands):
        with rio.open(path) as f:
            h = min(f.height,900)
            w = round(f.width*h/f.height)
            a = f.read(bands,out_shape=(3,h,w),resampling=Resampling.average,masked=True).filled(np.nan)
            return a.transpose(1,2,0), (f.bounds.left,f.bounds.right,f.bounds.bottom,f.bounds.top)

    def stretch(a,limits):
        lo,hi=limits
        out=np.clip((a-lo)/(hi-lo+1e-8),0,1) ** 0.66
        good=np.isfinite(out).all(axis=2)
        return np.dstack([np.nan_to_num(out,nan=0),good.astype("float32")])

    with rio.open(emit_file) as src:
        wavelengths = np.array([float(name.split()[0]) for name in src.descriptions])
    rgb_bands = [int(np.abs(wavelengths - goal).argmin()) + 1 for goal in (665, 560, 492)]
    a,where=rgb(emit_file,rgb_bands)
    b,_=rgb(s2_file,[3,2,1])
    b = b - 0.1  # BOA offset for display only; the model takes the original scaling.
    c,_=rgb(fused_file,rgb_bands)
    shared=(0,0.22)
    fig,axs=plt.subplots(1,3,figsize=(14,5),layout="constrained",sharex=True,sharey=True)
    for ax,panel,limits,title in zip(axs,[a,b,c],[shared,shared,shared],
                                    ["EMIT · 60 m","Sentinel-2 · 20 m","Fused reflectance · 20 m"]):
        ax.set_facecolor("#e7e7e7")
        ax.imshow(stretch(panel,limits),extent=where,interpolation="nearest")
        ax.set_title(title)
        ax.set_xlabel("Easting (m)")
    axs[0].set_ylabel("Northing (m)")
    fig.suptitle("Matagorda Bay, Texas | 6-7 October 2024 | common scene overlap")
    fig.savefig(preview_file,dpi=150,facecolor="white")
    plt.show()
    return Path(preview_file)
