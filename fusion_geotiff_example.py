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



def show_spectral_comparison(emit_file, s2_file, fused_file, preview_file):
    """Compare the three products on the same four 60 m footprints."""
    import matplotlib.pyplot as plt
    import numpy as np
    import rasterio as rio
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    sites = {
        "A. Inner bay": (209, 264),
        "B. Gulf side": (389, 487),
        "C. Mapped submerged seagrass": (378, 187),
        "D. Mapped emergent marsh": (202, 82),
    }
    # Nominal Sentinel-2A wavelength centers, B02/B03/B04/B05/B06/B07/B8A.
    msi_nm = [492.4, 559.8, 664.6, 704.1, 740.5, 782.8, 864.7]
    fig = plt.figure(figsize=(14, 7), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=[1.12, 1, 1])
    location = fig.add_subplot(grid[:, 0])
    with rio.open(emit_file) as emit, rio.open(s2_file) as s2, rio.open(fused_file) as fused:
        nm = np.array([float(name.split()[0]) for name in emit.descriptions])
        rgb = [int(np.abs(nm - goal).argmin()) + 1 for goal in (665, 560, 492)]
        array = fused.read(rgb, out_shape=(3, 500, round(fused.width / fused.height * 500)),
                           resampling=Resampling.average, masked=True).filled(np.nan)
        array = np.moveaxis(array, 0, -1)
        rgba = np.dstack((np.nan_to_num(np.clip(array / 0.22, 0, 1) ** 0.66),
                          np.isfinite(array).all(axis=2)))
        box = fused.bounds
        location.imshow(rgba, extent=(box.left, box.right, box.bottom, box.top))
        location.set(facecolor="#e7e7e7", title="Sample footprints")
        location.set_xticks([])
        location.set_yticks([])
        for i, (name, (row, col)) in enumerate(sites.items()):
            x, y = emit.xy(row, col)
            location.text(x, y, name[0], ha="center", va="center", weight="bold",
                          bbox={"boxstyle": "circle,pad=0.22", "fc": "#ffe29a", "ec": "#14364c"})
            ax = fig.add_subplot(grid[i // 2, i % 2 + 1])
            source = emit.read(window=Window(col, row, 1, 1))[:, 0, 0]
            window = Window(col * 3, row * 3, 3, 3)
            prediction = fused.read(window=window)
            msi = s2.read(window=window) - 0.1  # Restore BOA offset for the comparison only.
            if not all(np.isfinite(a).all() for a in (source, prediction, msi)):
                raise ValueError(f"Missing reflectance at sample footprint {name}.")
            ax.plot(nm, source, color="#2464a4", label="EMIT (51 bands)")
            ax.plot(nm, prediction.mean((1, 2)), "--", color="#11836e", label="Fusion (51 bands)")
            ax.fill_between(nm, prediction.min((1, 2)), prediction.max((1, 2)),
                            color="#11836e", alpha=0.15)
            ax.scatter(msi_nm, msi.mean((1, 2)), color="#b64a19", marker="D", s=22,
                       label="Sentinel-2A MSI (7 bands)", zorder=5)
            ax.set(title=name, xlabel="Wavelength (nm)", ylabel="Surface reflectance")
            ax.grid(alpha=0.22)
            if i == 0:
                ax.legend(fontsize=8, loc="best")
    fig.suptitle("Matagorda Bay, Texas | matched-footprint spectra")
    fig.savefig(preview_file, dpi=145, facecolor="white")
    plt.show()
    return Path(preview_file)



def show_fusion_scatter(emit_file, fused_file, preview_file, *, n_pixels=900):
    """Plot original and fused reflectance on the same EMIT footprints, by wavelength."""
    import matplotlib.pyplot as plt
    import numpy as np
    import rasterio as rio
    from rasterio.windows import Window

    rng = np.random.default_rng(42)
    with rio.open(emit_file) as emit, rio.open(fused_file) as fused:
        if (emit.crs != fused.crs or emit.bounds != fused.bounds
                or emit.count != fused.count or fused.shape != (emit.height * 3, emit.width * 3)
                or not (emit.transform * emit.transform.scale(1 / 3)).almost_equals(fused.transform)):
            raise ValueError("Expected aligned EMIT and fusion rasters on matching 60 m and 20 m grids.")
        wavelengths = np.array([float(name.split()[0]) for name in emit.descriptions])
        # Determine shared support with band 1; all valid bands are checked again below.
        support = (emit.read_masks(1) > 0) & (fused.read_masks(1) > 0).reshape(
            emit.height, 3, emit.width, 3
        ).all(axis=(1, 3))
        candidates = np.argwhere(support)
        if not 0 < n_pixels or not len(candidates):
            raise ValueError("A positive sample size and valid shared pixels are required.")
        selected = candidates[rng.choice(len(candidates), min(len(candidates), n_pixels), replace=False)]
        original, predicted = [], []
        for r, c in selected:
            x = emit.read(window=Window(int(c), int(r), 1, 1), masked=True).filled(np.nan)[:, 0, 0]
            y = fused.read(window=Window(3 * int(c), 3 * int(r), 3, 3), masked=True).filled(np.nan)
            if np.isfinite(x).all() and np.isfinite(y).all():
                original.append(x)
                predicted.append(y.mean(axis=(1, 2)))
    if not original:
        raise ValueError("No sampled footprints contain valid reflectance in all bands.")
    x, y = np.asarray(original).ravel(), np.asarray(predicted).ravel()
    nm = np.tile(wavelengths, len(original))
    order = rng.permutation(len(x))
    lo, hi = min(0, float(x.min()), float(y.min())), max(float(x.max()), float(y.max()))
    pad = max((hi - lo) * 0.025, 0.001)
    fig, ax = plt.subplots(figsize=(7.4, 6.1), layout="constrained")
    points = ax.scatter(x[order], y[order], c=nm[order], cmap="viridis",
                        s=8, alpha=0.36, linewidths=0, rasterized=True)
    ax.plot([lo, hi], [lo, hi], "--", color="#394b59", lw=1.1, label="1:1 line")
    ax.set(xlim=(lo - pad, hi + pad), ylim=(lo - pad, hi + pad), aspect="equal",
           xlabel="Original EMIT surface reflectance",
           ylabel="Fused surface reflectance (averaged to 60 m)",
           title="Matagorda Bay | Original EMIT vs. fusion")
    ax.grid(alpha=0.17)
    ax.legend(loc="upper left", frameon=False)
    fig.colorbar(points, ax=ax, label="EMIT wavelength (nm)", shrink=0.88)
    print(f"{len(original):,} shared footprints x {len(wavelengths)} bands = {len(x):,} points.")
    fig.savefig(preview_file, dpi=165, facecolor="white")
    plt.show()
    return Path(preview_file)
