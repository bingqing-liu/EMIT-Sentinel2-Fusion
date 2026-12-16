"""Support functions for the Terrebonne Bay demonstration notebook."""

def prepare_demo():
    """Fetch and verify the example and install its dependencies."""
    from pathlib import Path
    import hashlib, shutil, subprocess, sys
    from urllib.request import urlopen
    from zipfile import ZipFile

    archive = Path("inference.zip")
    sample_url = "https://github.com/bingqing-liu/EMIT-Sentinel2-Fusion/releases/download/terrebonne-demo-v1/inference.zip"
    sha256 = "3797e5b3515390c16af53f60d722fddcb954807a28883762c38a8ba98bec3cef"
    if not archive.is_file():
        print("Downloading the Terrebonne Bay example (~453 MB)...", flush=True)
        tmp = archive.with_suffix(".part")
        with urlopen(sample_url, timeout=120) as source, tmp.open("wb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
        tmp.replace(archive)

    with archive.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == sha256, "Wrong sample ZIP or incomplete download."
    inputs = Path("author-input")
    inputs.mkdir(exist_ok=True)
    with ZipFile(archive) as bundle:
        for name in ("best.pth.tar", "norm_stats.json", "Terrebonne Bay_20230219.h5", "Test1.png"):
            with bundle.open("inference/" + name) as source, (inputs / name).open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
    print("Sample ready: February 19, 2023, Terrebonne Bay.")

    from importlib.util import find_spec
    from pathlib import Path
    import subprocess, sys

    packages = {"torch": "torch>=2.6", "h5py": "h5py", "numpy": "numpy",
                "scipy": "scipy", "matplotlib": "matplotlib", "PIL": "pillow"}
    missing = [spec for module, spec in packages.items() if find_spec(module) is None]
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])

    if not all(Path(".deps", name).is_dir() for name in ("timm", "einops")):
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-deps",
                               "--target", ".deps", "timm==1.0.27", "einops==0.8.2"])

    repo = "https://github.com/Mugunthan98/EMIT_S2_fusion.git"
    commit = "e8345c97f819f2f0467a99bfc377fe47007ac01b"
    source = Path("upstream")
    if not source.exists():
        subprocess.check_call(["git", "init", str(source)])
        subprocess.check_call(["git", "-C", str(source), "fetch", "--depth", "1", repo, commit])
        subprocess.check_call(["git", "-C", str(source), "checkout", "--detach", "FETCH_HEAD"])
    got = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    assert got == commit, "The upstream source must match the tested revision."
    assert not subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True).strip(), "The pinned source has local edits."
    print("Original PSRT source:", got[:8])

def run_demo():
    """Run the author’s checkpoint on the reference block and save the 51-band array."""
    from pathlib import Path
    import json, os, sys, types
    import numpy as np, torch
    from torch.nn import functional as F

    project = Path.cwd()

    inputs, output = project / "author-input", project / "results"
    output.mkdir(exist_ok=True)
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(project / ".deps"), str(project / "upstream" / "Models" / "PSRT"), str(project / "upstream" / "src" / "data")]

    # PSRT needs only these three helpers. Load the original timm helpers without
    # initializing timm's unrelated vision model registry (torchvision is not needed).
    timm = project / ".deps" / "timm"
    for name, folder in (("timm", timm), ("timm.layers", timm / "layers"), ("timm.models", timm / "models")):
        package = types.ModuleType(name)
        package.__path__ = [str(folder)]
        sys.modules[name] = package
    from timm.layers.drop import DropPath
    from timm.layers.helpers import to_2tuple
    from timm.layers.weight_init import trunc_normal_
    layers = types.ModuleType("timm.models.layers")
    layers.DropPath, layers.to_2tuple, layers.trunc_normal_ = DropPath, to_2tuple, trunc_normal_
    sys.modules[layers.__name__] = layers

    from model.model_SR import PSRTnet
    from dataset import FusionDataset
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    print("PyTorch", torch.__version__, "|", device)

    checkpoint = torch.load(inputs / "best.pth.tar", map_location="cpu", weights_only=True)
    args = types.SimpleNamespace(**{k: checkpoint["args"][k] for k in ("n_bands", "msi_bands", "image_size")})
    model = PSRTnet(args)
    model.load_state_dict({k.removeprefix("model."): v for k, v in checkpoint["state_dict"].items()}, strict=True)
    model.to(device).eval()

    stats = json.loads((inputs / "norm_stats.json").read_text())
    mean, std = (np.asarray(stats["emit"][k], dtype="float32")[:, None, None] for k in ("mean", "std"))
    s2_mean, s2_std = (np.asarray(stats["s2"][k], dtype="float32")[:, None, None] for k in ("mean", "std"))
    data = FusionDataset([inputs / "Terrebonne Bay_20230219.h5"], split="test", norm_stats=stats, augment=False)
    grid = {}
    for i, (_, key) in enumerate(data.index):
        _, row, col = key.rsplit("_", 2)
        grid[int(row[2:]) // 96, int(col[2:]) // 96] = i

    origin, side, tile = (6, 5), 8, 288
    positions = [(row, col) for row in range(side) for col in range(side)]
    assert all((origin[0]+r, origin[1]+c) in grid for r,c in positions)
    print(f"Loaded epoch {checkpoint['epoch']} strictly; {len(data)} scene patches, 64 in the reference block.")

    from time import perf_counter
    started = perf_counter()
    cube = np.lib.format.open_memmap(output / "Terrebonne_Bay_fused_51band.npy", mode="w+", dtype="float32", shape=(51, side*tile, side*tile))
    emit_rgb = np.empty((side*96, side*96, 3), dtype="float32")
    s2_rgb = np.empty((side*tile, side*tile, 3), dtype="float32")
    pred_rgb = np.empty_like(s2_rgb)
    selected = [23, 9, 0]
    with torch.inference_mode():
        for n, (row, col) in enumerate(positions, 1):
            sample = data[grid[origin[0]+row, origin[1]+col]]
            lr, s2 = (sample[k][None].to(device) for k in ("lr_emit", "hr_s2"))
            lms = F.interpolate(lr, size=s2.shape[-2:], mode="bicubic", align_corners=False)
            pred_z = model(s2, lms)[0].cpu().numpy()
            assert pred_z.shape == (51, tile, tile) and np.isfinite(pred_z).all()
            y, x = slice(row*tile, (row+1)*tile), slice(col*tile, (col+1)*tile)
            cube[:, y, x] = pred_z * std + mean
            pred_rgb[y, x] = pred_z[selected].transpose(1,2,0)
            s2_rgb[y, x] = sample["hr_s2"][[2,1,0]].numpy().transpose(1,2,0)
            emit_rgb[row*96:(row+1)*96, col*96:(col+1)*96] = sample["lr_emit"][selected].numpy().transpose(1,2,0)
            if n == 1 or n % 8 == 0:
                print(f"{n}/64 complete ({perf_counter()-started:.1f} s)", flush=True)
    cube.flush()
    print("Predicted reflectance cube:", cube.shape, cube.dtype)
    return {key: value for key, value in locals().items() if key in ('inputs', 'output', 'checkpoint', 'origin', 'cube', 'device', 'emit_rgb', 's2_rgb', 'pred_rgb', 'mean', 'std', 's2_mean', 's2_std', 'selected')}

def show_demo(state):
    """Draw the three panels and save the run summary."""
    import json
    import numpy as np
    import torch
    inputs = state['inputs']
    output = state['output']
    checkpoint = state['checkpoint']
    origin = state['origin']
    cube = state['cube']
    device = state['device']
    emit_rgb = state['emit_rgb']
    s2_rgb = state['s2_rgb']
    pred_rgb = state['pred_rgb']
    mean = state['mean']
    std = state['std']
    s2_mean = state['s2_mean']
    s2_std = state['s2_std']
    selected = state['selected']
    import matplotlib.pyplot as plt
    from PIL import Image

    def stretch(a, separate=False):
        lo, hi = np.percentile(a, (2,98), axis=(0,1) if separate else None)
        return np.clip((a-lo)/(hi-lo+1e-8),0,1)

    def match(source, target):
        return np.clip((source-source.mean((0,1)))/(source.std((0,1))+1e-8)*target.std((0,1))+target.mean((0,1)),0,1)

    def display_panels(style):
        if style == "normalized":
            lr, guide, pred = map(stretch, (emit_rgb, s2_rgb, pred_rgb))
        else:
            a, b = mean[selected,0,0], std[selected,0,0]
            c, d = s2_mean[[2,1,0],0,0], s2_std[[2,1,0],0,0]
            lr,guide,pred = (stretch(v,True) for v in (emit_rgb*b+a,s2_rgb*d+c,pred_rgb*b+a))
        return [lr, match(guide,pred), pred]

    ref = Image.open(inputs / "Test1.png").convert("RGB")
    # Compare rendered RGB only, not the underlying reflectance values.
    boxes = [(288,174,731,617),(878,174,1321,617),(1468,174,1911,617)]
    scores = {}
    if ref.size == (2199,627):
        for style in ("normalized","vibrant"):
            scores[style] = []
            for img, box in zip(display_panels(style), boxes):
                rgb8 = Image.fromarray(np.round(img*255).astype("uint8"))
                rgb8 = np.asarray(rgb8.resize((443,443), Image.Resampling.LANCZOS),dtype="float32")
                target = np.asarray(ref.crop(box),dtype="float32")
                scores[style].append(round(float(np.abs(rgb8-target).mean()),2))
    style = min(scores,key=lambda k:sum(scores[k])) if scores else "normalized"
    print("Display RGB mean absolute differences (0-255):",scores,"| selected",style)
    fig, axes = plt.subplots(1,3,figsize=(13.5,5.1), layout="constrained")
    fig.suptitle("Terrebonne Bay | February 19, 2023 | EMIT–Sentinel-2 fusion",fontweight="bold")
    for ax, label, img in zip(axes, ("EMIT input (60 m)","Sentinel-2 guidance (20 m)","Fused prediction (20 m)"), display_panels(style)):
        ax.imshow(img,interpolation="nearest")
        ax.set_title(label)
        ax.set_axis_off()
    fig.savefig(output / "Terrebonne_Bay_Fusion_Comparison.png",dpi=160,facecolor="white")
    summary = {"scene":"Terrebonne Bay 2023-02-19","epoch":checkpoint["epoch"],"grid_origin_row_col":origin,
               "patches":64,"cube_shape_bands_rows_cols":list(cube.shape),"device":str(device),"torch":torch.__version__,
               "reference_rgb_mean_abs_diff_by_style":scores,"display_style":style,"author_source_commit":"e8345c97f819f2f0467a99bfc377fe47007ac01b",
               "note":"Source HDF5 supplies patch offsets, no map CRS or affine. RGB comparison is visual only; Test1.png is not a numerical reflectance reference."}
    (output / "Run_Summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    plt.show()
    return output / 'Terrebonne_Bay_Fusion_Comparison.png'
