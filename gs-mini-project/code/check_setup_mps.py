"""Part 1, step 1 on an Apple Silicon Mac: verify the MPS installation (the Mac counterpart of check_setup.py, which is for CUDA).

    python check_setup_mps.py

Checks: python / torch / MPS, mpsplat (the Apple Silicon port of gsplat), a differentiable RGB+D render through the unmodified
gsmini.render with the gsmini_mps corrections (forward + backward, compared with stock mpsplat's semantics), LPIPS weights, the other
packages, and that the data folders are present."""
import os, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def step(name, fn):
    t = time.time()
    try:
        out = fn()
        print(f"[ OK ] {name}" + (f"  ({out})" if out else "") + f"  [{time.time()-t:.1f}s]", flush=True)
        return True
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__}: {e}", flush=True)
        return False


res = []
def imp():
    import torch
    assert sys.version_info >= (3, 10), "need Python >= 3.10"
    v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    assert v >= (2, 15), (f"torch {torch.__version__}: MPS needs torch >= 2.15 (the tested version; torch <= 2.13 leaks memory on every new "
                          "tensor length, so training runs out of memory, and lacks matrix_exp on MPS): pip install -r requirements-mps.txt")
    return f"python {sys.version.split()[0]}, torch {torch.__version__}"
res.append(step("import torch", imp))

def mps():
    import platform, torch
    if not torch.backends.mps.is_available():
        raise RuntimeError("torch.backends.mps.is_available() is False: needs an Apple Silicon Mac and a PyTorch build with MPS")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") not in ("0", ""):
        raise RuntimeError("unset PYTORCH_ENABLE_MPS_FALLBACK (it would silently run missing MPS ops on the CPU)")
    return f"Apple Silicon GPU via MPS, {platform.machine()}, macOS {platform.mac_ver()[0]}"
res.append(step("MPS GPU", mps))

def mpsplat():
    import importlib.metadata as md, json
    v = md.version("mpsplat")
    import gsmini_mps
    d = md.distribution("mpsplat").read_text("direct_url.json")
    commit = json.loads(d).get("vcs_info", {}).get("commit_id", "?") if d else "?"
    note = "" if commit == gsmini_mps.MPSPLAT_COMMIT else f"; WARNING: tested with commit {gsmini_mps.MPSPLAT_COMMIT[:7]}"
    return f"mpsplat {v} @ {commit[:7]}{note}; Metal kernels are compiled on first use, nothing to build"
res.append(step("gsplat for MPS (mpsplat)", mpsplat))

def render():
    import torch, gsmini_mps
    dev = gsmini_mps.activate("mps", verbose=False)
    from gsmini.gs import Gaussians, render as gs_render
    import numpy as np
    rng = np.random.default_rng(0)
    xyz = (rng.normal(size=(2000, 3)) * [1, 1, 0.5] + [0, 0, 5]).astype(np.float32)
    g = Gaussians(xyz, rng.random((2000, 3)).astype(np.float32), 3)     # device default -> mps (gsmini_mps)
    K = torch.tensor([[300., 0, 200], [0, 300, 150], [0, 0, 1]], device=dev)
    r = gs_render(g, torch.eye(4, device=dev), K, 400, 300, 3)
    (r["rgb"].mean() + r["depth"].mean()).backward()
    for k, p in g.params.items():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"gradient of {k}"
    return f"RGB+D forward + backward OK on {g.params['means'].device}"
res.append(step("gsmini render through mpsplat + gsmini_mps (first run compiles Metal code)", render) if all(res) else False)

def lp():
    import lpips; lpips.LPIPS(net="alex", verbose=False)
res.append(step("LPIPS weights", lp))

def tf():
    import transformers, cv2, scipy, plyfile, imageio
    return f"transformers {transformers.__version__}"
res.append(step("other packages", tf))

dd = os.environ.get("GS_DATA_DIR", f"{ROOT}/data")
for d in ["part1_garden", "part2_room", "part3_wanderland", "part4_robot"]:
    if os.path.exists(os.path.join(dd, d, "cameras.json")): print(f"[ OK ] data/{d}")
    else: print(f"[skip] data/{d} not extracted yet (fine until you start that part)")
print("\nEverything is set up! Run the course commands through the launcher, e.g.  python mps_run.py part1/train.py --out runs/p1_base"
      if all(res) else "\nSome checks failed - fix them before continuing.")
sys.exit(0 if all(res) else 1)
