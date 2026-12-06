"""Rasterizer equivalence test: gsplat.rasterization on the selected backend vs. the float64 gsplat-1.5.3 reference (reference.py).

    python gsmini_mps/tests/test_rasterizer.py --device mps      # also reports stock mpsplat (without gsmini_mps), for contrast
    python gsmini_mps/tests/test_rasterizer.py --device cuda     # on Colab: the original gsplat 1.5.3 CUDA kernels

Checks, for random scenes built to exercise every rule (Gaussians below the 1/255 cut, opaque ones that end pixels early, partly
off-screen ones, image sizes that are not multiples of 16), the forward outputs (RGB, depth, alpha), the projected radii, and the
gradients w.r.t. means, quats, scales, opacities, SH coefficients and the camera pose (viewmat; used by --pose-opt).  --save FILE stores inputs and outputs (to compare backends).
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _setup import compat  # noqa: E402  (reads --device, activates gsmini_mps)
from reference import rasterization_ref  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--save", default=None, help="write inputs + outputs + gradients of every case to this .pt file")
ap.add_argument("--quiet", action="store_true")
a = ap.parse_args()
DEV = compat.device()
LEAVES = ("means", "quats", "scales", "opacities", "colors", "viewmat")


def make_case(seed, n, w, h, sh_degree, behind=False):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g, dtype=torch.float64)
    z = 2 + 6 * r(n)
    if behind:                                      # a third of the Gaussians behind the camera (culled; must get zero gradient)
        z = torch.where(r(n) < 0.33, -(0.5 + 20 * r(n)), z)
        near0 = r(n) < 0.03                                    # and some at camera depth ~0 beside the camera (pose grad: 0 * inf)
        z = torch.where(near0, (r(n) - 0.5) * 2e-3, z)
    fx = fy = 0.9 * w
    K = torch.tensor([[fx, 0, w / 2 - 3.3], [0, fy, h / 2 + 2.1], [0, 0, 1]], dtype=torch.float64)
    x = (r(n) * 1.3 - 0.65) * w / fx * z           # a bit wider than the view: some Gaussians are partly off-screen
    y = (r(n) * 1.3 - 0.65) * h / fy * z
    if behind:
        x = torch.where(near0, (r(n) - 0.5) * 4, x); y = torch.where(near0, (r(n) - 0.5) * 4, y)
    means = torch.stack([x, y, z], -1)
    quats = torch.nn.functional.normalize(torch.randn(n, 4, generator=g, dtype=torch.float64), dim=-1)
    scales = torch.exp(torch.randn(n, 3, generator=g, dtype=torch.float64) * 0.6 - 3.2)
    u = r(n)
    opac = torch.where(u < 0.35, 0.001 + 0.02 * r(n), torch.where(u < 0.8, 0.05 + 0.9 * r(n), 0.97 + 0.0299 * r(n)))
    k = (sh_degree + 1) ** 2 if sh_degree is not None else None
    colors = torch.randn(n, 16, 3, generator=g, dtype=torch.float64) * 0.4 if k else r(n, 3)
    viewmat = torch.eye(4, dtype=torch.float64)
    ang = 0.05 * seed
    viewmat[:3, :3] = torch.tensor([[1, 0, 0], [0, torch.cos(torch.tensor(ang)), -torch.sin(torch.tensor(ang))],
                                    [0, torch.sin(torch.tensor(ang)), torch.cos(torch.tensor(ang))]], dtype=torch.float64)
    viewmat[:3, 3] = torch.tensor([0.05, -0.03, 0.1])
    return dict(means=means, quats=quats, scales=scales, opacities=opac, colors=colors, viewmat=viewmat, K=K, w=w, h=h,
                sh_degree=sh_degree)


def run_backend(c, mode, bg, stock=None):
    import gsplat.rendering as gr
    from gsplat import rasterization
    saved = gr.rasterize_to_pixels, gr.fully_fused_projection
    if stock is not None:   # mpsplat without gsmini_mps
        from gsplat.mps._projection import _FullyFusedProjection3DGSMetal as PF
        import gsmini_mps.projection as gp
        saved_bwd = PF.backward
        PF.backward = staticmethod(gp._ORIG_BWD)
        gr.rasterize_to_pixels, gr.fully_fused_projection = stock["rasterize_to_pixels"], stock["fully_fused_projection"]
    try:
        leaf = {k: c[k].float().to(DEV).requires_grad_() for k in LEAVES}
        out, alpha, info = rasterization(leaf["means"], leaf["quats"], leaf["scales"], leaf["opacities"], leaf["colors"],
                                         leaf["viewmat"][None], c["K"].float().to(DEV)[None], c["w"], c["h"],
                                         sh_degree=c["sh_degree"], render_mode=mode, packed=False,
                                         backgrounds=None if bg is None else bg.float().to(DEV)[None])
        loss = (out[0] * c["wc"].float().to(DEV)).sum() + (alpha[0] * c["wa"].float().to(DEV)).sum()
        loss.backward()
        compat.synchronize()
        return dict(out=out[0].detach().cpu().double(), alpha=alpha[0].detach().cpu().double(),
                    radii=info["radii"][0].cpu(), **{"g_" + k: (torch.zeros_like(v) if v.grad is None else v.grad).cpu().double()
                                                         for k, v in leaf.items()})
    finally:
        gr.rasterize_to_pixels, gr.fully_fused_projection = saved
        if stock is not None:
            PF.backward = saved_bwd


def run_ref(c, mode, bg):
    leaf = {k: c[k].clone().requires_grad_() for k in LEAVES}
    out, alpha, radii, _ = rasterization_ref(leaf["means"], leaf["quats"], leaf["scales"], leaf["opacities"], leaf["colors"],
                                             leaf["viewmat"], c["K"], c["w"], c["h"], c["sh_degree"], mode, bg)
    loss = (out * c["wc"]).sum() + (alpha * c["wa"]).sum()
    loss.backward()
    return dict(out=out.detach(), alpha=alpha.detach(), radii=radii.int(),
                **{"g_" + k: torch.zeros_like(v) if v.grad is None else v.grad for k, v in leaf.items()})


def compare(x, ref):
    """forward: max abs error (and on the depth channel relative to the depth scale); grads: relative L2 error."""
    res = {}
    D = ref["out"].shape[-1]
    res["rgb_maxabs"] = (x["out"][..., :min(D, 3)] - ref["out"][..., :min(D, 3)]).abs().max().item() if D != 1 else 0.0
    if D in (1, 4):
        res["depth_maxabs_rel"] = ((x["out"][..., -1] - ref["out"][..., -1]).abs().max() / ref["out"][..., -1].abs().max()).item()
    res["alpha_maxabs"] = (x["alpha"] - ref["alpha"]).abs().max().item()
    res["radii_mismatch"] = int((x["radii"] != ref["radii"]).any(-1).sum())
    res["nonfinite"] = int(sum((~torch.isfinite(x[k])).sum() for k in x if k.startswith("g_") or k in ("out", "alpha")))
    for k in LEAVES:
        gx, gr_ = x["g_" + k], ref["g_" + k]
        res["grad_" + k] = 0.0 if gr_.norm() == 0 and gx.norm() == 0 else ((gx - gr_).norm() / gr_.norm().clamp(min=1e-30)).item()
    return res


TOL = dict(nonfinite=0, rgb_maxabs=2e-3, depth_maxabs_rel=2e-3, alpha_maxabs=2e-3, radii_mismatch=2,
           grad_means=1e-2, grad_quats=1e-2, grad_scales=1e-2, grad_opacities=1e-2, grad_colors=1e-2, grad_viewmat=1e-2)

cases = [  # (seed, N, W, H, sh_degree, mode, background)
    (0, 300, 96, 72, 3, "RGB+D", None),
    (1, 600, 130, 97, 3, "RGB+D", None),
    (2, 400, 64, 64, 0, "RGB", None),
    (3, 400, 80, 50, None, "RGB", torch.tensor([0.2, 0.5, 0.7], dtype=torch.float64)),
    (4, 400, 80, 61, 2, "D", None),
    (5, 500, 100, 70, 3, "RGB+ED", None),
    (6, 2000, 160, 120, 3, "RGB+D", None),
    (7, 1500, 120, 90, 3, "RGB+D", "behind"),       # Gaussians behind the camera (stock mpsplat: NaN gradients)
]
mps_stock = None
if compat.is_mps():
    import gsmini_mps
    mps_stock = gsmini_mps.ORIGINAL

ok, saved = True, []
print(f"backend: {compat.describe()}")
for seed, n, w, h, shd, mode, bg in cases:
    c = make_case(seed, n, w, h, shd, behind=isinstance(bg, str))
    bg = None if isinstance(bg, str) else bg
    D = {"RGB": 3, "D": 1, "ED": 1, "RGB+D": 4, "RGB+ED": 4}[mode]
    g = torch.Generator().manual_seed(100 + seed)
    c["wc"] = torch.randn(h, w, D, generator=g, dtype=torch.float64)
    c["wa"] = torch.randn(h, w, 1, generator=g, dtype=torch.float64)
    ref = run_ref(c, mode, bg)
    got = run_backend(c, mode, bg)
    r = compare(got, ref)
    bad = [k for k, v in r.items() if not v <= TOL[k]]   # (NaN fails too)
    ok &= not bad
    line = "  ".join(f"{k}={v:.1e}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items())
    print(f"[{'PASS' if not bad else 'FAIL'}] case {seed} N={n} {w}x{h} sh={shd} {mode}{' +bg' if bg is not None else ''}: {line}"
          + (f"   <- over tolerance: {bad}" if bad else ""))
    if mps_stock is not None and not a.quiet:
        try:
            st = compare(run_backend(c, mode, bg, stock=mps_stock), ref)
            print("        stock mpsplat (no gsmini_mps):  " + "  ".join(f"{k}={v:.1e}" if isinstance(v, float) else f"{k}={v}"
                                                                    for k, v in st.items()))
        except Exception as e:
            print(f"        stock mpsplat (no gsmini_mps): {type(e).__name__}: {e}")
    saved.append(dict(case=(seed, n, w, h, shd, mode, bg), inputs=c, got=got, ref=ref, cmp=r))

if a.save:
    torch.save(dict(backend=compat.describe(), cases=saved), a.save)
    print("saved", a.save)
print("\nALL RASTERIZER CHECKS PASSED" if ok else "\nSOME RASTERIZER CHECKS FAILED")
sys.exit(0 if ok else 1)
