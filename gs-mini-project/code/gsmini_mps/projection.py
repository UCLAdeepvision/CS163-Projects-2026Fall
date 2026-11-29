"""`fully_fused_projection` for MPS that also gives the gradient w.r.t. the camera pose (viewmats), as gsplat 1.5.3 does on CUDA.

mpsplat's Metal projection returns no gradient for `viewmats` (its backward returns None), so on stock mpsplat the camera-pose
corrections of gsmini (camopt.py: --pose-opt, and the test-time pose refinement of Trainer._refine_pose) silently never move.

Here the forward values (radii, means2d, depths, conics) and the gradients w.r.t. the Gaussians stay exactly mpsplat's Metal ones.
Only when `viewmats` requires a gradient, a pure-PyTorch evaluation of the same EWA projection (gsplat's reference
`_fully_fused_projection`, identical to gsplat 1.5.3's for these outputs) with the Gaussians detached is added as
`x + (x_torch - x_torch.detach())`: zero in value, and autograd then gives d/d(viewmats) of the same formula the CUDA kernel
differentiates analytically.  Gaussians that are culled (radii == 0) contribute nothing, as in CUDA.

Second correction: mpsplat's Metal projection BACKWARD does not skip culled Gaussians (gsplat 1.5.3's CUDA backward returns early
when radii <= 0, leaving their gradient 0).  For Gaussians behind the camera it produces NaN (0 * inf), and a single NaN gradient
poisons that Gaussian through Adam for the rest of training (on the Part 1 scene: ~12k of 127k Gaussians in every view).
`_masked_backward` zeroes the gradients of culled Gaussians, exactly CUDA's result; the other rows are untouched.
"""
import inspect

import torch

_ORIG = None
_SIG = None


def _bind(args, kwargs):
    b = _SIG.bind(*args, **kwargs)
    b.apply_defaults()
    return b.arguments


def fully_fused_projection(*args, **kwargs):
    out = _ORIG(*args, **kwargs)
    p = _bind(args, kwargs)
    vm = p["viewmats"]
    if not (torch.is_grad_enabled() and vm.requires_grad):
        return out
    if p["packed"] or p["covars"] is not None or p["camera_model"] != "pinhole" or p["calc_compensations"]:
        raise NotImplementedError("gsmini's MPS pose gradient supports only what gsmini uses: pinhole, quats/scales, packed=False, "
                                  "classic (no compensations)")
    if p["Ks"].requires_grad:
        raise NotImplementedError("gradients w.r.t. the intrinsics Ks are not computed (neither by gsplat 1.5.3)")
    from gsplat.cuda._math import _quat_scale_to_covar_preci
    from gsplat.cuda._torch_impl import _fully_fused_projection

    radii, means2d, depths, conics, comp = out
    if vm.dim() != 3 or vm.shape[0] != 1:
        raise NotImplementedError("gsmini's MPS pose gradient supports one camera per call without batch dims (what gsmini does)")
    valid = (radii > 0).all(dim=-1)                                   # [1, N]
    # Culled Gaussians are moved (detached) to a harmless point 1 unit in front of the camera before differentiating: their
    # contribution is masked out below anyway, but a Gaussian at camera depth ~0 would give an infinite local derivative and
    # 0 * inf = NaN in the pose gradient (torch.where does not stop that in backward).
    with torch.no_grad():
        c2w = torch.linalg.inv(vm[0])
        safe = c2w[:3, 3] + c2w[:3, 2]
    means = torch.where(valid[0][:, None], p["means"].detach(), safe)
    covars, _ = _quat_scale_to_covar_preci(p["quats"].detach(), p["scales"].detach(), compute_covar=True,
                                           compute_preci=False, triu=False)
    _, m2_t, d_t, c_t, _ = _fully_fused_projection(means, covars, vm, p["Ks"], p["width"], p["height"],
                                                   eps2d=p["eps2d"], near_plane=p["near_plane"], far_plane=p["far_plane"])
    zero = lambda t: torch.zeros((), device=t.device, dtype=t.dtype)
    means2d = means2d + torch.where(valid[..., None], m2_t - m2_t.detach(), zero(m2_t))
    depths = depths + torch.where(valid, d_t - d_t.detach(), zero(d_t))
    conics = conics + torch.where(valid[..., None], c_t - c_t.detach(), zero(c_t))
    return radii, means2d, depths, conics, comp


_ORIG_BWD = None


def _masked_backward(ctx, *grads):
    out = list(_ORIG_BWD(ctx, *grads))
    radii = ctx.saved_tensors[5]                      # [B, C, N, 2]
    culled = ~(radii > 0).all(dim=-1)                 # [B, C, N]
    if culled.dim() > 2:                              # a Gaussian gets no gradient from the cameras that cull it; with one camera
        culled = culled.all(dim=-2)                   # per call (gsmini) this is exactly the CUDA rule
    culled = culled.reshape(out[0].shape[:-1])
    for k in range(3):                                # v_means, v_quats, v_scales
        if out[k] is not None:
            out[k] = torch.where(culled[..., None], torch.zeros((), device=out[k].device, dtype=out[k].dtype), out[k])
    return tuple(out)


def install(rendering_module):
    global _ORIG, _SIG, _ORIG_BWD
    from gsplat.mps._projection import _FullyFusedProjection3DGSMetal as F
    if _ORIG_BWD is None:
        _ORIG_BWD = F.backward
        F.backward = staticmethod(_masked_backward)
    _ORIG = rendering_module.fully_fused_projection
    _SIG = inspect.signature(_ORIG)
    rendering_module.fully_fused_projection = fully_fused_projection
    return _ORIG
