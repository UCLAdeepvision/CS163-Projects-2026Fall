"""`rasterize_to_pixels` for MPS with the semantics of gsplat 1.5.3 (same signature and outputs as gsplat.cuda._wrapper's).

Compiles rasterize_3dgs.metal once per channel count with torch.mps.compile_shader and wraps the forward / backward kernels in an
autograd Function, exactly like gsplat's _RasterizeToPixels (gradients flow to means2d, conics, colors, opacities, backgrounds).
"""
import functools
import math
import os
from typing import Optional

import torch
from torch import Tensor

TILE_SIZE = 16   # fixed in the kernels (one 16x16 threadgroup per tile); gsmini always uses gsplat's default tile_size=16
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rasterize_3dgs.metal")


@functools.lru_cache(maxsize=None)
def _lib(cdim: int):
    with open(_SRC) as f:
        src = f.read()
    return torch.mps.compile_shader(f"#define CDIM {cdim}\n" + src)


def _launch_dims(tile_w, tile_h, I):
    return dict(threads=(tile_w * TILE_SIZE, tile_h * TILE_SIZE, I), group_size=(TILE_SIZE, TILE_SIZE, 1))


class _RasterizeToPixels(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means2d, conics, colors, opacities, backgrounds, width, height, isect_offsets, flatten_ids):
        I, N, D = colors.shape
        tile_h, tile_w = isect_offsets.shape[-2:]
        dev = means2d.device
        render_colors = torch.empty(I, height, width, D, device=dev, dtype=torch.float32)
        render_alphas = torch.empty(I, height, width, 1, device=dev, dtype=torch.float32)
        last_ids = torch.empty(I, height, width, device=dev, dtype=torch.int32)
        has_bg = backgrounds is not None
        bg = backgrounds.contiguous() if has_bg else torch.zeros(1, device=dev, dtype=torch.float32)
        _lib(D).gsmini_rasterize_fwd(
            render_colors, render_alphas, last_ids, means2d, conics, colors, opacities, bg, isect_offsets, flatten_ids,
            width, height, tile_w, tile_h, int(flatten_ids.numel()), I, int(has_bg), **_launch_dims(tile_w, tile_h, I))
        ctx.save_for_backward(means2d, conics, colors, opacities, bg, isect_offsets, flatten_ids, render_alphas, last_ids)
        ctx.dims = (width, height, has_bg)
        return render_colors, render_alphas

    @staticmethod
    def backward(ctx, v_render_colors, v_render_alphas):
        means2d, conics, colors, opacities, bg, isect_offsets, flatten_ids, render_alphas, last_ids = ctx.saved_tensors
        width, height, has_bg = ctx.dims
        I, N, D = colors.shape
        tile_h, tile_w = isect_offsets.shape[-2:]
        v_means2d = torch.zeros_like(means2d)
        v_conics = torch.zeros_like(conics)
        v_colors = torch.zeros_like(colors)
        v_opacities = torch.zeros_like(opacities)
        v_render_colors = v_render_colors.contiguous()
        v_render_alphas = v_render_alphas.contiguous()
        _lib(D).gsmini_rasterize_bwd(
            v_means2d, v_conics, v_colors, v_opacities, means2d, conics, colors, opacities, bg, render_alphas, last_ids,
            v_render_colors, v_render_alphas, isect_offsets, flatten_ids,
            width, height, tile_w, tile_h, int(flatten_ids.numel()), I, int(has_bg), **_launch_dims(tile_w, tile_h, I))
        v_backgrounds = None
        if has_bg and ctx.needs_input_grad[4]:   # as gsplat 1.5.3: dL/dbg = sum over pixels of dL/dC * T_final
            v_backgrounds = (v_render_colors * (1.0 - render_alphas)).sum(dim=(-3, -2))
        return v_means2d, v_conics, v_colors, v_opacities, v_backgrounds, None, None, None, None


def rasterize_to_pixels(
    means2d: Tensor,  # [..., N, 2]
    conics: Tensor,  # [..., N, 3]
    colors: Tensor,  # [..., N, channels]
    opacities: Tensor,  # [..., N]
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Tensor,  # [..., tile_height, tile_width]
    flatten_ids: Tensor,  # [n_isects]
    backgrounds: Optional[Tensor] = None,  # [..., channels]
    masks: Optional[Tensor] = None,  # [..., tile_height, tile_width]
    packed: bool = False,
    absgrad: bool = False,
):
    """Drop-in for gsplat.rasterize_to_pixels on MPS tensors (non-packed, tile_size 16, no tile masks, no absgrad)."""
    if means2d.device.type != "mps":
        raise RuntimeError(f"gsmini's MPS rasterizer got tensors on {means2d.device}: use --device mps (or the original gsplat on CUDA)")
    for what, bad in (("packed=True", packed), ("absgrad=True", absgrad), ("tile masks", masks is not None),
                      (f"tile_size={tile_size} (only 16)", tile_size != TILE_SIZE)):
        if bad:
            raise NotImplementedError(f"gsmini's MPS rasterizer does not support {what}; gsmini itself never uses it")
    image_dims = means2d.shape[:-2]
    N, D = means2d.shape[-2], colors.shape[-1]
    I = math.prod(image_dims)
    assert means2d.shape == image_dims + (N, 2), means2d.shape
    assert conics.shape == image_dims + (N, 3), conics.shape
    assert colors.shape == image_dims + (N, D), colors.shape
    assert opacities.shape == image_dims + (N,), opacities.shape
    tile_h, tile_w = isect_offsets.shape[-2:]
    assert isect_offsets.shape == image_dims + (tile_h, tile_w), isect_offsets.shape
    assert tile_h * TILE_SIZE >= image_height and tile_w * TILE_SIZE >= image_width
    if backgrounds is not None:
        assert backgrounds.shape == image_dims + (D,), backgrounds.shape
        backgrounds = backgrounds.reshape(I, D).float()
    f32 = lambda t, *s: t.reshape(*s).float().contiguous()
    rc, ra = _RasterizeToPixels.apply(
        f32(means2d, I, N, 2), f32(conics, I, N, 3), f32(colors, I, N, D), f32(opacities, I, N), backgrounds,
        int(image_width), int(image_height),
        isect_offsets.reshape(I, tile_h, tile_w).to(torch.int32).contiguous(), flatten_ids.to(torch.int32).contiguous())
    return rc.reshape(image_dims + (image_height, image_width, D)), ra.reshape(image_dims + (image_height, image_width, 1))
