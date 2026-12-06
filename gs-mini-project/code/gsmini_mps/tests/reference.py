"""An independent, dense float64 reference of what gsplat 1.5.3 `rasterization(..., packed=False)` computes on CUDA, for the options
gsmini uses (pinhole, classic, SH colours or plain colours, render modes RGB / D / ED / RGB+D / RGB+ED, optional backgrounds).

It follows the CUDA kernels of gsplat 1.5.3 rule by rule and lets autograd produce the gradients:
  projection (ProjectionEWA3DGSFused.cu): near/far cull, EWA with the clamped Jacobian (_persp_proj), +eps2d blur, det <= 0 cull,
      opacity < 1/255 cull, opacity-aware extent min(3.33, sqrt(2 ln(o / (1/255)))), radius = ceil(extent * sqrt(diag)),
      radius_clip and off-image cull;
  colours: SH of the view direction (means - camera centre), + 0.5, clamped at 0 (rendering.py);
  tiles (IntersectTile.cu): a Gaussian is in tile (tx, ty) iff floor((m - r) / 16) <= t < ceil((m + r) / 16), ordered by depth;
  compositing (RasterizeToPixels3DGSFwd.cu): alpha = min(0.999, o exp(-sigma)); skip if sigma < 0 or alpha < 1/255; stop before the
      Gaussian whose next_T = T (1 - alpha) <= 1e-4; C = sum alpha T c (+ T_final * background).
Only for small images (it materialises a [pixels, Gaussians] matrix).  Uses the 1.5.3 projection / SH functions verbatim.
"""
import math

import torch

import _gsplat153_ref as R

ALPHA_T, MAX_ALPHA, T_T = 1.0 / 255.0, 0.999, 1e-4


def rasterization_ref(means, quats, scales, opacities, colors, viewmat, K, width, height, sh_degree=None, render_mode="RGB",
                      backgrounds=None, eps2d=0.3, near_plane=0.01, far_plane=1e10, radius_clip=0.0, tile_size=16):
    """One camera. means [N,3], quats [N,4] (normalised inside like gsplat), scales [N,3], opacities [N], colors [N,K,3] (SH) or
    [N,D]; viewmat [4,4], K [3,3]. Returns (render [H,W,D'], alpha [H,W,1], radii [N,2], means2d [N,2])."""
    dt = means.dtype
    N = means.shape[0]
    covars, _ = R._quat_scale_to_covar_preci(quats, scales, compute_preci=False)
    means_c, covars_c = R._world_to_cam(means, covars, viewmat[None])          # [1, N, ...]
    means2d, covars2d = R._persp_proj(means_c, covars_c, K[None], width, height)
    means_c, means2d, covars2d = means_c[0], means2d[0], covars2d[0]
    depths = means_c[:, 2]
    covars2d = covars2d + torch.eye(2, dtype=dt) * eps2d
    det = covars2d[:, 0, 0] * covars2d[:, 1, 1] - covars2d[:, 0, 1] * covars2d[:, 1, 0]
    conics = torch.stack([covars2d[:, 1, 1], -covars2d[:, 0, 1], covars2d[:, 0, 0]], -1) / det.clamp(min=1e-30)[:, None]

    # radii (non-differentiable, as in CUDA)
    with torch.no_grad():
        op = opacities.detach()
        valid = (depths >= near_plane) & (depths <= far_plane) & (det > 0) & (op >= ALPHA_T)
        extend = torch.clamp(torch.sqrt(2.0 * torch.log((op / ALPHA_T).clamp(min=1.0))), max=3.33)
        rx = torch.ceil(extend * torch.sqrt(covars2d[:, 0, 0].clamp(min=0)))
        ry = torch.ceil(extend * torch.sqrt(covars2d[:, 1, 1].clamp(min=0)))
        valid &= ~((rx <= radius_clip) & (ry <= radius_clip))
        m2 = means2d.detach()
        valid &= ~((m2[:, 0] + rx <= 0) | (m2[:, 0] - rx >= width) | (m2[:, 1] + ry <= 0) | (m2[:, 1] - ry >= height))
        radii = torch.stack([rx, ry], -1) * valid[:, None]

    # colours
    if sh_degree is not None:
        campos = torch.inverse(viewmat)[:3, 3]
        col = R._spherical_harmonics(sh_degree, means - campos, colors)
        col = torch.clamp_min(col + 0.5, 0.0)
    else:
        col = colors
    if render_mode in ("RGB+D", "RGB+ED"):
        col = torch.cat([col, depths[:, None]], -1)
        if backgrounds is not None:
            backgrounds = torch.cat([backgrounds, torch.zeros(1, dtype=dt)])
    elif render_mode in ("D", "ED"):
        col = depths[:, None]
        if backgrounds is not None:
            backgrounds = torch.zeros(1, dtype=dt)

    # tiles a Gaussian touches, and depth order
    with torch.no_grad():
        tw, th = math.ceil(width / tile_size), math.ceil(height / tile_size)
        tmin_x = torch.floor((m2[:, 0] - radii[:, 0]) / tile_size).clamp(0, tw)
        tmax_x = torch.ceil((m2[:, 0] + radii[:, 0]) / tile_size).clamp(0, tw)
        tmin_y = torch.floor((m2[:, 1] - radii[:, 1]) / tile_size).clamp(0, th)
        tmax_y = torch.ceil((m2[:, 1] + radii[:, 1]) / tile_size).clamp(0, th)
        ys, xs = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
        ptx, pty = (xs // tile_size).reshape(-1), (ys // tile_size).reshape(-1)          # [P]
        in_tile = (valid[None] & (ptx[:, None] >= tmin_x[None]) & (ptx[:, None] < tmax_x[None])
                   & (pty[:, None] >= tmin_y[None]) & (pty[:, None] < tmax_y[None]))   # [P, N]
        order = torch.sort(depths.detach().float(), stable=True).indices                  # CUDA sorts the float32 depth bits

    px = (xs.reshape(-1).to(dt) + 0.5)[:, None]
    py = (ys.reshape(-1).to(dt) + 0.5)[:, None]
    mu, cn, o, c = means2d[order], conics[order], opacities[order], col[order]
    inside = in_tile[:, order]
    dx, dy = mu[None, :, 0] - px, mu[None, :, 1] - py
    sigma = 0.5 * (cn[None, :, 0] * dx * dx + cn[None, :, 2] * dy * dy) + cn[None, :, 1] * dx * dy
    alpha = torch.clamp(o[None] * torch.exp(-sigma), max=MAX_ALPHA)
    with torch.no_grad():
        take = inside & (sigma >= 0) & (alpha >= ALPHA_T)
        t_after = torch.cumprod(torch.where(take, 1.0 - alpha, torch.ones_like(alpha)), dim=1)
        take &= t_after > T_T                       # the Gaussian that would end the pixel, and all behind it, are dropped
    a = torch.where(take, alpha, torch.zeros_like(alpha))
    T = torch.cumprod(torch.cat([torch.ones_like(a[:, :1]), 1.0 - a[:, :-1]], 1), dim=1)
    w = a * T                                       # [P, N]
    img = w @ c                                     # [P, D]
    acc = w.sum(1, keepdim=True)
    if backgrounds is not None:
        img = img + (1.0 - acc) * backgrounds[None]
    if render_mode in ("ED", "RGB+ED"):
        img = torch.cat([img[:, :-1], img[:, -1:] / acc.clamp(min=1e-10)], -1)
    return img.reshape(height, width, -1), acc.reshape(height, width, 1), radii, means2d
