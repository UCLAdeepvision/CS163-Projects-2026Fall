// 3DGS tile rasterizer (forward + backward) for Apple Silicon, with the semantics of gsplat 1.5.3's CUDA kernels
// (gsplat/cuda/csrc/RasterizeToPixels3DGSFwd.cu and RasterizeToPixels3DGSBwd.cu, Apache-2.0, Nerfstudio team).
// Derived from mpsplat's rasterize_to_pixels_3dgs_{fwd,bwd}.metal (Apache-2.0), changed so that the numbers match CUDA:
//   * alpha = min(0.999, opacity * exp(-sigma))        (mpsplat: 0.99)
//   * a Gaussian with sigma < 0 or alpha < 1/255 is skipped (contributes nothing and gets no gradient)   (mpsplat: not skipped)
//   * a pixel stops before the Gaussian that would bring its transmittance to <= 1e-4                    (mpsplat: never stops)
//   * any number of channels CDIM (set with #define by the loader; mpsplat: 3 only, RGB+D fell back to a slow torch loop)
//   * an optional background colour (as CUDA), and the backward never reads outside its tile's range of intersections.
// One thread per pixel, one 16x16 threadgroup per tile; Gaussians are read from device memory (no shared-memory batching) and the
// backward accumulates with atomics instead of warp reductions: only the order of floating-point additions differs from CUDA.

#include <metal_stdlib>
using namespace metal;

#ifndef CDIM
#define CDIM 3
#endif

constant constexpr float ALPHA_THRESHOLD = 1.0f / 255.0f;
constant constexpr float MAX_ALPHA = 0.999f;
constant constexpr float T_THRESHOLD = 1e-4f;

kernel void gsmini_rasterize_fwd(
    device float*        render_colors [[buffer(0)]],   // [I, H, W, CDIM]
    device float*        render_alphas [[buffer(1)]],   // [I, H, W]
    device int*          last_ids      [[buffer(2)]],   // [I, H, W]
    device const float*  means2d       [[buffer(3)]],   // [I*N, 2]
    device const float*  conics        [[buffer(4)]],   // [I*N, 3]
    device const float*  colors        [[buffer(5)]],   // [I*N, CDIM]
    device const float*  opacities     [[buffer(6)]],   // [I*N]
    device const float*  backgrounds   [[buffer(7)]],   // [I, CDIM] (read only if has_bg)
    device const int*    tile_offsets  [[buffer(8)]],   // [I, tile_h, tile_w]
    device const int*    flatten_ids   [[buffer(9)]],   // [n_isects]
    constant uint&       image_width   [[buffer(10)]],
    constant uint&       image_height  [[buffer(11)]],
    constant uint&       tile_width    [[buffer(12)]],
    constant uint&       tile_height   [[buffer(13)]],
    constant uint&       n_isects      [[buffer(14)]],
    constant uint&       num_images    [[buffer(15)]],
    constant uint&       has_bg        [[buffer(16)]],
    uint3 gid   [[thread_position_in_grid]],
    uint3 tg_id [[threadgroup_position_in_grid]])
{
    const uint image_id = gid.z;
    const uint px_i = gid.x, py_i = gid.y;
    if (px_i >= image_width || py_i >= image_height) return;
    const uint tile_id = tg_id.y * tile_width + tg_id.x;
    const uint toff = image_id * tile_height * tile_width + tile_id;
    const int range_start = tile_offsets[toff];
    const int range_end = (image_id == num_images - 1 && tile_id == tile_width * tile_height - 1)
                              ? (int)n_isects : tile_offsets[toff + 1];
    const float px = (float)px_i + 0.5f, py = (float)py_i + 0.5f;

    float T = 1.0f;
    int cur_idx = 0;
    float pix_out[CDIM];
    for (uint k = 0; k < CDIM; ++k) pix_out[k] = 0.0f;

    for (int idx = range_start; idx < range_end; ++idx) {
        const int g = flatten_ids[idx];
        const float cx = conics[3 * g], cy = conics[3 * g + 1], cz = conics[3 * g + 2];
        const float dx = means2d[2 * g] - px, dy = means2d[2 * g + 1] - py;
        const float sigma = 0.5f * (cx * dx * dx + cz * dy * dy) + cy * dx * dy;
        const float alpha = min(MAX_ALPHA, opacities[g] * exp(-sigma));
        if (sigma < 0.0f || alpha < ALPHA_THRESHOLD) continue;
        const float next_T = T * (1.0f - alpha);
        if (next_T <= T_THRESHOLD) break;               // this pixel is done (exclusive), as in CUDA
        const float vis = alpha * T;
        for (uint k = 0; k < CDIM; ++k) pix_out[k] += colors[(uint)g * CDIM + k] * vis;
        cur_idx = idx;
        T = next_T;
    }

    const uint pix = (image_id * image_height + py_i) * image_width + px_i;
    render_alphas[pix] = 1.0f - T;
    for (uint k = 0; k < CDIM; ++k)
        render_colors[pix * CDIM + k] = pix_out[k] + (has_bg != 0u ? T * backgrounds[image_id * CDIM + k] : 0.0f);
    last_ids[pix] = cur_idx;
}

kernel void gsmini_rasterize_bwd(
    device atomic_float* v_means2d       [[buffer(0)]],   // [I*N, 2]
    device atomic_float* v_conics        [[buffer(1)]],   // [I*N, 3]
    device atomic_float* v_colors        [[buffer(2)]],   // [I*N, CDIM]
    device atomic_float* v_opacities     [[buffer(3)]],   // [I*N]
    device const float*  means2d         [[buffer(4)]],
    device const float*  conics          [[buffer(5)]],
    device const float*  colors          [[buffer(6)]],
    device const float*  opacities       [[buffer(7)]],
    device const float*  backgrounds     [[buffer(8)]],   // [I, CDIM] (read only if has_bg)
    device const float*  render_alphas   [[buffer(9)]],   // [I, H, W]
    device const int*    last_ids        [[buffer(10)]],  // [I, H, W]
    device const float*  v_render_colors [[buffer(11)]],  // [I, H, W, CDIM]
    device const float*  v_render_alphas [[buffer(12)]],  // [I, H, W]
    device const int*    tile_offsets    [[buffer(13)]],
    device const int*    flatten_ids     [[buffer(14)]],
    constant uint&       image_width     [[buffer(15)]],
    constant uint&       image_height    [[buffer(16)]],
    constant uint&       tile_width      [[buffer(17)]],
    constant uint&       tile_height     [[buffer(18)]],
    constant uint&       n_isects        [[buffer(19)]],
    constant uint&       num_images      [[buffer(20)]],
    constant uint&       has_bg          [[buffer(21)]],
    uint3 gid   [[thread_position_in_grid]],
    uint3 tg_id [[threadgroup_position_in_grid]])
{
    const uint image_id = gid.z;
    const uint px_i = gid.x, py_i = gid.y;
    if (px_i >= image_width || py_i >= image_height) return;
    const uint tile_id = tg_id.y * tile_width + tg_id.x;
    const uint toff = image_id * tile_height * tile_width + tile_id;
    const int range_start = tile_offsets[toff];
    const int range_end = (image_id == num_images - 1 && tile_id == tile_width * tile_height - 1)
                              ? (int)n_isects : tile_offsets[toff + 1];
    const float px = (float)px_i + 0.5f, py = (float)py_i + 0.5f;
    const uint pix = (image_id * image_height + py_i) * image_width + px_i;

    const float T_final = 1.0f - render_alphas[pix];
    float T = T_final;
    float buffer[CDIM];
    float v_render_c[CDIM];
    for (uint k = 0; k < CDIM; ++k) { buffer[k] = 0.0f; v_render_c[k] = v_render_colors[pix * CDIM + k]; }
    const float v_render_a = v_render_alphas[pix];
    float bg_dot = 0.0f;                               // sum_k background_k * dL/dC_k
    if (has_bg != 0u)
        for (uint k = 0; k < CDIM; ++k) bg_dot += backgrounds[image_id * CDIM + k] * v_render_c[k];

    // back to front over the Gaussians this pixel composited (index <= last_ids), inside this tile's range only
    const int bin_final = min(last_ids[pix], range_end - 1);
    for (int idx = bin_final; idx >= range_start; --idx) {
        const int g = flatten_ids[idx];
        const float cx = conics[3 * g], cy = conics[3 * g + 1], cz = conics[3 * g + 2];
        const float dx = means2d[2 * g] - px, dy = means2d[2 * g + 1] - py;
        const float sigma = 0.5f * (cx * dx * dx + cz * dy * dy) + cy * dx * dy;
        const float opac = opacities[g];
        const float vis = exp(-sigma);
        const float alpha = min(MAX_ALPHA, opac * vis);
        if (sigma < 0.0f || alpha < ALPHA_THRESHOLD) continue;   // skipped in the forward too

        const float ra = 1.0f / (1.0f - alpha);
        T *= ra;                                      // transmittance in front of this Gaussian
        const float fac = alpha * T;
        float v_alpha = 0.0f;
        for (uint k = 0; k < CDIM; ++k) {
            const float c = colors[(uint)g * CDIM + k];
            atomic_fetch_add_explicit(v_colors + (uint)g * CDIM + k, fac * v_render_c[k], memory_order_relaxed);
            v_alpha += (c * T - buffer[k] * ra) * v_render_c[k];
            buffer[k] += c * fac;
        }
        v_alpha += T_final * ra * v_render_a;
        if (has_bg != 0u) v_alpha += -T_final * ra * bg_dot;

        if (opac * vis <= MAX_ALPHA) {
            const float v_sigma = -opac * vis * v_alpha;
            atomic_fetch_add_explicit(v_conics + (uint)g * 3 + 0, 0.5f * v_sigma * dx * dx, memory_order_relaxed);
            atomic_fetch_add_explicit(v_conics + (uint)g * 3 + 1, v_sigma * dx * dy, memory_order_relaxed);
            atomic_fetch_add_explicit(v_conics + (uint)g * 3 + 2, 0.5f * v_sigma * dy * dy, memory_order_relaxed);
            atomic_fetch_add_explicit(v_means2d + (uint)g * 2 + 0, v_sigma * (cx * dx + cy * dy), memory_order_relaxed);
            atomic_fetch_add_explicit(v_means2d + (uint)g * 2 + 1, v_sigma * (cy * dx + cz * dy), memory_order_relaxed);
            atomic_fetch_add_explicit(v_opacities + (uint)g, vis * v_alpha, memory_order_relaxed);
        }
    }
}
