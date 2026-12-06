# Running the project on an Apple Silicon Mac (MPS)

Optional and unofficial. Colab and CUDA machines are not affected: nothing in the course code imports these files, and no course
file is changed. On a Mac, the course scripts run unchanged on the Apple GPU through a launcher.

| file | what it is |
|---|---|
| `code/mps_run.py` | launcher: `python mps_run.py <course script> <its usual arguments>` |
| `code/gsmini_mps/` | in-memory corrections so that [mpsplat](https://github.com/zacsmms/mpsplat) (the Apple Silicon port of gsplat) computes what gsplat 1.5.3 computes on CUDA |
| `code/check_setup_mps.py` | Mac counterpart of `check_setup.py` |
| `code/requirements-mps.txt` | pinned Mac environment (mpsplat instead of gsplat; torch 2.15) |
| `code/gsmini_mps/tests/test_rasterizer.py` | checks the renderer and its gradients against an independent float64 gsplat-1.5.3 reference |

## Install

```bash
cd code
mkdir -p data && for p in 1 2 3 4; do tar xzf ../part$p.tar.gz -C data; done
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-mps.txt
python check_setup_mps.py                          # -> "Everything is set up!"
python gsmini_mps/tests/test_rasterizer.py         # optional: -> "ALL RASTERIZER CHECKS PASSED"
```

- Use **torch ≥ 2.15** (pinned). On MPS, torch ≤ 2.13 leaks memory for every new tensor length (3DGS hits this at every step;
  Part 1 runs out of memory after ~1400 steps) and lacks `matrix_exp` (needed by `--pose-opt`).
- Do not install the original `gsplat` in this environment: mpsplat installs itself as the `gsplat` package.
- Leave `PYTORCH_ENABLE_MPS_FALLBACK` unset, so that unsupported ops raise instead of silently running on the CPU.

## Commands

Prefix every course command with `mps_run.py`:

```bash
python mps_run.py part1/train.py --out runs/p1_base
python mps_run.py part1/render_video.py --run runs/p1_base --frames 120
python export_ply.py --run runs/p1_base            # CPU only: no launcher needed
python mps_run.py part2/check_losses.py
python mps_run.py part2/train.py --loss l1 --out runs/p2_l1
python mps_run.py part3/check_goal.py --baseline runs/p3_base --mine runs/p3_mine
```

`--device {auto,mps,cuda}` (before the script name) chooses the backend. `auto` (the default) uses CUDA if available, else MPS.
With CUDA, the script runs unpatched. Checkpoints (`gaussians.pt`) hold CPU tensors and work on both platforms.

Write your own code device-agnostic so that it also runs on Colab: take the device from tensors (`x.device`), never the strings
`"cuda"` or `"mps"`, and avoid float64 on GPU tensors (MPS has none).

## What the MPS layer corrects

mpsplat (pinned at `5a6bf1b`) offers the gsplat 1.5.3 API, but differs from it in ways that matter for this project.
`gsmini_mps.activate()` corrects them in memory:

| # | stock mpsplat | effect | correction |
|---|---|---|---|
| 1 | Metal rasterizer clamps α at 0.99 (CUDA: 0.999), has no α ≥ 1/255 cut and no T ≤ 1e-4 early stop | images differ by up to ~2e-2; opacity gradients off by 20–36 % | `rasterize_3dgs.metal`: forward and backward with the CUDA rules |
| 2 | Metal rasterizer handles 3 channels only; RGB+D (every gsmini step) falls back to a torch loop | ~40× slower, numerically different | the same kernel, any channel count |
| 3 | projection backward does not skip culled Gaussians | NaN gradients for Gaussians behind the camera, which poison them through Adam (Part 1 stalls at ~18 dB) | `projection.py`: culled Gaussians get zero gradient, as on CUDA |
| 4 | projection backward returns no camera-pose (`viewmats`) gradient | `--pose-opt` and test-time pose refinement silently do nothing | `projection.py` adds it |
| 5 | `DefaultStrategy` changes gsplat 1.5.3's opacity-reset test | MPS would reset opacities; CUDA 1.5.3 never does (see below) | `strategy153.py`: the 1.5.3 code, verbatim |
| 6 | gsmini defaults to `device="cuda"`; `render_video.py` calls `.cuda()`; MPS has no float64 (used by the provided `fit_scale_shift`) | scripts fail on a Mac | defaults become `"mps"`, `.cuda()` moves to MPS, `fit_scale_shift`'s inputs go to the CPU (the function is unchanged) |

Unsupported options (packed mode, tile masks, absgrad, tile size ≠ 16, several cameras per call with `--pose-opt`) raise errors
instead of falling back.

**Note, also for CUDA:** gsplat 1.5.3's opacity-reset test reads `if step % self.reset_every == 0 & step > 0:`. Python parses it
as `(step % self.reset_every == 0) and (0 > 0)`, which is always False, so the periodic opacity reset never happens with gsplat
1.5.3, on Colab too (verified on a T4: 0 resets). `--reset-every` still matters: large Gaussians are only pruned once
`step > reset_every`. The MPS layer reproduces this exactly.

## Validation

Baselines with the default commands, Mac (M4 Pro, torch 2.15) vs Colab (T4, torch 2.11 + the course's gsplat 1.5.3 wheel):

| run | Mac (MPS) | Colab T4 (CUDA) |
|---|---|---|
| Part 1 baseline (`val`) | PSNR 25.99, 2.06 M Gaussians | PSNR 26.02, 2.06 M Gaussians |
| Part 2 `--loss none` (`val`) | PSNR 16.92 | PSNR 16.88 |
| Part 3 baseline (`val_offtraj`) | PSNR 17.12 | PSNR 17.37 |
| Part 4 baseline (`val_pass2`) | LPIPS 0.622 | LPIPS 0.622 |

The training differences (0.03–0.25 dB) are the normal run-to-run spread of float32 training with atomic adds; a checkpoint trained
on CUDA evaluates on MPS to the same metrics within 1e-5. Speed on an M4 Pro is roughly 1.3–2.5× the T4's training time (Part 1
baseline: 17 min).
