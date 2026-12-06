"""gsplat 1.5.3's DefaultStrategy.step_post_backward and ._update_state, for mpsplat (which changed both).

The two method bodies below are copied verbatim from gsplat 1.5.3 (gsplat/strategy/default.py, lines 152-261; Apache-2.0,
Copyright the Regents of the University of California, Nerfstudio Team and contributors), dedented to module level.
The only edit: `torch.cuda.empty_cache()` -> `torch.mps.empty_cache()` (frees cached memory; no effect on any number).

Why it matters: in gsplat 1.5.3 the opacity-reset test reads

    if step % self.reset_every == 0 & step > 0:

which Python parses as  (step % reset_every == (0 & step)) and ((0 & step) > 0)  ->  always False.  So with gsplat 1.5.3 on CUDA
the periodic opacity reset NEVER runs (reset_every still controls when large Gaussians start to be pruned, step > reset_every).
mpsplat "fixed" it to `and`, which would reset opacities on MPS only.  To keep MPS runs equivalent to the CUDA runs the course
grades, the 1.5.3 behaviour is reproduced exactly.  mpsplat also returns silently when means2d has no gradient; 1.5.3 raises.
"""
from typing import Any, Dict, Union

import torch
from gsplat.strategy.ops import reset_opa


def step_post_backward(
    self,
    params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
    optimizers: Dict[str, torch.optim.Optimizer],
    state: Dict[str, Any],
    step: int,
    info: Dict[str, Any],
    packed: bool = False,
):
    """Callback function to be executed after the `loss.backward()` call."""
    if step >= self.refine_stop_iter:
        return

    self._update_state(params, state, info, packed=packed)

    if (
        step > self.refine_start_iter
        and step % self.refine_every == 0
        and step % self.reset_every >= self.pause_refine_after_reset
    ):
        # grow GSs
        n_dupli, n_split = self._grow_gs(params, optimizers, state, step)
        if self.verbose:
            print(
                f"Step {step}: {n_dupli} GSs duplicated, {n_split} GSs split. "
                f"Now having {len(params['means'])} GSs."
            )

        # prune GSs
        n_prune = self._prune_gs(params, optimizers, state, step)
        if self.verbose:
            print(
                f"Step {step}: {n_prune} GSs pruned. "
                f"Now having {len(params['means'])} GSs."
            )

        # reset running stats
        state["grad2d"].zero_()
        state["count"].zero_()
        if self.refine_scale2d_stop_iter > 0:
            state["radii"].zero_()
        torch.mps.empty_cache()  # gsplat 1.5.3: torch.cuda.empty_cache()

    if step % self.reset_every == 0 & step > 0:
        reset_opa(
            params=params,
            optimizers=optimizers,
            state=state,
            value=self.prune_opa * 2.0,
        )

def _update_state(
    self,
    params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
    state: Dict[str, Any],
    info: Dict[str, Any],
    packed: bool = False,
):
    for key in [
        "width",
        "height",
        "n_cameras",
        "radii",
        "gaussian_ids",
        self.key_for_gradient,
    ]:
        assert key in info, f"{key} is required but missing."

    # normalize grads to [-1, 1] screen space
    if self.absgrad:
        grads = info[self.key_for_gradient].absgrad.clone()
    else:
        grads = info[self.key_for_gradient].grad.clone()
    grads[..., 0] *= info["width"] / 2.0 * info["n_cameras"]
    grads[..., 1] *= info["height"] / 2.0 * info["n_cameras"]

    # initialize state on the first run
    n_gaussian = len(list(params.values())[0])

    if state["grad2d"] is None:
        state["grad2d"] = torch.zeros(n_gaussian, device=grads.device)
    if state["count"] is None:
        state["count"] = torch.zeros(n_gaussian, device=grads.device)
    if self.refine_scale2d_stop_iter > 0 and state["radii"] is None:
        assert "radii" in info, "radii is required but missing."
        state["radii"] = torch.zeros(n_gaussian, device=grads.device)

    # update the running state
    if packed:
        # grads is [nnz, 2]
        gs_ids = info["gaussian_ids"]  # [nnz]
        radii = info["radii"].max(dim=-1).values  # [nnz]
    else:
        # grads is [C, N, 2]
        sel = (info["radii"] > 0.0).all(dim=-1)  # [C, N]
        gs_ids = torch.where(sel)[1]  # [nnz]
        grads = grads[sel]  # [nnz, 2]
        radii = info["radii"][sel].max(dim=-1).values  # [nnz]
    state["grad2d"].index_add_(0, gs_ids, grads.norm(dim=-1))
    state["count"].index_add_(
        0, gs_ids, torch.ones_like(gs_ids, dtype=torch.float32)
    )
    if self.refine_scale2d_stop_iter > 0:
        # Should be ideally using scatter max
        state["radii"][gs_ids] = torch.maximum(
            state["radii"][gs_ids],
            # normalize radii to [0, 1] screen space
            radii / float(max(info["width"], info["height"])),
        )
