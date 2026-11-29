"""In-memory adjustments of the unmodified course code for MPS (see gsmini_mps/__init__.py, items 4 and 7)."""
import importlib
import inspect
import os
import sys

GSMINI_MODULES = ("gsmini.gs", "gsmini.data", "gsmini.metrics", "gsmini.camopt", "gsmini.depth")


def _swap(values, dev):
    return tuple(dev if v == "cuda" else v for v in values)


def retarget_gsmini_defaults(dev):
    """Replace every default argument value "cuda" of the functions and methods defined in gsmini by `dev`. Returns how many."""
    n = 0
    for name in GSMINI_MODULES:
        mod = importlib.import_module(name)
        funcs = []
        for obj in vars(mod).values():
            if inspect.isfunction(obj) and obj.__module__ == name:
                funcs.append(obj)
            elif inspect.isclass(obj) and obj.__module__ == name:
                funcs += [inspect.unwrap(f) for f in vars(obj).values() if inspect.isfunction(f)]
        for f in funcs:
            if f.__defaults__ and "cuda" in f.__defaults__:
                f.__defaults__ = _swap(f.__defaults__, dev); n += 1
            if f.__kwdefaults__ and "cuda" in f.__kwdefaults__.values():
                f.__kwdefaults__ = {k: (dev if v == "cuda" else v) for k, v in f.__kwdefaults__.items()}; n += 1
    return n


def patch_depth_losses(script_dir):
    """If the script's folder has depth_losses.py (part2), import it as the script will (module name `depth_losses`) and run its
    PROVIDED float64 fit_scale_shift on CPU copies of MPS inputs (MPS has no float64). The file and the function are unchanged."""
    path = os.path.join(script_dir, "depth_losses.py")
    if not os.path.exists(path):
        return False
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    import depth_losses as DL
    orig = DL.fit_scale_shift
    if getattr(orig, "_gsmini_mps", False):
        return True

    def fit_scale_shift(pred, target, iters=3):
        cpu = lambda x: x.cpu() if hasattr(x, "device") and x.device.type == "mps" else x
        return orig(cpu(pred), cpu(target), iters)

    fit_scale_shift._gsmini_mps = True
    fit_scale_shift.__doc__ = orig.__doc__
    DL.fit_scale_shift = fit_scale_shift
    return True
