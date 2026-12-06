"""Run any course script unchanged on an Apple Silicon Mac (MPS), or on CUDA when it is available.

    python mps_run.py part1/train.py --out runs/p1_base                 # = python part1/train.py --out runs/p1_base, on the Mac
    python mps_run.py part1/render_video.py --run runs/p1_base --frames 120
    python mps_run.py --device mps part3/train.py --pose-opt --out runs/p3_try1

--device {auto,mps,cuda} (before the script name; default auto): auto uses CUDA if torch.cuda.is_available(), else MPS.
With CUDA nothing is patched: the script runs exactly as `python <script> ...`.  With MPS, gsmini_mps.activate() first adapts gsplat
(mpsplat) and gsmini in memory (see gsmini_mps/__init__.py and MPS_COMPAT.md); no file is modified.  On Colab / a CUDA machine you
do not need this launcher at all: run the course commands as written.
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
USAGE = "usage: python mps_run.py [--device auto|mps|cuda] SCRIPT.py [script arguments ...]"


def main():
    args = sys.argv[1:]
    dev = "auto"
    if args and args[0].startswith("--device"):
        if "=" in args[0]:
            dev, args = args[0].split("=", 1)[1], args[1:]
        elif len(args) >= 2:
            dev, args = args[1], args[2:]
        else:
            sys.exit(USAGE)
    if not args or not args[0].endswith(".py"):
        sys.exit(USAGE)
    script = os.path.abspath(args[0])
    if not os.path.exists(script):
        sys.exit(f"{args[0]}: no such script")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") not in ("0", ""):
        print("[gsmini_mps] warning: PYTORCH_ENABLE_MPS_FALLBACK is set, so ops MPS lacks would silently run on the CPU", file=sys.stderr)
    sys.path.insert(0, HERE)
    import gsmini_mps
    gsmini_mps.activate(dev, script_dir=os.path.dirname(script))
    sys.argv = [script] + args[1:]                 # exactly what `python SCRIPT args` would see
    sys.path[0] = os.path.dirname(script)          # (and the script's folder first on the path)
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
