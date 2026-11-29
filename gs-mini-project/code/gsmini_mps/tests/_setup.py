"""Shared set-up of the gsmini_mps tests: reads --device {auto,mps,cuda} from sys.argv (and removes it), activates gsmini_mps
(a no-op on CUDA: the original gsmini + gsplat 1.5.3 then run untouched), and offers a few backend helpers as `compat`."""
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, CODE):
    if p not in sys.path:
        sys.path.insert(0, p)
import torch  # noqa: E402

import gsmini_mps  # noqa: E402


def _take_device(argv):
    for i, x in enumerate(argv[1:], 1):
        if x == "--device" and i + 1 < len(argv):
            v = argv[i + 1]; del argv[i:i + 2]; return v
        if x.startswith("--device="):
            del argv[i]; return x.split("=", 1)[1]
    return "auto"


DEV = gsmini_mps.activate(_take_device(sys.argv), script_dir=os.path.join(CODE, "part2"), verbose=False)
compat = types.SimpleNamespace(
    device=lambda: DEV, is_mps=lambda: DEV == "mps", describe=gsmini_mps.describe, synchronize=gsmini_mps.synchronize,
    memory_mb=gsmini_mps.memory_mb, gsplat_flavour=gsmini_mps.gsplat_flavour,
    load=lambda p: torch.load(p, map_location="cpu"))
