#!/usr/bin/env python3
"""What the engine environment is, as the node sees it (mode b0_env): interpreter, torch and its CUDA, the GPUs torch sees,
NCCL, and whether sglang, flashinfer, transformers and the sglang kernel package import. Every import is tried alone; a
failure is recorded, never raised. Writes one JSON file. Run it with the engine environment's python.

NOT VERIFIED: ``torch.cuda.nccl.version()`` and the property names used below exist in the installed torch (each is read
inside its own try block, so a missing one is recorded as an error string and nothing stops).
"""
from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
from typing import Any, Dict, Optional, Sequence


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rep: Dict[str, Any] = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(), "imports": {}}
    errs = []
    for name in ("torch", "sglang", "flashinfer", "transformers", "sgl_kernel", "aiohttp", "numpy"):
        try:
            m = importlib.import_module(name)
            rep["imports"][name] = {"ok": True, "version": str(getattr(m, "__version__", "unknown"))}
        except Exception as e:  # noqa: BLE001
            rep["imports"][name] = {"ok": False, "error": "%s: %s" % (type(e).__name__, str(e)[:300])}
            if name in ("torch", "sglang"):
                errs.append(name)
    t = sys.modules.get("torch")
    if t is not None:
        tr: Dict[str, Any] = {}
        for key, fn in (("cuda_version", lambda: t.version.cuda), ("cuda_available", lambda: bool(t.cuda.is_available())),
                        ("device_count", lambda: int(t.cuda.device_count())), ("nccl", lambda: str(t.cuda.nccl.version())),
                        ("cudnn", lambda: str(t.backends.cudnn.version()))):
            try:
                tr[key] = fn()
            except Exception as e:  # noqa: BLE001
                tr[key] = "error: %s: %s" % (type(e).__name__, str(e)[:200])
        devs = []
        try:
            for i in range(int(t.cuda.device_count())):
                p = t.cuda.get_device_properties(i)
                devs.append({"ordinal": i, "name": str(p.name), "total_memory": int(p.total_memory),
                             "capability": "%d.%d" % (p.major, p.minor)})
        except Exception as e:  # noqa: BLE001
            devs.append({"error": "%s: %s" % (type(e).__name__, str(e)[:200])})
        tr["devices"] = devs
        rep["torch"] = tr
        if tr.get("cuda_available") is not True:
            errs.append("torch.cuda not available")
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rep, f, indent=1)
    print("env report: " + ", ".join("%s %s" % (k, v.get("version", "FAILED")) for k, v in rep["imports"].items()))
    for e in errs:
        print("env report problem: " + e, file=sys.stderr)
    return 0 if not errs else 1


if __name__ == "__main__":
    sys.exit(main())
