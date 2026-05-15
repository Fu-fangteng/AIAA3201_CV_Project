from __future__ import annotations

from pathlib import Path
import sys
_FOCUSVSR_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _FOCUSVSR_ROOT.parents[1]
for _p in (str(_FOCUSVSR_ROOT), str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


import runpy

if __name__ == "__main__":
    runpy.run_module("focusvsr.evaluation.eval_vimeo_multimetric", run_name="__main__")
