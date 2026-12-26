"""Backward-compatibility alias shim for `src.model.hybrid_model`.

The production hybrid MLA / Mamba + BitLinear / Sub-1-Bit + Engram model was renamed
from `DummyQwenHybridModel` (`dummy_model.py`) to `HybridMLATransformer` (`hybrid_model.py`).
This shim aliases `sys.modules[__name__]` directly to `src.model.hybrid_model` so legacy
imports, aliases (`DummyQwenHybridModel`, `HybridBitMambaEngramModel`), and test monkeypatches
remain 100% transparent with zero duplicate module state.
"""

from __future__ import annotations

import sys

from . import hybrid_model as _hybrid_model
from .hybrid_model import *  # noqa: F401,F403

DummyQwenHybridModel = _hybrid_model.HybridMLATransformer
HybridBitMambaEngramModel = _hybrid_model.HybridMLATransformer

sys.modules[__name__] = _hybrid_model
