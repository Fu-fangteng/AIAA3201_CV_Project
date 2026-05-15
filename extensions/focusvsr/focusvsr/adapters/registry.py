from __future__ import annotations

from typing import Protocol

import numpy as np


class CandidateAdapter(Protocol):
    name: str

    def predict_frame(self, lr_frame_rgb_uint8: np.ndarray) -> np.ndarray:
        ...

    def predict_sequence(self, lr_frames_rgb_uint8_list: list[np.ndarray]) -> list[np.ndarray]:
        ...


_REGISTRY: dict[str, type] = {}


def register_candidate(name: str):
    def deco(cls):
        _REGISTRY[name.lower()] = cls
        cls.name = name.lower()
        return cls
    return deco


def _ensure_imported() -> None:
    from focusvsr.adapters import basicvsrpp_adapter, cfm_clean_adapter, pretrained_flow_sr_adapter, realesrgan_adapter  # noqa: F401


def candidate_names() -> list[str]:
    _ensure_imported()
    return sorted(_REGISTRY)


def build_candidate(name: str, **kwargs) -> CandidateAdapter:
    _ensure_imported()
    key = name.lower().strip()
    if key not in _REGISTRY:
        raise KeyError(f"Unknown candidate {name!r}. Available: {candidate_names()}")
    return _REGISTRY[key](**kwargs)
