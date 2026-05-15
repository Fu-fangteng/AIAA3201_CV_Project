from __future__ import annotations

from pathlib import Path

import numpy as np

from focusvsr.adapters.registry import register_candidate


class ExternalModelUnavailable(RuntimeError):
    pass


@register_candidate("oftsr")
@register_candidate("fluxsr")
@register_candidate("pretrained_flow_sr")
class PretrainedFlowSRCandidateAdapter:
    """Explicit local-checkpoint adapter for optional external SR candidates.

    This adapter intentionally does not download large models. Wire a concrete
    backend before running OFTSR/FluxSR experiments.
    """

    def __init__(self, checkpoint: str | None = None, backend: str | None = None, **kwargs):
        if not checkpoint:
            raise ExternalModelUnavailable("External SR candidates require an explicit local checkpoint path.")
        self.checkpoint = Path(checkpoint)
        if not self.checkpoint.exists():
            raise FileNotFoundError(self.checkpoint)
        self.backend = backend
        self.kwargs = kwargs

    def predict_frame(self, lr_frame_rgb_uint8: np.ndarray) -> np.ndarray:
        if self.name == "oftsr":
            raise ExternalModelUnavailable(
                "OFTSR checkpoint/repo can be downloaded, but the official code path is not a stable direct LR-frame to SR-frame API. "
                "Refusing to fabricate candidate outputs; use this only after a validated LR inference wrapper is added."
            )
        raise ExternalModelUnavailable("No external backend is wired yet; refusing silent fallback/download.")

    def predict_sequence(self, lr_frames_rgb_uint8_list: list[np.ndarray]) -> list[np.ndarray]:
        return [self.predict_frame(frame) for frame in lr_frames_rgb_uint8_list]
