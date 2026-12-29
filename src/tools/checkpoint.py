"""Strict local loader for the pinned, released discrete-gesture network."""
import functools
import hashlib
from pathlib import Path

import torch
from torch import nn

from .study import neural_settings


def load_decoder(path):
    cfg = neural_settings()["decoder_checkpoint"]
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != cfg["sha256"]:
            raise ValueError("Unrecognized Meta checkpoint")
        stream.seek(0)
        from generic_neuromotor_interface.networks import (
            DiscreteGesturesArchitecture, ReinhardCompression,
        )
        # Lightning serialized architecture metadata as well as the tensors.
        # Torch 2.4 has no safe_globals context manager. Restore the old list.
        previous = list(torch.serialization.get_safe_globals())
        try:
            torch.serialization.add_safe_globals([
                DiscreteGesturesArchitecture, ReinhardCompression, nn.ReLU,
                nn.Dropout, nn.LSTM, nn.LayerNorm, nn.Linear, nn.Conv1d,
                torch.optim.Adam, functools.partial, set,
            ])
            saved = torch.load(stream, map_location="cpu", weights_only=True)
        finally:
            torch.serialization.clear_safe_globals()
            torch.serialization.add_safe_globals(previous)
    state = saved["state_dict"]
    if not all(k.startswith("network.") for k in state):
        raise ValueError("Unexpected Lightning state keys")
    decoder = DiscreteGesturesArchitecture(output_channels=cfg["output_channels"])
    decoder.load_state_dict({k.removeprefix("network."): v for k, v in state.items()}, strict=True)
    return decoder.requires_grad_(False).eval()
