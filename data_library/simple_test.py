"""Render one short multichannel batch with generated speech and noise."""
import torch

from .plan import DataPlan


def main():
    plan = DataPlan('simple_test')
    with plan.loader('val') as batches:
        audio, labels = next(iter(batches))
    expected_audio = (2, 6400, 12)
    expected_doa = (2, 2, 2, 2)
    if tuple(audio.shape) != expected_audio or tuple(labels['doa'].shape) != expected_doa:
        raise RuntimeError(f"Unexpected shapes: audio {audio.shape}, DOA {labels['doa'].shape}")
    if not torch.isfinite(audio).all() or audio.abs().amax() == 0:
        raise RuntimeError('Rendered audio must be finite and nonzero')
    print(f"Audio {tuple(audio.shape)}, DOA {tuple(labels['doa'].shape)}, "
          f"VAD {tuple(labels['vad_sources'].shape)} on {audio.device}")


if __name__ == '__main__':
    main()
