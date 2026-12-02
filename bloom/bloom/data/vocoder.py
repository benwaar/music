"""Griffin-Lim vocoder: normalised mel-spectrogram → audio waveform.

Adapted from drift's vocoder. Converts a normalised mel-spectrogram
(values in [-1, 1]) back to an audio waveform via inverse mel filterbank
and Griffin-Lim phase reconstruction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf  # type: ignore[import-untyped]

from bloom.data.spectrograms import HOP_LENGTH, N_FFT, N_MELS, SR


def denormalise_spectrogram(
    spec: np.ndarray,
    global_min: float,
    global_max: float,
) -> np.ndarray:
    """Convert a normalised spectrogram in [-1, 1] back to dB scale.

    Args:
        spec: Normalised spectrogram, shape (N_MELS, T) or (1, N_MELS, T).
        global_min: Dataset-wide minimum dB value used during normalisation.
        global_max: Dataset-wide maximum dB value used during normalisation.

    Returns:
        Spectrogram in dB scale, shape (N_MELS, T).
    """
    arr = np.array(spec, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.squeeze(0)
    return (arr + 1.0) / 2.0 * (global_max - global_min) + global_min


def mel_to_audio(
    spec_db: np.ndarray,
    sr: int = SR,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    n_mels: int = N_MELS,
    n_iter: int = 64,
) -> np.ndarray:
    """Convert a mel-spectrogram in dB to a waveform via Griffin-Lim.

    Args:
        spec_db: Mel-spectrogram in dB scale, shape (N_MELS, T).
        sr: Sample rate.
        n_fft: FFT size.
        hop_length: Hop length.
        n_mels: Number of mel filterbank channels.
        n_iter: Griffin-Lim iterations (more = better phase but slower).

    Returns:
        Audio waveform as float32 array.
    """
    s_power = librosa.db_to_power(spec_db)
    s_linear = librosa.feature.inverse.mel_to_stft(
        s_power, sr=sr, n_fft=n_fft
    )
    waveform = librosa.griffinlim(
        s_linear, n_iter=n_iter, hop_length=hop_length, n_fft=n_fft
    )
    return waveform.astype(np.float32)


def spectrogram_to_audio(
    spec: np.ndarray,
    global_min: float,
    global_max: float,
    **kwargs: Any,
) -> np.ndarray:
    """Denormalise a spectrogram and reconstruct the audio waveform.

    Accepts both numpy arrays and torch Tensors (channel dim is squeezed).

    Args:
        spec: Normalised spectrogram in [-1, 1], shape (N_MELS, T) or
              (1, N_MELS, T). Can be a torch.Tensor.
        global_min: Dataset-wide minimum dB value used during normalisation.
        global_max: Dataset-wide maximum dB value used during normalisation.
        **kwargs: Forwarded to mel_to_audio (e.g. n_iter, sr).

    Returns:
        Audio waveform as float32 numpy array.
    """
    try:
        import torch  # noqa: PLC0415
        if isinstance(spec, torch.Tensor):
            spec = spec.squeeze(0).cpu().numpy()
    except ImportError:
        pass

    spec_db = denormalise_spectrogram(spec, global_min, global_max)
    spec_db = np.clip(spec_db, global_min, global_max)
    return mel_to_audio(spec_db, **kwargs)


def save_audio(waveform: np.ndarray, path: str | Path, sr: int = SR) -> None:
    """Write a waveform to disk as a WAV file.

    Parent directories are created as needed.

    Args:
        waveform: Audio samples as a 1-D float32 array.
        path: Output file path (should end in .wav).
        sr: Sample rate.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), waveform, sr)
