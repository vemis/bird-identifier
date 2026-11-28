"""Audio decoding and the window framing Perch uses. No TensorFlow here."""

import io
from pathlib import Path

import librosa
import numpy as np

from birdid import config


def load_audio(source: str | Path | bytes, sr: int = config.SAMPLE_RATE) -> np.ndarray:
    """Decode a file path or raw file bytes (mp3, wav, ...) to mono float32 at ``sr`` Hz.

    Resampling uses librosa's default (soxr). Clips shorter than one window are
    zero-padded at the end to exactly one window, so every recording has a window.
    """
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    audio, _ = librosa.load(source, sr=sr, mono=True)
    return pad_to_window(audio.astype(np.float32, copy=False), sr)


def pad_to_window(audio: np.ndarray, sr: int = config.SAMPLE_RATE, window_s: float = config.WINDOW_S) -> np.ndarray:
    frame_length = int(window_s * sr)
    if len(audio) >= frame_length:
        return audio
    return np.pad(audio, (0, frame_length - len(audio)))


def frame(audio: np.ndarray, sr: int = config.SAMPLE_RATE, window_s: float = config.WINDOW_S,
          hop_s: float = config.HOP_S) -> np.ndarray:
    """Cut audio into windows exactly like hoplite: starts at 0, hop, 2·hop, ...; a trailing
    partial window is dropped. Returns a [windows, samples] view (audio must be >= one window)."""
    frame_length, hop_length = int(window_s * sr), int(hop_s * sr)
    if len(audio) < frame_length:
        raise ValueError(f"audio shorter than one window ({len(audio)} < {frame_length} samples); pad it first")
    return librosa.util.frame(audio, frame_length=frame_length, hop_length=hop_length, axis=0)


def window_starts(n_windows: int, hop_s: float = config.HOP_S) -> np.ndarray:
    return (np.arange(n_windows) * hop_s).astype(np.float32)


def frame_peaks(frames: np.ndarray) -> np.ndarray:
    """Peak amplitude of each window after mean removal, the quantity hoplite normalizes by."""
    return np.max(np.abs(frames - frames.mean(axis=-1, keepdims=True)), axis=-1)


def silent_mask(frames: np.ndarray, threshold: float = config.SILENCE_PEAK) -> np.ndarray:
    return frame_peaks(frames) <= threshold
