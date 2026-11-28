"""The only module that touches TensorFlow / Perch.

Audio is framed here (not by hoplite), silent windows are dropped, and the model is
always called with exactly ``config.EMBED_BATCH`` windows, so XLA compiles once per process.
"""

import dataclasses
import importlib.metadata

import numpy as np

import birdid.embedding.gpu  # noqa: F401  GPU preload; TensorFlow is only imported later, in PerchEmbedder
from birdid import config
from birdid.data import audio as audio_lib


@dataclasses.dataclass
class WindowEmbeddings:
    """The non-silent windows of one recording or query, in time order."""

    vectors: np.ndarray  # [n, EMBEDDING_DIM] float32, L2-normalized
    logits: np.ndarray  # [n, NUM_CLASSES] float32, Perch's classifier head
    start_s: np.ndarray  # [n] float32, window start within the audio
    raw_norm: np.ndarray  # [n] float32, L2 norm before normalization
    peak: np.ndarray  # [n_windows] float32, peak after mean removal, for all windows
    n_windows: int  # windows before dropping silent ones

    @property
    def n_silent(self) -> int:
        return self.n_windows - len(self.vectors)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=-1, keepdims=True)).astype(np.float32)


class PerchEmbedder:
    def __init__(self, require_gpu: bool = True, hop_s: float = config.HOP_S, batch_size: int = config.EMBED_BATCH):
        import tensorflow as tf
        from perch_hoplite.zoo import model_configs

        gpus = tf.config.list_physical_devices("GPU")
        if require_gpu and not gpus:
            raise RuntimeError(
                "TensorFlow sees no GPU, so hoplite would silently load the slow perch_v2_cpu variant. "
                "Check birdid.embedding.gpu and the cuDNN pin, or pass require_gpu=False (--allow-cpu)."
            )
        self.device = tf.config.experimental.get_device_details(gpus[0])["device_name"] if gpus else "CPU"
        self.model = model_configs.load_model_by_name(config.MODEL_NAME)
        if (self.model.sample_rate, self.model.window_size_s) != (config.SAMPLE_RATE, config.WINDOW_S):
            raise RuntimeError("model sample rate/window differ from birdid.config")
        self.hop_s = hop_s
        self.batch_size = batch_size
        (self.class_names,) = [cl.classes for cl in self.model.class_list.values()
                               if len(cl.classes) == config.NUM_CLASSES]

    def info(self) -> dict:
        """Model identity for embedding manifests."""
        return {
            "model_name": config.MODEL_NAME,
            "kaggle_handle": self.model.tfhub_path,
            "kaggle_version": self.model.tfhub_version,
            "device": self.device,
            "perch_hoplite_version": importlib.metadata.version("perch-hoplite"),
            "tensorflow_version": importlib.metadata.version("tensorflow"),
            "target_peak": self.model.target_peak,
            "embed_batch": self.batch_size,
        }

    def embed_frames(self, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Raw (unnormalized) embeddings and logits of [n, samples] non-silent windows.

        Runs fixed-size batches; the last one is padded with copies of a real window
        (not zeros, which would hit hoplite's silent-window bug) and the padding discarded.
        """
        n = len(frames)
        if n == 0:
            return np.zeros((0, config.EMBEDDING_DIM), np.float32), np.zeros((0, config.NUM_CLASSES), np.float32)
        embeddings, logits = [], []
        for start in range(0, n, self.batch_size):
            batch = frames[start:start + self.batch_size]
            real = len(batch)
            if real < self.batch_size:
                batch = np.concatenate([batch, np.repeat(batch[:1], self.batch_size - real, axis=0)])
            # Each row is exactly one window, so hoplite frames it as a single window.
            out = self.model.batch_embed(np.ascontiguousarray(batch, dtype=np.float32))
            embeddings.append(out.embeddings.reshape(self.batch_size, -1)[:real])
            logits.append(out.logits["label"].reshape(self.batch_size, -1)[:real])
        return np.concatenate(embeddings), np.concatenate(logits)

    def embed_many(self, audios: list[np.ndarray]) -> list[WindowEmbeddings]:
        """Embed several clips with their windows pooled into shared batches (less padding)."""
        framed = [audio_lib.frame(audio_lib.pad_to_window(a), hop_s=self.hop_s) for a in audios]
        peaks = [audio_lib.frame_peaks(f) for f in framed]
        keeps = [p > config.SILENCE_PEAK for p in peaks]
        kept_frames = [f[k] for f, k in zip(framed, keeps)]
        raw, logits = self.embed_frames(np.concatenate(kept_frames))
        results, offset = [], 0
        for f, k, p, kf in zip(framed, keeps, peaks, kept_frames):
            r = raw[offset:offset + len(kf)]
            results.append(WindowEmbeddings(
                vectors=l2_normalize(r),
                logits=logits[offset:offset + len(kf)],
                start_s=audio_lib.window_starts(len(f), self.hop_s)[k],
                raw_norm=np.linalg.norm(r, axis=1).astype(np.float32),
                peak=p.astype(np.float32),
                n_windows=len(f),
            ))
            offset += len(kf)
        return results

    def embed(self, audio: np.ndarray) -> WindowEmbeddings:
        """Embed one clip (a recording or a GUI query): 32 kHz mono float32."""
        return self.embed_many([audio])[0]
