"""EmbeddingStore: all window vectors of a collection plus the window -> recording map.

On disk (``datasets/embeddings/``), for an embedding set named e.g. ``perch_v2``:
    perch_v2.npz              vectors, window_rec, window_start_s, raw_norm, rec_ids
    perch_v2.json             manifest: model, framing, versions, counts, failures
    perch_v2_logits.npy       [windows, classes] float32, row-aligned with vectors (memory-mappable)
    perch_v2_classes.txt      the logit class names, one per line
No TensorFlow here: everything after the embedding step loads only this.
"""

import dataclasses
import json
from pathlib import Path

import numpy as np

from birdid import config


@dataclasses.dataclass
class StorePaths:
    vectors: Path
    manifest: Path
    logits: Path
    classes: Path
    parts: Path

    @classmethod
    def for_name(cls, name: str, directory: Path = config.EMBEDDINGS_DIR) -> "StorePaths":
        return cls(
            vectors=directory / f"{name}.npz",
            manifest=directory / f"{name}.json",
            logits=directory / f"{name}_logits.npy",
            classes=directory / f"{name}_classes.txt",
            parts=directory / f"{name}_parts",
        )


@dataclasses.dataclass
class EmbeddingStore:
    vectors: np.ndarray  # [N, D] float32, unit length
    window_rec: np.ndarray  # [N] int32, row in rec_ids
    window_start_s: np.ndarray  # [N] float32
    raw_norm: np.ndarray  # [N] float32
    rec_ids: np.ndarray  # [R] int64 xeno-canto ids
    file_row: np.ndarray | None = None  # [N] int32, row in the saved file (aligns logits); default arange(N)
    manifest: dict = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        n = len(self.vectors)
        if self.file_row is None:
            self.file_row = np.arange(n, dtype=np.int32)
        for name in ("window_rec", "window_start_s", "raw_norm", "file_row"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"{name} has {len(getattr(self, name))} rows, vectors have {n}")
        if n and (self.window_rec.min() < 0 or self.window_rec.max() >= len(self.rec_ids)):
            raise ValueError("window_rec points outside rec_ids")
        self._row_of = {int(rid): i for i, rid in enumerate(self.rec_ids)}
        order = np.argsort(self.window_rec, kind="stable")
        counts = np.bincount(self.window_rec, minlength=len(self.rec_ids))
        self._windows = np.split(order, np.cumsum(counts)[:-1])

    @property
    def n_windows(self) -> int:
        return len(self.vectors)

    @property
    def n_recordings(self) -> int:
        return len(self.rec_ids)

    @property
    def window_rec_ids(self) -> np.ndarray:
        """[N] xeno-canto id of each window's recording."""
        return self.rec_ids[self.window_rec]

    def windows_of(self, rec_id: int) -> np.ndarray:
        """Row indices of the windows of one recording, in time order."""
        return self._windows[self._row_of[int(rec_id)]]

    def subset(self, rec_ids) -> "EmbeddingStore":
        """A store with only these recordings (in this store's order); keeps file_row for logits."""
        wanted = {int(r) for r in rec_ids}
        if missing := wanted - self._row_of.keys():
            raise KeyError(f"{len(missing)} recordings not in the store, e.g. {sorted(missing)[:5]}")
        rec_keep = np.array([int(r) in wanted for r in self.rec_ids])
        new_row = np.cumsum(rec_keep) - 1
        win_keep = rec_keep[self.window_rec]
        return EmbeddingStore(
            vectors=self.vectors[win_keep],
            window_rec=new_row[self.window_rec[win_keep]].astype(np.int32),
            window_start_s=self.window_start_s[win_keep],
            raw_norm=self.raw_norm[win_keep],
            rec_ids=self.rec_ids[rec_keep],
            file_row=self.file_row[win_keep],
            manifest=self.manifest,
        )

    def save(self, paths: StorePaths) -> None:
        paths.vectors.parent.mkdir(parents=True, exist_ok=True)
        np.savez(paths.vectors, vectors=self.vectors, window_rec=self.window_rec,
                 window_start_s=self.window_start_s, raw_norm=self.raw_norm, rec_ids=self.rec_ids)
        paths.manifest.write_text(json.dumps(self.manifest, indent=2, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, paths: StorePaths, hop_s: float | None = None) -> "EmbeddingStore":
        """Load and check the manifest against birdid.config (and the expected hop, if given)."""
        manifest = json.loads(paths.manifest.read_text())
        expected = {"model_name": config.MODEL_NAME, "embedding_dim": config.EMBEDDING_DIM,
                    "sample_rate": config.SAMPLE_RATE, "window_s": config.WINDOW_S}
        if hop_s is not None:
            expected["hop_s"] = hop_s
        if bad := {k: (manifest.get(k), v) for k, v in expected.items() if manifest.get(k) != v}:
            raise ValueError(f"{paths.manifest} does not match birdid.config: {bad} (found, expected)")
        with np.load(paths.vectors) as f:
            store = cls(vectors=f["vectors"], window_rec=f["window_rec"], window_start_s=f["window_start_s"],
                        raw_norm=f["raw_norm"], rec_ids=f["rec_ids"], manifest=manifest)
        if store.vectors.shape[1] != config.EMBEDDING_DIM or store.n_windows != manifest.get("n_windows"):
            raise ValueError(f"{paths.vectors} shape {store.vectors.shape} does not match its manifest")
        return store


def load_logits(paths: StorePaths) -> np.ndarray:
    """[windows, classes] logits, memory-mapped; index rows with EmbeddingStore.file_row."""
    return np.load(paths.logits, mmap_mode="r")


def load_class_names(paths: StorePaths) -> list[str]:
    return paths.classes.read_text().splitlines()
