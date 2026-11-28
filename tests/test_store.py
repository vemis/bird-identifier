import json

import numpy as np
import pytest

from birdid import config
from birdid.embedding.store import EmbeddingStore, StorePaths


def make_store(windows_per_rec=(3, 1, 2)):
    rng = np.random.default_rng(0)
    n = sum(windows_per_rec)
    v = rng.standard_normal((n, config.EMBEDDING_DIM)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    window_rec = np.repeat(np.arange(len(windows_per_rec)), windows_per_rec).astype(np.int32)
    starts = np.concatenate([np.arange(k) * config.HOP_S for k in windows_per_rec]).astype(np.float32)
    manifest = {"model_name": config.MODEL_NAME, "embedding_dim": config.EMBEDDING_DIM,
                "sample_rate": config.SAMPLE_RATE, "window_s": config.WINDOW_S, "hop_s": config.HOP_S,
                "n_windows": n}
    return EmbeddingStore(vectors=v, window_rec=window_rec, window_start_s=starts,
                          raw_norm=np.full(n, 4.0, np.float32), rec_ids=np.array([101, 202, 303]),
                          manifest=manifest)


def test_save_load_round_trip(tmp_path):
    store = make_store()
    paths = StorePaths.for_name("test", tmp_path)
    store.save(paths)
    loaded = EmbeddingStore.load(paths, hop_s=config.HOP_S)
    for name in ("vectors", "window_rec", "window_start_s", "raw_norm", "rec_ids", "file_row"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(store, name))
    assert loaded.manifest == store.manifest


def test_windows_of_and_window_rec_ids():
    store = make_store()
    np.testing.assert_array_equal(store.windows_of(101), [0, 1, 2])
    np.testing.assert_array_equal(store.windows_of(202), [3])
    np.testing.assert_array_equal(store.window_rec_ids, [101, 101, 101, 202, 303, 303])


def test_subset_reindexes_and_keeps_file_rows():
    store = make_store()
    sub = store.subset([303, 101])
    assert list(sub.rec_ids) == [101, 303]
    assert sub.n_windows == 5
    np.testing.assert_array_equal(sub.window_rec, [0, 0, 0, 1, 1])
    np.testing.assert_array_equal(sub.windows_of(303), [3, 4])
    np.testing.assert_array_equal(sub.file_row, [0, 1, 2, 4, 5])  # rows of the logits file
    np.testing.assert_array_equal(sub.vectors[3], store.vectors[4])


def test_subset_unknown_id_raises():
    with pytest.raises(KeyError):
        make_store().subset([101, 999])


@pytest.mark.parametrize(("key", "value"), [("embedding_dim", 1024), ("window_s", 3.0), ("hop_s", 2.5),
                                            ("model_name", "birdnet")])
def test_manifest_mismatch_raises(tmp_path, key, value):
    paths = StorePaths.for_name("test", tmp_path)
    make_store().save(paths)
    manifest = json.loads(paths.manifest.read_text())
    manifest[key] = value
    paths.manifest.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        EmbeddingStore.load(paths, hop_s=config.HOP_S)


def test_inconsistent_arrays_raise():
    store = make_store()
    with pytest.raises(ValueError):
        EmbeddingStore(vectors=store.vectors, window_rec=store.window_rec[:-1], window_start_s=store.window_start_s,
                       raw_norm=store.raw_norm, rec_ids=store.rec_ids)
