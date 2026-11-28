"""Tests that load Perch on the GPU; run with `pytest -m model`."""

import numpy as np
import pytest

from birdid import config

pytestmark = pytest.mark.model
SR = config.SAMPLE_RATE


@pytest.fixture(scope="module")
def embedder():
    from birdid.embedding.model import PerchEmbedder

    return PerchEmbedder(require_gpu=True)


def chirp(seconds=12.0):
    t = np.arange(int(seconds * SR)) / SR
    return (0.5 * np.sin(2 * np.pi * (2000 * t + 4000 / (2 * seconds) * t**2))).astype(np.float32)


def test_gpu_is_used(embedder):
    assert embedder.device != "CPU"


def test_chirp_gives_two_unit_vectors(embedder):
    emb = embedder.embed(chirp(12.0))
    assert emb.vectors.shape == (2, config.EMBEDDING_DIM) and emb.vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(emb.vectors, axis=1), 1.0, atol=1e-5)
    assert emb.logits.shape == (2, config.NUM_CLASSES)
    np.testing.assert_array_equal(emb.start_s, [0.0, 5.0])
    assert emb.n_silent == 0


def test_matches_hoplite_own_embed(embedder):
    """Our framing + fixed padded batches give the same vectors as hoplite's model.embed()."""
    audio = chirp(12.0)
    ours = embedder.embed(audio).vectors
    theirs = embedder.model.embed(audio).embeddings[:, 0, :]
    theirs = theirs / np.linalg.norm(theirs, axis=1, keepdims=True)
    assert np.min(np.sum(ours * theirs, axis=1)) > 0.9999


def test_silent_window_dropped(embedder):
    audio = chirp(15.0)
    audio[5 * SR:10 * SR] = 0.0
    emb = embedder.embed(audio)
    assert emb.n_windows == 3 and emb.n_silent == 1
    np.testing.assert_array_equal(emb.start_s, [0.0, 10.0])
    assert np.all(np.isfinite(emb.vectors))


def test_batch_padding_does_not_change_results(embedder):
    """A window gets the same vector alone or inside a full batch of other windows."""
    many = [chirp(5.0 + i) for i in range(config.EMBED_BATCH + 1)]  # > one batch of windows
    pooled = embedder.embed_many(many)
    alone = embedder.embed(many[3])
    np.testing.assert_allclose(pooled[3].vectors, alone.vectors, atol=1e-4)
