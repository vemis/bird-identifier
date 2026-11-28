"""Checks on the real local dataset; skipped where it (or the embeddings) is missing."""

import pytest

from birdid import config
from birdid.data import metadata

pytestmark = pytest.mark.skipif(not config.XC_METADATA.exists(), reason="local dataset not present")


def test_dataset_is_50_species_by_50_recordings():
    md = metadata.load_metadata()
    assert len(md) == 2500
    counts = md["species"].value_counts()
    assert len(counts) == 50 and (counts == 50).all()


def test_every_audio_file_exists():
    md = metadata.load_metadata()
    missing = [i for i in md.index if not metadata.audio_path(md, i).exists()]
    assert not missing
