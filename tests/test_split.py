import itertools

import numpy as np
import pandas as pd
import pytest

from birdid import config
from birdid.data.split import SIDES, Split, make_split


@pytest.fixture
def md():
    """60 recordings: 3 species x 20, 24 recordists; recordist 'dup' mimics XC721682/XC721683."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        species = ["A a", "B b", "C c"][i % 3]
        rows.append({"id": 1000 + i, "species": species, "recordist": f"r{rng.integers(0, 23)}"})
    rows += [{"id": 721682, "species": "A a", "recordist": "dup"}, {"id": 721683, "species": "A a", "recordist": "dup"}]
    return pd.DataFrame(rows).set_index("id")


def test_recordings_and_recordists_on_one_side_only(md):
    split = make_split(md.index, md, seed=1)
    assert set(split.assignment) == set(md.index)
    for a, b in itertools.combinations(SIDES, 2):
        assert not set(split.ids(a)) & set(split.ids(b))
        assert not set(md.loc[split.ids(a), "recordist"]) & set(md.loc[split.ids(b), "recordist"])


def test_duplicate_pair_stays_together(md):
    split = make_split(md.index, md, seed=1)
    assert split.side_of(721682) == split.side_of(721683)


def test_every_species_on_every_side_and_close_to_target(md):
    split = make_split(md.index, md, seed=1)
    counts, targets = split.counts(md), split.targets(md)
    assert (counts > 0).all().all()
    assert (counts - targets).abs().max().max() <= 3


def test_deterministic_for_a_seed(md):
    assert make_split(md.index, md, seed=7).assignment == make_split(md.index, md, seed=7).assignment


def test_save_load_round_trip_and_refuse_overwrite(md, tmp_path):
    split = make_split(md.index, md, seed=1, excluded=[5])
    path = tmp_path / "split.json"
    split.save(path, metadata=md)
    loaded = Split.load(path)
    assert loaded.assignment == split.assignment and loaded.excluded == [5] and loaded.seed == 1
    with pytest.raises(FileExistsError):
        split.save(path)
    split.save(path, force=True)


def test_bad_fractions_raise(md):
    with pytest.raises(ValueError):
        make_split(md.index, md, fractions={"reference": 0.5, "val": 0.2, "test": 0.2})


@pytest.mark.skipif(not (config.SPLITS_DIR / "split.json").exists(), reason="split not created")
def test_real_split_matches_store():
    from birdid.data.metadata import load_metadata
    from birdid.embedding.store import EmbeddingStore, StorePaths

    split, md = Split.load(), load_metadata()
    store = EmbeddingStore.load(StorePaths.for_name("perch_v2"))
    assert set(split.assignment) == set(store.rec_ids.tolist())
    assert split.excluded == store.manifest["recordings_without_windows"]
    for a, b in itertools.combinations(SIDES, 2):
        assert not set(md.loc[split.ids(a), "recordist"]) & set(md.loc[split.ids(b), "recordist"])
    assert (split.counts(md) > 0).all().all()
