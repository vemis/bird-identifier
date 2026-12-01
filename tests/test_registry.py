"""The registry rejects unknown indexes, unknown parameters and invalid values with a useful message."""

import pytest

from birdid.search.registry import INDEXES, check_params, describe_indexes, make_index


def test_defaults_are_valid_and_build_every_index():
    for name, spec in INDEXES.items():
        check_params(name, spec.defaults())
        assert make_index(name).params == spec.defaults()


def test_override_is_applied():
    assert make_index("faiss_hnsw", ef_search=50).params["ef_search"] == 50
    assert make_index("faiss_ivf", nlist=None).params["nlist"] is None  # None = automatic, allowed for nlist


@pytest.mark.parametrize(("name", "params", "message"), [
    ("hnsw", {}, "available: sequential"),                          # unknown index lists the valid ones
    ("sequential", {"ef_search": 10}, "takes no parameters"),       # parameterless index
    ("faiss_hnsw", {"ef": 10}, r"ef_search \(int in"),              # typo lists the valid parameters
    ("faiss_hnsw", {"ef_search": 0}, "outside"),                    # below the range
    ("faiss_hnsw", {"M": 1000}, "outside"),                         # above the range
    ("faiss_hnsw", {"ef_search": 2.5}, "expected an integer"),      # wrong type
    ("faiss_hnsw", {"ef_search": "200"}, "expected an integer"),
    ("faiss_hnsw", {"ef_search": True}, "expected an integer"),     # bool is an int subclass, still rejected
    ("faiss_ivf", {"nprobe": None}, "None is not allowed"),         # None only where it is the default
])
def test_invalid_input_is_rejected(name, params, message):
    with pytest.raises(ValueError, match=message):
        make_index(name, **params)


def test_describe_lists_every_index_and_parameter():
    text = describe_indexes()
    for name, spec in INDEXES.items():
        assert name in text
        for key in spec.params:
            assert f"{key}=" in text
