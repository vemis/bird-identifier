"""The Streamlit app renders and builds every registered index (headless, no audio query, so Perch never loads)."""

import pytest
from streamlit.testing.v1 import AppTest

from birdid import config
from birdid.embedding.store import StorePaths
from birdid.search.registry import list_indexes

APP = config.REPO_ROOT / "app" / "streamlit_app.py"
pytestmark = pytest.mark.skipif(
    not (StorePaths.for_name(config.embeddings_name()).vectors.exists() and (config.SPLITS_DIR / "split.json").exists()),
    reason="real embeddings or split missing")


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    return at


def test_starts_without_errors(app):
    assert not app.exception and not app.error
    assert app.title[0].value.endswith("Bird identifier")
    assert app.info  # the "upload or record" prompt


@pytest.mark.parametrize("index", list_indexes())
@pytest.mark.parametrize("aggregation", ["mean", "pooled"])
def test_every_index_builds(app, index, aggregation):
    app.sidebar.selectbox[0].set_value(index)
    app.sidebar.segmented_control[0].set_value(aggregation)
    app.run()
    assert not app.exception and not app.error, (app.exception, app.error)
    assert app.sidebar.selectbox[0].value == index


@pytest.mark.model
def test_audio_query_end_to_end():
    """Upload a val recording: same vote as scripts/query_audio.py; ef_search changes the cost, no rebuild."""
    audio = config.XC_AUDIO_DIR / "XC737729.mp3"
    if not audio.exists():
        pytest.skip("audio file missing")
    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    at.file_uploader[0].set_value((audio.name, audio.read_bytes(), "audio/mpeg"))
    at.run()
    assert not at.exception and not at.error, (at.exception, at.error)
    assert "Passer domesticus" in " ".join(m.value for m in at.markdown)  # the guess (English name + italics)
    cost_200 = at.metric[0].value
    at.sidebar.slider(key="faiss_hnsw.ef_search").set_value(50)
    at.run()
    assert not at.exception
    assert int(at.metric[0].value.replace(",", "")) < int(cost_200.replace(",", ""))


def test_k_slider_hidden_for_pooled_and_value_kept():
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    at.sidebar.slider(key="k_windows").set_value(100)
    at.run()
    at.sidebar.segmented_control[0].set_value("pooled")
    at.run()
    assert not any(s.key == "k_windows" for s in at.sidebar.slider)
    at.sidebar.segmented_control[0].set_value("mean")
    at.run()
    assert at.sidebar.slider(key="k_windows").value == 100
    assert not at.exception
