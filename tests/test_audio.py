import numpy as np
import pytest
import soundfile as sf

from birdid import config
from birdid.data import audio

SR = config.SAMPLE_RATE


def tone(seconds, sr=SR, freq=3000.0):
    t = np.arange(int(seconds * sr)) / sr
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_stereo_44k_wav_becomes_32k_mono(tmp_path):
    left, right = tone(2.0, 44_100), tone(2.0, 44_100, freq=2000.0)
    path = tmp_path / "stereo.wav"
    sf.write(path, np.stack([left, right], axis=1), 44_100)

    y = audio.load_audio(path)
    assert y.dtype == np.float32 and y.ndim == 1
    # 2 s is shorter than one window, so it is padded to exactly 5 s.
    assert len(y) == int(config.WINDOW_S * SR)
    assert np.abs(y[: 2 * SR - 100]).max() > 0.1 and np.all(y[2 * SR + 100:] == 0)


def test_bytes_decode_like_path(tmp_path):
    path = tmp_path / "mono.wav"
    sf.write(path, tone(6.0), SR)
    np.testing.assert_allclose(audio.load_audio(path.read_bytes()), audio.load_audio(path), atol=1e-6)


def test_short_clip_padded_long_clip_untouched():
    assert len(audio.pad_to_window(tone(3.0))) == 5 * SR
    assert len(audio.pad_to_window(tone(7.0))) == 7 * SR


@pytest.mark.parametrize(("seconds", "hop", "windows"), [(5.0, 5.0, 1), (12.0, 5.0, 2), (15.0, 5.0, 3),
                                                         (12.0, 2.5, 3)])
def test_framing_drops_trailing_partial_window(seconds, hop, windows):
    frames = audio.frame(tone(seconds), hop_s=hop)
    assert frames.shape == (windows, int(config.WINDOW_S * SR))
    np.testing.assert_array_equal(audio.window_starts(windows, hop), np.arange(windows) * hop)


def test_frames_match_source_samples():
    y = tone(12.0)
    frames = audio.frame(y)
    np.testing.assert_array_equal(frames[1], y[5 * SR:10 * SR])


def test_frame_shorter_than_window_raises():
    with pytest.raises(ValueError):
        audio.frame(tone(4.0))


def test_silent_windows_detected_after_mean_removal():
    y = tone(15.0)
    y[5 * SR:10 * SR] = 0.0  # digital silence
    y[10 * SR:] = 0.3  # constant (DC) offset is silent too: hoplite removes the mean first
    frames = audio.frame(y)
    np.testing.assert_allclose(audio.frame_peaks(frames), [1.0, 0.0, 0.0], atol=0.51)
    np.testing.assert_array_equal(audio.silent_mask(frames), [False, True, True])
