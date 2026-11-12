from pathlib import Path

import cv2
import numpy as np
import pytest

from pigmotion.video import FrameCache, VideoSource

VIDEO = Path(__file__).resolve().parents[1] / "angular_videos" / "000_cropped.mp4"
pytestmark = pytest.mark.skipif(not VIDEO.exists(), reason="example video missing")


@pytest.fixture(scope="module")
def reference():
    """Ground truth: every frame by plain sequential decode, RGB."""
    cap = cv2.VideoCapture(str(VIDEO))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def _order(n):
    rng = np.random.default_rng(0)
    rand = list(rng.integers(0, n, 60))
    back = list(range(n - 1, n - 40, -1))           # scrub backwards
    fwd = list(range(100, 140)) + list(range(145, 200, 7))
    return [0, n - 1, n // 2, 1] + rand + back + fwd + [0, 158, 157, 159, 5]


def test_frame_accurate_random_access(reference):
    vs = VideoSource(VIDEO, cache=FrameCache(64 * 1024**2))
    assert vs.frame_count == len(reference)
    assert (vs.width, vs.height) == (reference[0].shape[1], reference[0].shape[0])
    assert vs.fps == pytest.approx(30.0)
    for i in _order(vs.frame_count):
        f = vs.get_frame(i)
        assert f.dtype == np.uint8 and not f.flags.writeable
        assert np.array_equal(f, reference[i]), f"frame {i} differs"
    assert vs.stats["seek_failures"] == 0
    with pytest.raises(IndexError):
        vs.get_frame(vs.frame_count)
    vs.close()


def test_fallback_without_seeking(reference):
    vs = VideoSource(VIDEO, cache=FrameCache(16 * 1024**2))
    vs.seek_reliable = False
    for i in [200, 3, 150, 149, 286 if vs.frame_count > 286 else vs.frame_count - 1]:
        assert np.array_equal(vs.get_frame(i), reference[i])
    vs.close()


class _OffByTwo:
    """VideoCapture proxy whose seeks land 2 frames late."""

    def __init__(self, cap):
        self._cap = cap

    def set(self, prop, val):
        return self._cap.set(prop, val + 2 if prop == cv2.CAP_PROP_POS_FRAMES else val)

    def __getattr__(self, name):
        return getattr(self._cap, name)


def test_bad_seek_detected(reference):
    vs = VideoSource(VIDEO, cache=FrameCache(16 * 1024**2))
    vs._cap = _OffByTwo(vs._cap)
    for i in [120, 40, 200]:
        assert np.array_equal(vs.get_frame(i), reference[i])
    assert vs.stats["seek_failures"] == 1 and not vs.seek_reliable
    vs.close()


def test_thumbnails():
    vs = VideoSource(VIDEO, thumb_height=72)
    idx, imgs = vs.thumbnails(10)
    assert idx[0] == 0 and idx[-1] == vs.frame_count - 1 and len(idx) == 10
    assert imgs.shape == (10, 72, 96, 3)
    _, small = vs.thumbnails(5, height=36)
    assert small.shape == (5, 36, 48, 3)
    vs.close()


def test_peek_frame_never_decodes():
    vs = VideoSource(VIDEO, cache=FrameCache(64 * 1024**2))
    before = dict(vs.stats)
    assert vs.peek_frame(10) is None and vs.peek_frame(200) is None
    assert vs.stats == before                          # a miss decodes nothing (no seek, no frames)
    a = vs.get_frame(10)
    after_get = dict(vs.stats)
    assert after_get["seeks"] == before["seeks"] + 1 and after_get["seq_frames"] > before["seq_frames"]
    assert vs.peek_frame(10) is a
    for j in range(2, 10):                             # backfill frames are cached, so peek finds them
        assert vs.peek_frame(j) is not None
    assert vs.peek_frame(11) is None and vs.peek_frame(200) is None
    assert vs.stats == after_get                       # peeks (hits and misses) leave every counter alone
    with pytest.raises(IndexError):
        vs.peek_frame(vs.frame_count)
    vs.close()
