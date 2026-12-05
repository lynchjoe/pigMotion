"""Hidden ("feature not visible") marks, the two-pass required set, the longest-breath crop and the
fusion over resolved states: session, fusion and export, no GUI."""
import csv
import json
import math

import numpy as np
import pytest

from pigmotion.export import export
from pigmotion.fusion import fuse, fuse_session
from pigmotion.session import HIDDEN, NO_DATA, UNKNOWN, Session, VideoEntry


def one(L=13, stride=4, n=1):
    """n videos with exactly L frames after start (no end frames)."""
    s = Session(videos=[VideoEntry(f"/v/{i}.mp4", angle_deg=20.0 * i, start=0, frame_count=L, fps=30.0)
                        for i in range(n)])
    s.set_stride(stride)
    return s


def label(s, i, spec):
    """spec: {k: 'c' | 'h'}; clicks at (k, 2k)."""
    for k, m in spec.items():
        if m == "h":
            s.set_hidden(i, k)
        else:
            s.set_click(i, k, float(k), 2.0 * k)


# -- labels -------------------------------------------------------------------------------

def test_click_and_hidden_are_exclusive_and_frame0_never_hidden():
    s = one()
    s.set_click(0, 4, 1, 1)
    s.set_hidden(0, 4)
    assert 4 not in s.videos[0].clicks and s.videos[0].hidden == {4} and s.get_mark(0, 4) == HIDDEN
    s.set_click(0, 4, 2, 3)
    assert s.videos[0].hidden == set() and s.get_mark(0, 4) == (2.0, 3.0)
    with pytest.raises(ValueError):
        s.set_hidden(0, 0)
    with pytest.raises(IndexError):
        s.set_hidden(0, 13)
    s.set_hidden(0, 5)
    assert s.is_frame_done(0, 5) and s.is_frame_done(0, 4) and not s.is_frame_done(0, 6)
    assert s.remove_hidden(0, 5) and not s.remove_hidden(0, 5)
    s.set_mark(0, 6, HIDDEN)
    s.set_mark(0, 6, None)
    assert s.marks(0) == {4: (2.0, 3.0)}


def test_hidden_marks_follow_the_click_clearing_rules():
    s = Session(videos=[VideoEntry(f"/v/{i}.mp4", frame_count=100, fps=30.0) for i in range(2)])
    s.set_start(0, 10)
    s.set_start(1, 20)                        # L = 80
    s.set_click(0, 0, 1, 1)
    s.set_hidden(0, 5)
    s.set_hidden(0, 70)
    s.set_click(1, 0, 1, 1)
    s.set_hidden(1, 75)
    assert s.clicks_cleared_by_start(0, 11) == 3 and s.videos[0].hidden == {5, 70}   # dry run
    assert s.clicks_cleared_by_start(1, 40) == 2 + 1                                  # own 2 + video 0's k=70
    s.set_end(0, 60)
    s.set_end(1, 85)
    assert s.clicks_cleared_by_length(use_end_frames=True) == 2     # L = max(51, 66) = 66: k=70, 75 go
    assert s.set_use_end_frames(True) == 2
    assert s.videos[0].hidden == {5} and s.videos[1].hidden == set()
    assert s.set_start(0, 12) == 2 and s.videos[0].hidden == set()
    assert s.remove_video(1) == 1


def test_save_load_and_old_files(tmp_path):
    s = one(n=2)
    label(s, 0, {0: "c", 4: "h", 6: "h"})
    p = tmp_path / "h.session.json"
    s.save(p)
    d = json.loads(p.read_text())
    assert d["version"] == 2 and d["videos"][0]["hidden"] == [4, 6] and d["videos"][1]["hidden"] == []
    assert Session.load(p) == s
    for v in d["videos"]:                     # a version-1 file has no "hidden"
        del v["hidden"]
    d["version"] = 1
    old = Session.from_dict(d)
    assert old.videos[0].hidden == set() and old.videos[0].clicks == {0: (0.0, 0.0)}


@pytest.mark.parametrize("hidden", [[0], [-1], ["3"], [True], {"4": 1}, [None], [2]])
def test_from_dict_rejects_bad_hidden(hidden):
    s = one()
    s.set_click(0, 2, 1, 1)
    d = s.to_dict()
    d["videos"][0]["hidden"] = hidden          # [2] overlaps the click at k=2
    with pytest.raises(ValueError):
        Session.from_dict(d)


# -- required set: the two-pass rule ---------------------------------------------------------

def test_grid_only_until_labels_disagree():
    s = one()                                  # L 13, stride 4: grid 0, 4, 8, 12
    assert s.required_indices(0) == [0, 4, 8, 12] == s.grid_indices(0) == s.required_indices()
    label(s, 0, {0: "c", 4: "c", 8: "h", 12: "h"})
    assert s.required_indices(0) == [0, 4, 5, 6, 7, 8, 12]      # 4c|8h: second pass 5..7
    assert s.second_pass(0) == [5, 6, 7] and not s.is_video_complete(0)
    st = s.resolved_states(0)
    assert st[2] == (2.0, 4.0) and st[10] == HIDDEN and st[6] == UNKNOWN


def test_transition_frames_stay_required_while_labelled():
    s = one()
    label(s, 0, {0: "c", 4: "c", 8: "h", 12: "h"})
    label(s, 0, {5: "c"})
    assert s.required_indices(0) == [0, 4, 5, 6, 7, 8, 12] and s.missing_clicks(0) == [6, 7]
    label(s, 0, {6: "h"})                      # 7 lies between two hidden marks but is still asked for
    assert s.missing_clicks(0) == [7] and s.resolved_states(0)[7] == HIDDEN
    label(s, 0, {7: "c"})                      # a flicker is recorded as such
    assert s.is_video_complete(0) and s.click_progress() == (7, 7)


def test_unlabelled_grid_frame_blocks_a_transition():
    s = one()
    label(s, 0, {0: "c", 8: "h"})              # 4 not labelled yet: no second pass decided
    assert s.required_indices(0) == [0, 4, 8, 12]
    label(s, 0, {4: "h"})
    assert s.required_indices(0) == [0, 1, 2, 3, 4, 8, 12]


def test_off_grid_label_of_the_other_kind():
    s = one()
    label(s, 0, {0: "c", 4: "c", 8: "c", 12: "c", 10: "h"})    # off-grid hidden inside a click cell
    assert s.required_indices(0) == [0, 4, 8, 9, 11, 12]
    label(s, 0, {9: "c"})                       # 9c|10h adjacent: settled; 9 no longer required
    assert s.required_indices(0) == [0, 4, 8, 11, 12] and s.missing_clicks(0) == [11]
    label(s, 0, {11: "h"})
    assert s.is_video_complete(0)
    st = s.resolved_states(0)
    assert st[9] == (9.0, 18.0) and st[10] == st[11] == HIDDEN and st[12] == (12.0, 24.0)


def test_stride_change_after_labelling():
    s = one()
    label(s, 0, {0: "c", 4: "c", 8: "h", 12: "h", 5: "c", 6: "h", 7: "h"})
    assert s.is_video_complete(0)
    s.set_stride(2)                            # grid 0,2,..,12: 2, 10 now required; 6h|8h cell needs no 7
    assert s.required_indices(0) == [0, 2, 4, 5, 6, 8, 10, 12] and s.missing_clicks(0) == [2, 10]
    assert s.resolved_states(0)[7] == HIDDEN   # its label stays and is used
    s.set_stride(8)                            # grid 0, 8, 12: 0c|8h is one big transition cell
    assert s.required_indices(0) == list(range(9)) + [12] and s.missing_clicks(0) == [1, 2, 3]
    s.set_stride(4)
    assert s.is_video_complete(0)              # labels were never cleared


def test_second_pass_comes_after_the_grid():
    s = one(L=17)                              # grid 0, 4, 8, 12, 16
    label(s, 0, {0: "c", 4: "h"})
    assert s.next_missing(0, after=4) == 8     # first pass continues forward
    label(s, 0, {8: "h", 12: "c", 16: "c"})
    assert s.second_pass(0) == [1, 2, 3, 9, 10, 11]
    assert s.next_missing(0, after=16) == 1    # wraps into the second pass
    assert s.next_missing_pick(0, 2) == (0, 3)


def test_progress_counts_dynamic_required_sets():
    s = one(n=2)
    assert s.click_progress() == (0, 8)
    label(s, 0, {0: "c", 4: "h", 8: "h", 12: "h"})
    assert s.click_progress() == (4, 11)       # video 0 gained 1, 2, 3
    assert s.complete_videos() == []


# -- longest crop and no data -----------------------------------------------------------------

def test_longest_crop_and_no_data_frames():
    s = Session(videos=[VideoEntry("/a", frame_count=40), VideoEntry("/b", frame_count=30)], use_end_frames=True)
    s.set_start(0, 5)
    s.set_end(0, 34)                           # 30 frames
    s.set_start(1, 10)
    s.set_end(1, 24)                           # 15 frames; file has 20 after start
    assert s.common_length() == 30 and s.limiting_videos() == [0]
    assert s.data_length(0) == 30 and s.data_length(1) == 20
    s.set_stride(7)
    assert s.grid_indices(1) == [0, 7, 14, 19]         # "last frame" = its last available frame
    assert s.required_indices(0) == [0, 7, 14, 21, 28, 29]
    with pytest.raises(IndexError):
        s.set_click(1, 20, 1, 1)
    with pytest.raises(IndexError):
        s.set_hidden(1, 25)
    st = s.resolved_states(1)
    assert len(st) == 30 and st[20:] == [NO_DATA] * 10 and st[19] == UNKNOWN
    assert s.frames_without_position() == list(range(30))
    s.use_end_frames = False                   # without ends: min, no NO_DATA
    assert s.common_length() == 20 and s.data_length(0) == 20


def test_data_shrink_prunes_and_problems_report_gaps():
    s = Session(videos=[VideoEntry("/a", frame_count=40), VideoEntry("/b", frame_count=40)], use_end_frames=True)
    for i in range(2):
        s.set_start(i, 0)
        s.set_end(i, 9)
    s.x_positive = "right"
    s.scale.p1, s.scale.p2, s.scale.mm = (0, 0), (0, 10), 1.0
    label(s, 0, {k: "c" for k in range(10)})
    label(s, 1, {0: "c", 1: "c", 2: "h", 3: "h", 4: "h", 5: "c", 6: "c", 7: "c", 8: "c", 9: "c"})
    label(s, 0, {3: "h", 4: "h"})
    assert s.problems() == ["frames 3–4: not seen in any video (values are bridged)"]
    label(s, 0, {4: "c"})
    assert s.problems() == ["frame 3: not seen in any video (values are bridged)"]
    s.set_end(1, 5)                              # video 1's breath is shorter: L stays 10 (video 0)
    assert s.common_length() == 10 and s.data_length(1) == 10 and max(s.videos[1].clicks) == 9
    assert s.set_video_info(1, 8, 30.0) == 2     # its file is shorter than thought: k = 8, 9 go
    assert s.data_length(1) == 8 and max(s.videos[1].clicks) == 7 and s.videos[1].end == 5


# -- fusion -------------------------------------------------------------------------------------

def _tr(u_w):
    """{video: [(u, w) or None per k]} -> (V, L, 2) tracks with k=0 at (100, 200)."""
    V = len(u_w)
    L = len(next(iter(u_w.values())))
    tr = np.full((V, L, 2), np.nan)
    for i, seq in u_w.items():
        for k, uw in enumerate(seq):
            if uw is not None:
                tr[i, k] = (100 + uw[0], 200 + uw[1])
    return tr


def test_fuse_with_changing_views_and_a_bridged_frame():
    tr = _tr({0: [(0, 0), (2, 1), None, None, (6, 3)],
              1: [(0, 0), None, None, (-4, 5), (-6, 7)]})
    r = fuse(tr, [0.0, 180.0], smoothing=0.0)     # per-frame: one view = its in-plane point
    assert list(r.n_views) == [2, 1, 0, 1, 2] and r.bridged_frames() == [2]
    assert (r.xyz_px[0] == 0).all() and np.isfinite(r.xyz_px).all()
    np.testing.assert_allclose(r.xyz_px[1], [2, 0, 1], atol=1e-12)
    np.testing.assert_allclose(r.xyz_px[3], [4, 0, 5], atol=1e-12)     # 180 deg, u < 0 -> +x
    assert (r.xyz_px[4] == 0).all()                                     # last frame = frame 0 (closed loop)
    # QA: data-term residuals where each video sees the feature (k >= 1); at the seam they carry the mismatch
    np.testing.assert_allclose(r.depth_residual_px[:, 4], [-3, -7])
    np.testing.assert_allclose(r.closure_gap_px, [6, 0, 5], atol=1e-12)  # where the open fit ends
    assert np.isnan(r.depth_residual_px[0, 2:4]).all() and np.isnan(r.lateral_residual_px[:, 0]).all()
    rs = fuse(tr, [0.0, 180.0], smoothing=1e-7)     # light smoothing bridges k = 2 between its neighbours
    assert 2 < rs.xyz_px[2, 0] < 5 and np.isfinite(rs.xyz_px).all()
    # DEFAULT smoothing needs a real breath length (this 5-frame loop is 0.13 s, flattened to ~0): 61 frames,
    # both views blind for frames 10..19 (on the rising slope; at the turnaround the default smoothing of a 2 s
    # breath already flattens seen frames by ~0.4 px), exact picks -> the bridge follows the true path
    L = 61
    ph = 2 * np.pi * np.arange(L) / (L - 1)
    x, z = 8 * (1 - np.cos(ph)) / 2, 20 * (1 - np.cos(ph)) / 2
    seen = [None if 10 <= k <= 19 else (x[k], z[k]) for k in range(L)]
    r = fuse(_tr({0: seen, 1: [None if s is None else (-s[0], s[1]) for s in seen]}), [0.0, 180.0])
    assert r.bridged_frames() == list(range(10, 20)) and r.smoothing == 1e-3
    np.testing.assert_allclose(r.xyz_px[10:20, 0], x[10:20], atol=0.15)     # measured 0.07
    np.testing.assert_allclose(r.xyz_px[10:20, 2], z[10:20], atol=0.3)      # measured 0.19


def _hidden_session():
    """Videos at 0 and 90 deg, L = 9, stride 4; feature moves along +x then out of the 0-deg plane."""
    s = Session(videos=[VideoEntry(f"/v/{a:03d}.mp4", angle_deg=a, start=0, frame_count=9, fps=30.0)
                        for a in (0, 90)], stride=4, x_positive="right")
    for k in range(9):                         # 0 deg: visible 0..4, hidden 5..8
        if k <= 4:
            s.set_click(0, k, 100 + k, 50 + k)
        else:
            s.set_hidden(0, k)
    s.set_click(1, 0, 300, 60)                 # 90 deg: visible only at 0 and from 4 on
    for k in (1, 2, 3):
        s.set_hidden(1, k)
    for k in (4, 8):
        s.set_click(1, k, 300 + k, 60 + k)
    return s


def test_fuse_session_uses_resolved_states():
    s = _hidden_session()
    assert s.required_indices(0) == [0, 4, 5, 6, 7, 8] and s.required_indices(1) == [0, 4, 8]   # 1..3 off-grid
    assert s.complete_videos() == [0, 1]
    r = fuse_session(s, smoothing=0.0, mu=0.0)
    assert list(r.n_views) == [2, 1, 1, 1, 2, 1, 1, 1, 1]
    np.testing.assert_allclose(r.xyz_px[2], [2, 0, 2], atol=1e-12)            # 0 deg alone
    np.testing.assert_allclose(r.xyz_px[6], [0, 6, 6], atol=1e-12)            # 90 deg alone, interpolated
    np.testing.assert_allclose(r.xyz_px[4], [4, 4, 4], atol=1e-12)            # both: least squares
    # an incomplete video without a frame-0 click never fuses, even with include_incomplete
    s.remove_click(1, 0)
    r2 = fuse_session(s, include_incomplete=True)
    assert not r2.used[1] and r2.used[0]
    assert fuse_session(s).used.tolist() == [True, False]


def test_export_hidden_metadata_and_n_views(tmp_path):
    s = _hidden_session()
    s.set_hidden(0, 4)                         # now k = 4 is hidden in video 0 too
    s.set_click(0, 1, 101, 51)
    c, j = export(s, fuse_session(s), tmp_path / "h.csv")
    rows = list(csv.DictReader(c.open()))
    assert [r["n_views"] for r in rows] == ["2", "1", "1", "1", "1", "1", "1", "1", "1"]
    d = json.loads(j.read_text())
    assert d["videos"][0]["hidden"] == [4, 5, 6, 7, 8] and d["videos"][1]["hidden"] == [1, 2, 3]
    assert d["videos"][0]["required_indices"] == [0, 1, 2, 3, 4, 8] and d["videos"][0]["position_frames"] == 4
    assert d["fusion"]["method"] == "smoothed-fit-dead-zone" and "lam = smoothing * fps^4" in d["fusion"]["description"]
    assert d["session"]["videos"][0]["hidden"] == [4, 5, 6, 7, 8]
    s2 = Session.from_dict(d["session"])
    np.testing.assert_allclose(fuse_session(s2).xyz_px, fuse_session(s).xyz_px)
