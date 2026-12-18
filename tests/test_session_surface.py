"""Session additions for the "surface" workflow: skin profiles and pins, origin, volume / skin settings,
schema version 3, and the invalidation rules shared with clicks."""
import json

import pytest

from pigmotion.session import (SCHEMA_VERSION, Session, SkinSettings, Stage, VideoEntry, VolumeSettings)

LINE = [(100.0, 300.0), (400.0, 310.5), (900.0, 295.0)]


def make(n=2, fcs=(50, 60), starts=(0, 0)):
    s = Session(videos=[VideoEntry(path=f"/x/{20 * i:03d}_v.mp4", angle_deg=20.0 * i, frame_count=fcs[i], fps=30.0)
                        for i in range(n)], workflow="surface")
    for i in range(n):
        s.set_start(i, starts[i])
    return s


def shifted(dy):
    return [(x, y + dy) for x, y in LINE]


def test_stage_members_added_not_reordered():
    assert [m.value for m in Stage][:8] == ["import", "start", "end", "click", "orient", "scale", "width", "export"]
    assert {Stage.SEGMENT.value, Stage.ORIGIN.value, Stage.VOLUME.value} == {"segment", "origin", "volume"}


def test_defaults():
    s = Session()
    assert s.workflow == "motion" and s.origin is None
    assert s.volume == VolumeSettings(c_above_m_s=1480.0, c_below_m_s=1540.0, voxel_mm=1.0, half_width_mm=None,
                                      depth_mm=142.0, below_mm=0.0, aperture_mm=None)
    assert isinstance(s.skin, SkinSettings)
    assert VideoEntry(path="/a").profiles == {} and VideoEntry(path="/a").pinned == set()


def test_set_get_remove_profile():
    s = make()
    assert s.common_length() == 50
    s.set_profile(0, 3, [(900, 295), (100, 300), (400.0, 310.5)])            # sorted by x on the way in
    assert s.get_profile(0, 3) == LINE and s.videos[0].pinned == set()
    got = s.get_profile(0, 3)
    got.append((1.0, 1.0))                                                    # a copy, not the stored list
    assert s.get_profile(0, 3) == LINE
    assert s.get_profile(0, 4) is None
    s.set_profile(0, 3, LINE, pinned=True)
    assert s.videos[0].pinned == {3}
    s.set_profile(0, 3, shifted(2), pinned=False)                             # an auto re-detect unpins
    assert s.videos[0].pinned == set() and s.get_profile(0, 3) == shifted(2)
    s.set_profile(0, 3, LINE, pinned=True)
    assert s.remove_profile(0, 3) is True and s.remove_profile(0, 3) is False
    assert s.videos[0].profiles == {} and s.videos[0].pinned == set()


@pytest.mark.parametrize("pts", [
    [], [(1.0, 2.0)], [(1.0, 2.0), (1.0, 3.0)], [(1.0, 2.0), (2.0, float("nan"))], [(1.0, 2.0), (float("inf"), 3.0)],
    [(1.0, 2.0), (2.0,)], "ab",
])
def test_set_profile_rejects(pts):
    s = make()
    with pytest.raises(ValueError):
        s.set_profile(0, 0, pts)
    assert s.videos[0].profiles == {}


def test_set_profile_index_checks():
    s = make()
    with pytest.raises(IndexError):
        s.set_profile(0, 50, LINE)
    with pytest.raises(IndexError):
        s.set_profile(0, -1, LINE)
    u = Session(videos=[VideoEntry(path="/x/a.mp4", frame_count=10)])
    with pytest.raises(ValueError):
        u.set_profile(0, 0, LINE)                                             # no start frame yet


def test_progress_and_clear():
    s = make(fcs=(4, 6))                                                      # L = 4
    assert s.segment_progress() == (0, 8) and s.unsegmented(0) == [0, 1, 2, 3]
    assert not s.is_segmented(0) and s.segmented_videos() == []
    for k in range(4):
        s.set_profile(0, k, LINE, pinned=(k == 2))
    s.set_profile(1, 1, LINE)
    assert s.is_segmented(0) and s.segmented_videos() == [0]
    assert s.unsegmented(1) == [0, 2, 3] and s.segment_progress() == (5, 8)
    assert s.clear_profiles(0, keep_pinned=True) == 3
    assert sorted(s.videos[0].profiles) == [2] and s.videos[0].pinned == {2}
    assert s.clear_profiles() == 2
    assert all(v.profiles == {} and v.pinned == set() for v in s.videos)
    u = Session(videos=[VideoEntry(path="/x/a.mp4", frame_count=10)])
    assert u.segment_progress() == (0, 0) and u.unsegmented(0) == [] and not u.is_segmented(0)


def test_start_change_clears_profiles_and_counts_pins():
    s = make()
    for k in range(5):
        s.set_profile(0, k, LINE, pinned=(k < 2))
    s.set_profile(1, 0, LINE, pinned=True)
    assert s.clicks_cleared_by_start(0, 3) == 2                               # dry run: pinned only
    assert len(s.videos[0].profiles) == 5
    assert s.set_start(0, 0) == 0 and len(s.videos[0].profiles) == 5          # unchanged start: nothing
    assert s.set_start(0, 3) == 2
    assert s.videos[0].profiles == {} and s.videos[0].pinned == set()
    assert s.videos[1].profiles == {0: LINE} and s.videos[1].pinned == {0}    # other video untouched


def test_shorter_length_drops_profiles_beyond_it():
    s = make(fcs=(50, 60))                                                    # L = 50
    for k in (0, 10, 30, 49):
        s.set_profile(0, k, LINE, pinned=(k in (30, 49)))
        s.set_profile(1, k, LINE)
    s.set_profile(1, 45, LINE, pinned=True)
    assert s.set_use_end_frames(True) == 0
    assert s.common_length() is None and len(s.videos[0].profiles) == 4       # undetermined: nothing pruned
    assert s.set_end(1, 39) == 0                                              # video 0 has no end yet
    assert s.clicks_cleared_by_length(i=0, end=29) == 2                       # dry run: L -> 40, pinned 49 and 45
    assert len(s.videos[0].profiles) == 4 and len(s.videos[1].profiles) == 5
    assert s.set_end(0, 29) == 2
    assert s.common_length() == 40
    assert sorted(s.videos[0].profiles) == [0, 10, 30] and s.videos[0].pinned == {30}
    assert sorted(s.videos[1].profiles) == [0, 10, 30] and s.videos[1].pinned == set()
    assert s.set_end(1, 5) == 1 and s.common_length() == 30                   # pinned 30 of video 0; auto not counted
    assert sorted(s.videos[1].profiles) == [0, 10] and sorted(s.videos[0].profiles) == [0, 10]
    assert s.videos[0].pinned == set()


def test_set_video_info_and_remove_video():
    s = make(fcs=(50, 60), starts=(5, 0))                                     # L = 45
    for k in (0, 20, 44):
        s.set_profile(0, k, LINE, pinned=True)
        s.set_profile(1, k, LINE, pinned=(k == 44))
    assert s.set_video_info(0, 30, 30.0) == 2                                 # L -> 25: k = 44 pinned in both
    assert sorted(s.videos[0].profiles) == [0, 20] and sorted(s.videos[1].profiles) == [0, 20]
    assert s.set_video_info(0, 4, 30.0) == 2                                  # start 5 no longer exists
    assert s.videos[0].start is None and s.videos[0].profiles == {} and s.videos[0].pinned == set()
    t = make(fcs=(50, 20))                                                    # L = 20; video 1 limits
    t.set_profile(0, 3, LINE, pinned=True)
    t.set_profile(1, 3, LINE, pinned=True)
    t.set_profile(1, 4, LINE)
    assert t.remove_video(1) == 1                                             # its pinned profile; auto not counted
    assert t.videos[0].profiles == {3: LINE}


def test_motion_labels_and_profiles_are_independent():
    s = make()
    s.set_profile(0, 2, LINE, pinned=True)
    s.set_click(0, 2, 5.0, 6.0)
    s.set_hidden(0, 3)
    assert s.clear_clicks() == 2 and s.get_profile(0, 2) == LINE
    s.set_click(0, 2, 5.0, 6.0)
    assert s.clear_profiles() == 1 and s.videos[0].clicks == {2: (5.0, 6.0)}


def test_origin():
    s = make()
    s.set_origin((720, 650.5))
    assert s.origin == (720.0, 650.5)
    with pytest.raises(ValueError):
        s.set_origin((float("nan"), 1.0))
    assert s.origin == (720.0, 650.5)
    s.set_origin(None)
    assert s.origin is None


def test_problems_surface():
    s = make(fcs=(3, 4))
    p = s.problems()
    assert "000_v.mp4: 3 frames without a skin line" in p and "020_v.mp4: 3 frames without a skin line" in p
    assert "origin not set" in p and "image-right direction not labelled" in p
    assert any(q.startswith("scale not set") for q in p)
    assert not any("unlabelled" in q or "not seen" in q for q in p)           # clicks play no part
    for i in range(2):
        for k in range(3):
            s.set_profile(i, k, LINE)
    s.set_origin((500.0, 600.0))
    s.x_positive = "right"
    s.scale.p1, s.scale.p2, s.scale.mm = (0.0, 0.0), (0.0, 100.0), 20.0
    assert s.problems() == []
    s.volume.aperture_mm = 400.0                                              # >= 2 * depth_mm
    assert len(s.problems()) == 1 and s.problems()[0].startswith("volume settings:")
    s.volume.aperture_mm = None
    s.set_start(1, None)
    assert s.problems() == ["020_v.mp4: no start frame"]
    assert Session(workflow="surface").problems() == ["no videos"]


def test_problems_motion_unchanged_by_surface_fields():
    s = make(fcs=(3, 4))
    s.workflow = "motion"
    before = s.problems()
    assert "000_v.mp4: 3 frames unlabelled" in before and not any("skin" in q or "origin" in q for q in before)
    s.set_profile(0, 0, LINE)
    s.set_origin((1.0, 2.0))
    assert s.problems() == before
    assert any(q == "scale not set (mm columns will be omitted)" for q in before)


def test_round_trip(tmp_path):
    s = make()
    s.set_profile(0, 0, LINE, pinned=True)
    s.set_profile(0, 7, shifted(1.25))
    s.set_profile(1, 49, shifted(-3))
    s.set_origin((719.5, 640.25))
    s.volume = VolumeSettings(c_above_m_s=1500.0, c_below_m_s=1580.0, voxel_mm=0.5, half_width_mm=45.0,
                              depth_mm=142.0, below_mm=10.0, aperture_mm=120.0)
    s.skin = SkinSettings(band_px=25.0, smooth_px=0.0, min_contrast=20.0, col_step_px=8, thickness_px=30.0,
                          max_slope=0.8, tol_px=0.5)
    s.stage = Stage.SEGMENT
    s.x_positive = "left"
    p = tmp_path / "a.session.json"
    s.save(p)
    d = json.loads(p.read_text())
    assert d["version"] == SCHEMA_VERSION == 3 and d["workflow"] == "surface"
    assert d["videos"][0]["profiles"]["7"] == [list(q) for q in shifted(1.25)] and d["videos"][0]["pinned"] == [0]
    t = Session.load(p)
    assert t.to_dict() == s.to_dict()
    assert t.workflow == "surface" and t.stage is Stage.SEGMENT and t.origin == (719.5, 640.25)
    assert t.volume == s.volume and t.skin == s.skin
    assert t.videos[0].profiles == {0: LINE, 7: shifted(1.25)} and t.videos[0].pinned == {0}
    assert t.videos[1].profiles == {49: shifted(-3)} and t.videos[1].pinned == set()
    assert isinstance(t.videos[0].profiles[0][0], tuple)


@pytest.mark.parametrize("version", [1, 2])
def test_older_files_load_as_motion(version):
    s = make()
    s.workflow = "motion"
    s.set_click(0, 1, 3.0, 4.0)
    d = s.to_dict()
    d["version"] = version
    for key in ("workflow", "origin", "volume", "skin"):
        del d[key]
    for vd in d["videos"]:
        del vd["profiles"], vd["pinned"]
    t = Session.from_dict(d)
    assert t.workflow == "motion" and t.origin is None
    assert t.volume == VolumeSettings() and t.skin == SkinSettings()
    assert t.videos[0].clicks == {1: (3.0, 4.0)} and t.videos[0].profiles == {} and t.videos[0].pinned == set()
    assert t.to_dict()["version"] == 2     # a motion session stays readable by version-2 builds
    t.workflow = "surface"
    assert t.to_dict()["version"] == 3


def test_load_prunes_profiles_beyond_known_frame_counts():
    s = make()
    s.set_profile(0, 40, LINE, pinned=True)
    d = s.to_dict()
    d["videos"][0]["frame_count"] = 30                                        # file got shorter since
    t = Session.from_dict(d)
    assert t.videos[0].profiles == {} and t.videos[0].pinned == set()


def _bad(mutate):
    s = make()
    s.set_profile(0, 0, LINE, pinned=True)
    d = s.to_dict()
    mutate(d)
    return d


@pytest.mark.parametrize("mutate", [
    lambda d: d.update(workflow="other"),
    lambda d: d.update(origin=[1.0]),
    lambda d: d.update(origin=[1.0, "x"]),
    lambda d: d.update(volume=[1, 2]),
    lambda d: d["volume"].update(c_above_m_s=-1.0),
    lambda d: d["volume"].update(c_below_m_s="fast"),
    lambda d: d["volume"].update(voxel_mm=0.0),
    lambda d: d["volume"].update(depth_mm=0.0),
    lambda d: d["volume"].update(below_mm=-1.0),
    lambda d: d["volume"].update(half_width_mm=-5.0),
    lambda d: d["volume"].update(aperture_mm=0.0),
    lambda d: d["volume"].update(aperture_mm=284.0),                          # must be < 2 * depth_mm
    lambda d: d["skin"].update(band_px=0),
    lambda d: d["skin"].update(col_step_px=2.5),
    lambda d: d["skin"].update(smooth_px=-1),
    lambda d: d["videos"][0].update(profiles=[1, 2]),
    lambda d: d["videos"][0]["profiles"].update({"0": [[1.0, 2.0]]}),
    lambda d: d["videos"][0]["profiles"].update({"0": [[1.0, 2.0], [1.0, 3.0]]}),
    lambda d: d["videos"][0]["profiles"].update({"0": [[1.0, 2.0], [2.0, None]]}),
    lambda d: d["videos"][0]["profiles"].update({"0": "line"}),
    lambda d: d["videos"][0]["profiles"].update({"-2": [[1.0, 2.0], [2.0, 3.0]]}),
    lambda d: d["videos"][0]["profiles"].update({"x": [[1.0, 2.0], [2.0, 3.0]]}),
    lambda d: d["videos"][0].update(pinned=[0, 9]),                           # 9 has no profile
    lambda d: d["videos"][0].update(pinned="0"),
    lambda d: d["videos"][0].update(pinned=[0.5]),
])
def test_malformed_surface_content(mutate):
    with pytest.raises(ValueError):
        Session.from_dict(_bad(mutate))


def test_unknown_setting_keys_are_ignored():
    d = _bad(lambda d: (d["volume"].update(future_option=1), d["skin"].update(other=2)))
    t = Session.from_dict(d)
    assert t.volume == VolumeSettings() and t.skin == SkinSettings()


def test_settings_validate():
    VolumeSettings().validate()
    SkinSettings().validate()
    VolumeSettings(aperture_mm=283.9).validate()
    for bad in (VolumeSettings(aperture_mm=284.0), VolumeSettings(voxel_mm=float("nan")),
                VolumeSettings(c_above_m_s=True), SkinSettings(tol_px=0.0), SkinSettings(max_slope=-1.0)):
        with pytest.raises(ValueError):
            bad.validate()
