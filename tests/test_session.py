import json
import shutil

import pytest

from pigmotion.session import Session, Stage, VideoEntry, parse_leading_number, sort_video_paths


def make(n=3, fcs=(100, 90, 120)):
    return Session(videos=[VideoEntry(path=f"/x/v{i}.mp4", frame_count=fcs[i], fps=30.0) for i in range(n)])


def test_parse_and_sort():
    assert parse_leading_number("/a/020_cropped.mp4") == 20.0
    assert parse_leading_number("12.5deg.mp4") == 12.5
    assert parse_leading_number("cropped_020.mp4") is None
    assert sort_video_paths(["/a/100_x.mp4", "/a/020_x.mp4", "/a/b.mp4", "/a/000_x.mp4"]) == [
        "/a/000_x.mp4", "/a/020_x.mp4", "/a/100_x.mp4", "/a/b.mp4"]


def test_angle_assignment(tmp_path):
    names = ["160_c.mp4", "000_c.mp4", "020_c.mp4", "040_c.mp4"]
    s = Session.from_paths([tmp_path / n for n in names])
    assert [v.angle_deg for v in s.videos] == [0, 20, 40, 160]
    assert s.angle_mode == "filename"
    s.set_fixed_spacing(15)
    assert [v.angle_deg for v in s.videos] == [0, 15, 30, 45] and s.angle_mode == "fixed"
    s.set_angle(2, 33)
    assert s.videos[2].angle_deg == 33 and s.angle_mode == "custom"

    u = Session.from_paths([tmp_path / n for n in ["020_a.mp4", "000_a.mp4", "040_a.mp4"]])
    assert u.spacing_deg == 20.0
    s2 = Session.from_paths([tmp_path / n for n in ["b.mp4", "a.mp4", "c.mp4"]])
    assert [v.angle_deg for v in s2.videos] == [0, 60, 120]  # 180/N default
    assert [v.name for v in s2.videos] == ["a.mp4", "b.mp4", "c.mp4"]


def test_reference_and_axes():
    s = make()
    for i, a in enumerate([350.0, 20.0, 90.0]):
        s.videos[i].angle_deg = a
    assert s.reference_video_index() == 0
    assert s.x_sign == 1
    s.x_positive = "left"
    assert s.x_sign == -1
    assert s.lateral_axis(2) == pytest.approx((0, 1))
    s.flip_y = True
    assert s.lateral_axis(2) == pytest.approx((0, -1))
    assert s.lateral_axis(1) == pytest.approx((0.9396926208, -0.3420201433))   # cos 20, -sin 20


def test_common_length_without_ends():
    s = make()
    assert s.common_length() is None
    s.set_start(0, 10)
    s.set_start(1, 5)
    assert s.common_length() is None
    s.set_start(2, 40)
    assert [s.available_length(i) for i in range(3)] == [90, 85, 80]
    assert s.common_length() == 80 and s.limiting_videos() == [2]
    assert s.video_frame(1, 79) == 84


def test_common_length_with_ends():
    s = make()
    for i, (a, b) in enumerate([(10, 60), (5, 70), (40, 119)]):
        s.set_start(i, a)
        s.set_end(i, b)
    assert s.common_length() == 80  # ends ignored until enabled
    s.set_use_end_frames(True)
    assert [s.available_length(i) for i in range(3)] == [51, 66, 80]
    assert s.common_length() == 80 and s.limiting_videos() == [2]   # ends: the longest marked breath
    s.set_end(2, 100)
    assert s.common_length() == 66 and s.limiting_videos() == [1]
    s.set_end(1, None)
    assert s.common_length() is None


def test_frame_validation():
    s = make()
    with pytest.raises(ValueError):
        s.set_start(0, 100)
    s.set_start(0, 10)
    with pytest.raises(ValueError):
        s.set_end(0, 5)
    s.set_end(0, 20)
    s.set_use_end_frames(True)
    with pytest.raises(ValueError):          # ends in use: start may not pass the end
        s.set_start(0, 25)
    assert (s.videos[0].start, s.videos[0].end) == (10, 20)
    s.set_use_end_frames(False)
    s.set_start(0, 25)                       # ends off: the stale end is dropped instead (A2)
    assert (s.videos[0].start, s.videos[0].end) == (25, None)
    assert s.clicks_cleared_by_start(0, 30) == 0
    with pytest.raises(ValueError):
        s.set_stride(0)


def test_required_indices():
    s = Session(videos=[VideoEntry("/a", start=0, frame_count=10)])
    assert s.required_indices() == list(range(10))
    s.set_stride(4)
    assert s.required_indices() == [0, 4, 8, 9]
    s.set_stride(3)
    assert s.required_indices() == [0, 3, 6, 9]
    s.set_stride(50)
    assert s.required_indices() == [0, 9]
    assert Session(videos=[VideoEntry("/a", start=9, frame_count=10)]).required_indices() == [0]


def test_progress_and_invalidation():
    s = make()
    for i, a in enumerate([10, 5, 40]):
        s.set_start(i, a)
    s.set_stride(10)
    req = s.required_indices()
    assert req == [0, 10, 20, 30, 40, 50, 60, 70, 79]
    assert s.click_progress() == (0, 27)
    for k in req:
        s.set_click(0, k, k, k)
    s.set_click(1, 0, 1, 1)
    s.set_click(1, 5, 1, 1)          # off-stride extra click is allowed and kept
    assert s.complete_videos() == [0]
    assert s.click_progress() == (10, 27)
    assert s.missing_clicks(1)[:2] == [10, 20]
    assert s.next_missing(1) == 10 and s.next_missing(1, after=75) == 79
    with pytest.raises(IndexError):
        s.set_click(0, 80, 0, 0)

    s.set_stride(5)                  # stride change clears nothing
    assert len(s.videos[1].clicks) == 2 and 5 not in s.missing_clicks(1)
    s.set_stride(10)

    # start change clears that video only; same value is a no-op
    assert s.set_start(1, 5) == 0
    assert s.clicks_cleared_by_start(1, 6) == 2 and len(s.videos[1].clicks) == 2  # dry run
    assert s.set_start(1, 6) == 2 and s.videos[1].clicks == {}
    assert len(s.videos[0].clicks) == 9

    # shortening L drops clicks with k >= L everywhere
    for i in range(3):
        s.set_end(i, s.videos[i].start + 60)
    assert s.clicks_cleared_by_length(use_end_frames=True) == 2
    assert s.set_use_end_frames(True) == 2      # k=70, 79 dropped from video 0
    assert s.common_length() == 61 and max(s.videos[0].clicks) == 60
    assert s.missing_clicks(0) == []             # 60 is now the last index and was clicked
    assert s.clicks_cleared_by_length(0, 40) == 0  # longest crop: others keep L = 61, video 0's file goes on
    assert s.clicks_cleared_by_length(None, None, use_end_frames=False) == 0
    # start change that shrinks L also prunes other videos
    s.set_use_end_frames(False)
    assert s.set_start(2, 70) == 2 and s.common_length() == 50  # video 0 loses k=50, 60


def test_problems():
    s = make(1, (10,))
    p = s.problems()
    assert any("start" in x for x in p) and any("image-right" in x for x in p)
    s.set_start(0, 0)
    s.x_positive = "right"
    s.scale.p1, s.scale.p2, s.scale.mm = (0, 0), (3, 4), 10
    assert s.scale.mm_per_px == 2.0
    assert s.problems() == ["v0.mp4: 10 frames unlabelled"]


def test_json_roundtrip(tmp_path):
    vids = tmp_path / "data"
    vids.mkdir()
    for n in ["000_a.mp4", "020_a.mp4"]:
        (vids / n).write_bytes(b"")
    s = Session.from_paths(sorted(vids.iterdir()))
    s.set_video_info(0, 100, 30.0)
    s.set_video_info(1, 90, 29.97)
    s.set_start(0, 3)
    s.set_start(1, 4)
    s.set_end(0, 50)
    s.set_stride(2)
    s.set_click(0, 0, 1.5, 2.25)
    s.set_click(1, 7, 10, 20)
    s.x_positive = "left"
    s.flip_y = True
    s.scale.p1, s.scale.p2, s.scale.mm, s.scale.video_index, s.scale.frame = (1, 2), (3, 4), 5.0, 0, 3
    s.stage = Stage.CLICK
    p = tmp_path / "sess" / "a.session.json"
    p.parent.mkdir()
    s.save(p)
    assert json.loads(p.read_text())["version"] == 2   # 2 added "hidden"; only surface sessions are written as 3
    assert [f.name for f in p.parent.iterdir()] == ["a.session.json"]  # no temp left behind
    assert Session.load(p) == s

    # moved project: absolute paths gone, relative paths resolve
    moved = tmp_path / "moved"
    moved.mkdir()
    shutil.move(str(tmp_path / "sess"), moved / "sess")
    shutil.move(str(vids), moved / "data")
    s2 = Session.load(moved / "sess" / "a.session.json")
    assert s2.missing_files() == []
    assert s2.videos[0].path == str((moved / "data" / "000_a.mp4").resolve())

    d = s.to_dict()
    d["version"] = 99
    with pytest.raises(ValueError):
        Session.from_dict(d)


def test_add_and_remove_videos_never_move_existing_angles(tmp_path):
    s = Session()
    assert s.add_videos([tmp_path / "040_c.mp4", tmp_path / "000_c.mp4"]) == [0, 1]
    assert [v.angle_deg for v in s.videos] == [0, 40] and s.angle_mode == "filename"
    s.videos[0].start = 3
    s.videos[0].frame_count = 50
    assert s.add_videos([tmp_path / "020_c.mp4", tmp_path / "000_c.mp4"]) == [1]   # duplicate skipped
    assert [v.angle_deg for v in s.videos] == [0, 20, 40] and s.videos[0].start == 3
    assert s.angle_mode == "filename"
    # filename angle colliding with an existing one -> largest so far + spacing (spacing 40 from the first add)
    s.add_videos([tmp_path / "020_d.mp4"])
    assert [v.name for v in s.videos] == ["000_c.mp4", "020_c.mp4", "020_d.mp4", "040_c.mp4"]
    assert [v.angle_deg for v in s.videos] == [0, 20, 80, 40] and s.angle_mode == "custom"
    s.add_videos([tmp_path / "zzz.mp4"])                       # no number -> 80 + 40
    assert [v.angle_deg for v in s.videos] == [0, 20, 80, 40, 120]
    s.scale.video_index = 3                                    # 040_c
    assert s.remove_video(1) == 0
    assert [v.name for v in s.videos] == ["000_c.mp4", "020_d.mp4", "040_c.mp4", "zzz.mp4"]
    assert [v.angle_deg for v in s.videos] == [0, 80, 40, 120] and s.scale.video_index == 2


def test_fixed_spacing_remove_keeps_angles_and_mode_downgrades(tmp_path):
    s = Session.from_paths([tmp_path / n for n in ("a.mp4", "b.mp4", "c.mp4")], spacing_deg=20)
    assert [v.angle_deg for v in s.videos] == [0, 20, 40] and s.angle_mode == "fixed"
    s.videos[2].clicks = {0: (1.0, 1.0)}
    assert s.angles_changed_by(lambda t: t.remove_video(1)) == []
    s.remove_video(1)
    assert [v.angle_deg for v in s.videos] == [0, 40] and s.angle_mode == "custom"
    assert s.angles_changed_by(lambda t: t.set_fixed_spacing(20)) == [1]   # explicit re-space would move c


def test_remove_shorter_video_does_not_prune_and_add_keeps_clicks(tmp_path):
    s = Session(videos=[VideoEntry(path=str(tmp_path / "v0.mp4"), frame_count=100, fps=30.0)])
    s.set_start(0, 0)
    for k in range(60):
        s.set_click(0, k, 1.0, 1.0)
    assert s.add_videos([tmp_path / "v1.mp4"]) == [1]
    s.set_video_info(1, 30, 30.0)
    assert len(s.videos[0].clicks) == 60                        # v1 has no start yet: L undetermined
    s.set_start(1, 0)                                           # L 100 -> 30: k >= 30 dropped
    assert sorted(s.videos[0].clicks) == list(range(30))
    assert s.remove_video(1) == 0 and s.common_length() == 100  # removing the short one prunes nothing more
    assert sorted(s.videos[0].clicks) == list(range(30))
