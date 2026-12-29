import numpy as np

from badminton_analytics.reid_harvest import build_tracklets, conflicts, iou_matrix, mark_clean, pick_crops


def box(cx, top=100, w=60, h=160):
    return [cx - w / 2, top, cx + w / 2, top + h]


def test_two_separate_walkers_make_two_tracklets_that_coexist():
    dets = [([box(100 + 5 * i), box(500 - 5 * i)], [0.9, 0.9]) for i in range(10)]
    ts = build_tracklets(dets)
    assert len(ts) == 2 and all(len(t.samples) == 10 for t in ts)
    assert conflicts(ts) == [(0, 1)]


def test_crossing_players_cut_the_tracklets_instead_of_swapping():
    # two players walk towards each other and pass: while they overlap the links are ambiguous
    dets = []
    for i in range(12):
        dets.append(([box(100 + 40 * i), box(500 - 40 * i)], [0.9, 0.9]))
    ts = build_tracklets(dets)
    # whatever the split, no tracklet may jump from the left-moving track to the right-moving one
    for t in ts:
        xs = [(b[0] + b[2]) / 2 for b in t.boxes]
        d = np.diff(xs)
        assert (d > 0).all() or (d < 0).all()


def test_duplicate_box_on_one_person_is_not_a_conflict():
    dets = [([box(100 + 3 * i), box(104 + 3 * i, h=150)], [0.9, 0.5]) for i in range(8)]
    ts = build_tracklets(dets)
    assert conflicts(ts) == []


def test_missing_sample_ends_tracklet_and_low_conf_boxes_are_ignored():
    dets = [([box(100)], [0.9]), ([box(100)], [0.9]), ([], []), ([box(100)], [0.9]), ([box(100)], [0.2])]
    ts = build_tracklets(dets)
    assert [t.samples for t in ts] == [[0, 1], [3]]


def test_clean_views_reject_overlap_border_and_odd_size():
    dets = []
    for i in range(10):
        b = [box(300)]
        c = [0.9]
        if i == 3:                       # a neighbour overlapping from the side
            b.append(box(330))
            c.append(0.9)
        if i == 5:                       # truncated box
            b[0] = box(300, h=100)
        dets.append((b, c))
    ts = build_tracklets(dets)
    t = max(ts, key=lambda t: len(t.samples))
    mark_clean(ts, dets, (1920, 1080))
    flags = {}
    for u in ts:
        for si, b, g in zip(u.samples, u.boxes, u.clean):
            flags[(si, round(b[0]))] = g
    assert flags[(0, 270)] and flags[(9, 270)]
    assert not flags[(3, 270)] and not flags[(5, 270)]      # overlapped / truncated
    sel = pick_crops(t, k=4, min_gap=2)
    assert len(sel) <= 4 and all(t.clean[i] for i in sel)
    assert all(t.samples[b] - t.samples[a] >= 2 for a, b in zip(sel, sel[1:]))


def test_border_boxes_are_not_clean():
    dets = [([[0, 100, 60, 260]], [0.9])] * 3
    ts = build_tracklets(dets)
    mark_clean(ts, dets, (1920, 1080))
    assert not any(ts[0].clean)


def test_iou_matrix_basic():
    m = iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert np.allclose(m[0], [1, 1 / 3, 0])
