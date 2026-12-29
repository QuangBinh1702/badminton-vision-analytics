"""The court follows a camera that is moved without a cut, and is dropped while it looks elsewhere."""
import cv2
import numpy as np

from badminton_analytics.court import LINES, CameraFollower, Court

CORNERS_IMG = [[700, 400], [1220, 400], [1500, 950], [420, 950]]


def test_oblique_yellow_court_with_adjacent_lines_and_faint_far_end():
    # Low club camera: the left doubles sideline is only 15.5 degrees from
    # horizontal and the near-left corner lies outside the picture.
    court = Court.coerce([[500, 224], [787, 246], [838, 499], [-7, 365]])
    img = np.full((540, 960, 3), (105, 150, 70), np.uint8)
    yellow = (65, 215, 205)
    for i, line in enumerate(LINES):
        a, b = np.rint(court.to_image(line)).astype(int)
        cv2.line(img, a, b, (131, 180, 105) if i in (0, 2, 4) else yellow, 2, cv2.LINE_AA)
    cv2.line(img, (0, 135), (950, 180), (240, 240, 240), 2)
    cv2.line(img, (0, 270), (435, 218), yellow, 2)
    cv2.line(img, (0, 310), (440, 221), yellow, 2)
    cv2.rectangle(img, (472, 153), (522, 351), (30, 30, 30), -1)

    found, fit = Court.detect([img])
    assert fit > 0.82
    assert np.allclose(found.corners, court.corners, atol=15)
    points = [[3.05, 6.7], [0, 8.68], [6.1, 4.72]]
    assert np.allclose(found.to_image(points), court.to_image(points), atol=6)


def _hall():
    rng = np.random.default_rng(1)
    img = np.full((1080, 1920, 3), (90, 120, 40), np.uint8)
    for _ in range(250):                             # a wall with posters, windows, ...
        x, y = rng.integers(0, 1900), rng.integers(0, 330)
        cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(8, 60)), int(y + rng.integers(8, 40))), rng.integers(0, 130, 3).tolist(), -1)
    court = Court.coerce(CORNERS_IMG)
    for a, b in LINES:
        p = court.to_image([a, b]).astype(int)
        cv2.line(img, tuple(map(int, p[0])), tuple(map(int, p[1])), (245, 245, 245), 4, cv2.LINE_AA)
    return img, court


def test_court_follows_a_nudged_camera():
    img, court = _hall()
    f = CameraFollower()
    assert f.check(img, court) == "same" and f.check(img, court) == "same"
    c, s = np.cos(0.02), np.sin(0.02)
    M = np.array([[1.06 * c, -1.06 * s, -70], [1.06 * s, 1.06 * c, -45], [0, 0, 1.0]])
    moved = f.check(cv2.warpPerspective(img, M, (1920, 1080), borderMode=cv2.BORDER_REFLECT), court)
    assert isinstance(moved, Court)
    want = cv2.perspectiveTransform(np.float64(CORNERS_IMG).reshape(-1, 1, 2), M).reshape(-1, 2)
    assert np.abs(np.array(moved.corners) - want).max() < 4


def test_court_is_lost_and_found_again():
    img, court = _hall()
    f = CameraFollower()
    f.check(img, court)
    other = np.random.default_rng(5).integers(40, 90, (1080, 1920, 3)).astype(np.uint8)
    assert [f.check(other, court) for _ in range(3)] == ["same", "same", "lost"]
    gone = court.fresh()
    gone.hidden = True
    assert f.check(other, gone) == "same"
    back = f.check(img, gone)
    assert isinstance(back, Court) and not back.hidden
    assert np.abs(np.array(back.corners) - CORNERS_IMG).max() < 3


def test_player_walking_past_the_lens_changes_nothing():
    img, court = _hall()
    f = CameraFollower()
    f.check(img, court)
    near = img.copy()
    near[200:1080, 600:1000] = (30, 30, 30)
    assert all(f.check(near, court) == "same" for _ in range(5))
