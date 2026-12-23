"""Chapter 38: has a point gone? Rooms and planes whose answers are known, and the rule
of the lab."""

import numpy as np

from recon3d import change as H


def cast(room=(12, 9, 4), eye=(3, 3, 1.5)):
    """A sweep in an empty box, by Open3D's ray caster: directions, rings, ranges,
    eye."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    box = o3d.geometry.TriangleMesh.create_box(*room)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(box))
    el = np.radians(np.linspace(-52, 52, H.RINGS))
    az = -np.pi + (np.arange(H.CELLS) + 0.5) * 2 * np.pi / H.CELLS
    ring, a = (x.ravel() for x in np.meshgrid(np.arange(H.RINGS), az, indexing="ij"))
    e = el[ring]
    d = np.column_stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    eye = np.array(eye, float)
    rays = np.column_stack([np.tile(eye, (len(d), 1)), d]).astype(np.float32)
    return (
        d,
        ring,
        scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().astype(float),
        eye,
    )


def test_room():
    d, ring, t, eye = cast()
    image = H.range_image(eye + t[:, None] * d, ring, eye, np.eye(3))
    pick = np.random.default_rng(0).choice(len(d), 2000, replace=False)
    for at, want in ((0.5 * t, H.THROUGH), (t, H.CONFIRMED), (t + 0.7, H.HIDDEN)):
        q = eye + at[pick, None] * d[pick]
        for a in (H.ask(image, q, both=False), H.ask(image, q), H.ask_four(image, q)):
            assert (a != H.NONE).mean() > 0.9
            assert np.all(a[a != H.NONE] == want)


def test_to_sensor_and_nearest_return():
    az, el, r = H.to_sensor(np.array([[0.0, 2, 0], [0, 2, 2]]), np.zeros(3), np.eye(3))
    np.testing.assert_allclose(np.degrees(az), [90, 90])
    np.testing.assert_allclose(np.degrees(el), [0, 45])
    np.testing.assert_allclose(r, [2, np.sqrt(8)])
    image = H.range_image(
        np.array([[5.0, 0, 0], [3, 0.01, 0], [8, 0, 0]]),
        np.array([7, 7, 7]),
        np.zeros(3),
        np.eye(3),
    )
    assert np.isfinite(image["near"]).sum() == 1
    assert abs(np.nanmin(image["near"]) - np.hypot(3, 0.01)) < 1e-12


def plane_answers(anywhere):
    """False "through" per rule for points on 60 planes: at the azimuth of the beams, or
    anywhere between them. Each ring fires at its own place within the cells."""
    rng = np.random.default_rng(38)
    step = 2 * np.pi / H.CELLS
    el = np.radians(np.linspace(-52, 52, H.RINGS))
    middle = -np.pi + (np.arange(H.CELLS) + 0.5) * step
    ring = np.repeat(np.arange(H.RINGS), H.CELLS)
    point = lambda e, a: np.column_stack(
        [np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]
    )
    accused = np.zeros(3, int)
    for _ in range(60):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        c = rng.uniform(1, 10)
        phase = rng.uniform(-0.49, 0.49, H.RINGS) * step * anywhere
        d = point(el[ring], np.tile(middle, H.RINGS) + phase[ring])
        ends = d @ n > 1e-3
        p = d[ends] * (c / (d[ends] @ n))[:, None]
        image = H.range_image(p, ring[ends], np.zeros(3), np.eye(3))
        a = middle[rng.integers(0, H.CELLS, 4000)]
        a = a + rng.uniform(-0.5, 0.5, 4000) * step * anywhere
        q = point(rng.uniform(-0.9, 0.9, 4000), a)
        q = q[q @ n > c / 30]
        q = q * (c / (q @ n))[:, None]
        answers = H.ask(image, q, both=False), H.ask(image, q), H.ask_four(image, q)
        accused += [np.sum(a == H.THROUGH) for a in answers]
    return accused


def test_two_rings_never_see_through_a_plane_at_their_own_azimuth():
    one, both, four = plane_answers(anywhere=False)
    assert one > 100
    assert both == four == 0


def test_only_four_beams_never_see_through_a_plane():
    """Beside the azimuth of the beams both rings can end beyond a point of a plane that
    they meet at a flat angle. Four beams with the point among them cannot."""
    one, both, four = plane_answers(anywhere=True)
    assert one > both > 20
    assert four == 0


def test_four_beams_see_through_a_gap_only_with_every_beam():
    """A wall at 10 m, a point at 5 m in front of it: through. If the ring above in the
    next column stops at the point, confirmed; if it came back empty, no answer."""
    step, ring = 2 * np.pi / H.CELLS, np.array([30, 30, 31, 31])
    az, el = np.array([0.5, 1.5, 0.5, 1.5]) * step, np.radians([-1, -1, 1, 1])
    d = np.column_stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    q = 5 * np.array([[np.cos(0.7 * step), np.sin(0.7 * step), -np.sin(np.radians(0.9))]])
    for last, want in ((10, H.THROUGH), (5, H.CONFIRMED), (None, H.NONE)):
        p = d * np.array([10, 10, 10, last or 10])[:, None]
        n = 4 if last else 3
        image = H.range_image(p[:n], ring[:n], np.zeros(3), np.eye(3))
        assert H.ask(image, q)[0] == H.THROUGH
        assert H.ask_four(image, q)[0] == want


def test_agrees_with_the_lab():
    """With one beam the answers are those of labs/ch38/change.py."""
    from labs.ch38 import change as lab

    d, ring, t, eye = cast()
    rng = np.random.default_rng(1)
    keep = rng.random(len(d)) < 0.8  # with holes in the image
    p, ring = eye + t[keep, None] * d[keep], ring[keep]
    q = rng.uniform([0, 0, 0], [12, 9, 4], (5000, 3))
    ours = H.ask(H.range_image(p, ring, eye, np.eye(3)), q, both=False)
    theirs = lab.classify(lab.range_image(p, eye, np.eye(3)), ring, q, eye, np.eye(3))
    assert np.mean(ours == theirs) > 0.999


def test_walker():
    p, hit = H.add_walker(
        np.array([[8.0, 0, -1], [8, 3, -1], [8, 0, 3]]),
        np.zeros((3, 3)),
        np.array([4.0, 0]),
    )
    assert hit.tolist() == [True, False, False]
    np.testing.assert_allclose(p[0], [3.7, 0, -0.4625])
    np.testing.assert_allclose(p[1:], [[8, 3, -1], [8, 0, 3]])


def test_rule():
    through, confirmed = np.array([1, 2, 2, 5]), np.array([0, 2, 3, 0])
    assert H.gone(through, confirmed).tolist() == [False, True, False, True]


def test_block_errors_know_about_clumps():
    """Shares that vary from block to block: the block error must exceed the naive one
    and match the spread over repeated draws."""
    rng = np.random.default_rng(2)

    def draw():
        xy = rng.uniform(0, 50, (20_000, 2))
        level = rng.beta(1, 9, (10, 10))
        i = (xy // 5).astype(int)
        return H.by_block(xy, rng.random(len(xy)) < level[i[:, 0], i[:, 1]])

    out = [H.difference(draw(), draw(), 400) for _ in range(60)]
    spread, claimed = np.std([d for d, _, _ in out]), np.mean([s for _, s, _ in out])
    assert 0.7 < claimed / spread < 1.4
    assert claimed > 3 * np.sqrt(2 * 0.1 * 0.9 / 20_000)
