import math
import os
import sys

import numpy as np
import pytest
import trimesh

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import insolation  # noqa: E402


def test_trapezoid_weights_sum_to_duration():
    t = np.array([0.0, 10.0, 30.0, 60.0])
    w = insolation.trapezoid_weights(t)
    assert w.sum() == pytest.approx(60.0)
    assert w.tolist() == [5.0, 15.0, 25.0, 15.0]


def test_sphere_lambert_cosine():
    mesh = trimesh.creation.icosphere(subdivisions=3)
    times = np.linspace(0, 3600, 7)
    s = np.array([1.0, 0.0, 0.0])
    res = insolation.compute_insolation(mesh, times, np.tile(s, (7, 1)),
                                        np.full(7, 1361.0), progress=False)
    expected = 1361.0 * np.clip(mesh.face_normals @ s, 0, None) * 3600
    # convex body: no self-shadowing, exact Lambert law
    np.testing.assert_allclose(res['energy'], expected, rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(res['mean_flux'], expected / 3600, rtol=1e-9, atol=1e-9)
    lit = mesh.face_normals @ s > 0
    np.testing.assert_allclose(res['sunlit_fraction'], lit.astype(float))


def test_rotating_sun_gives_equal_equatorial_energy():
    # Sun goes round the equator once: faces at the same latitude get the same energy
    mesh = trimesh.creation.uv_sphere(count=[16, 32])
    n = 721
    ang = np.linspace(0, 2 * np.pi, n)
    dirs = np.c_[np.cos(ang), np.sin(ang), np.zeros(n)]
    res = insolation.compute_insolation(mesh, ang, dirs, np.ones(n), progress=False)
    nz = np.round(mesh.face_normals[:, 2], 3)
    for lat in np.unique(nz):
        e = res['energy'][nz == lat]
        assert e.std() <= 0.02 * max(e.mean(), 1e-12)
    # energy decreases towards the poles
    eq = res['energy'][np.abs(nz) < 0.1].mean()
    pole = res['energy'][np.abs(nz) > 0.95].mean()
    assert eq > pole


def test_self_shadowing():
    # a small plate on the floor, under a larger plate held above it
    floor = trimesh.creation.box(extents=[1, 1, 0.1])
    roof = trimesh.creation.box(extents=[3, 3, 0.1])
    roof.apply_translation([0, 0, 2])
    mesh = trimesh.util.concatenate([floor, roof])
    s = np.array([[0.0, 0.0, 1.0]])
    shadow = insolation.compute_insolation(mesh, [0.0], s, [1000.0], progress=False)
    noshadow = insolation.compute_insolation(mesh, [0.0], s, [1000.0],
                                             self_shadowing=False, progress=False)
    up = mesh.face_normals[:, 2] > 0.99
    floor_top = up & (mesh.triangles_center[:, 2] < 1)
    roof_top = up & (mesh.triangles_center[:, 2] > 1)
    assert np.all(shadow['mean_flux'][floor_top] == 0)
    np.testing.assert_allclose(shadow['mean_flux'][roof_top], 1000.0)
    np.testing.assert_allclose(noshadow['mean_flux'][floor_top], 1000.0)


def test_two_sided_panel():
    # single-sheet panel facing +Z, lit from below
    panel = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
                            faces=[[0, 1, 2], [0, 2, 3]])
    s = np.array([[0.0, 0.0, -1.0]])
    one = insolation.compute_insolation(panel, [0.0], s, [100.0], progress=False)
    two = insolation.compute_insolation(panel, [0.0], s, [100.0], two_sided=True,
                                        progress=False)
    assert np.all(one['mean_flux'] == 0)
    np.testing.assert_allclose(two['mean_flux'], 100.0)


@pytest.mark.parametrize('sep,expected', [
    (1.0, 1.0),            # far apart
    (0.0, 0.0),            # total (occulter bigger than the Sun)
])
def test_visible_disc_fraction_limits(sep, expected):
    assert insolation.visible_disc_fraction(0.01, 0.02, sep) == pytest.approx(expected)


def test_visible_disc_fraction_annular_and_partial():
    assert insolation.visible_disc_fraction(0.02, 0.01, 0.0) == pytest.approx(0.75)
    # equal discs, centres one radius apart: lens area = (2pi/3 - sqrt(3)/2) r^2
    r = 0.01
    lens = (2 * math.pi / 3 - math.sqrt(3) / 2) * r ** 2
    assert insolation.visible_disc_fraction(r, r, r) == pytest.approx(1 - lens / (math.pi * r ** 2))
    # monotonic as the occulter moves in
    seps = np.linspace(0.031, 0.0, 50)
    vals = [insolation.visible_disc_fraction(0.02, 0.01, d) for d in seps]
    assert all(a >= b - 1e-12 for a, b in zip(vals, vals[1:]))


def test_model_axes_blender_y_up():
    M = insolation.MODEL_AXES['blender_y_up']
    # Blender +Z (up) was written to OBJ as +Y
    np.testing.assert_allclose(M @ np.array([0, 1, 0]), [0, 0, 1])
    np.testing.assert_allclose(M.T @ M, np.eye(3))


def test_moving_occluder():
    # a plate lit from +Z; an occluder above it only at the second sample
    plate = trimesh.creation.box(extents=[1, 1, 0.1])
    roof = trimesh.creation.box(extents=[3, 3, 0.1])
    roof.apply_translation([0, 0, 2])
    s = np.tile([0.0, 0.0, 1.0], (2, 1))
    occ = lambda k: [roof] if k == 1 else []  # noqa: E731
    res = insolation.compute_insolation(plate, [0.0, 10.0], s, [100.0, 100.0],
                                        occluders=occ, progress=False)
    top = plate.face_normals[:, 2] > 0.99
    # lit only during the first half of the interval -> half the energy
    np.testing.assert_allclose(res['energy'][top], 100.0 * 5.0)
    np.testing.assert_allclose(res['sunlit_fraction'][top], 0.5)


def test_sample_weights_select_subset():
    # Sun from +X for the first half, from -X for the second; select only the second half
    mesh = trimesh.creation.icosphere(subdivisions=2)
    t = np.arange(5, dtype=float)
    dirs = np.array([[1, 0, 0]] * 3 + [[-1, 0, 0]] * 2, dtype=float)
    w = insolation.trapezoid_weights(t) * np.array([0, 0, 0, 1, 1])
    res = insolation.compute_insolation(mesh, t, dirs, np.full(5, 10.0), weights=w,
                                        progress=False)
    expected = 10.0 * np.clip(mesh.face_normals @ [-1, 0, 0], 0, None)
    np.testing.assert_allclose(res['mean_flux'], expected, atol=1e-12)


def test_mask_intervals():
    t = np.arange(8) * 600.0
    utc = ['t{}'.format(i) for i in range(8)]
    mask = np.array([1, 1, 0, 0, 1, 1, 1, 0], dtype=bool)
    iv = insolation.mask_intervals(mask, t, utc)
    # trapezoidal weights: 300 s at the ends, 600 s inside
    assert [i[:2] for i in iv] == [('t0', 't1'), ('t4', 't6')]
    np.testing.assert_allclose([i[2] for i in iv], [900 / 3600, 1800 / 3600])
