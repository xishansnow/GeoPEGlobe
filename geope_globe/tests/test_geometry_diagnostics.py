import numpy as np

from geope_globe.src.encoders import lonlat_xyz
from geope_globe.src.geometry_diagnostics import diagnose


def test_xyz_has_uniform_local_resolution_and_no_far_collisions():
    result = diagnose(lambda coords: lonlat_xyz(coords), nlat=16, step_degrees=2)
    resolution = np.asarray(result['fields']['resolution'])
    anisotropy = np.asarray(result['fields']['anisotropy'])
    collision = np.asarray(result['fields']['collision'])
    assert len(resolution) == 16 * 32
    assert np.max(np.abs(resolution - 1)) < 1e-10
    # One-sided finite differences have a small curvature term even for xyz.
    assert np.max(np.abs(anisotropy - 1)) < 4e-4
    assert np.max(collision) == 0
    assert abs(result['summary']['region_resolution_ratio'] - 1) < 1e-10
    assert abs(result['summary']['resolution_p90_p10_ratio'] - 1) < 1e-10


def test_constant_encoding_marks_direction_and_collision_undefined():
    result = diagnose(lambda coords: np.ones((len(coords), 3)), nlat=16, step_degrees=2)
    assert set(result['fields']['resolution']) == {0.0}
    assert set(result['fields']['anisotropy']) == {None}
    assert set(result['fields']['collision']) == {None}
    assert result['summary']['region_resolution_ratio'] is None
