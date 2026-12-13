import numpy as np
import pytest

from geope_globe.src.tte_encoder import evaluate_tte, voronoi_pe


def sphere_features(lat_lon):
    """Small deterministic sphere encoder with the official (lat, lon) input order."""
    lat, lon = np.deg2rad(np.asarray(lat_lon)).T
    return np.column_stack((np.cos(lat) * np.cos(lon),
                            np.cos(lat) * np.sin(lon), np.sin(lat)))


def test_tte_raw_only_result_uses_lat_lon_input_and_masks_subspace_metrics():
    result = evaluate_tte({'config': {'encoder': 'tte'}, 'anchor': {'lon': 90, 'lat': 30},
                           'grid': {'nlat': 16, 'nlon': 32}, 'channel': 1},
                          encode=sphere_features)
    assert result['point']['features'] == pytest.approx([0, np.sqrt(3) / 2, .5], abs=1e-12)
    assert result['info']['analysis_kind'] == 'raw_only'
    assert result['info']['feature_count'] == 3
    assert result['info']['rank'] is None
    assert result['spectrum'] is None
    assert result['point']['metric'] is None
    assert result['fields']['energy'] == [None] * (16 * 32)
    assert result['fields']['similarity'] == [None] * (16 * 32)
    assert result['fields']['channel'][0] == pytest.approx(sphere_features([[84.375, -174.375]])[0, 1])
    assert result['neighborhood']['points'][result['neighborhood']['center_index']]['similarity'] == pytest.approx(1)
    assert result['info']['boundary_diagnostics']['dateline_plus_vs_minus_180_relative_difference'] < 1e-12
    assert result['info']['boundary_diagnostics']['north_pole_0_vs_90_relative_difference'] < 1e-12


def test_tte_rejects_invalid_channel_and_bad_encoder_output():
    request = {'config': {'encoder': 'tte'}, 'channel': 4}
    with pytest.raises(ValueError, match='原始通道'):
        evaluate_tte(request, encode=sphere_features)
    with pytest.raises(ValueError, match='非有限'):
        evaluate_tte({'config': {'encoder': 'tte'}},
                     encode=lambda x: np.full((len(x), 3), np.nan))


def test_tte_publication_export_rejects_uncomputed_subspace_layer():
    from geope_globe.src.figure_export import render_publication_png
    result = evaluate_tte({'config': {'encoder': 'tte'}, 'grid': {'nlat': 16, 'nlon': 32}},
                          encode=sphere_features)
    with pytest.raises(ValueError, match='TTE.*未计算'):
        render_publication_png([result, result], 'energy')


def test_tte_encoder_receives_contiguous_lat_lon_array_for_torch():
    def strict_encoder(lat_lon):
        assert lat_lon.flags.c_contiguous
        return sphere_features(lat_lon)

    result = evaluate_tte({'config': {'encoder': 'tte'}, 'grid': {'nlat': 16, 'nlon': 32}},
                          encode=strict_encoder)
    assert result['point']['raw_norm'] == pytest.approx(1)


def test_tte_pe_response_identifies_presemantic_voronoi_stage():
    result = evaluate_tte({'config': {'encoder': 'tte_pe'}, 'grid': {'nlat': 16, 'nlon': 32}},
                          encode=sphere_features)
    assert result['config']['encoder'] == 'tte_pe'
    assert result['info']['representation_stage'] == 'voronoi_pe'
    assert result['info']['analysis_kind'] == 'raw_only'


def test_tte_pe_is_soft_assignment_weighted_site_embedding():
    torch = pytest.importorskip('torch')
    class Location:
        scaled_sites = torch.tensor([[0., 0., 1.], [0., 0., -1.]])
        _embeddings = torch.tensor([[1., 0.], [0., 1.]])
    class Model:
        device = torch.device('cpu')
        location = Location()
    weights = torch.softmax(torch.tensor([1., -1.]), dim=0).numpy()
    actual = voronoi_pe(Model(), np.array([[90., 0.]]))
    np.testing.assert_allclose(actual[0], weights, rtol=1e-6)
