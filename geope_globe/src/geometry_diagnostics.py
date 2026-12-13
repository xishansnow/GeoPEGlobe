"""Label-free, location-resolved diagnostics of a frozen raw PE."""
import numpy as np

from .encoders import integer, lonlat_xyz, real_sh
from .geometry import numbers


def _weighted_quantile(values, weights, fraction):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cumulative, cumulative[-1] * fraction)]])


def _weighted_median(values, weights):
    return _weighted_quantile(values, weights, .5)


def diagnose(encode, nlat=16, step_degrees=2):
    """Sample a regular lon/lat map; use area weights for global summaries.

    Values are raw-PE Euclidean geometry. ``resolution`` is divided by one
    global median, so feature-wide scalar changes do not change the map.
    """
    nlat = integer(nlat, '诊断网格 nlat', 16, 32)
    step_degrees = integer(step_degrees, '局部步长', 1, 5)
    nlon = 2 * nlat
    longitudes = -180 + (np.arange(nlon) + .5) * 360 / nlon
    latitudes = 90 - (np.arange(nlat) + .5) * 180 / nlat
    longitude, latitude = np.meshgrid(longitudes, latitudes)
    coords = np.column_stack((longitude.ravel(), latitude.ravel()))
    sphere = lonlat_xyz(coords)
    lon, lat = np.deg2rad(coords).T
    east = np.column_stack((-np.sin(lon), np.cos(lon), np.zeros(len(lon))))
    north = np.column_stack((-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)))
    angle = np.deg2rad(step_degrees)

    def shifted(tangent):
        point = np.cos(angle)*sphere + np.sin(angle)*tangent
        return np.rad2deg(np.column_stack((np.arctan2(point[:, 1], point[:, 0]),
            np.arctan2(point[:, 2], np.hypot(point[:, 0], point[:, 1])))))

    queries = np.vstack((coords, shifted(east), shifted(north)))
    values = np.asarray(encode(queries), dtype=float)
    if values.ndim != 2 or values.shape[0] != len(queries) or not values.shape[1] or not np.isfinite(values).all():
        raise ValueError('诊断编码器必须返回有限的二维原始 PE 数组')
    count = len(coords)
    base, toward_east, toward_north = np.split(values, 3)
    de, dn = toward_east-base, toward_north-base
    # The 2x2 Gram matrix of finite tangent differences determines both
    # average local resolution and directional singular-value ratio.
    ee, nn = np.sum(de*de, axis=1), np.sum(dn*dn, axis=1)
    en = np.sum(de*dn, axis=1)
    trace = ee+nn
    gap = np.sqrt(np.maximum((ee-nn)**2+4*en**2, 0))
    high = np.maximum((trace+gap)/2, 0)
    low = np.maximum((trace-gap)/2, 0)
    slope = np.sqrt(trace/2) / step_degrees
    anisotropy = np.full(count, np.nan)
    good = low > np.maximum(high * 1e-12, 1e-24)
    anisotropy[good] = np.sqrt(high[good]/low[good])

    weights = np.cos(lat)
    typical = _weighted_median(slope, weights)
    resolution = slope/typical if typical > 0 else slope
    # Equal-area latitude bands are defined by equal increments of sin(lat).
    bands = np.minimum(5, np.floor((np.sin(lat)+1)*3).astype(int))
    region = [_weighted_median(slope[bands == i], weights[bands == i]) for i in range(6)]
    positive = [v for v in region if v > 0]
    region_ratio = max(positive)/min(positive) if len(positive) == 6 else None
    low_slope = _weighted_quantile(slope, weights, .1)
    spread_ratio = _weighted_quantile(slope, weights, .9)/low_slope if low_slope > 0 else None

    # A far pair is a collision when its PE distance falls below the global
    # median distance produced by a local step. This is a diagnostic threshold,
    # not a claim about task-relevant similarity.
    local_distances = np.sqrt((ee+nn)/2)
    threshold = _weighted_median(local_distances, weights)
    collision = np.full(count, np.nan)
    if threshold > 0:
        far = sphere@sphere.T <= np.cos(np.deg2rad(30))
        norms = np.sum(base*base, axis=1)
        distances2 = np.maximum(norms[:, None]+norms[None, :]-2*base@base.T, 0)
        denominator = far.sum(axis=1)
        valid = denominator > 0
        collision[valid] = np.sum((distances2 < threshold**2)&far, axis=1)[valid]/denominator[valid]

    return {
        'grid': {'nlat': nlat, 'nlon': nlon, 'longitudes': longitudes.tolist(), 'latitudes': latitudes.tolist()},
        'fields': {'resolution': numbers(resolution), 'anisotropy': numbers(anisotropy), 'collision': numbers(collision)},
        'summary': {'step_degrees': step_degrees, 'far_degrees': 30,
                    'median_raw_slope_per_degree': typical,
                    'region_resolution_ratio': region_ratio,
                    'resolution_p90_p10_ratio': spread_ratio,
                    'latitude_band_resolution': [value/typical if typical > 0 else value for value in region],
                    'undefined_anisotropy_fraction': float((~good).mean()),
                    'mean_collision_rate': float(np.average(collision, weights=weights)) if threshold > 0 else None},
    }


def compute(body):
    if not isinstance(body, dict) or not isinstance(body.get('config'), dict):
        raise ValueError('诊断请求须包含 config 对象')
    config = body['config']
    step = body.get('step_degrees', 2)
    nlat = body.get('nlat', 16)
    if config.get('encoder') in {'tte', 'tte_pe'}:
        from .tte_encoder import _official_encode

        def encode(coords):
            chunks = np.array_split(coords, max(1, (len(coords)+127)//128))
            return np.concatenate([_official_encode(np.ascontiguousarray(chunk[:, ::-1]), config['encoder'])
                                   for chunk in chunks])
    else:
        from .service import cached_model
        import json
        identity = json.dumps(config, sort_keys=True, allow_nan=False, separators=(',', ':'))
        raw = cached_model(identity).raw
        if raw.coordinate_evaluator is not None:
            encode = raw.coordinate_evaluator
        else:
            degree = int(np.sqrt(raw.coefficients.shape[0]))-1

            def encode(coords):
                return real_sh(lonlat_xyz(coords), degree) @ raw.coefficients
    result = diagnose(encode, nlat=nlat, step_degrees=step)
    result['config'] = config
    return result
