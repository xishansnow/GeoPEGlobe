"""Raw embedding geometry for the official pretrained TTE location encoder."""
from functools import lru_cache
import time

import numpy as np

from .encoders import finite, integer, lonlat_xyz
from .geometry import numbers, raw_cosine, stable_norm, tangent_frame

TTE_REVISION = '488591e726dd4b7ab53ede869286eb1e31c4df9b'


@lru_cache(maxsize=1)
def _load_model():
    try:
        from geope_globe.vendor.tte import TTE
    except ImportError as exc:
        raise ValueError('TTE 需要可选依赖：请运行 pip install -r requirements-tte.txt') from exc
    try:
        return TTE.from_pretrained('MVRL/TTE', revision=TTE_REVISION).eval()
    except Exception as exc:
        raise ValueError('无法加载 MVRL/TTE 预训练权重；请检查网络连接或 Hugging Face 缓存') from exc


def voronoi_pe(model, lat_lon):
    """The learned spherical Voronoi stage before semantic tokens and MLP."""
    import torch
    with torch.no_grad():
        coords = torch.as_tensor(np.ascontiguousarray(lat_lon), dtype=torch.float32, device=model.device)
        lat, lon = torch.deg2rad(coords[:, 0]), torch.deg2rad(coords[:, 1])
        sphere = torch.stack((torch.cos(lat)*torch.cos(lon),
                              torch.cos(lat)*torch.sin(lon), torch.sin(lat)), dim=-1)
        logits = sphere @ model.location.scaled_sites.T
        weights = torch.softmax(logits - logits.max(dim=-1, keepdim=True).values, dim=-1)
        return (weights @ model.location._embeddings).cpu().numpy()


def _official_encode(lat_lon, method):
    model = _load_model()
    if method == 'tte_pe':
        return voronoi_pe(model, lat_lon)
    return model.encode(lat_lon).cpu().numpy()


def evaluate_tte(body, encode=None):
    """Evaluate TTE on the same raw-cosine sampling geometry as fixed PEs.

    ``encode`` accepts (latitude, longitude) degree pairs and is injectable for
    deterministic tests. No area whitening or finite harmonic band is implied.
    """
    started = time.perf_counter()
    config = body.get('config', {'encoder': 'tte'})
    method = config.get('encoder') if isinstance(config, dict) else None
    if method not in {'tte', 'tte_pe'}:
        raise ValueError('TTE config 必须指定 encoder=tte 或 tte_pe')
    grid = body.get('grid', {'nlat': 32, 'nlon': 64})
    anchor = body.get('anchor', {'lon': 110, 'lat': 35})
    if not isinstance(grid, dict) or not isinstance(anchor, dict):
        raise ValueError('grid 与 anchor 必须为对象')
    nlat = integer(grid.get('nlat', 32), 'nlat', 16, 96)
    nlon = integer(grid.get('nlon', 2 * nlat), 'nlon', 32, 192)
    if nlon != 2 * nlat:
        raise ValueError('nlon 必须等于 2*nlat')
    lon = finite(anchor.get('lon', 110), '锚点经度', -180, 180)
    lat = finite(anchor.get('lat', 35), '锚点纬度', -90, 90)
    channel = body.get('channel', 0)
    encoder = encode or (lambda coords: _official_encode(coords, method))

    def evaluate(lon_lat):
        pairs = np.asarray(lon_lat, dtype=float)
        output = []
        for chunk in np.array_split(pairs, max(1, (len(pairs) + 255) // 256)):
            values = np.asarray(encoder(np.ascontiguousarray(chunk[:, ::-1])), dtype=float)
            if values.ndim != 2 or values.shape[0] != len(chunk) or values.shape[1] < 1:
                raise ValueError('TTE 返回的特征维度无效')
            if not np.isfinite(values).all():
                raise ValueError('TTE 返回非有限特征')
            output.append(values)
        return np.concatenate(output)

    anchor_raw = evaluate([[lon, lat]])[0]
    feature_count = len(anchor_raw)
    channel = integer(channel, '原始通道', 0, feature_count - 1)
    anchor_xyz = lonlat_xyz([[lon, lat]])[0]
    equivalent = evaluate([[0, 90], [90, 90], [0, -90], [90, -90], [180, 0], [-180, 0]])

    def gap(i, j):
        a, b = equivalent[i], equivalent[j]
        denom = max(stable_norm(a), stable_norm(b))
        return float(np.linalg.norm(a - b) / denom) if denom else 0., denom

    north, north_norm = gap(0, 1)
    south, south_norm = gap(2, 3)
    seam, seam_norm = gap(4, 5)
    boundary = dict(north_pole_0_vs_90_relative_difference=north,
                    north_pole_0_vs_90_max_norm=north_norm,
                    south_pole_0_vs_90_relative_difference=south,
                    south_pole_0_vs_90_max_norm=south_norm,
                    dateline_plus_vs_minus_180_relative_difference=seam,
                    dateline_plus_vs_minus_180_max_norm=seam_norm)

    longitudes = -180 + (np.arange(nlon) + .5) * 360 / nlon
    latitudes = 90 - (np.arange(nlat) + .5) * 180 / nlat
    mesh_lon, mesh_lat = np.meshgrid(longitudes, latitudes)
    coordinates = np.column_stack((mesh_lon.ravel(), mesh_lat.ravel()))
    raw_grid = evaluate(coordinates)
    similarity = raw_cosine(raw_grid, anchor_raw)
    channel_field = raw_grid[:, channel]

    first, second = tangent_frame(anchor_xyz)
    offsets = np.arange(-20, 21, 2, dtype=float)
    local_xy = np.array([(x, y) for y in offsets for x in offsets if np.hypot(x, y) <= 20])
    radii = np.deg2rad(np.linalg.norm(local_xy, axis=1))
    tangent = np.deg2rad(local_xy[:, 0, None]) * first + np.deg2rad(local_xy[:, 1, None]) * second
    local_xyz = (np.cos(radii)[:, None] * anchor_xyz +
                 np.sin(radii)[:, None] * tangent / np.where(radii > 0, radii, 1)[:, None])

    def xyz_to_lonlat(points):
        return np.rad2deg(np.column_stack((np.arctan2(points[:, 1], points[:, 0]),
                np.arctan2(points[:, 2], np.hypot(points[:, 0], points[:, 1])))))

    local_coords = xyz_to_lonlat(local_xyz)
    center_index = int(np.flatnonzero(np.all(local_xy == 0, axis=1))[0])
    local_coords[center_index] = [lon, lat]
    local_raw = evaluate(local_coords)
    local_raw[center_index] = anchor_raw
    local_similarity = numbers(raw_cosine(local_raw, anchor_raw))
    neighborhood = dict(definition='tangent_exponential_map', radius_degrees=20,
        step_degrees=2, center_index=center_index,
        points=[dict(lon=float(place[0]), lat=float(place[1]),
                     distance_degrees=float(np.linalg.norm(delta)), similarity=value)
                for place, delta, value in zip(local_coords, local_xy, local_similarity)])

    angles = np.linspace(-60, 60, 161)
    radians = np.deg2rad(angles)
    profile_xyz = np.cos(radians)[:, None] * anchor_xyz + np.sin(radians)[:, None] * first
    profile_coords = xyz_to_lonlat(profile_xyz)
    profile_coords[angles == 0] = [lon, lat]
    profile_raw = evaluate(profile_coords)
    profile_raw[angles == 0] = anchor_raw
    none_grid = [None] * len(coordinates)
    none_profile = [None] * len(angles)
    return {
        'config': {'encoder': method},
        'grid': dict(nlat=nlat, nlon=nlon, longitudes=longitudes.tolist(), latitudes=latitudes.tolist()),
        'fields': dict(raw_similarity=numbers(similarity), channel=numbers(channel_field),
                       energy=none_grid, kernel=none_grid, similarity=none_grid, band_energy=none_grid),
        'spectrum': None,
        'info': dict(encoder=method, analysis_kind='raw_only',
            representation_stage='voronoi_pe' if method == 'tte_pe' else 'final_embedding',
            feature_count=feature_count,
            rank=None, bandlimited=None, actual_max_degree=None, band_complete=False,
            band_energy=None, normalization=('预训练 TTE 可学习 Voronoi PE' if method == 'tte_pe' else
                 '预训练 TTE 最终位置嵌入')+'；仅原始向量几何，非预测精度',
            warnings=['TTE 的可学习 Voronoi 位置编码在语义 token 与 MLP 前' if method == 'tte_pe' else
                      'TTE 最终嵌入包含可学习 Voronoi 编码、语义 token 与 MLP；非单独 PE',
                      '球谐频谱、共同空间秩与白化指标未计算'],
            channels=[dict(name=f'{"TTE PE" if method == "tte_pe" else "TTE final"} {i}', kind='tte') for i in range(feature_count)],
            centers=[], boundary_diagnostics=boundary, build_seconds=0.,
            evaluation_seconds=time.perf_counter() - started),
        'point': dict(lon=lon, lat=lat, features=numbers(anchor_raw), raw_norm=stable_norm(anchor_raw),
                      energy=None, metric=None, eigenvalues=[None, None], sensitivity=None,
                      finite_difference_step=None, finite_difference_relative_error=None),
        'profile': dict(angles=angles.tolist(), raw_similarity=numbers(raw_cosine(profile_raw, anchor_raw)),
                        kernel=none_profile, similarity=none_profile),
        'neighborhood': neighborhood,
    }
