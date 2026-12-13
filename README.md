# GeoPEGlobe

An interactive globe for comparing **fixed geographic positional encodings and TTE's learned Voronoi PE**. The full pretrained TTE location embedding is available as a separate choice. Pick any point on either globe and compare its raw encoding, nearby and global cosine similarity, and coordinate chart behavior. Fixed encoders also expose their common spherical harmonic spectrum. A/B views share the selected location.

中文：这是一个本地运行的地理位置编码器可视化工作台。点击地球任意位置，可同时查看 A/B 两种编码在该点的原始特征、邻域和全球余弦相似度，以及极点和日界线的坐标表现。TTE 的可学习 Voronoi PE（384 维）和完整位置嵌入（512 维）分别可选；固定编码器另有共同球谐频谱。工具不训练预测模型。

## Start locally

Requires Python 3.12, a browser with WebGL 2, and Node.js only if you want to run the frontend tests. Run the following commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m geope_globe.server
```

Open <http://127.0.0.1:8876>. To choose another port, pass `--port 8877`. The service binds to localhost by default and serves the numerical API and bundled browser assets without a map service or CDN.

To compare with **TTE**, install the optional inference dependencies in the same environment before starting the server:

```bash
pip install -r requirements-tte.txt
```

The first TTE selection downloads the official `MVRL/TTE` location-only checkpoint (about 14 MB) to the Hugging Face cache; later runs reuse it. TTE uses CPU inference and never needs the satellite-image backbone at inference. If your platform's default PyTorch wheel includes GPU packages, install a CPU PyTorch wheel first using the [official selector](https://pytorch.org/get-started/locally/). To compare learned versus fixed **PE**, choose **TTE · 可学习 Voronoi PE** on one side and a fixed encoder on the other. **TTE · 最终嵌入** instead shows the full 512-dimensional output after semantic tokens and an MLP. Keep the default raw cosine similarity layer and click different locations. The 20° neighborhood and route profile use the same spherical sampling on both sides.

![TTE learned Voronoi PE versus degree-8 spherical harmonics, raw cosine similarity to 110°E, 35°N](docs/tte-vs-sh-example.png)

Example: TTE learned Voronoi PE (left) and degree-8 real spherical harmonics (right), using the same selected point and color scale. This shows representation shape, not predictive accuracy.

## Encoders

- Regional Slepian with optional low-degree global real spherical harmonics; global real spherical harmonics; Cartesian unit-sphere xyz.
- TorchSpatial-style fixed PE formula adapters: wrap, Space2Vec grid and theory, NeRF, RFF, RBF, Sphere2Vec sphereC, sphereC+, sphereM, sphereM+, and DFS.
- Pretrained [Tessellating the Earth (TTE)](https://github.com/mvrl/TTE): the 384-dimensional soft-Voronoi-weighted site embedding before semantic tokens and MLP, and the separate 512-dimensional final location embedding.

Controls include Slepian cap center, radius, bandlimit and mode selection; method-specific scales and frequencies; RBF center layout; random seed; and a shared globe grid. The app does **not** train models, use task labels, or rank predictive accuracy. TTE's learned Voronoi PE uses site positions, temperatures, and site vectors optimized with satellite-image supervision; its final embedding additionally passes through semantic tokens and an MLP. Raw cosine similarity is descriptive, and the two stages must be interpreted separately. TTE does **not** report common-subspace rank, whitened fields, local sensitivity, band energy or spherical harmonic spectrum. Those views show unavailable values for TTE rather than fabricated comparisons. Several formula adapters intentionally differ from upstream training systems; see [source and adaptation notes](docs/torchspatial_sources.json).

## Reading the views

1. **Encoder organization:** inspect native feature groups and centers. The optional cap outline is a *construction region*, not a hard support mask.
2. **PE at this point:** inspect signed raw feature values and numerical diagnostics.
3. **Local change:** compare raw PE cosine similarity on a fine geodesic neighborhood and distance bands around the selected point.
4. **Similar locations:** see global similarity on the two globes and a route-distance profile. Cosine similarity is `φ(x)·φ(x₀)/(|φ(x)||φ(x₀)|)`; it can be negative and is undefined when either vector has zero norm.
5. **Location-resolved geometry:** select local resolution, directional anisotropy, or far-distance collision rate. Each map uses a fixed global query grid and the selected encoder's raw output, with a shared 95th-percentile color cap when common colors are enabled. Local step and grid resolution are adjustable. Six equal-area latitude-band summaries and a global P90/P10 ratio reveal broad and local variation; the clicked value refers to the displayed grid cell center. TTE's final output is a full encoder embedding rather than its PE stage. These are label-free representation diagnostics, not task error or Geo-Bias Scores.

The right rail shows the common spherical harmonic spectrum for fixed encoders and pole/date-line coordinate checks for all encoders. Those panels describe an encoder configuration and do not move with the selected point. The common spectrum of non-bandlimited fixed encoders is truncated and reports its unaccounted tail. The raw PE and globally normalized subspace quantities answer different questions; their values are not directly interchangeable.

Export the current workspace to JSON or a PNG. The light PNG option renders a full-sphere equirectangular map; the dark option captures the current globe view. The JSON includes the configuration, camera, last request, and summary diagnostics; it does not embed full numerical fields.

## API and checks

- `GET /api/health`: readiness.
- `GET /api/catalog`: method defaults and bounds.
- `POST /api/evaluate`: numerical fields for one encoder, point, grid and band.
- `POST /api/geometry`: location-resolved raw-PE geometry fields for one encoder, with `nlat` (16–32) and `step_degrees` (1–5).
- `POST /api/export/figure`: two-panel light PNG from two evaluation requests.

Example:

```bash
curl -s http://127.0.0.1:8876/api/evaluate \
  -H 'Content-Type: application/json' \
  -d '{"config":{"encoder":"xyz"},"anchor":{"lon":110,"lat":35},"grid":{"nlat":16,"nlon":32}}'
```

Tests, after installing `pytest`:

```bash
python -m pytest -q geope_globe/tests
node --test geope_globe/tests/*.test.mjs
```

## License and sources

GeoPEGlobe's original code is MIT licensed. See [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md) for bundled software, data, pinned versions, and separate licenses.
