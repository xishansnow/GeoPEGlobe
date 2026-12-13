# Third-party software and data

The browser assets are served locally. Their original license files are retained beside the assets.

| Asset | Version | License | Source |
| --- | --- | --- | --- |
| [three.js](https://github.com/mrdoob/three.js) | 0.180.0 | [MIT](geope_globe/web/vendor/three/LICENSE) | [Pinned commit](https://github.com/mrdoob/three.js/commit/0af9729d0c143a86a1d725d6e2c3ad83301f3f34) |
| [world-atlas](https://github.com/topojson/world-atlas) | 2.0.2 | [ISC](geope_globe/web/vendor/world-atlas/LICENSE) | [Pinned commit](https://github.com/topojson/world-atlas/commit/a912c0a22c3fbd1979cb6defdd6389d8c35e7c2a) |
| [topojson-client](https://github.com/topojson/topojson-client) | 3.1.0 | [ISC](geope_globe/web/vendor/topojson-client/LICENSE) | [Pinned commit](https://github.com/topojson/topojson-client/commit/71e5bd6428fd8b7a40fa980d2ef7862140851f03) |
| [TTE inference code](https://github.com/mvrl/TTE) | 2bce5e6 | [MIT](geope_globe/vendor/tte/LICENSE) | [Pinned commit](https://github.com/mvrl/TTE/commit/2bce5e6c5a963f884ea01fe1cb8a1262a6b9efbf) |

The 110m land outlines in world-atlas derive from [Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/), whose map data are public domain. They are generalized visual context, not precise boundaries.

Numerical dependencies (NumPy, SciPy, PySHTOOLS and Matplotlib) are installed through `requirements.txt`; their source code is not copied here. The fixed encoder formula adapters were independently implemented against a [pinned TorchSpatial revision](https://github.com/seai-lab/TorchSpatial/tree/ac7dbcf5694dc99cce136b17fa0c26964d7ee0de). Upstream source files are not bundled; see [source metadata](docs/torchspatial_sources.json) for the checked files and adaptations. These adapters do not include learned networks or training.

TTE model weights are **not** bundled. Selecting TTE downloads the author's [MIT-licensed MVRL/TTE checkpoint](https://huggingface.co/MVRL/TTE/tree/488591e726dd4b7ab53ede869286eb1e31c4df9b) at pinned revision `488591e726dd4b7ab53ede869286eb1e31c4df9b` into the local Hugging Face cache. Optional dependencies are listed in `requirements-tte.txt`; only the location encoder runs during inference.

Package metadata and vendored asset hashes are recorded in [docs](docs/).
