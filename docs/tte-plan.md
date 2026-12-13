# TTE comparison implementation plan

1. Add a raw-only TTE API evaluator, validate bounded grid/anchor/channel inputs, and test it with a deterministic encoder before connecting the checkpoint.
2. Vendor the official inference code and load the official checkpoint lazily with optional dependencies and documented provenance. Verify real inference.
3. Add TTE to frontend selection and validate its distinct response shape. Show raw similarities, channel, local changes, coordinate checks, and explicit unsupported indicators for subspace/spectral views. Test frontend contracts.
4. Update PNG export and README so learned embeddings are labeled accurately. Run backend and browser suites plus a real A/B smoke check.
