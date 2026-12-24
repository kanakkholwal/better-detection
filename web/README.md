# ecgmi web

Static, client-side MI screening page. Research use only, not a diagnosis. ECG files are parsed in the browser and never uploaded; the ONNX model runs with onnxruntime-web (WASM, single thread).

Refresh the model and test vectors from the repo root after changing `ecgmi/deploy`:

```sh
.venv/Scripts/python scripts/export_web_assets.py
.venv/Scripts/python scripts/make_web_vectors.py
```

Run locally (in `web/`). Use the exact path case, `C:\Users\kanak\Coding\...`; pnpm fails with
"manifestsByPath" errors from a lowercase `coding` path:

```sh
pnpm install
pnpm dev           # or: pnpm build && pnpm preview
```

Build, check and test (in `web/`):

```sh
pnpm install
pnpm test          # vitest: resample/prepare vectors and golden ecgmi.v1 outputs
pnpm typecheck
pnpm lint && pnpm format:check
pnpm build         # writes dist/
```

Deploy to Cloudflare Pages (static, no functions):

```sh
wrangler pages deploy web/dist
```
