# Browser LLM — PizzAI

**Question:** Can a quantized LLM run entirely in a browser via WebGPU, with zero server-side inference?

## What this proves

A 135M-parameter instruction-tuned model (`SmolLM2-135M-Instruct`, q4 quantized) can be downloaded once, cached in the browser's origin-private file system (OPFS), and run on the local GPU via WebGPU — no backend, no API key, no data leaving the device.

The demo domain is a pizza ordering assistant (PizzAI) that advises customers on topping combinations. The system prompt constrains the model to pizza-related answers only.

## Stack

| Component | Technology |
|---|---|
| Web server | `nginx:alpine` — serves a single static `index.html` |
| ML runtime | [`@huggingface/transformers@3`](https://huggingface.co/docs/transformers.js) loaded from CDN |
| Model | `HuggingFaceTB/SmolLM2-135M-Instruct` — q4 quantized (~270 MB) |
| Inference backend | WebGPU (primary) → WASM (fallback) |
| Model cache | Browser OPFS — survives page reload, no re-download |

## Browser support

| Browser | WebGPU | WASM fallback |
|---|---|---|
| Chrome 113+ | ✅ | ✅ |
| Edge 113+ | ✅ | ✅ |
| Safari 18+ | ✅ | ✅ |
| Firefox | ❌ | ✅ (slower) |

WebGPU is required for practical response times (~2–5 s/reply on a mid-range GPU). WASM fallback works but is roughly 5× slower.

## Run

```bash
cd lab
make browser-llm          # build image, start nginx, open http://localhost:8091
make browser-llm-down     # stop the container
```

On first visit the browser downloads the model weights (~270 MB) directly from Hugging Face CDN. Subsequent visits load from OPFS cache in a few seconds.

## First-visit flow

```
make browser-llm
  └─ docker compose build pizzai-web      # nginx:alpine + index.html (~50 MB image)
  └─ docker compose up -d pizzai-web      # starts on port 8091
  └─ opens http://localhost:8091

browser loads index.html
  └─ imports @huggingface/transformers from CDN (JS only, ~1 MB)
  └─ downloads SmolLM2-135M-Instruct weights from HF CDN (~270 MB, once)
  └─ caches weights in OPFS
  └─ loads model onto GPU via WebGPU
  └─ chat input unlocks → inference runs locally
```

## Files

| File | Purpose |
|---|---|
| `index.html` | Full chat UI + Transformers.js integration — single self-contained file, no build step |
| `Dockerfile` | `nginx:alpine` serving `index.html` |
| `docker-compose.yaml` | `pizzai-web` service on host port 8091 |

## Constraints and caveats

- **Model quality**: 135M parameters is small. Answers are coherent for narrow domains but will hallucinate on complex reasoning. The system prompt and short `max_new_tokens` limit mitigate this.
- **Memory**: q4 quantization requires ~200 MB GPU VRAM. Devices with < 1 GB available VRAM may fall back to WASM automatically.
- **Cold start**: First inference after model load takes 1–3 s due to shader compilation (WebGPU). Subsequent calls are faster.
- **No streaming**: The full reply is generated before it appears. Token streaming via WebGPU is possible but not implemented here.
