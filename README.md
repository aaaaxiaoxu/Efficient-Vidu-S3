# Vidu S3 Avatar Mini · RTX 5090 Rust Runtime

This project ports the GB10 Rust scheduler, CUDA Driver runtime, and C++/CUDA operators to the NVIDIA RTX 5090 (SM120). Rust manages the persistent worker, GPU queues, and KV cache memory. Python and PyTorch handle Avatar Mini model loading, audio conditioning, and LightVAE. The default configuration uses Avatar Mini's INT8 W8A8 weights, keeps BF16 layers at their original precision, and runs all 24 layers.

## Contributions

- **Rust scheduling and C++/CUDA kernels.** Rust keeps the inference worker resident and uses two CUDA streams and events to overlap denoising the next video chunk with LightVAE decoding of the current chunk. It also owns and reuses GPU memory for the attention KV cache. Custom C++/CUDA kernels handle groupwise INT8 activation quantization, fused SwiGLU and quantization, KV packing with rotary embeddings, and tiled INT8 Tensor Core matrix multiplication.
- **Mixed-precision NVFP4.** In the BF16-preserving mode, the experimental adapter uses vLLM's CUTLASS backend to pack W8A8 projection weights into NVFP4 and quantize their activations at runtime. The original BF16 projections retain their precision. In a GB10 benchmark, 238 INT8 projections ran in NVFP4 and 51 BF16 projections were preserved. The default RTX 5090 launcher uses the validated W8A8 + BF16 configuration.
- **Distilled video super-resolution.** The ×2 track targets distillation from FlashVSR v1.1 Full. The native ×4 track uses a lightweight Real-ESRGAN General student trained on RGB targets from FlashVSR+ Base. Public checkpoints and launcher integration for the two upscalers are pending. [FlashVSR v1.1](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1) · [FlashVSR+ Base](https://huggingface.co/ruchangyao/FlashVSR_plus)

## Real-time benchmarks

Each RTX 5090 benchmark starts from a Vidu frame with more than 147,456 pixels (288 × 512) and averages over 24 FPS end to end. The pipeline uses two-step Vidu S3 Avatar Mini (W8A8 + BF16, all 24 layers), LightVAE decode, and stock Real-ESRGAN General at native ×4 (FP16).

| Vidu input (W × H) | Video output (W × H) | Clip | Driving audio | Frames | Wall time | Throughput (FPS) | First decodable segment |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| 320 × 568 | 1280 × 2272 | 30 s | New | 721 | 26.40 s | **27.31** | 2.28 s |
| 320 × 568 | 1280 × 2272 | 30 s | Cached | 721 | 25.29 s | **28.51** | 0.88 s |
| 320 × 568 | 1280 × 2272 | 5 s | Cached | 121 | 4.67 s | **25.89** | 0.93 s |

Throughput is output frames divided by request wall time with the model already loaded. The measurement includes video generation, decoding, super-resolution, and encoding to fragmented MP4. New-audio requests also include audio conditioning. The output plays at 24 FPS.

## Build

The tested environment uses Linux x86-64, an RTX 5090 with 32 GB of VRAM, CUDA Toolkit 12.8, Python 3.12, PyTorch 2.8.0+cu128, Triton 3.4.0, and Rust 1.85.1. Building requires a C++20-capable CUDA host compiler, a Rust toolchain, and an NVIDIA driver. Running inference requires FFmpeg with libx264 and AAC support.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
./scripts/setup_upstream.sh
./scripts/build.sh
```

`setup_upstream.sh` fetches a pinned revision of the official Vidu S3 source and applies the RTX 5090 compatibility changes. Use a clean virtual environment so the runtime selects the PyTorch SDPA fallback when `flash-attn` and `sageattention` are absent.

`build.sh` builds the Rust dispatcher, the shared library for the CUDA Driver runtime, and the SM120 CUDA extension. Set `CUDA_HOME` to the CUDA Toolkit directory and `LIBCUDA_DIR` to the directory containing the link-time `libcuda.so`. The installed NVIDIA driver provides `libcuda.so.1` at runtime.

## Model weights

Download the Avatar Mini quantized backbone, Audio VAE, and LightVAE decoder from the official Vidu S3 model repository. [ModelScope](https://modelscope.cn/models/GensPI/Vidu-S3) · [Hugging Face](https://huggingface.co/GensPI/Vidu-S3)

Download the other three model components from their official repositories. [T5Gemma](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) · [Wan 2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) · [wav2vec2](https://huggingface.co/facebook/wav2vec2-base-960h)

Arrange the model files as shown below. You can also symlink to existing local weight directories.

```text
weights/
├── Wan2.2_VAE.pth
├── t5gemma/
├── wav2vec2/
└── vidu/
    ├── avatar-mini/backbone/quantized/
    ├── audio_vae/
    └── lightvae/decoder.safetensors
```

The complete official T5Gemma directory works as downloaded. If you reuse a four-shard encoder-only cache, keep its matching `model.safetensors.index.json` and tokenizer files.

## Run

Supply a reference portrait, a driving speech file, and a UTF-8 prompt file. Specify the dimensions as width × height. Use `288x512` for portrait or `512x288` for landscape. Choose either 2 or 3 denoising steps.

Each chunk covers 0.5 seconds. The supported chunk counts are `8`, `10`, and `60`, corresponding to 4, 5, and 30 seconds. The runner pads shorter audio with silence and rejects audio longer than the selected duration.

```bash
./scripts/run_avatar.sh weights portrait.png speech.wav prompt.txt runs/portrait 288x512 2 10
```

The script writes a 24 FPS video to `runs/portrait/avatar/avatar_lr.mp4`. The accompanying `timings.json` records per-stage timings and GPU runtime metrics. Calculate processing throughput as `frames / wall_s`. The worker's initial load time is recorded separately in `resident_load.json`.

Use `VIDU_UPSTREAM_DIR` and `VIDU_BUILD_DIR` to override the upstream source and build directories. Jobs sharing a GPU can use the same `VIDU_GPU_LOCK` file to run one at a time.

The CUDA operators and scheduling code are in `src/`. The upstream compatibility changes are in `scripts/adapt_upstream.py`. The original GB10 module names are retained for compatibility with existing callers.

## Attribution

This product is based on Vidu S3.

The upstream Vidu S3 code and models are subject to the official license and the applicable model terms. The RTX 5090 changes support the PyTorch and CUDA environment used for this port. The setup script retrieves the original source from the upstream repository. [Upstream license](https://github.com/shengshu-ai/Vidu-S3/blob/c03189aacaf4aed85d3cb26ef35ddae150c3086f/LICENSE) · [NOTICE](https://github.com/shengshu-ai/Vidu-S3/blob/c03189aacaf4aed85d3cb26ef35ddae150c3086f/NOTICE) · [Third-party notices](https://github.com/shengshu-ai/Vidu-S3/blob/c03189aacaf4aed85d3cb26ef35ddae150c3086f/THIRD_PARTY_NOTICES.md)
