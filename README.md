# Vidu S3 Avatar Mini · Real-Time Rust Runtime on GB10 and RTX 5090

[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?style=flat&logo=huggingface&logoColor=FFD21E)](https://huggingface.co/yunfengWu/tiny-sr4x) [![ModelScope Weights](https://img.shields.io/badge/ModelScope-Weights-624AFF?style=flat)](https://www.modelscope.cn/models/WillWu111/tiny-sr4x)

Efficient Vidu S3 uses Rust scheduling, custom C++/CUDA kernels, and ×4 super-resolution to deliver real-time avatar video at **1152p on NVIDIA GB10** and **1280p on RTX 5090**. The runtime also supports backbone pruning and NVFP4 quantization.

## Contributions

- **Rust scheduling and C++/CUDA kernels.** Rust keeps the inference worker resident and uses CUDA events to coordinate two streams on one GPU, with up to two chunks in flight. The compute stream denoises the next chunk while the media stream decodes the current chunk with LightVAE. In the super-resolution benchmark, the media stage also runs Real-ESRGAN and sends frames to FFmpeg for fragmented MP4 output. Rust also owns and reuses GPU memory for the attention KV cache. Custom C++/CUDA kernels handle groupwise INT8 activation quantization, fused SwiGLU and quantization, KV packing with rotary embeddings, and tiled INT8 Tensor Core matrix multiplication.
- **Pruning and quantization.** We used relative residual RMS to shortlist backbone blocks for pruning. Skipping layers 17–19 (1-based) and using NVFP4 gave the highest resolution with stable delivery in our RTX 5090 sweep. The experimental vLLM/CUTLASS adapter packs W8A8 projection weights into NVFP4 and quantizes their activations at runtime, preserving the original BF16 projections. The GB10 benchmark ran 238 INT8 projections in NVFP4 and kept 51 in BF16. The default RTX 5090 launcher uses the validated W8A8 + BF16 configuration. [Native benchmarks](#quantized-two-step-output-without-super-resolution)
- **Distilled ×4 video super-resolution.** Our lightweight upscaler uses FlashVSR v1.1 Base as its teacher. It turns 288 × 512 Vidu S3 portrait frames into 1152 × 2048 output and is designed for streaming avatar video.

<details>
<summary>Backbone layer norms</summary>

We profiled the full 24-layer model on Ascend over 100 clips and 2,000 video solver calls. For each block with input `x` and output `y`, the relative residual RMS is `sqrt(sum((y - x)^2) / sum(x^2))`, pooled across calls and activation elements. Rank 1 has the smallest relative change. Bold block numbers mark the three layers skipped in the RTX 5090 benchmark.

| Block (1-based) | Input RMS | Residual RMS | Relative residual RMS | Norm rank |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.9794 | 0.8242 | 84.157% | 24 |
| 2 | 1.3778 | 0.9514 | 69.051% | 23 |
| 3 | 1.8480 | 0.8310 | 44.965% | 22 |
| 4 | 1.9339 | 0.6226 | 32.193% | 21 |
| 5 | 2.2800 | 0.5150 | 22.589% | 17 |
| 6 | 2.7349 | 0.5738 | 20.982% | 15 |
| 7 | 3.2537 | 0.7266 | 22.332% | 16 |
| 8 | 3.9276 | 0.9872 | 25.134% | 19 |
| 9 | 4.8636 | 1.2491 | 25.683% | 20 |
| 10 | 6.0643 | 1.4140 | 23.317% | 18 |
| 11 | 7.4262 | 1.3806 | 18.591% | 14 |
| 12 | 8.7339 | 1.2877 | 14.744% | 13 |
| 13 | 9.9078 | 1.1269 | 11.373% | 12 |
| 14 | 10.8648 | 1.1175 | 10.285% | 11 |
| 15 | 11.7767 | 1.0029 | 8.516% | 7 |
| 16 | 12.4683 | 0.9731 | 7.805% | 5 |
| **17** | 13.0590 | 0.9825 | 7.523% | 4 |
| **18** | 13.5399 | 0.9186 | 6.785% | 2 |
| **19** | 13.8465 | 0.9197 | 6.642% | 1 |
| 20 | 14.0865 | 0.9585 | 6.804% | 3 |
| 21 | 14.2159 | 1.1473 | 8.070% | 6 |
| 22 | 14.4981 | 1.2392 | 8.547% | 8 |
| 23 | 14.7867 | 1.3456 | 9.100% | 10 |
| 24 | 15.0806 | 1.3543 | 8.981% | 9 |

</details>

## Real-time benchmarks

All measurements use one RTX 5090 and Vidu S3 Avatar Mini. The tables cover portrait Vidu coarse outputs of 288 × 512 or larger. The super-resolution table lists sustained benchmarks at or above **24 FPS**. Dimensions are width × height.

Throughput is encoded frames divided by request wall time with the models already loaded. It includes generation, LightVAE decoding, any upscaling, and MP4 or fragmented MP4 encoding. New audio includes audio conditioning. Output playback is **24 FPS**.

### With native ×4 super-resolution

Vidu uses W8A8 + BF16 with all 24 layers. Each cell shows the fastest measured run for that configuration and audio cache state. These results use stock FP16 Real-ESRGAN General weights at the model's native ×4 scale.

| Vidu Coarse Output | Vidu Denoising Steps | Upscale | Output | Uncached Audio FPS | Cached Audio FPS |
| :--- | ---: | :---: | :--- | ---: | ---: |
| 288 × 512 | 2 | ×4 | 1152 × 2048 | **33.87** | **35.69** |
| 288 × 512 | 3 | ×4 | 1152 × 2048 | **27.17** | **28.29** |
| 304 × 528 | 2 | ×4 | 1216 × 2112 | **31.72** | **32.94** |
| 304 × 528 | 3 | ×4 | 1216 × 2112 | **25.22** | **26.59** |
| 320 × 568 | 2 | ×4 | 1280 × 2272 | **27.31** | **28.51** |
| 336 × 592 | 2 | ×4 | 1344 × 2368 | **24.38** | **25.67** |

<details>
<summary>Voice-driven upscaling tests</summary>

All rows start from 288 × 512 with two denoising steps and use stock FP16 Real-ESRGAN General at native ×4. Render throughput runs from supplied speech to encoded avatar video. The Qwen rows replay recorded PCM from the first supplied audio packet.

| Speech input | Case | Output | Encoded frames | Render FPS |
| :--- | :--- | :--- | ---: | ---: |
| Complete WAV | 5.65 s long reply | 1152 × 2048 | 145 | **30.47** |
| Complete WAV | Back-to-back short reply | 1152 × 2048 | 37 | **25.76** |
| Complete WAV | Back-to-back long reply | 1152 × 2048 | 145 | **31.01** |
| Qwen PCM replay | Short reply | 1152 × 2048 | 133 | **29.10** |
| Qwen PCM replay | Follow-up reply | 1152 × 2048 | 181 | **33.53** |
| Qwen PCM replay | Reply after interruption | 1152 × 2048 | 265 | **36.26** |

</details>

### Quantized two-step output without super-resolution

Vidu renders at the listed portrait resolution in two denoising steps. Throughput includes LightVAE decoding and MP4 encoding. Both precision modes preserve the original BF16 projections. The tables show runs averaging at least **24 FPS**.

#### NVFP4 and layer skipping

FPS measured on 30-second requests with uncached audio. The 21-layer variants skip layers 17–19 using 1-based indexing.

| Ours Output | W8A8 · 21 layers | NVFP4 · 24 layers | NVFP4 · 21 layers |
| :--- | ---: | ---: | ---: |
| 360 × 640 | **25.35** | — | — |
| **368 × 656** | **24.45** | **25.72** | — |
| **384 × 688** | — | — | **26.34** |
| 392 × 704 | — | — | **24.41** |

- **Stable at 384 × 688.** NVFP4 with 21 layers averaged **26.34 FPS**, with all 59 output intervals within 500 ms and a maximum of 499.7 ms. At 392 × 704 it averaged **24.41 FPS**, with 16 intervals over 500 ms.
- **Stable at 368 × 656 with all 24 layers.** NVFP4 averaged **25.72 FPS**, with all 59 intervals within 500 ms.
- **Quality at 384 × 688.** The 21-layer run executed 208 NVFP4 projections and preserved 45 BF16 projections. Its SSIM against the 24-layer NVFP4 run on the same clip was 0.867.

<details>
<summary>W8A8 baseline · 24 layers</summary>

The cached column shows the fastest measured run at each resolution.

| Ours Output | Uncached Audio FPS | Cached Audio FPS |
| :--- | ---: | ---: |
| 288 × 512 | — | **42.98** |
| 304 × 544 | — | **38.75** |
| 320 × 568 | — | **34.08** |
| 336 × 592 | — | **31.89** |
| 352 × 624 | **26.48** | **29.61** |
| 352 × 640 | **25.46** | **26.91** |
| 360 × 640 | — | **25.13** |
| 368 × 656 | — | **24.01** |

The W8A8 baseline reached **25.46 FPS** at 352 × 640 with all 59 output intervals within 500 ms. The longest interval was 494 ms.

The larger runs use expandable CUDA allocator segments and share packed KV scratch across ten attention layers, or across 16 layers for 368 × 656 and above. At 360 × 640 the runner pads the backbone input to 368 × 640 and crops back to the listed output size. At 368 × 656, three of nine short-clip delivery intervals exceeded 500 ms.

</details>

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

### Vidu S3 Avatar Mini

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

### tiny-sr4x

Download the distilled native ×4 checkpoint from either model hub. Launcher integration is pending. [Hugging Face](https://huggingface.co/yunfengWu/tiny-sr4x) · [ModelScope](https://www.modelscope.cn/models/WillWu111/tiny-sr4x)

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
