<h1 align="center">Efficient Vidu S3</h1>

<p align="center">Real-time Vidu S3 Avatar Mini inference with Rust and CUDA on NVIDIA RTX 5090 and GB10, plus an offline pipeline on Ascend 910B.</p>

<p align="center">
  <a href="https://aaaaxiaoxu.github.io/Efficient-Vidu-S3/"><img src="https://img.shields.io/badge/Project%20Page-Video%20Comparisons-E1FD09?style=flat&amp;logo=github&amp;logoColor=white" alt="Project Page: Video Comparisons"></a>
  <a href="https://huggingface.co/yunfengWu/Efficient-Vidu-s3"><img src="https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?style=flat&amp;logo=huggingface&amp;logoColor=FFD21E" alt="Hugging Face Weights"></a>
  <a href="https://www.modelscope.cn/models/WillWu111/Efficient-Vidu-s3"><img src="https://img.shields.io/badge/ModelScope-Weights-624AFF?style=flat" alt="ModelScope Weights"></a>
</p>

https://github.com/user-attachments/assets/6b2f0cf5-d9b1-40a7-be6e-a0b4c8115adf

*Nine dialogues comparing the official Vidu S3 Refiner (left) and our Real-ESRGAN General ×4 pipeline (right). The FPS labels refer to earlier generation benchmarks. [Compare all 13 scenes](https://aaaaxiaoxu.github.io/Efficient-Vidu-S3/).*

![3×3 portrait crop comparison](https://raw.githubusercontent.com/aaaaxiaoxu/Efficient-Vidu-s3/bdb98c15dc68f5b1044326722743820fcb140b75/assets/portrait_zoom_grid.png)

## 🔥 News

**2026-12-14**

- **[Ascend 910B3](src/ascend910b/)**: Released an offline Avatar Mini pipeline with sparse attention and TinySR4x. One NPU achieved [25.65 FPS](src/ascend910b/README.md#measured-throughput) across three warm 1024 × 2048 renders, including MP4 encoding.
- **[Vidu S3 Studio](studio/README.md#pipeline)**: The RTX 5090 worker now streams Qwen Omni replies as avatar video and stays loaded across conversation turns.
- **[NVIDIA GB10](#gb10-generation-and-super-resolution)**: Added two-step NVFP4/BF16 inference with three CUDA streams that overlap denoising, LightVAE decoding and fused TinySR4x upscaling.
- **[RTX 5090 batch inference](#run-rtx-5090)**: The launcher now defaults to three denoising steps, with optional NVFP4, layer skipping and TinySR4x. You can also [upscale an existing MP4](#upscale-a-video-from-an-existing-vidu-pipeline) without loading Vidu.

**2026-12-13**

- **[Rust and CUDA runtime](#contributions)**: Released the RTX 5090 runtime with overlapping denoising and LightVAE decoding, reusable GPU memory for the KV cache and custom C++/CUDA kernels. We also shared the [TinySR4x weights](#model-weights).

## Start here

| Goal | Hardware | Entry point |
| :--- | :--- | :--- |
| Talk to an avatar from a phone or laptop | RTX 5090 server | [Studio quick start](#studio-quick-start) · Qwen Omni via DashScope |
| Make an MP4 from a portrait and speech | RTX 5090 | [Build](#build-rtx-5090) → [Run](#run-rtx-5090) · optional TinySR4x |
| Make an MP4 from a portrait and speech | GB10 | [GB10 launcher](#gb10-generation-and-super-resolution) · fused TinySR4x |
| Upscale an existing MP4 | CUDA GPU | [Standalone upscaler](#upscale-a-video-from-an-existing-vidu-pipeline) · TinySR4x only |
| Test a single push-to-talk turn | RTX 5090 | [Browser benchmark](#browser-voice-interaction) · fixed reply or speech services |

[Model weights](#model-weights) · [Benchmarks](#real-time-benchmarks) · [Contributions](#contributions) · [Source layout](#source-layout)

## Studio quick start

https://github.com/user-attachments/assets/76c96d69-9f25-4af6-b910-6bbc721f4585

Studio uses Qwen Omni for conversation and Vidu S3 Avatar Mini for video. It runs all 24 layers in three steps with W8A8 + BF16 weights, then upscales 288 × 512 to 1152 × 2048 with TinySR4x.

**Before you start:** check the [RTX 5090 prerequisites](#build-rtx-5090). Studio needs at least **28 GiB of free VRAM**, Git, Python 3.12 with `venv`, Node.js 22.12+ and npm. Keep `ffmpeg` on your `PATH`.

**1. Install Studio.** The installer builds the runtime and web client. Skip the manual build below.

```bash
git clone https://github.com/aaaaxiaoxu/Efficient-Vidu-S3.git
cd Efficient-Vidu-S3
bash install.sh
cp -n .env.example .env
chmod 600 .env
```

**2. Configure the server.** Download the [model weights](#model-weights) separately. Set these values in `.env`:

```dotenv
MODEL_PATH=/absolute/path/to/weights
DASHSCOPE_API_KEY=your_key
```

`MODEL_PATH` must point to the directory containing `vidu/` and `tiny_sr4x.safetensors`. Use a DashScope key with realtime model access and available quota.

**3. Check the installation and start Studio.**

```bash
bash start.sh --check
bash start.sh --share --share-minutes 30
```

`--check` validates local files and settings without loading the models or testing the key. The second command starts Studio and prints a temporary HTTPS link. The 30-minute timer starts after link verification. Omit `--share-minutes 30` to run until stopped.

**4. Join from a phone or laptop.** Open the **Public URL** printed in the terminal and enter the **Temporary access code** in **访问口令**. Choose a voice and use the [included portrait](studio/portrait.md) or an authorized photo.

Click **开始通话** (Start call), allow microphone access and speak when you see **正在聆听** (Listening). Ask follow-up questions in the same call. Use **打断** to interrupt or **结束通话** to hang up.

> [!IMPORTANT]
> Keep the DashScope key on the server, never in the browser or in Git. The relay carries call traffic. Anyone with the link and access code can use your GPU and paid quota. Press Ctrl+C to stop Studio and the relay.

<details>
<summary>中文操作说明</summary>

在 RTX 5090 服务器上运行第 1 步的安装命令，另行准备[模型权重](#model-weights)。在服务器的 `.env` 中填写权重根目录的绝对路径和百炼 API Key，再执行第 3 步的检查和启动命令。

在手机或电脑上打开终端打印的 **Public URL**，用 **Temporary access code** 填写「访问口令」，不要填写百炼 Key。点击「开始通话」并允许使用麦克风，等「正在聆听」出现后再说话。通话会消耗百炼额度。上面的示例在链接验证通过 30 分钟后自动关闭。

</details>

<details>
<summary>Private access over SSH</summary>

Run `bash start.sh --no-share` on the GPU host instead of the share command. For a remote host, run this on your laptop, replacing the server name and ports as needed:

```bash
ssh -N -L 127.0.0.1:7860:127.0.0.1:7860 user@your-server
```

Open [localhost:7860](http://127.0.0.1:7860/) on your laptop. This is a private tunnel, not a public link.

</details>

The default WebSocket transport uses one browser-facing port and needs neither TURN nor UDP. See the [Studio guide](studio/README.md) for DashScope regions, custom domains and optional WebRTC.

## Model weights

Studio and both batch launchers share these files. Use `weights/` as the root or symlink existing files into it. The build scripts do not download weights.

| Component | Path under `weights/` | Source |
| :--- | :--- | :--- |
| Vidu S3 Avatar Mini | `vidu/avatar-mini/backbone/quantized/`<br>`vidu/audio_vae/`<br>`vidu/lightvae/decoder.safetensors` | [Hugging Face](https://huggingface.co/GensPI/Vidu-S3) · [ModelScope](https://modelscope.cn/models/GensPI/Vidu-S3) |
| Text encoder | `t5gemma/` | [T5Gemma](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) |
| Video VAE | `Wan2.2_VAE.pth` | [Wan 2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) |
| Speech encoder | `wav2vec2/` | [wav2vec2](https://huggingface.co/facebook/wav2vec2-base-960h) |
| TinySR4x | `tiny_sr4x.safetensors` | [Hugging Face](https://huggingface.co/yunfengWu/Efficient-Vidu-s3) · [ModelScope](https://www.modelscope.cn/models/WillWu111/Efficient-Vidu-s3) |

**TinySR4x** is required for Studio, GB10 and the push-to-talk benchmark. On RTX 5090, batch generation can skip it for native output. The [standalone upscaler](#upscale-a-video-from-an-existing-vidu-pipeline) needs only this checkpoint.

<details>
<summary>Expected directory tree and GB10 reference checksum</summary>

```text
weights/
├── tiny_sr4x.safetensors
├── Wan2.2_VAE.pth
├── t5gemma/
├── wav2vec2/
└── vidu/
    ├── avatar-mini/backbone/quantized/
    ├── audio_vae/
    └── lightvae/decoder.safetensors
```

Use the complete T5Gemma directory. If you reuse a four-shard encoder-only cache, include its matching `model.safetensors.index.json` and tokenizer files.

The TinySR4x checkpoint used in the GB10 reference run has SHA-256 `d73e832442ff55674bd511058d83b41423cd9ce75a1e28d24aa7d7b37c3eea56`. The loader checks the model structure and runs TinySR4x in FP16. See `sr_sha256` in `timings.json` for the checkpoint used in your run.

</details>

## Batch generation

Run commands from the repository root. Use the [model files](#model-weights), a reference image (`portrait.png`), speech (`speech.wav`) and a UTF-8 prompt (`prompt.txt`). Choose a fresh output directory for each run.

The RTX 5090 launcher accepts **3.5 to 8 seconds** in half-second increments (7 to 16 chunks), or **30 seconds** (60 chunks). GB10 accepts **4, 5 or 30 seconds**. The default is 5 seconds for both. Shorter audio is padded with silence; longer audio is rejected. The portrait occupies the first frame, so 5 seconds of speech produces 121 frames at 24 fps.

### Build (RTX 5090)

Use Linux x86-64, an RTX 5090 (32 GB), an NVIDIA driver, CUDA Toolkit 12.8, a C++20 host compiler, Python 3.12, Rust and FFmpeg with libx264/AAC. The tested versions were PyTorch 2.8.0+cu128, Triton 3.4.0 and Rust 1.85.1.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
./scripts/setup_upstream.sh
./scripts/build.sh
```

### Run (RTX 5090)

The default is **288 × 512, three steps, 24 layers, W8A8 + BF16**. Choose one of these outputs:

**Native resolution** → `runs/portrait/avatar/avatar_lr.mp4`

```bash
./scripts/run_avatar.sh weights portrait.png speech.wav prompt.txt runs/portrait
```

**TinySR4x, 1152 × 2048** → `runs/portrait_x4/avatar/avatar_tiny_sr4x.mp4`

```bash
VIDU_SR_WEIGHTS=weights/tiny_sr4x.safetensors \
  ./scripts/run_avatar.sh weights portrait.png speech.wav prompt.txt runs/portrait_x4
```

The launcher writes per-stage metrics to `timings.json` alongside the video and model load times to `resident_load.json` in the run directory.

<details>
<summary>Resolution, duration, NVFP4 and layer skipping</summary>

Append `[WIDTHxHEIGHT] [STEPS] [CHUNKS]` after the output directory. For example, `512x288 3 60` selects landscape, three steps and 30 seconds. Pass named options last.

These flags work independently in `run_avatar.sh` and `run_interactive.sh`. They do not change Studio.

| Setting | Default | Alternative |
| :--- | :--- | :--- |
| Denoising | `--steps 3` | `--steps 2` |
| Backbone | `--quantization official` | `--quantization nvfp4` |
| Layers | All 24 | `--drop-layers 17,18,19` keeps 21 |

Use distinct, comma-separated layer numbers from 1 to 23. NVFP4 requires native CUTLASS kernels. For the CUDA 12.8 build above, install the optional [vLLM dependency](https://docs.vllm.ai/en/v0.10.2/getting_started/installation/gpu.html):

```bash
python -m pip install -r requirements.txt 'vllm==0.10.2' --extra-index-url https://download.pytorch.org/whl/cu128
```

To combine all three options with TinySR4x:

```bash
VIDU_SR_WEIGHTS=weights/tiny_sr4x.safetensors \
  ./scripts/run_avatar.sh weights portrait.png speech.wav prompt.txt runs/portrait_x4_nvfp4 \
  --steps 2 --quantization nvfp4 --drop-layers 17,18,19
```

Check `timings.json` for the applied schedule, skipped layers and NVFP4 execution counts.

</details>

### Run a project-page case (RTX 5090)

The [13 bundled dialogue cases](examples/cases.json) use the original portraits, driving audio and prompts from the [project page](https://aaaaxiaoxu.github.io/Efficient-Vidu-S3/). The launcher chooses the original clip length and runs at 288 × 512 with three denoising steps. It defaults to Golden hour (`atrium`).

After building the RTX 5090 runtime, list the presets or run a case by ID:

```bash
python3 scripts/run_example.py --list
python3 scripts/run_example.py --case p17_zh1 --weights weights
```

This writes `runs/p17_zh1/avatar/avatar_lr.mp4`. Set `VIDU_SR_WEIGHTS=weights/tiny_sr4x.safetensors` to render the ×4 output with the same input, or pass `--output` to choose a fresh run directory.

### GB10 generation and super-resolution

GB10 uses 24 layers, two steps and mixed NVFP4/BF16. FP16 TinySR4x upscales **204 × 458 → 816 × 1832**.

Use Linux aarch64, an SM121-capable CUDA toolkit, Python 3.12 with development headers, Rust, DejaVu Sans and FFmpeg with libx264/AAC. The launcher checks for **42 GiB of available unified memory** before loading.

Install GB10-compatible builds of PyTorch, Triton and vLLM first. **Do not use the RTX 5090 wheels or binaries.**

```bash
python -m pip install -r requirements-gb10.txt
./scripts/setup_upstream.sh
./scripts/build.sh --gb10
./scripts/run_gb10.sh weights portrait.png speech.wav prompt.txt runs/gb10
```

Output: `runs/gb10/avatar_tiny_sr4x.mp4` with audio and an AI-generated label, plus `resident_load.json` and `timings.json`. Use `--chunks 8`, `--chunks 10` or `--chunks 60` to set duration. For a 30-second export, allow about 3 GiB for host RGB frames in addition to the model. Encoding runs after the timed region.

<details>
<summary>GB10: compare generation alone, PyTorch TinySR4x and fused TinySR4x</summary>

```bash
./scripts/run_gb10.sh weights portrait.png speech30.wav prompt.txt runs/gb10-ab \
    --chunks 60 --benchmark-only --compare
```

`--benchmark-only` keeps a bounded frame buffer and writes no video. `--compare` checks that all three runs use identical pre-upscale RGB frames and also times the two upscalers in isolation.

In `timings.json`, `runs.fused.ready_s` lists frame completion times. `runs.fused.min_preroll_s` estimates the initial buffer needed to play this clip at 24 fps. See [timing definitions](#real-time-benchmarks) before comparing results.

</details>

<details>
<summary>Build details and environment overrides for both GPUs</summary>

- **RTX 5090:** `scripts/build.sh` builds the Rust dispatcher, CUDA driver runtime and SM120 extension in `bin/`. A clean virtual environment uses the PyTorch SDPA fallback when `flash-attn` and `sageattention` are absent.
- **GB10:** `scripts/build.sh --gb10` targets SM121 in `bin/gb10/`. The tested stack used CUDA 13.0, PyTorch 2.14.0, Triton 3.8.0, vLLM `0.35.0rc1.dev438+g3b3ffc977`, cuDNN 9.24 and cuDNN frontend 1.34.0. The launcher checks for CUTLASS FP4 and fused SwiGLU packing.
- **Paths:** `scripts/setup_upstream.sh` fetches a pinned Vidu S3 revision and applies [compatibility changes](scripts/adapt_upstream.py). Override `VIDU_UPSTREAM_DIR` or `VIDU_BUILD_DIR` consistently at build and run time. Set `CUDA_HOME`, `PYTHON`, `RUSTC` or `LIBCUDA_DIR` as needed. The last points to the directory containing link-time `libcuda.so`; the driver supplies `libcuda.so.1` at runtime.
- **Launchers:** `VIDU_SR_WEIGHTS` specifies the TinySR4x checkpoint. To serialize jobs on one GPU, set `VIDU_GPU_LOCK` to the same lock file across launchers.

</details>

## Other tools

### Upscale a video from an existing Vidu pipeline

Use the [RTX 5090 Python dependencies](requirements.txt) with a CUDA build of PyTorch and FFmpeg. No Vidu backbone or Rust build is needed. Supply a constant-frame-rate MP4 and a new output path. TinySR4x preserves the frame rate and copies the first audio stream, if present.

```bash
python scripts/upscale_video.py coarse.mp4 enhanced.mp4 --sr-weights weights/tiny_sr4x.safetensors
```

### Browser voice interaction

For an ongoing Qwen Omni conversation, use [Studio](#studio-quick-start). The RTX 5090 push-to-talk benchmark below processes one turn at a time and accepts up to 12 seconds of reply audio.

<details>
<summary>Test playback with a fixed WAV or connect separate voice services</summary>

After the [RTX 5090 build](#build-rtx-5090), try a **fixed reply**. This tests rendering and playback without generating an answer to your question.

```bash
./scripts/run_interactive.sh \
  --weights weights --image portrait.png --prompt-file prompt.txt \
  --sr-weights weights/tiny_sr4x.safetensors --fixture-reply speech.wav
```

Open [localhost:18765](http://127.0.0.1:18765/) in a browser with H.264 Media Source Extensions support. For a remote server, forward port 18765 over SSH. The server sends fragmented MP4 as it encodes the reply. Per-turn logs go to `runs/interaction_metrics/`.

For **generated replies**, omit `--fixture-reply` and configure a provider with `audio/transcriptions`, `chat/completions` and `audio/speech` endpoints. The speech endpoint must return WAV.

```bash
export VIDU_BENCH_BASE_URL=https://your-provider.example/v1
export VIDU_BENCH_ASR_MODEL=your-asr-model
export VIDU_BENCH_CHAT_MODEL=your-chat-model
export VIDU_BENCH_TTS_MODEL=your-tts-model
export VIDU_BENCH_VOICE=your-voice
read -rsp 'Voice provider API key: ' VIDU_BENCH_API_KEY
export VIDU_BENCH_API_KEY
printf '\n'

./scripts/run_interactive.sh \
  --weights weights --image portrait.png --prompt-file prompt.txt \
  --sr-weights weights/tiny_sr4x.safetensors
```

</details>

## Real-time benchmarks

Playback is **24 fps**. The launchers time different parts of a request. Their FPS values are not directly comparable, and neither measures voice response latency.

| Launcher | Metric in `timings.json` | Timed work |
| :--- | :--- | :--- |
| RTX 5090 | `frames / wall_s` | Audio conditioning for new audio, generation, LightVAE, optional upscaling and MP4 encoding |
| GB10 | `runs.fused.fps` | After warm-up: prefill, backbone, LightVAE, TinySR4x and RGB8 readback. Excludes audio preparation and encoding |

Both exclude model loading. The two performance tables below use **one RTX 5090** and uncached audio. Dimensions are **width × height**.

### With native ×4 super-resolution

With all 24 layers and W8A8 + BF16, **1152 × 2048** output reached **27.17 FPS at three steps** and **33.87 FPS at two**. These measurements used stock FP16 Real-ESRGAN General.

| Backbone output | Final output | 3 steps (FPS) | 2 steps (FPS) |
| :--- | :--- | ---: | ---: |
| 288 × 512 | 1152 × 2048 | 27.17 | 33.87 |
| 304 × 528 | 1216 × 2112 | 25.22 | 31.72 |
| 320 × 568 | 1280 × 2272 | — | 27.31 |
| 336 × 592 | 1344 × 2368 | — | 24.38 |

Each cell shows the fastest measured run at or above 24 FPS for that configuration. A dash means no result is listed.

### Quantized two-step output without super-resolution

Each run used 30 seconds of audio. Both precision settings keep the original BF16 projections. The 21-layer runs skip blocks 17–19 (one-based). Only configurations averaging at least 24 fps are shown.

| Output | W8A8 · 21 layers | NVFP4 · 24 layers | NVFP4 · 21 layers |
| :--- | ---: | ---: | ---: |
| 360 × 640 | **25.35** | — | — |
| **368 × 656** | **24.45** | **25.72** | — |
| **384 × 688** | — | — | **26.34** |
| 392 × 704 | — | — | **24.41** |

**Average FPS can hide stalls.** At 384 × 688, the 21-layer NVFP4 run delivered all 59 intervals within 500 ms (maximum 499.7 ms). At 392 × 704 it still averaged 24.41 FPS, but 16 intervals exceeded 500 ms. With all 24 layers, the 368 × 656 NVFP4 run met all 59 deadlines.

At 384 × 688, the 21-layer model used 208 NVFP4 and 45 BF16 projections. Its SSIM against the 24-layer NVFP4 output on the same clip was 0.867.

## Contributions

- **Rust scheduling.** The runtime overlaps denoising and LightVAE decoding on two CUDA streams with up to two chunks in flight. It reuses GPU memory for the attention KV cache. GB10 adds a third stream for framewise super-resolution.
- **C++ and CUDA kernels.** Custom kernels handle groupwise INT8 activation quantization, fused SwiGLU and quantization, KV packing with rotary embeddings, and tiled INT8 Tensor Core matrix multiplication.
- **Mixed precision and pruning.** The vLLM/CUTLASS adapter packs W8A8 projection weights into NVFP4 and quantizes input activations at runtime. GB10 converts 238 projections and retains 51 in BF16. No separate NVFP4 checkpoint is needed. Residual RMS measurements informed the [RTX 5090 layer-skipping experiments](#quantized-two-step-output-without-super-resolution).
- **Native ×4 super-resolution.** TinySR4x upscales decoded RGB frames as Vidu generates them. It turns a 288 × 512 portrait into 1152 × 2048 output. [TinySR4x weights](https://huggingface.co/yunfengWu/Efficient-Vidu-s3)

<details>
<summary>Pruning analysis: residual RMS for all 24 backbone blocks</summary>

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

## Source layout

| Directory | Contents |
| :--- | :--- |
| [`frontend/`](frontend/) | Static video comparison gallery |
| [`studio/`](studio/) and [`app.py`](app.py) | Continuous voice calls and browser client |
| [`scripts/`](scripts/) | Setup, build and launch commands |
| [`src/interaction/`](src/interaction/) | Push-to-talk benchmark |
| [`src/runtime/`](src/runtime/) and [`src/tuning/`](src/tuning/) | Shared inference worker, model adapters and kernel profiles |
| [`src/gb10/`](src/gb10/) | SM121 generation, fused TinySR4x and benchmarks |
| [`src/rust/`](src/rust/) and [`src/cuda/`](src/cuda/) | GPU scheduler, CUDA kernels and extension builder |

## Attribution

This product is based on Vidu S3. The upstream code and models are subject to the official license and applicable model terms. The setup script retrieves the original source from the upstream repository.

[Upstream license](https://github.com/shengshu-ai/Vidu-S3/blob/c03189aacaf4aed85d3cb26ef35ddae150c3086f/LICENSE) · [NOTICE](https://github.com/shengshu-ai/Vidu-S3/blob/c03189aacaf4aed85d3cb26ef35ddae150c3086f/NOTICE) · [Third-party notices](https://github.com/shengshu-ai/Vidu-S3/blob/c03189aacaf4aed85d3cb26ef35ddae150c3086f/THIRD_PARTY_NOTICES.md)
