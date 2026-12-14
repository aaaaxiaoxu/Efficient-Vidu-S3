<h1 align="center">Efficient Vidu S3</h1>

<p align="center">Real-time talking avatars with Vidu S3 Avatar Mini on NVIDIA RTX 5090 and GB10</p>

<p align="center">
  <a href="https://aaaaxiaoxu.github.io/Efficient-Vidu-S3/"><img src="https://img.shields.io/badge/Project%20Page-Video%20Comparisons-E1FD09?style=flat&amp;logo=github&amp;logoColor=white" alt="Project Page: Video Comparisons"></a>
  <a href="https://huggingface.co/yunfengWu/Efficient-Vidu-s3"><img src="https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?style=flat&amp;logo=huggingface&amp;logoColor=FFD21E" alt="Hugging Face Weights"></a>
  <a href="https://www.modelscope.cn/models/WillWu111/Efficient-Vidu-s3"><img src="https://img.shields.io/badge/ModelScope-Weights-624AFF?style=flat" alt="ModelScope Weights"></a>
</p>

https://github.com/user-attachments/assets/916977dd-248f-41a1-a41b-b43dcdcda95e

*Five dialogues: official Vidu S3 Refiner on the left, Real-ESRGAN General ×4 on the right. The FPS labels show generation speed, not playback speed. [Compare all 13 scenes](https://aaaaxiaoxu.github.io/Efficient-Vidu-S3/).*

## Start here

| Goal | Hardware | Entry point |
| :--- | :--- | :--- |
| Talk to an avatar from a phone or laptop | RTX 5090 server | [Studio quick start](#studio-quick-start) · Qwen Omni via DashScope |
| Render a portrait and speech to MP4 | RTX 5090 | [Build](#build-rtx-5090) → [Run](#run-rtx-5090) · optional TinySR4x |
| Render a portrait and speech to MP4 | GB10 | [GB10 launcher](#gb10-generation-and-super-resolution) · fused TinySR4x |
| Upscale an existing MP4 | CUDA GPU | [Standalone upscaler](#upscale-a-video-from-an-existing-vidu-pipeline) · TinySR4x only |

[Model weights](#model-weights) · [Benchmarks](#real-time-benchmarks) · [Contributions](#contributions) · [Source layout](#source-layout)

## Studio quick start

Studio uses Qwen Omni for conversation and Vidu S3 Avatar Mini for video. It runs all 24 layers in three steps with W8A8 + BF16 weights, then upscales 288 × 512 to 1152 × 2048 with TinySR4x.

On the GPU server, use the [RTX 5090 build environment](#build-rtx-5090) with **28 GiB of free GPU memory**, Python 3.12 with `venv`, Git, Node.js 22.12+ and npm. Keep `ffmpeg` on your `PATH`.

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

**3. Check the installation and start a call.**

```bash
bash start.sh --check
bash start.sh --share --share-minutes 30
```

`--check` validates local files and settings without loading the models or testing the key. The second command starts Studio and prints a temporary HTTPS link. The 30-minute timer starts after link verification. Omit `--share-minutes 30` to run until stopped.

**4. Connect from a phone or laptop.** Open the **Public URL** printed in the terminal. Enter the **Temporary access code** in **访问口令**, click **开始通话** and allow microphone access. Speak when you see **正在聆听**. You can interrupt with **打断** or hang up with **结束通话**.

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

The default WebSocket transport uses one browser-facing port and needs neither TURN nor UDP. See the [Studio guide](studio/README.md) for other regions, custom domains and optional WebRTC.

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

The GB10 reference run used G9450 (SHA-256 `d73e832442ff55674bd511058d83b41423cd9ce75a1e28d24aa7d7b37c3eea56`). The loader checks the model structure and runs TinySR4x in FP16. See `sr_sha256` in `timings.json` for the checkpoint used in your run.

</details>

## Batch generation

### Build (RTX 5090)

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

### Run (RTX 5090)

Supply a reference portrait, a driving speech file, and a UTF-8 prompt file. The default uses **three denoising steps**, the official **W8A8 + BF16** weights, and **all 24 backbone layers**. Specify the dimensions as width × height. Use `288x512` for portrait or `512x288` for landscape.

Each chunk covers 0.5 seconds. The supported chunk counts are `8`, `10`, and `60`, corresponding to 4, 5, and 30 seconds. The runner pads shorter audio with silence and rejects audio longer than the selected duration.

```bash
./scripts/run_avatar.sh weights portrait.png speech.wav prompt.txt runs/portrait
```

The script writes a 24 FPS video to `runs/portrait/avatar/avatar_lr.mp4`. The accompanying `timings.json` records per-stage timings and GPU runtime metrics. Calculate processing throughput as `frames / wall_s`. The worker's initial load time is recorded separately in `resident_load.json`.

Use `VIDU_UPSTREAM_DIR` and `VIDU_BUILD_DIR` to override the upstream source and build directories. Jobs sharing a GPU can use the same `VIDU_GPU_LOCK` file to run one at a time.

#### Generate a 1152 × 2048 portrait video

Use the same Avatar Mini weights, portrait, driving audio, and prompt as the low-resolution launcher. This command runs Vidu at **288 × 512** with three denoising steps and streams decoded RGB through TinySR4x before MP4 encoding.

```bash
VIDU_SR_WEIGHTS=weights/tiny_sr4x.safetensors \
  ./scripts/run_avatar.sh weights portrait.png speech.wav prompt.txt runs/portrait_x4
```

The resulting video with audio is at `runs/portrait_x4/avatar/avatar_tiny_sr4x.mp4`.

#### Choose steps, quantization, and pruning

The batch and browser launchers accept the same three options. Each option can be set independently, with or without TinySR4x in the batch launcher.

| Setting | Default | Optional setting |
| :--- | :--- | :--- |
| Denoising steps | `--steps 3` | `--steps 2` |
| Backbone precision | `--quantization official` (official W8A8 + BF16) | `--quantization nvfp4` (convert W8A8 projections to NVFP4 and retain BF16 projections) |
| Backbone layers | All 24 layers | `--drop-layers 17,18,19` (skip these one-based layers and run the remaining 21) |

The batch launcher still accepts the positional arguments `[WIDTHxHEIGHT] [STEPS] [CHUNKS]`. Pass named options after those arguments. To prune a custom set, pass distinct comma-separated layer numbers from 1 to 23.

NVFP4 packs the official checkpoint at runtime and requires a vLLM build with native CUTLASS NVFP4 kernels. For the RTX 5090 CUDA 12.8 and PyTorch 2.8 setup above, install the optional dependency using the [vLLM CUDA 12.8 wheels](https://docs.vllm.ai/en/v0.10.2/getting_started/installation/gpu.html).

```bash
python -m pip install -r requirements.txt 'vllm==0.10.2' --extra-index-url https://download.pytorch.org/whl/cu128
```

For example, this runs two steps with NVFP4 and skips layers 17–19 before ×4 upscaling.

```bash
VIDU_SR_WEIGHTS=weights/tiny_sr4x.safetensors \
  ./scripts/run_avatar.sh weights portrait.png speech.wav prompt.txt runs/portrait_x4_nvfp4 \
  --steps 2 --quantization nvfp4 --drop-layers 17,18,19
```

The timing report records the applied denoising schedule, active and skipped layers, and NVFP4 execution counts when enabled.

### GB10 generation and super-resolution

The GB10 launcher runs **24 layers, two steps, 204 × 458**, with LightVAE and native FP16 TinySR4x. It uses the [same weights](#model-weights) as the RTX 5090 code. The 238 W8A8 projections are packed into NVFP4 in memory; their input activations are quantized at runtime. The 51 BF16 projections stay in BF16. There is no separate NVFP4 checkpoint.

Use a Linux aarch64 environment with an SM121-capable CUDA toolkit, Python 3.12 and development headers, Rust, DejaVu Sans and FFmpeg with libx264/AAC. Start with compatible CUDA builds of PyTorch, Triton and vLLM **for GB10**, not the x86-64 wheels above. The tested stack used CUDA 13.0, torch 2.14.0, Triton 3.8.0, vLLM 0.35.0rc1.dev438+g3b3ffc977, cuDNN 9.24 and cuDNN frontend 1.34.0. The launcher checks for CUTLASS FP4 and fused SwiGLU packing before model loading.

```bash
python -m pip install -r requirements-gb10.txt
./scripts/setup_upstream.sh
./scripts/build.sh --gb10
./scripts/run_gb10.sh weights portrait.png speech.wav prompt.txt runs/gb10
```

Use a fresh output directory. The default is 10 half-second chunks; `--chunks 8`, `10` and `60` accept up to 4, 5 and 30 seconds of speech. Shorter audio is padded; longer audio is rejected. The first frame is the portrait head. The launcher writes `avatar_tiny_sr4x.mp4` with audio and the AI-generated label, plus `resident_load.json` and `timings.json`. Encoding runs **after** the timed region. For a 30-second export, allow about 3 GiB for host RGB frames beyond the model working set.

To compare generation alone, the existing PyTorch TinySR4x implementation and the fused path on the same inputs:

```bash
./scripts/run_gb10.sh weights portrait.png speech30.wav prompt.txt runs/gb10-ab \
    --chunks 60 --benchmark-only --compare
```

`--benchmark-only` uses a bounded output ring instead of saving a video. `--compare` also measures isolated SR on the same generated frames and verifies the pre-SR RGB hashes. In `timings.json`, `runs.fused.fps` measures **prefill through the final host RGB8 frame**, after warm-up. This includes the backbone, LightVAE, framewise SR, packing and readback, not model loading, audio conditioning, encoding, playback or voice services. `ready_s` lists frame completion times; `min_preroll_s` estimates the initial buffer needed for this clip at 24 fps. These numbers are not browser or end-to-end streaming measurements.

The GB10 build goes to `bin/gb10/`. Set `CUDA_HOME`, `LIBCUDA_DIR` (directory containing link-time `libcuda.so`), `PYTHON` or `RUSTC` if needed. Use the same `VIDU_BUILD_DIR` for build and run when overriding it. The launcher also honors `VIDU_UPSTREAM_DIR`, `VIDU_GPU_LOCK` and `VIDU_SR_WEIGHTS`.

## Other tools

### Upscale a video from an existing Vidu pipeline

Pass a constant-frame-rate Vidu MP4 to the standalone upscaler. Use the coarse Vidu output as the input when you want to apply ×4 to the backbone resolution. The script preserves the video frame rate and copies the first audio stream.

```bash
python scripts/upscale_video.py coarse.mp4 enhanced.mp4 --sr-weights weights/tiny_sr4x.safetensors
```

### Browser voice interaction

For continuous voice conversation with Qwen Omni and a single browser-facing port, use [Studio](studio/README.md). The push-to-talk benchmark below is a separate application.

Start the local push-to-talk demo with the same Vidu inputs and TinySR4x weights. A fixture reply lets you try playback and video generation before configuring a voice provider.

```bash
./scripts/run_interactive.sh \
  --weights weights --image portrait.png --prompt-file prompt.txt \
  --sr-weights weights/tiny_sr4x.safetensors --fixture-reply speech.wav
```

Open `http://127.0.0.1:18765` in a browser that supports H.264 Media Source Extensions. For a remote GPU, forward port 18765 over SSH. Once the reply audio is available, the server generates the avatar video and sends fragmented MP4 as frames are encoded. It processes one turn at a time and accepts reply audio up to 12 seconds.

To generate spoken replies, omit `--fixture-reply` and configure a server with `audio/transcriptions`, `chat/completions`, and `audio/speech` endpoints. The speech endpoint should return WAV. Supply the API key through your environment.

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

Per-turn timings are saved under `runs/interaction_metrics/`. Set the same `VIDU_GPU_LOCK` path in the batch launcher and browser demo when they share a GPU.

## Real-time benchmarks

All measurements use one RTX 5090 and Vidu S3 Avatar Mini. The tables cover portrait Vidu coarse outputs of 288 × 512 or larger. The super-resolution table lists sustained benchmarks at or above **24 FPS**. Dimensions are width × height.

Throughput is encoded frames divided by request wall time with the models already loaded. It includes generation, LightVAE decoding, any upscaling, and MP4 or fragmented MP4 encoding. New audio includes audio conditioning. Output playback is **24 FPS**.

### With native ×4 super-resolution

Vidu uses W8A8 + BF16 with all 24 layers. Each row reports the fastest measured run with uncached audio. These results use stock FP16 Real-ESRGAN General weights at the model's native ×4 scale.

| Vidu Coarse Output | Vidu Denoising Steps | Upscale | Output | FPS |
| :--- | ---: | :---: | :--- | ---: |
| 288 × 512 | 2 | ×4 | 1152 × 2048 | **33.87** |
| 288 × 512 | 3 | ×4 | 1152 × 2048 | **27.17** |
| 304 × 528 | 2 | ×4 | 1216 × 2112 | **31.72** |
| 304 × 528 | 3 | ×4 | 1216 × 2112 | **25.22** |
| 320 × 568 | 2 | ×4 | 1280 × 2272 | **27.31** |
| 336 × 592 | 2 | ×4 | 1344 × 2368 | **24.38** |

### Quantized two-step output without super-resolution

Vidu renders at the listed portrait resolution in two denoising steps. Throughput includes LightVAE decoding and MP4 encoding. Both precision modes preserve the original BF16 projections. The table shows runs averaging at least **24 FPS**.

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

## Contributions

- **Rust scheduling and C++/CUDA kernels.** Rust coordinates denoising and LightVAE decoding on two streams, with up to two chunks in flight. The GB10 build adds a third stream for framewise TinySR4x. Rust also owns and reuses GPU memory for the attention KV cache. Custom C++/CUDA kernels handle groupwise INT8 activation quantization, fused SwiGLU and quantization, KV packing with rotary embeddings, and tiled INT8 Tensor Core matrix multiplication.
- **Pruning and quantization.** We used relative residual RMS to shortlist backbone blocks for pruning. Skipping layers 17–19 (1-based) and using NVFP4 gave the highest resolution with stable delivery in our RTX 5090 sweep. The experimental vLLM/CUTLASS adapter packs W8A8 projection weights into NVFP4 and quantizes their activations at runtime, preserving the original BF16 projections. The GB10 benchmark ran 238 INT8 projections in NVFP4 and kept 51 in BF16. The default RTX 5090 launcher uses the validated W8A8 + BF16 configuration. [Native benchmarks](#quantized-two-step-output-without-super-resolution)
- **Distilled ×4 video super-resolution.** [TinySR4x](https://huggingface.co/yunfengWu/Efficient-Vidu-s3) is a framewise RGB upscaler trained from Real-ESRGAN General with FlashVSR v1.1 Full in the later distillation stage. No teacher model is needed at inference.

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

## Source layout

```text
src/
├── gb10/         SM121 generation, fused TinySR4x and benchmarks
├── interaction/  Local voice server and browser client
├── runtime/      Shared Python inference worker and model adapters
├── rust/         Rust dispatcher and CUDA Driver runtime
├── cuda/         C++/CUDA kernels and extension builder
└── tuning/       Kernel tuning profiles
```

The upstream compatibility changes are in `scripts/adapt_upstream.py`.

## Attribution

This product is based on Vidu S3.

The upstream Vidu S3 code and models are subject to the official license and the applicable model terms. The RTX 5090 changes support the PyTorch and CUDA environment used for this port. The setup script retrieves the original source from the upstream repository. [Upstream license](https://github.com/shengshu-ai/Vidu-S3/blob/c03189aacaf4aed85d3cb26ef35ddae150c3086f/LICENSE) · [NOTICE](https://github.com/shengshu-ai/Vidu-S3/blob/c03189aacaf4aed85d3cb26ef35ddae150c3086f/NOTICE) · [Third-party notices](https://github.com/shengshu-ai/Vidu-S3/blob/c03189aacaf4aed85d3cb26ef35ddae150c3086f/THIRD_PARTY_NOTICES.md)
