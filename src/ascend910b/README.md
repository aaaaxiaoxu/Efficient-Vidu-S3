# Vidu S3 Avatar Mini on Ascend 910B3

One Ascend 910B3, one portrait and one recorded speech file. This is a standalone
offline video pipeline, not a voice agent or a network streaming service. It does
not install into the RTX 5090 or GB10 environments, change their launchers, or
deploy anything to the gallery. The only shared runtime import is the existing
[TinySR4x architecture](../runtime/tiny_sr4x.py).

| `--backend` | Order after the DiT | Width x height |
| --- | --- | --- |
| `tinysr` (default) | LightVAE, then FP16 TinySR4x on each RGB frame | 1024 x 2048 |
| `native` | LightVAE only | 256 x 512 |
| `refiner` | Official Avatar latent Refiner, then LightVAE | 512 x 1024 |

The Refiner does not run in the TinySR path. It adds a learned latent upscaler and
one 24-block refinement pass per window. Use TinySR for the throughput target.

## Environment

Run from the repository root. Use an **isolated Linux AArch64 Ascend environment**
with one allocated 910B3 (64 GiB), a compatible driver, Python 3.12, Git, CMake,
a C++17 compiler and a full CANN toolkit with AscendC and Bisheng. The tested
userspace was the extracted filesystem of this image, using its Python packages,
CANN libraries and vLLM sources with the host driver:

```text
quay.io/ascend/vllm-omni@sha256:cfb3b558172868b7017051a6a5e4a65ba581521abd39d17c17e5f32d9c01d82b
```

Tested with CANN 9.3.0, torch 2.10.0, torch_npu 2.10.0.post7, MindIE-SD 3.3.0,
Transformers 5.19.0 and PyAV 19.0.2 with libx264/AAC. Keep the image's vLLM,
vLLM-Ascend and vLLM-Omni available to Python. Do not install the root CUDA
requirements or CUDA wheels in this environment.

```bash
# Source the toolkit's set_env.sh if ASCEND_HOME_PATH isn't set.
export ASCEND_RT_VISIBLE_DEVICES=0  # substitute your allocated physical card
export OMP_NUM_THREADS=12 TASK_QUEUE_ENABLE=0
bash src/ascend910b/setup.sh
```

The setup script builds five shared libraries in `src/ascend910b/build/lib/` and installs
the extra AArch64 wheels under `src/ascend910b/.deps/python/` only. It checks out
[the pinned Vidu sources](https://github.com/shengshu-ai/Vidu-S3/tree/c03189aacaf4aed85d3cb26ef35ddae150c3086f)
for the causal decoder in its own `.deps/` directory. To work offline, set
`VIDU_UPSTREAM_DIR` to an absolute path to that checkout for **both** setup and
inference, and set `PIP_NO_INDEX=1 PIP_FIND_LINKS=/path/to/wheelhouse` for setup.
Use a scheduler or an external device lock on shared hosts. The process uses
logical NPU 0 of the visible device set; it does not evict or reserve devices.

## Weights

Reuse the [repository weight layout](../../README.md#model-weights). No weights,
cached embeddings, binary libraries, private paths or example recordings are
part of this backend.

```text
weights/
  Wan2.2_VAE.pth
  t5gemma/                         # only for encode_prompt.py
  wav2vec2/
  tiny_sr4x.safetensors            # only for tinysr
  vidu/
    avatar-mini/backbone/quantized/
    audio_vae/
    lightvae/decoder.safetensors
    refiner/avatar/quantized/       # only for refiner
```

- Use the config, index and all shards from [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3).
  The normal path takes the official INT8 Mini export and repacks 238 projections
  once for per-channel weights and dynamically quantized tokens. It needs neither
  a BF16 backbone nor private calibration data.
- The tested [TinySR4x release](https://huggingface.co/yunfengWu/Efficient-Vidu-s3)
  has SHA-256 `7c94264c47aa39da7f2189bce2e2ee848c157b88f396ae4256c3d1739f89dd64`.
  Its 101 generator tensors match G11946. The loader records the supplied file hash.
- Optional research route: `--smooth-scales FILE` selects
  `vidu/avatar-mini/backbone/bf16/` instead of the INT8 export. This needs a
  matching external safetensors file with 220 calibrated smoothing vectors.
  It is **not** the default or the basis of the release benchmark.

## Render

Use a portrait prepared for a 1:2 canvas. The input is resized to 256 x 512;
the Refiner additionally encodes the original portrait at 512 x 1024.
Prepare one cached T5Gemma embedding per prompt. The separate process exits
before the video model is loaded.

```bash
python3 src/ascend910b/encode_prompt.py weights cache/ascend-prompt.safetensors
python3 src/ascend910b/run.py weights portrait.png speech.wav runs/ascend-demo \
  --prompt-cache cache/ascend-prompt.safetensors --verify
```

The output directory must be new. Each run writes `avatar.mp4` and
`timings.json`. The MP4 carries an AI-generated label. Use a mono or stereo
recording; the timeline rounds up to half seconds (minimum one second,
maximum 30 seconds) and adds a one-frame silent portrait head. An explicit
`--chunks N` selects the first N half seconds, padding short audio with silence.

Pass the same `--prompt-file caption.txt` to both commands to replace the
[default prompt](prompt.txt). The cache checks the prompt digest, dimensions
and mask. The fixed AscendC path requires 117 valid tokens; other lengths run
dense attention without changing or padding the text. Use `--dense` to force
that fallback. The sparse timing does not apply to dense attention.

## Reproduce the benchmark

For a 30-second recording, preheat with 97 frames in the same process, then
measure three independent full renders. No audio features or generated video
are reused between requests. The warm-up uses the full recording for audio
conditioning to prepare the same operator shapes.

```bash
python3 src/ascend910b/run.py weights portrait.png speech30.wav runs/ascend-bench \
  --prompt-cache cache/ascend-prompt.safetensors --backend tinysr \
  --chunks 60 --warmup-chunks 8 --repeat 3 --verify
```

- All 24 blocks, three Euler steps (1, 0.953125, 0.75, 0), seed 42, 24 fps.
  SGLang dispatches one request in process. MindIE-SD handles the first seven
  dense windows. The sparse kernel keeps the first eight video blocks, selects
  16 of 80 remaining candidates per query block and head, and retains the audio
  and text conditions. The audio condition graph is replayed on fresh buffers.
- A bounded queue hands latents from the compute stream to the ordered media
  stream by NPU events. A host thread encodes H.264 and AAC while rendering.
  `--depth` limits outstanding windows (1 to 4), not the number of users.
- The budget is `frames / 24`. Compare it to `runs[].mp4_s`, which includes
  reading and conditioning speech, DiT, decoding, enhancement, RGB readback,
  encoding and closing the file. Initialization, portrait encoding, the
  optional warm-up, post-export verification and networking are excluded.
  `init_s`, `warmup`, and `wall_s` report different scopes. Device event
  intervals overlap and must not be summed.
- `first_rgb_s` is the first host RGB. `packet_min_start_s` is the maximum
  of packet delivery time minus frame index / 24. It estimates the earliest
  local playout start for the observed trace, not a player or network test.
  `--verify` decodes every frame, checks timestamps and validates audio length.
  A cold single CLI invocation is not a real-time latency claim.

## Measured throughput

Clean checkout, single 910B3, INT8 export, sparse attention, original 30-second
Mandarin product demo with a freshly encoded 117-token caption, TinySR4x,
four windows in flight. Each export contained 721 frames (30.042 seconds)
at 1024 x 2048 with AAC audio. One 97-frame warm-up preceded the three runs.

| Run | To first RGB | To closed MP4 | Frames/s | Margin vs 24 fps | Estimated packet start |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.406 s | 26.853 s | 26.85 | 3.189 s | 1.612 s |
| 2 | 1.430 s | 29.099 s | 24.78 | 0.942 s | 2.142 s |
| 3 | 1.455 s | 28.362 s | 25.42 | 1.680 s | 2.170 s |

Mean 28.105 s per clip, 25.65 fps aggregate. All three files passed full
decode and had matching SHA-256 values. The 24 fps threshold was met in these
warm, single-request runs, not guaranteed across other machines or workloads.
Initialization took 92.22 s and warm-up 29.46 s, excluding the separate T5
preparation command. There was no microphone, ASR, LLM, TTS or network path.
Do not apply these numbers to the optional Refiner.

SGLang can log a missing optional `sgl_kernel_npu` during discovery of unrelated
MiniMax pipelines. This path uses the five libraries built from [ops](ops/)
and native torch_npu operators. Do not ignore a failure to load one of those
libraries, an incomplete export, or a failing video verification.

## Attribution

The single-device model adapters in [avatar](avatar/) are adapted from
vLLM-Omni and Vidu S3. See [notices](notices/NOTICE), the [Apache license](notices/LICENSE.Apache-2.0),
[DAC licenses](notices/audio_vae/NOTICE) and [model notices](notices/THIRD_PARTY_NOTICES.md).
The AscendC sparse attention implementation is for Huawei AI processors only.
Its [CANN license](ops/licenses/CANN_LICENSE) and [source notice](ops/licenses/VSA_NOTICE.txt)
are kept with the kernels. The NVIDIA backends do not import or build this code.
