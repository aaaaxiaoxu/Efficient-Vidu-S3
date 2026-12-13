# Vidu S3 Avatar Mini · RTX 5090 Rust runtime

将 GB10 版 Rust 调度、CUDA Driver 运行时和 C++/CUDA 算子迁移到 NVIDIA RTX 5090（SM120）。Rust 管理常驻 worker、GPU 队列和 KV 内存，Python/PyTorch 负责加载 Avatar Mini、音频条件及 LightVAE。默认使用 Avatar Mini 的 INT8 W8A8 权重和 BF16 层，保留全部 24 层。

## 构建

实测环境为 Linux x86-64、RTX 5090 32 GB、CUDA Toolkit 12.8、Python 3.12、PyTorch 2.8.0+cu128、Triton 3.4.0 和 Rust 1.85.1。构建需要支持 C++20 的 CUDA 主机编译器、Rust 工具链及 NVIDIA 驱动，运行需要支持 libx264 和 AAC 的 FFmpeg。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
./scripts/setup_upstream.sh
./scripts/build.sh
```

`setup_upstream.sh` 获取固定版本的官方 Vidu S3 源码并应用 5090 兼容改动。使用独立的虚拟环境，SDPA 路径依赖此环境未安装 `flash-attn` 和 `sageattention`。`build.sh` 产生 Rust 调度器、CUDA Driver 动态库和 SM120 CUDA 扩展。用 `CUDA_HOME` 指向 CUDA Toolkit，用 `LIBCUDA_DIR` 指定构建时包含 `libcuda.so` 的目录。运行时由系统 NVIDIA 驱动提供 `libcuda.so.1`。

## 权重

从官方 [Vidu S3 ModelScope](https://modelscope.cn/models/GensPI/Vidu-S3) 或 [Hugging Face](https://huggingface.co/GensPI/Vidu-S3) 获取 Avatar Mini 的 quantized backbone、Audio VAE 和 LightVAE decoder。其余组件为 [T5Gemma](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it)、[Wan 2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) 和 [wav2vec2](https://huggingface.co/facebook/wav2vec2-base-960h)。按以下结构放置完整模型文件，也可以链接已有的本地权重目录。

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

T5Gemma 可直接使用完整的官方模型目录。若复用仅含 encoder 的四分片缓存，需同时保留与该缓存匹配的 `model.safetensors.index.json` 和 tokenizer 文件。

## 运行

提供参考人像、驱动语音和 UTF-8 提示词文件。尺寸按宽×高填写，`288x512` 为竖屏，`512x288` 为横屏。步数可选 2 或 3。每个 chunk 对应 0.5 秒，`8`、`10` 和 `60` 分别对应 4、5 和 30 秒；接受更短的输入音频并补齐，超过所选时长的输入会被拒绝。

```bash
./scripts/run_avatar.sh weights portrait.png speech.wav prompt.txt runs/portrait 288x512 2 10
```

成片路径为 `runs/portrait/avatar/avatar_lr.mp4`，成片以 24 FPS 播放，旁边的 `timings.json` 包含分阶段耗时和 GPU 运行信息。吞吐可用报告中的 `frames / wall_s` 计算，常驻进程的首次加载时间单列在 `resident_load.json`。可用 `VIDU_UPSTREAM_DIR` 和 `VIDU_BUILD_DIR` 指定其他源码、构建目录。共享 GPU 的任务可使用同一个 `VIDU_GPU_LOCK` 文件串行运行。

CUDA 算子及调度在 `src/`，上游适配在 `scripts/adapt_upstream.py`。归档的 GB10 模块名称保留，以便与原有调用接口对照。

## 归属

This product is based on Vidu S3.

Vidu S3 上游代码与模型适用官方许可和对应模型条款。RTX 5090 适配用于兼容移植所用的 PyTorch/CUDA 环境。官方源码由安装脚本从上游获取。 [上游许可](https://github.com/shengshu-ai/Vidu-S3/blob/c03189aacaf4aed85d3cb26ef35ddae150c3086f/LICENSE) · [NOTICE](https://github.com/shengshu-ai/Vidu-S3/blob/c03189aacaf4aed85d3cb26ef35ddae150c3086f/NOTICE) · [第三方声明](https://github.com/shengshu-ai/Vidu-S3/blob/c03189aacaf4aed85d3cb26ef35ddae150c3086f/THIRD_PARTY_NOTICES.md)
