"""Render Vidu S3 Avatar Mini on a single Ascend 910B3."""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("portrait", type=Path)
    p.add_argument("audio", type=Path)
    p.add_argument("output", type=Path, help="New output directory")
    p.add_argument("--prompt-cache", required=True, type=Path, help="Output from encode_prompt.py")
    p.add_argument("--prompt-file", type=Path, default=HERE / "prompt.txt")
    p.add_argument("--backend", choices=("tinysr", "refiner", "native"), default="tinysr")
    p.add_argument("--chunks", type=int, help="Render the first N half-second windows (2..60)")
    p.add_argument("--depth", type=int, choices=range(1, 5), default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smooth-scales", type=Path, help="Use BF16 backbone and calibrated smoothing scales")
    p.add_argument("--dense", action="store_true", help="Disable fixed-window sparse attention")
    p.add_argument(
        "--warmup-chunks", type=int, default=0, help="Run an untimed export before measuring (0 or 1..chunks)"
    )
    p.add_argument("--repeat", type=int, default=1, help="Number of separately timed full renders")
    p.add_argument(
        "--verify", action="store_true", help="Decode exported MP4s and validate timestamps, outside the timer"
    )
    args = p.parse_args()
    if args.output.exists():
        p.error("Output directory already exists")
    if not 0 <= args.seed <= 2**32 - 1 or args.repeat < 1:
        p.error("Expected a uint32 seed and a positive repeat count.")
    for path in (args.portrait, args.audio, args.prompt_cache, args.prompt_file, args.smooth_scales):
        if path and not path.is_file():
            p.error(f"Missing file: {path}")
    import soundfile

    audio = soundfile.info(args.audio)
    windows = math.ceil(audio.frames * 2 / audio.samplerate)
    if args.chunks is None:
        args.chunks = max(2, windows)
    if not 2 <= args.chunks <= 60 or not 0 <= args.warmup_chunks <= args.chunks:
        p.error("Use 2..60 windows and warmup-chunks <= chunks. For audio over 30s specify --chunks to truncate.")
    if not audio.frames or audio.channels not in (1, 2):
        p.error("Expected a mono or stereo audio file")
    return args


def main():
    start = perf_counter()
    args = parse_args()
    os.environ.setdefault("VLLM_OMNI_TARGET_DEVICE", "npu")
    os.environ.setdefault("OMP_NUM_THREADS", "12")
    os.environ.setdefault("TASK_QUEUE_ENABLE", "0")
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    os.environ["HF_HUB_OFFLINE"] = "1"
    upstream = Path(os.environ.get("VIDU_UPSTREAM_DIR", HERE / ".deps" / "Vidu-S3"))
    if not (upstream / "engine/video_vae/wvae").is_dir() or not (HERE / ".deps/python/sglang").is_dir():
        raise SystemExit("Missing Ascend dependencies. Run bash src/ascend910b/setup.sh first.")
    sys.path[:0] = [
        str(HERE / ".deps/python"),
        str(upstream / "engine/video_vae"),
        str(HERE.parent / "runtime"),
    ]
    import torch
    import torch_npu

    torch_npu.npu.set_device(0)
    device = torch.npu.get_device_name(0)
    if not device.startswith("Ascend910B3"):
        raise SystemExit(f"Only 910B3 is supported; found {device}")
    from avatar.engine import Engine

    args.output.mkdir(parents=True)
    engine = Engine(args)
    report = dict(
        device=device,
        torch=torch.__version__,
        layers=24,
        steps=3,
        input_wh=[256, 512],
        precision="SmoothQuant W8A8" if args.smooth_scales else "W8A8",
        backend=args.backend,
        loading=engine.loading,
        init_s=perf_counter() - start,
        runs=[],
    )

    def record():
        report["wall_s"] = perf_counter() - start
        tmp = args.output / "timings.tmp"
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(args.output / "timings.json")

    record()
    if args.warmup_chunks:
        report["warmup"] = engine.generate(args.output / "warmup.mp4", args.warmup_chunks, args.chunks)
        record()
    for i in range(args.repeat):
        name = "avatar.mp4" if i == 0 else f"avatar_{i + 1}.mp4"
        stats = engine.generate(args.output / name, args.chunks, args.chunks)
        report["runs"].append(stats)
        record()
        print(
            f"{name}: {stats['frames']} frames, {stats['mp4_s']:.3f} s, "
            f"{stats['fps']:.2f} fps, first RGB {stats['first_rgb_s']:.3f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
