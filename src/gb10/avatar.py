"""GB10 Avatar Mini: two-step NVFP4 generation and native TinySR4x."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np
import torch

from .pipeline import generate, isolated_sr, prepare_audio
from .kernels import FusedTinySR, ViduOps
from resident_avatar import ResidentAvatar
from run_avatar_gb10 import GIB, ffmpeg_command, read_driver, save_mux_audio, write_avatar_watermark
from run_gb10 import video_command


def arguments():
    parser = argparse.ArgumentParser(prog="scripts/run_gb10.sh", description=__doc__)
    for name in ("weights", "image", "audio", "prompt_file", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--build-dir", type=Path, required=True, help=argparse.SUPPRESS)
    parser.add_argument("--sr-weights", type=Path, help="Default: WEIGHTS/tiny_sr4x.safetensors")
    parser.add_argument("--chunks", type=int, choices=(8, 10, 60), default=10,
                        help="Half-second audio chunks (default: 10)")
    parser.add_argument("--benchmark-only", action="store_true", help="Discard frames instead of encoding a video")
    parser.add_argument("--compare", action="store_true", help="Also measure generation alone, eager and isolated SR")
    args = parser.parse_args()
    args.sr_weights = args.sr_weights or args.weights / "tiny_sr4x.safetensors"
    build = args.build_dir
    tuning = Path(__file__).resolve().parents[1] / "tuning"
    args.cpp_library = build / "gb10_w8a8_ops.so"
    args.gpu_engine = build / "libavatar_gpu_compute.so"
    args.tile_plan = tuning / "matmul_tuning.json"
    args.compress_tiles = tuning / "matmul_compress_tuning.json"
    args.native_tiles = tuning / "gb10_native_speed_tiles.json"
    args.size, args.steps = (204, 458), 2
    args.packed_kv, args.keep_fp32_norm, args.cpp_quant_only = True, False, False
    for path in (args.image, args.audio, args.prompt_file, args.sr_weights,
                 args.cpp_library, args.gpu_engine, build / "libgb10_live.so"):
        if not path.is_file():
            parser.error(f"Missing file: {path}")
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")
    return args


def preflight():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
        raise RuntimeError("This entry point requires a CUDA SM121 device. For RTX 5090 use run_avatar.sh.")
    from vllm import _custom_ops as ops

    required = ("cutlass_scaled_mm_supports_fp4", "create_fp4_output_tensors",
                "scaled_fp4_quant", "cutlass_scaled_fp4_mm")
    if not (all(hasattr(ops, name) for name in required) and ops.cutlass_scaled_mm_supports_fp4(121)
            and hasattr(torch.ops._C, "silu_and_mul_nvfp4_quant")):
        raise RuntimeError("Install vLLM with native SM121 CUTLASS NVFP4 and fused SwiGLU packing")
    available = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    if available < 42 * GIB:
        raise RuntimeError("Need at least 42 GiB available unified memory before loading the GB10 worker")
    torch.cuda.set_per_process_memory_fraction(min(1.0, 38 * GIB / torch.cuda.mem_get_info()[1]))
    torch.set_num_threads(8)


def export_video(w, frames, driver):
    # The raw frames are already in pinned CPU memory. Do not duplicate the entire clip.
    output = w.args.output
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        audio = Path(tmp) / "driver.wav"
        save_mux_audio(audio, driver)
        size = (frames.shape[2], frames.shape[1])
        write_avatar_watermark(w.watermark, size[0])
        path = Path(tmp) / "avatar_tiny_sr4x.mp4"
        cmd = video_command(w.ffmpeg, path, size, audio=audio, overlay=w.watermark)
        subprocess.run(cmd, input=memoryview(frames.numpy()).cast("B"), check=True)
        path.replace(output / path.name)


def run(w, driver):
    args = w.args
    ops = ViduOps(args.build_dir / "libgb10_live.so")
    if not hasattr(w.engine, "restore"):
        raise RuntimeError("Rebuild the GB10 runtime with scripts/build.sh --gb10")
    eager = w.tiny_sr
    fused = FusedTinySR(eager, args.size, w.engine.restore)
    features = prepare_audio(args.weights, driver)
    warm = features[0], features[1][:8]
    methods = {"lr": None, "eager": eager, "fused": fused} if args.compare else {"fused": fused}
    for kind in methods:
        if kind != "lr":
            generate(w, warm, ops, kind, methods[kind])

    report = dict(input_wh=args.size, output_wh=[x * 4 for x in args.size], steps=args.steps,
                  layers=len(w.full_blocks), device=torch.cuda.get_device_name(),
                  sr_sha256=hashlib.sha256(args.sr_weights.read_bytes()).hexdigest(),
                  sr_dtype="fp16", plans=fused.plans, graph_mae_rgb8=fused.mae,
                  timing="prefill to host RGB8, excludes setup, audio features and encoding", runs={})
    reference = None
    for kind, sr in methods.items():
        export = kind == "fused" and not args.benchmark_only
        row, queue = generate(w, features, ops, kind, sr, export=export)
        if reference is None:
            reference = row["lr_sha256"]
        if row["lr_sha256"] != reference:
            raise RuntimeError("Low-resolution RGB differs between SR variants")
        report["runs"][kind] = row
        print(f"{kind}: {row['frames']} frames in {row['seconds']:.3f} s, {row['fps']:.2f} fps")
        if kind == "lr":
            inputs = queue.inputs
        if kind == "eager":
            samples = queue.samples
        if kind == "fused":
            if args.compare:
                report["eager_vs_fused_mae_rgb8"] = {
                    i: float(np.abs(x.astype(np.int16) - samples[i]).mean()) for i, x in queue.samples.items()
                }
            if export:
                start = perf_counter()
                export_video(w, queue.pixels, driver)
                report["encode_seconds"] = perf_counter() - start
        del queue
    if args.compare:
        report["sr_only"] = {k: isolated_sr(w, inputs, k, methods[k]) for k in ("eager", "fused")}
    (args.output / "timings.json").write_text(json.dumps(report, indent=2) + "\n")


@torch.inference_mode()
def main():
    args = arguments()
    preflight()
    driver, _ = read_driver(ffmpeg_command(), args.audio, args.chunks)
    args.output.mkdir(parents=True, exist_ok=False)
    worker = ResidentAvatar(args)
    try:
        run(worker, driver)
    finally:
        torch.cuda.synchronize()
        worker.kv.reset()
        gc.collect()
        worker.engine.close()


if __name__ == "__main__":
    main()
