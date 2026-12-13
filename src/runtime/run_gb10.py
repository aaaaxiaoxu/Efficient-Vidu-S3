"""Run Vidu S3 Editing Mini's two-step backbone, LightVAE, and NanoVSR on one GB10."""

import argparse
import gc
import json
import logging
import math
import platform
import shutil
import subprocess
import time
from contextlib import contextmanager
from itertools import chain
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps


TIMESTEPS = (0.0, 0.75, 1.0)
FPS = 24
WINDOW = 15
GIB = 1024**3


class Timings:
    def __init__(self):
        self.seconds = {}

    @contextmanager
    def stage(self, name, cuda=False):
        if cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        yield
        if cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        self.seconds[name] = round(self.seconds.get(name, 0.0) + elapsed, 6)
        print(f"{name}: {elapsed:.3f} s", flush=True)


def ffmpeg_command():
    if exe := shutil.which("ffmpeg"):
        return exe
    from imageio_ffmpeg import get_ffmpeg_exe

    return get_ffmpeg_exe()


def read_video(ffmpeg, path, width, height, num_frames):
    raw = subprocess.check_output([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-threads", "3", "-i", str(path),
        "-an", "-sn", "-filter_threads", "2", "-vf",
        f"fps={FPS},scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}",
        "-frames:v", str(num_frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3).copy()
    if len(frames) != num_frames:
        raise ValueError(f"Need {num_frames} input frames at {FPS} fps, got {len(frames)}")
    return frames


def video_command(ffmpeg, path, size, *, audio=None, overlay=None):
    width, height = size
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-",
    ]
    if audio is not None:
        cmd += ["-i", str(audio)]
    if overlay is not None:
        overlay_idx = 1 + int(audio is not None)
        cmd += ["-i", str(overlay), "-filter_complex_threads", "2", "-filter_complex",
                f"[0:v][{overlay_idx}:v]overlay=x=W-w-10:y=H-h-10[marked]", "-map", "[marked]"]
    elif audio is not None:
        cmd += ["-map", "0:v:0"]
    if audio is not None:
        cmd += ["-map", "1:a:0", "-c:a", "aac", "-b:a", "96k"]
    cmd += ["-c:v", "libx264",
        "-threads", "4", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ]
    return cmd


def write_video(ffmpeg, path, frames, *, audio=None, overlay=None):
    _, height, width, _ = frames.shape
    subprocess.run(video_command(ffmpeg, path, (width, height), audio=audio, overlay=overlay),
                   input=frames.tobytes(), check=True)


def to_vae_pixels(frames):
    return (torch.from_numpy(frames).to("cuda").permute(3, 0, 1, 2)[None].float()
            .div_(127.5).sub_(1).contiguous())


def clear_cuda():
    gc.collect()
    torch.cuda.empty_cache()


def model_bytes(model):
    return sum(p.numel() * p.element_size() for p in chain(model.parameters(), model.buffers()))


def update_peak(report, name):
    report["peak_allocated_bytes"][name] = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()


def vidu_decode(args, source, timings, report):
    from engine.text_encoder.t5gemma import T5GemmaTextEncoder
    from engine.transformer import ViduS3DenseBackbone, ViduS3EditingBackboneRequest
    from engine.video_vae.wvae import LightWan2_2_VAE

    width, height = args.size
    pad_w, pad_h = -width % 16, -height % 16
    left, top = pad_w // 2, pad_h // 2
    report["model_size_wh"] = [width + pad_w, height + pad_h]
    report["crop_left_top"] = [left, top]
    ckpt = args.weights / "vidu"
    with timings.stage("load_t5gemma"):
        text = T5GemmaTextEncoder(
            str(args.weights / "t5gemma"), device="cpu", dtype="bf16", attn_implementation="eager",
        )
    report["text_encoder_device"] = "cpu"
    report["text_encoder_attention"] = "eager"
    report["text_encoder_bytes"] = model_bytes(text.encoder)
    with timings.stage("text_encode"):
        hidden, mask = text(args.prompt_file.read_text(encoding="utf-8"), return_attention_mask=True)
    report["text_tokens"] = int(mask.sum())
    text.release()
    del text
    clear_cuda()

    with timings.stage("load_wan_encoder_and_lightvae", cuda=True):
        vae = LightWan2_2_VAE(
            vae_path=str(args.weights / "Wan2.2_VAE.pth"),
            student_ckpt=str(ckpt / "lightvae" / "decoder.safetensors"),
            pruning_rate=0.75, use_ema=True, decoder_only=False,
            dtype=torch.bfloat16, device=torch.device("cuda:0"), parallel=False,
            use_2d_split=False, use_tiling=True,
        ).eval().requires_grad_(False)
    with timings.stage("reference_encode", cuda=True):
        references = []
        for path in args.reference:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                ratio = math.sqrt((height + pad_h) * (width + pad_w) / (image.width * image.height))
                size = tuple(max(16, round(axis * ratio / 16) * 16) for axis in image.size)
                image = image.resize(size, Image.Resampling.LANCZOS)
                px = to_vae_pixels(np.array(image)[None])
                references.append(vae.encode(px)[0:1].contiguous())

    with timings.stage("source_vae_encode", cuda=True):
        padded = np.pad(source, ((0, 0), (top, pad_h - top), (left, pad_w - left), (0, 0)), mode="edge")
        vae.streaming_encode_init()
        chunks = (padded[:1], *(padded[i:i + 4] for i in range(1, len(padded), 4)))
        source_latents = [vae.streaming_encode_chunk(to_vae_pixels(chunk)).unsqueeze(0) for chunk in chunks]
        vae.streaming_encode_finish()
    update_peak(report, "vae_encode")
    clear_cuda()

    with timings.stage("load_editing_mini_int8", cuda=True):
        backbone = ViduS3DenseBackbone(
            path=(ckpt / "editing-mini" / "backbone" / "quantized").resolve(), task="editing",
            device="cuda:0", gemm_backend="int8", timesteps=TIMESTEPS,
        )
    report["backbone_bytes"] = model_bytes(backbone)
    records = []
    original_step = backbone.editing_step

    def measure_step(video, source_latent, step, *pos, **kwargs):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        result = original_step(video, source_latent, step, *pos, **kwargs)
        end.record()
        records.append((step, start, end))
        return result

    backbone.editing_step = measure_step
    with timings.stage("vidu_backbone_generate", cuda=True):
        latents = []
        for i, source_latent in enumerate(source_latents):
            request = ViduS3EditingBackboneRequest(source_latent=source_latent, seed=args.seed, mode="decode")
            if not i:
                request = ViduS3EditingBackboneRequest(
                    source_latent=source_latent, prompt=hidden, prompt_mask=mask,
                    reference_latents=tuple(references) or (source_latent,), seed=args.seed, mode="prefill",
                )
            latents.append(backbone.infer(request).video_latent[0])
            print(f"Vidu causal chunk {i + 1}/{len(source_latents)}", flush=True)
    if [step for step, *_ in records] != [2, 1] * len(source_latents):
        raise RuntimeError("The backbone did not run exactly two denoise steps per chunk")
    report["chunks"] = [
        {"index": i // 2, "step_1_s": round(records[i][1].elapsed_time(records[i][2]) / 1000, 6),
         "step_2_s": round(records[i + 1][1].elapsed_time(records[i + 1][2]) / 1000, 6)}
        for i in range(0, len(records), 2)
    ]
    update_peak(report, "backbone")
    backbone.release()
    del backbone, original_step, source_latents, references
    clear_cuda()

    with timings.stage("lightvae_decode", cuda=True):
        frames = torch.cat([vae.streaming_decode_chunk(z) for z in latents])
        vae.streaming_decode_finish()
        if tuple(frames.shape) != (len(source), 3, height + pad_h, width + pad_w):
            raise RuntimeError(f"Unexpected LightVAE frame shape: {tuple(frames.shape)}")
        frames = frames[:, :, top:top + height, left:left + width]
        if not torch.isfinite(frames).all().item():
            raise RuntimeError("LightVAE produced non-finite values")
    with timings.stage("vidu_rgb8_download", cuda=True):
        decoded = frames.add(1).mul_(127.5).round_().clamp_(0, 255).to(torch.uint8)
        pixels = decoded.permute(0, 2, 3, 1).contiguous().cpu().numpy()
    update_peak(report, "lightvae_decode")
    del vae, latents, frames, decoded
    clear_cuda()
    return pixels


def nanovsr_4x(args, low_res, timings, report):
    from models.nanovsr import NanoVSR
    from utils import detect_model_config, load_checkpoint_state_dict

    checkpoint = args.nano_checkpoint
    with timings.stage("load_nanovsr_and_fuse", cuda=True):
        state = load_checkpoint_state_dict(checkpoint)
        features, blocks = detect_model_config(state)
        model = NanoVSR(num_feat=features, num_blocks=blocks)
        model.load_state_dict(state, strict=True)
        model.switch_to_deploy()
        model.eval().requires_grad_(False).to("cuda")
    report["nanovsr"] = {"checkpoint": checkpoint.name, "features": features, "blocks": blocks,
                         "native_scale": 4, "autocast": "fp16", "window": WINDOW}
    results = []
    for start in range(0, len(low_res), WINDOW):
        with timings.stage("nanovsr_upload", cuda=True):
            batch = torch.from_numpy(low_res[start:start + WINDOW]).to("cuda")
            batch = batch.permute(0, 3, 1, 2).contiguous()[None].float().div_(255)
        with timings.stage("nanovsr_4x_forward", cuda=True), torch.autocast("cuda", dtype=torch.float16):
            restored = model(batch)[0]
        with timings.stage("nanovsr_rgb8_download", cuda=True):
            if not torch.isfinite(restored).all().item():
                raise RuntimeError("NanoVSR produced non-finite pixels")
            rgb = restored.float().clamp_(0, 1).mul_(255).round_().to(torch.uint8)
            results.append(rgb.permute(0, 2, 3, 1).contiguous().cpu().numpy())
    update_peak(report, "nanovsr")
    native = np.concatenate(results)
    width, height = args.size
    if native.shape != (len(low_res), height * 4, width * 4, 3):
        raise RuntimeError(f"Unexpected native NanoVSR shape: {native.shape}")
    return native


def size_arg(value):
    width, height = map(int, value.lower().split("x"))
    if min(width, height) < 16 or width % 2 or height % 2:
        raise argparse.ArgumentTypeError("Expected even WxH with dimensions >=16")
    return width, height


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--prompt-file", type=Path, required=True)
    cli.add_argument("--reference", type=Path, action="append", default=[])
    cli.add_argument("--size", type=size_arg, default=(228, 512), metavar="WxH")
    cli.add_argument("--frames", type=int, default=25)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--weights", type=Path, default=Path("weights"))
    cli.add_argument("--nano-checkpoint", type=Path, default=Path("nano_weights/nanovsr_226k.pth"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if not 5 <= args.frames <= 25 or (args.frames - 1) % 4 or len(args.reference) > 2:
        cli.error("Use 5, 9, 13, 17, 21, or 25 frames and up to two reference images")

    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(8)
    cv2.setNumThreads(4)
    torch.cuda.init()
    available, total = torch.cuda.mem_get_info()
    # GB10 memory is shared with other services; reserve headroom before allocating.
    budget = available - 2 * GIB
    if budget < 8 * GIB:
        raise RuntimeError(f"Not enough free CUDA memory with 2 GiB headroom: {available / GIB:.2f} GiB")
    torch.cuda.set_per_process_memory_fraction(budget / total)
    torch.cuda.reset_peak_memory_stats()
    args.output.mkdir(parents=True, exist_ok=True)
    ffmpeg = ffmpeg_command()
    report = {
        "gpu": torch.cuda.get_device_name(), "sm": torch.cuda.get_device_capability(),
        "arch": platform.machine(), "torch": str(torch.__version__), "torch_cuda": torch.version.cuda,
        "initial_cuda_free_bytes": available, "allocator_budget_bytes": budget, "peak_allocated_bytes": {},
        "source": str(args.input), "references": [str(p) for p in args.reference],
        "prompt_file": str(args.prompt_file), "size_wh": list(args.size), "frames": args.frames,
        "fps": FPS, "seed": args.seed, "timesteps_execution_order": list(reversed(TIMESTEPS)),
        "vidu_refiner": False, "status": "running", "outputs": {},
    }
    timings = Timings()
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            with timings.stage("source_video_decode_resize"):
                source = read_video(ffmpeg, args.input, *args.size, args.frames)
            low_res = vidu_decode(args, source, timings, report)
            report["vidu_until_rgb8_wall_s"] = round(time.perf_counter() - started, 6)
            with timings.stage("vidu_lr_encode_h264"):
                write_video(ffmpeg, args.output / "vidu_lr.mp4", low_res)
            report["outputs"]["vidu_lr.mp4"] = list(args.size)
            with timings.stage("save_decoded_frames"):
                np.save(args.output / "vidu_lr_rgb8.npy", low_res, allow_pickle=False)
            native = nanovsr_4x(args, low_res, timings, report)
            with timings.stage("nanovsr_4x_encode_h264"):
                write_video(ffmpeg, args.output / "vidu_nanovsr_x4.mp4", native)
            report["outputs"]["vidu_nanovsr_x4.mp4"] = [d * 4 for d in args.size]
            report["native_4x_file_wall_s"] = round(time.perf_counter() - started, 6)
            for scale in (2, 3):
                size = tuple(d * scale for d in args.size)
                name = f"vidu_nanovsr_x4_to_x{scale}.mp4"
                with timings.stage(f"derived_x{scale}_area_resize"):
                    derived = np.stack([cv2.resize(frame, size, interpolation=cv2.INTER_AREA) for frame in native])
                with timings.stage(f"derived_x{scale}_encode_h264"):
                    write_video(ffmpeg, args.output / name, derived)
                report["outputs"][name] = list(size)
            with timings.stage("source_preview_encode_h264"):
                write_video(ffmpeg, args.output / "source_crop.mp4", source)
            report["outputs"]["source_crop.mp4"] = list(args.size)
        report["status"] = "complete"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["all_outputs_wall_s"] = round(time.perf_counter() - started, 6)
        report["seconds"] = timings.seconds
        target = args.output / "timings.json"
        target.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{report['status']}: {target}", flush=True)


if __name__ == "__main__":
    main()
