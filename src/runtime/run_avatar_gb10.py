"""Run an audio-driven Vidu S3 Avatar Mini clip on a single GB10, without its refiner."""

import argparse
import json
import logging
import platform
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from run_gb10 import (
    FPS, GIB, Timings, clear_cuda, ffmpeg_command, model_bytes,
    nanovsr_4x, size_arg, to_vae_pixels, write_video,
)


SAMPLE_RATE = 48000
CHUNK_SAMPLES = SAMPLE_RATE // 2
HEAD_SAMPLES = SAMPLE_RATE // 6
HEAD_AUDIO_TOKENS, BODY_AUDIO_TOKENS = 8, 25
SCHEDULES = {2: (0.0, 0.75, 1.0), 3: (0.0, 0.75, 0.953125, 1.0)}


def read_driver(ffmpeg, path, chunks):
    raw = subprocess.check_output([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1",
        "-ar", str(SAMPLE_RATE), "-f", "f32le", "-",
    ])
    speech = np.frombuffer(raw, "<f4")
    if len(speech) > chunks * CHUNK_SAMPLES:
        raise ValueError("Driving audio exceeds the timeline; increase --duration instead of cutting speech")
    if len(speech) == 0 or not np.isfinite(speech).all() or np.max(np.abs(speech)) < 1e-3:
        raise ValueError("Driving audio must contain a non-silent finite audio track")
    return np.pad(speech, (0, chunks * CHUNK_SAMPLES - len(speech))).clip(-1, 1), len(speech)


def save_mux_audio(path, driver):
    # Like the official runner, reserve the first 1/24 s for the portrait head frame.
    pcm = np.rint(np.pad(driver, (SAMPLE_RATE // FPS, 0)) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, SAMPLE_RATE, len(pcm), "NONE", "not compressed"))
        output.writeframes(pcm.tobytes())
    return len(pcm)


def audio_conditions(args, driver, chunks, timing):
    from engine.apps.media import _encode_audio_chunks
    from engine.audio_vae import DacAudioVAE
    from engine.wav2vec import Wav2Vec2Encoder

    body = torch.from_numpy(driver).view(1, 1, -1).repeat(1, 2, 1)
    head = body.new_zeros((1, 2, HEAD_SAMPLES))
    with timing.stage("load_dac_audio_vae", cuda=True):
        dac = DacAudioVAE(str(args.weights / "vidu" / "audio_vae"), device="cuda", dtype="bf16")
    if (dac.sample_rate, dac.downsampling_ratio) != (SAMPLE_RATE, 960):
        raise RuntimeError("Avatar requires DAC at 48 kHz with a 960-sample stride")
    with timing.stage("dac_audio_encode", cuda=True):
        boundaries = range(0, chunks * BODY_AUDIO_TOKENS + 1, BODY_AUDIO_TOKENS)
        audio_ref = torch.cat([
            dac.encode(head), _encode_audio_chunks(dac, body, boundaries, overlap_tokens=5),
        ], dim=2)
    del dac
    with timing.stage("load_wav2vec2", cuda=True):
        wav2vec = Wav2Vec2Encoder(str(args.weights / "wav2vec2"), device="cuda", dtype="bf16")
    with timing.stage("wav2vec2_speech_encode", cuda=True):
        speech = wav2vec.encode(torch.cat([head, body], dim=-1)).transpose(1, 2).contiguous()
    del wav2vec
    clear_cuda()
    expected = HEAD_AUDIO_TOKENS + BODY_AUDIO_TOKENS * chunks
    if audio_ref.shape != (1, 64, expected) or speech.shape != (1, 768, expected):
        raise RuntimeError(f"Unexpected Avatar feature shapes: {audio_ref.shape}, {speech.shape}")
    return audio_ref, speech


def avatar_frames(args, audio_ref, speech, timings, report):
    from engine.text_encoder import T5GemmaTextEncoder
    from engine.transformer import ViduS3AvatarBackboneRequest, ViduS3DenseBackbone
    from engine.video_vae.wvae import LightWan2_2_VAE

    with timings.stage("load_t5gemma"):
        text = T5GemmaTextEncoder(str(args.weights / "t5gemma"), device="cpu", dtype="bf16",
                                 attn_implementation="eager")
    with timings.stage("text_encode"):
        hidden, mask = text(args.prompt_file.read_text(encoding="utf-8"), return_attention_mask=True)
    report["text_tokens"] = int(mask.sum())
    text.release()
    del text
    clear_cuda()

    width, height = args.size
    pad_w, pad_h = (-width) % 16, (-height) % 16
    left, top = pad_w // 2, pad_h // 2
    report["model_size_wh"] = [width + pad_w, height + pad_h]
    with timings.stage("portrait_prepare"):
        with Image.open(args.image) as image:
            portrait = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (width, height),
                                    Image.Resampling.LANCZOS)
            padded = np.pad(np.array(portrait)[None],
                            ((0, 0), (top, pad_h - top), (left, pad_w - left), (0, 0)), mode="edge")
    ckpt = args.weights / "vidu"
    with timings.stage("load_wan_encoder_and_lightvae", cuda=True):
        vae = LightWan2_2_VAE(
            vae_path=str(args.weights / "Wan2.2_VAE.pth"),
            student_ckpt=str(ckpt / "lightvae" / "decoder.safetensors"),
            pruning_rate=0.75, use_ema=True, decoder_only=False, dtype=torch.bfloat16,
            device=torch.device("cuda:0"), parallel=False, use_2d_split=False, use_tiling=True,
        ).eval().requires_grad_(False)
    with timings.stage("portrait_vae_encode", cuda=True):
        head_latent = vae.encode(to_vae_pixels(padded)).contiguous()
    clear_cuda()

    with timings.stage("load_avatar_mini_int8", cuda=True):
        model = ViduS3DenseBackbone(
            path=(ckpt / "avatar-mini" / "backbone" / "quantized").resolve(), task="avatar",
            device="cuda:0", gemm_backend="int8", timesteps=SCHEDULES[args.steps],
        )
    report["backbone_bytes"] = model_bytes(model)
    events = []

    def measure_start(_module, inputs):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        events.append((inputs[1], start, end))

    def measure_end(_module, _inputs, _output):
        events[-1][2].record()

    before, after = model.register_forward_pre_hook(measure_start), model.register_forward_hook(measure_end)
    cond = {"audio_ref": audio_ref, "speech_cond": speech, "resolution": (height + pad_h, width + pad_w),
            "seed": args.seed}
    with timings.stage("avatar_head_prefill", cuda=True):
        head = model.infer(ViduS3AvatarBackboneRequest(
            prompt=hidden, prompt_mask=mask, cond_video_latent=head_latent, mode="prefill", **cond,
        )).video_latent[0]
    chunks = report["body_chunks"]
    with timings.stage("avatar_backbone_generate", cuda=True):
        latents = []
        for i in range(chunks):
            latents.append(model.infer(ViduS3AvatarBackboneRequest(**cond)).video_latent[0])
            print(f"Avatar causal chunk {i + 1}/{chunks}", flush=True)
    before.remove()
    after.remove()
    if [step for step, *_ in events if step > 0] != list(range(args.steps, 0, -1)) * chunks:
        raise RuntimeError("Unexpected Avatar denoise step count")
    report["backbone_forward_steps"] = [step for step, _, _ in events]
    report["denoise_event_s_by_step"] = {
        str(step): round(sum(s.elapsed_time(e) for i, s, e in events if i == step) / 1000, 6)
        for step in range(args.steps, 0, -1)
    }
    model.release()
    del model
    clear_cuda()

    with timings.stage("lightvae_decode", cuda=True):
        windows = (torch.cat((head, latents[0]), dim=1), *latents[1:])
        frames = torch.cat([vae.streaming_decode_chunk(z) for z in windows])
        vae.streaming_decode_finish()
        if tuple(frames.shape) != (report["frames"], 3, height + pad_h, width + pad_w):
            raise RuntimeError(f"Unexpected Avatar frame shape: {frames.shape}")
        frames = frames[:, :, top:top + height, left:left + width]
        if not torch.isfinite(frames).all().item():
            raise RuntimeError("LightVAE produced non-finite pixels")
    with timings.stage("vidu_rgb8_download", cuda=True):
        rgb8 = frames.add(1).mul_(127.5).round_().clamp_(0, 255).to(torch.uint8)
        pixels = rgb8.permute(0, 2, 3, 1).contiguous().cpu().numpy()
    del vae, frames, rgb8
    clear_cuda()
    if np.array_equal(pixels[1], pixels[-1]):
        raise RuntimeError("Avatar body frames are static")
    return pixels


def write_avatar_watermark(path, width):
    # The ARM ffmpeg wheel has overlay but not drawtext. Keep the upstream disclosure on exports.
    size = max(18, width // 32)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        font = ImageFont.load_default(size=size)
    label = "AI-generated"
    x0, y0, x1, y1 = font.getbbox(label)
    tile = Image.new("RGBA", (x1 - x0 + 4, y1 - y0 + 4))
    ImageDraw.Draw(tile).text((2 - x0, 2 - y0), label, font=font,
                              fill=(255, 255, 255, 128), stroke_width=1, stroke_fill=(0, 0, 0, 92))
    tile.save(path)


def encode_output(ffmpeg, path, pixels, audio):
    with tempfile.TemporaryDirectory(prefix="avatar-mark-", dir=path.parent) as tmp:
        mark = Path(tmp) / "ai-generated.png"
        write_avatar_watermark(mark, pixels.shape[2])
        write_video(ffmpeg, path, pixels, audio=audio, overlay=mark)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--image", type=Path, required=True)
    cli.add_argument("--audio", type=Path, required=True)
    cli.add_argument("--prompt-file", type=Path, required=True)
    cli.add_argument("--duration", type=float, default=4.0)
    cli.add_argument("--size", type=size_arg, default=(228, 512), metavar="WxH")
    cli.add_argument("--steps", type=int, choices=(2, 3), default=2)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--weights", type=Path, default=Path("weights"))
    cli.add_argument("--nano-checkpoint", type=Path, default=Path("nano_weights/nanovsr_226k.pth"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if not 1 <= args.duration <= 6 or args.duration * 2 % 1:
        cli.error("--duration must be 1 to 6 seconds in 0.5-second increments")
    args.output.mkdir(parents=True, exist_ok=True)
    chunks = round(args.duration * 2)
    nframes = 1 + chunks * (FPS // 2)
    ffmpeg = ffmpeg_command()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(8)
    cv2.setNumThreads(4)
    torch.cuda.init()
    free, total = torch.cuda.mem_get_info()
    budget = free - 2 * GIB
    if budget < 26 * GIB:
        raise RuntimeError(f"Avatar needs at least 28 GiB free at startup; only {free / GIB:.2f} GiB free")
    torch.cuda.set_per_process_memory_fraction(budget / total)
    torch.cuda.reset_peak_memory_stats()
    timings = Timings()
    report = {
        "task": "avatar", "model": "avatar-mini-int8", "vidu_refiner": False, "status": "running",
        "gpu": torch.cuda.get_device_name(), "sm": torch.cuda.get_device_capability(), "arch": platform.machine(),
        "torch": str(torch.__version__), "torch_cuda": torch.version.cuda, "initial_cuda_free_bytes": free,
        "size_wh": args.size, "frames": nframes, "fps": FPS, "body_chunks": chunks, "seed": args.seed,
        "timesteps_execution_order": list(reversed(SCHEDULES[args.steps])), "audio_lead_frames": 1,
        "audio_rate": SAMPLE_RATE, "image": str(args.image), "driver": str(args.audio),
        "prompt_file": str(args.prompt_file), "outputs": {}, "peak_allocated_bytes": {},
    }
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            aligned = args.output / "driver_aligned.wav"
            with timings.stage("driver_audio_decode_and_align"):
                drive, report["driver_input_samples"] = read_driver(ffmpeg, args.audio, chunks)
                report["mux_audio_samples"] = save_mux_audio(aligned, drive)
            audio_ref, speech = audio_conditions(args, drive, chunks, timings)
            report["audio_condition_shapes"] = [list(audio_ref.shape), list(speech.shape)]
            low_res = avatar_frames(args, audio_ref, speech, timings, report)
            report["peak_allocated_bytes"]["vidu_avatar"] = torch.cuda.max_memory_allocated()
            report["vidu_until_rgb8_wall_s"] = round(time.perf_counter() - started, 6)
            with timings.stage("avatar_lr_h264_aac"):
                encode_output(ffmpeg, args.output / "avatar_lr.mp4", low_res, aligned)
            report["outputs"]["avatar_lr.mp4"] = list(args.size)
            torch.cuda.reset_peak_memory_stats()
            native = nanovsr_4x(args, low_res, timings, report)
            with timings.stage("nanovsr_4x_h264_aac"):
                encode_output(ffmpeg, args.output / "avatar_nanovsr_x4.mp4", native, aligned)
            report["outputs"]["avatar_nanovsr_x4.mp4"] = [d * 4 for d in args.size]
            report["native_4x_file_wall_s"] = round(time.perf_counter() - started, 6)
            for scale in (2, 3):
                size = tuple(d * scale for d in args.size)
                name = f"avatar_nanovsr_x4_to_x{scale}.mp4"
                with timings.stage(f"derived_x{scale}_resize"):
                    derived = np.stack([cv2.resize(frame, size, interpolation=cv2.INTER_AREA) for frame in native])
                with timings.stage(f"derived_x{scale}_h264_aac"):
                    encode_output(ffmpeg, args.output / name, derived, aligned)
                report["outputs"][name] = list(size)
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
