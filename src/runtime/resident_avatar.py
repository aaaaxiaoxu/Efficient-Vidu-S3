"""Resident GB10 Avatar worker. Chunk commands and tensors stay in separate planes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, redirect_stdout
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageOps

from run_avatar_gb10 import (CHUNK_SAMPLES, FPS, GIB, SCHEDULES, Timings, audio_conditions, clear_cuda,
                            ffmpeg_command, read_driver, save_mux_audio, size_arg,
                            to_vae_pixels, write_avatar_watermark)
from run_gb10 import WINDOW, video_command


def save(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n")


def finish_cuda():
    torch.cuda.synchronize()


class MatmulTrials:
    def __init__(self):
        from engine.transformer.triton_ops import int8 as ops

        self.ops = ops
        self.original = ops.int8_matmul
        self.shapes = Counter()
        self.examples = {}
        self.tiles = {}
        self.collect = False
        self.enabled = False
        self.native = None
        ops.int8_matmul = self.dispatch

    @staticmethod
    def shape(q, w, scales):
        return (q.shape[0], w.shape[0], w.shape[1], w.shape[1] // scales.shape[1])

    def tiled(self, args, shape, tile):
        m, n, k, group = shape
        bm, bn, warps, stages = tile
        triton = self.ops.triton
        bk = max(32, triton.next_power_of_2(group))
        self.ops.grouped_matmul[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
            *args, m, n, k, k // group, group, bm, bn, bk,
            num_warps=warps, num_stages=stages, enable_fp_fusion=False,
        )

    def dispatch(self, q, scale, w, ws, out):
        key = self.shape(q, w, ws)
        if self.collect:
            self.shapes[key] += 1
            if key not in self.examples:
                self.examples[key] = (q, scale, w, ws, torch.empty_like(out))
        tile = self.tiles.get(key) if self.enabled else None
        values = (q, scale, w, ws, out)
        if self.native is not None and self.native.matmul(values, key):
            return
        if tile is not None:
            self.tiled(values, key, tile)
        else:
            self.original(*values)

    def tune(self):
        def latency(fn):
            fn()
            finish_cuda()
            samples = []
            for _ in range(5):
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                fn()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end))
            return statistics.median(samples)

        rows = []
        ranked = sorted(self.examples, key=lambda s: self.shapes[s] * s[0] * s[1] * s[2], reverse=True)
        for shape in ranked[:5]:
            values = self.examples[shape]
            baseline = latency(lambda: self.original(*values))
            reference = values[-1].clone()
            candidates = []
            for tile in ((32, 64, 4, 2), (32, 128, 4, 2), (64, 128, 4, 3), (64, 256, 8, 2)):
                ms = latency(lambda: self.tiled(values, shape, tile))
                equal = bool(torch.equal(reference, values[-1]))
                candidates.append({"tile": tile, "ms": ms, "bitwise_equal": equal})
            viable = [x for x in candidates if x["bitwise_equal"] and x["ms"] < .95 * baseline]
            if viable:
                self.tiles[shape] = min(viable, key=lambda x: x["ms"])["tile"]
            rows.append({"shape_m_n_k_group": shape, "calls": self.shapes[shape], "baseline_ms": baseline,
                         "candidates": candidates, "selected": self.tiles.get(shape)})
            print(rows[-1], flush=True)
        self.examples.clear()
        return rows


class ResidentAvatar:
    def __init__(self, args):
        from engine.text_encoder import T5GemmaTextEncoder
        from engine.transformer import ViduS3AvatarBackboneRequest, ViduS3DenseBackbone
        from engine.video_vae.wvae import LightWan2_2_VAE

        self.args, self.request = args, ViduS3AvatarBackboneRequest
        self.ffmpeg = ffmpeg_command()
        self.session = None
        self.case_name = None
        self.superres = None
        self.sr_scale = 0
        self.tiny_sr = None
        self.audio_cache = {}
        timings = Timings()
        if getattr(args, "sr_weights", None) is not None:
            from tiny_sr4x import TinySR4xUpscaler

            with timings.stage("resident_tiny_sr4x_load", cuda=True):
                self.tiny_sr = TinySR4xUpscaler(args.sr_weights)
            self.sr_scale = self.tiny_sr.scale
        self.watermark = args.output / "ai-generated.png"
        with timings.stage("resident_text_condition"):
            text = T5GemmaTextEncoder(str(args.weights / "t5gemma"), device="cpu", dtype="bf16",
                                     attn_implementation="eager")
            self.hidden, self.mask = text(args.prompt_file.read_text(), return_attention_mask=True)
            del text
        clear_cuda()
        ckpt = args.weights / "vidu"
        with timings.stage("resident_vae_load", cuda=True):
            self.vae = LightWan2_2_VAE(
                vae_path=str(args.weights / "Wan2.2_VAE.pth"),
                student_ckpt=str(ckpt / "lightvae" / "decoder.safetensors"),
                pruning_rate=.75, use_ema=True, decoder_only=False, dtype=torch.bfloat16,
                device=torch.device("cuda:0"), parallel=False, use_2d_split=False, use_tiling=True,
            ).eval().requires_grad_(False)
        with timings.stage("resident_portrait_encode", cuda=True):
            self.resize(args.size)
        with timings.stage("resident_backbone_load", cuda=True):
            self.model = ViduS3DenseBackbone(
                path=(ckpt / "avatar-mini" / "backbone" / "quantized").resolve(), task="avatar",
                device="cuda:0", gemm_backend="int8", timesteps=SCHEDULES[args.steps],
            )
        self.full_blocks = self.model.vidu_blocks
        self.trials = MatmulTrials()
        self.base_tiles = {}
        if args.tile_plan is not None:
            rows = json.loads(args.tile_plan.read_text())
            self.base_tiles = {tuple(row["shape_m_n_k_group"]): tuple(row["selected"])
                               for row in rows if row["selected"] is not None}
        self.compress_tiles = {}
        if args.compress_tiles is not None:
            self.compress_tiles = {
                tuple(row["shape_m_n_k_group"]): tuple(row["selected"])
                for row in json.loads(args.compress_tiles.read_text()) if row["selected"] is not None
            }
        self.cpp = None
        self.kv = None
        self.engine = None
        self.video_graph = None
        self.fp4 = None
        if args.cpp_library is not None:
            from gb10_cpp_activation import CppActivation

            self.cpp = CppActivation(args.cpp_library)
            if args.cpp_quant_only:
                self.cpp.gated_exact = False
            if args.packed_kv:
                from gb10_avatar_kv import PackedAvatarKV

                self.kv = PackedAvatarKV()
        if args.gpu_engine is not None:
            from gb10_gpu_engine import GpuEngine

            self.engine = GpuEngine(args.gpu_engine, args.cpp_library,
                                    json.loads(args.native_tiles.read_text()))
        if self.engine is not None and self.kv is not None and self.compress_tiles:
            from gb10_avatar_graph import AvatarVideoGraph

            self.video_graph = AvatarVideoGraph(self.model, self.kv, self.engine.launch_graph)
        save(args.output / "resident_load.json", {"seconds": timings.seconds, "width_height": args.size})

    def resize(self, size):
        if self.session is not None:
            raise ValueError("Resize requires an idle resident worker")
        width, height = size
        pw, ph = -width % 16, -height % 16
        left, top = pw // 2, ph // 2
        with Image.open(self.args.image) as image:
            rgb = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), size, Image.Resampling.LANCZOS)
            padded = np.pad(np.array(rgb)[None], ((0, 0), (top, ph - top),
                            (left, pw - left), (0, 0)), mode="edge")
            portrait = self.vae.encode(to_vae_pixels(padded)).contiguous()
        write_avatar_watermark(self.watermark, width)
        self.args.size = size
        self.left, self.top = left, top
        self.resolution = (height + ph, width + pw)
        self.portrait = portrait
        if getattr(self, "video_graph", None) is not None:
            self.video_graph.entries.clear()

    def select_case(self, path):
        if self.session is not None:
            raise ValueError("Changing cases requires an idle resident worker")
        image, driver = path / "portrait.png", path / "driver.wav"
        if not image.is_file() or not driver.is_file():
            raise ValueError("Expected portrait.png and driver.wav in the case directory")
        self.args.image = image
        self.resize(self.args.size)
        finish_cuda()
        self.args.audio = self.args.long_audio = driver
        self.audio_cache.clear()
        self.case_name = path.name

    def select_sr(self, scale):
        if self.session is not None or scale not in (0, 2, 4):
            raise ValueError("Super-resolution scale must be 0, 2 or 4 on an idle worker")
        if self.tiny_sr is not None:
            if scale not in (0, self.tiny_sr.scale):
                raise ValueError("TinySR4x supports native ×4 output")
            self.sr_scale = scale
            return
        if scale and self.superres is None:
            from gb10_avatar_sr import AvatarSuperResolution

            self.superres = AvatarSuperResolution(self.args.nano_checkpoint)
            finish_cuda()
        self.sr_scale = scale

    def supports_chunk_count(self, chunks):
        return 7 <= chunks <= 16 or chunks == 60

    def configure_request(self, name, mode, kernel, chunks, drop=""):
        if not name.isascii() or not name.replace("-", "").replace("_", "").isalnum():
            raise ValueError("Expected a simple run id")
        if not self.supports_chunk_count(chunks):
            raise ValueError("Unsupported chunk count")
        return self.configure_kernel(mode, kernel, drop)

    def configure_kernel(self, mode, kernel, drop=""):
        """Configure an idle worker even when the live audio length is not yet known."""
        if self.session is not None:
            raise ValueError("Expected an idle worker")
        if mode not in ("serial", "stream", "overlap", "native") or kernel not in (
            "original", "tuned", "cpp", "cpp_kv", "cpp_fast", "cpp_turbo", "cpp_turbo_triton", "cpp_reuse",
            "cpp_tiles", "cpp_graph", "cpp_nvfp4", "cpp_nvfp4_fused", "cpp_nvfp4_keepbf16",
        ):
            raise ValueError("Unsupported mode or kernel")
        fp4 = kernel in ("cpp_nvfp4", "cpp_nvfp4_fused", "cpp_nvfp4_keepbf16")
        if self.sr_scale and mode != "native":
            raise ValueError("Super-resolution requires the native media queue")
        compress = kernel in ("cpp_tiles", "cpp_graph") or fp4
        reuse = kernel in ("cpp_turbo", "cpp_turbo_triton", "cpp_reuse") or compress
        fast = kernel == "cpp_fast" or reuse
        if compress and not self.compress_tiles:
            raise ValueError("The compressed path needs --compress-tiles")
        if kernel == "cpp_graph" and (mode != "native" or self.video_graph is None):
            raise ValueError("Avatar graph replay needs the Rust execution queue")
        dropped = tuple(sorted(map(int, drop.split(",")))) if drop else ()
        if dropped and (len(set(dropped)) != len(dropped) or dropped[0] < 1 or dropped[-1] >= len(self.full_blocks)):
            raise ValueError("Drop distinct 1-based backbone layers, excluding the final layer")
        if dropped and kernel == "cpp_graph":
            raise ValueError("A pruned backbone cannot use the full-model CUDA graph")
        if mode == "native" and (self.engine is None or not fast):
            raise ValueError("The Rust GPU engine requires the combined fast path")
        if kernel == "cpp_turbo" and self.engine is None:
            raise ValueError("Selected CUDA GEMM needs --gpu-engine and a tile policy")
        if kernel.startswith("cpp") and self.cpp is None:
            raise ValueError("The native path needs --cpp-library")
        if (kernel == "cpp_kv" or fast) and self.kv is None:
            raise ValueError("Packed attention needs --packed-kv")
        if fast and not self.base_tiles:
            raise ValueError("The full fast path needs a validated --tile-plan")
        self.trials.tiles = self.base_tiles | self.compress_tiles if compress else self.base_tiles.copy()
        if self.video_graph is not None:
            self.video_graph.enabled = kernel == "cpp_graph"
            self.video_graph.calls.clear()
        if self.kv is not None:
            self.kv.reset()
            self.kv.enabled = kernel == "cpp_kv" or fast
            self.kv.fast_norm = fast and not self.args.keep_fp32_norm
            self.kv.turbo = reuse
            self.kv.fuse = reuse and kernel != "cpp_reuse"
            self.kv.reserve = self.engine.reserve_kv if mode == "native" else None
        if self.engine is not None:
            self.engine.calls.clear()
            self.engine.use_queue = mode == "native"
        self.trials.native = self.engine if (
            kernel == "cpp_turbo" or (kernel == "cpp_fast" and mode == "native")
        ) else None
        if self.cpp is not None:
            self.cpp.enabled = kernel.startswith("cpp")
            self.cpp.calls.clear()
        if self.fp4 is not None:
            self.fp4.restore()
        self.model.vidu_blocks = (torch.nn.ModuleList(
            block for index, block in enumerate(self.full_blocks, 1) if index not in dropped
        ) if dropped else self.full_blocks)
        if fp4:
            if mode != "native":
                raise ValueError("Compare NVFP4 using the same native Rust GPU queue")
            if self.fp4 is None:
                from gb10_nvfp4 import NVFP4Backbone

                self.fp4 = NVFP4Backbone()
            self.fp4.enable(self.model, dropped, kernel != "cpp_nvfp4", keep_bf16=kernel == "cpp_nvfp4_keepbf16")
        self.trials.enabled = kernel == "tuned" or fast
        return dropped

    def start(self, name, mode, kernel, chunks, drop="", *, output_path=None, fragmented=False):
        dropped = self.configure_request(name, mode, kernel, chunks, drop)
        root = self.args.output / name
        root.mkdir(exist_ok=False)
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        timings = Timings()
        with timings.stage("audio_prepare_or_cached"):
            was_cached = chunks in self.audio_cache
            if not was_cached:
                if chunks in (8, 10) and self.args.short_from_long:
                    if 60 not in self.audio_cache:
                        audio, _ = read_driver(self.ffmpeg, self.args.long_audio, 60)
                        self.audio_cache[60] = (audio, *audio_conditions(self.args, audio, 60, timings))
                    source, dac, speech = self.audio_cache[60]
                    # Only the muxed audio is trimmed; keep exactly the same conditioning as the long run.
                    self.audio_cache[chunks] = (source[:chunks * CHUNK_SAMPLES], dac, speech)
                else:
                    path = self.args.audio if chunks == 8 else self.args.long_audio
                    audio, _ = read_driver(self.ffmpeg, path, chunks)
                    self.audio_cache[chunks] = (audio, *audio_conditions(self.args, audio, chunks, timings))
            audio, dac, speech = self.audio_cache[chunks]
            audio_path = root / "aligned.wav"
            save_mux_audio(audio_path, audio)
        self.model.reset()
        self.vae.streaming_decode_finish()
        cond = dict(audio_ref=dac, speech_cond=speech, resolution=self.resolution, seed=42)
        prefill_stream = self.engine.compute if mode == "native" else torch.cuda.current_stream()
        with timings.stage("prefill", cuda=True), torch.cuda.stream(prefill_stream):
            head = self.model.infer(self.request(prompt=self.hidden, prompt_mask=self.mask,
                                    cond_video_latent=self.portrait, mode="prefill", **cond)).video_latent[0]
        out_size = self.args.size
        path = root / "avatar_lr.mp4"
        overlay = self.watermark
        if self.sr_scale:
            out_size = tuple(axis * self.sr_scale for axis in out_size)
            model_name = "tiny_sr4x" if self.tiny_sr is not None else f"nanovsr_x{self.sr_scale}"
            path = root / f"avatar_{model_name}.mp4"
            overlay = root / "ai-generated.png"
            write_avatar_watermark(overlay, out_size[0])
        path = output_path or path
        command = video_command(self.ffmpeg, path, out_size, audio=audio_path, overlay=overlay)
        if fragmented:
            command[command.index("-preset") + 1] = "ultrafast"
            command[command.index("-crf") + 1] = "17"
            command[command.index("-movflags") + 1] = "+delay_moov+default_base_moof+frag_keyframe"
            command[-1:-1] = [
                "-tune", "zerolatency", "-g", "12", "-keyint_min", "12", "-sc_threshold", "0",
                "-frag_duration", "250000", "-use_editlist", "1", "-flush_packets", "1",
                "-max_interleave_delta", "100000",
            ]
        proc = subprocess.Popen(command, stdin=subprocess.PIPE)
        self.session = dict(name=name, mode=mode, kernel=kernel, start=start, cond=cond, head=head, proc=proc,
                            root=root, chunks=chunks, generated=0, frames=0, latents=[], timings=timings,
                            blocks=[], was_cached=was_cached, digest=None if self.sr_scale else hashlib.sha256(),
                            first_rgb8=None, emitted=0, rgb_emissions_s=[], output_size=out_size,
                            sr_pending=None, sr_scale=self.sr_scale, output_path=path, fragmented=fragmented)
        self.session.update(dropped_layers=dropped, active_layers=len(self.model.vidu_blocks))
        if mode == "overlap":
            self.session.update(media_stream=torch.cuda.Stream(), media_worker=ThreadPoolExecutor(max_workers=1),
                                pending=[])
        if mode == "native":
            self.session["engine_start"] = self.engine.stats()

    @contextmanager
    def timed_device_stage(self, name):
        session = self.session
        overlap = session["mode"] in ("overlap", "native")
        with self.trace_range(name), session["timings"].stage(name, cuda=not overlap):
            yield
            if overlap:
                torch.cuda.current_stream().synchronize()

    def trace_range(self, name):
        if self.args.trace_chunk is not None and self.session["name"].startswith("trace_"):
            return torch.cuda.nvtx.range("avatar/" + name)
        return nullcontext()

    def decode(self, latent):
        s = self.session
        width, height = self.args.size
        if not s["frames"]:
            latent = torch.cat((s["head"], latent), dim=1)
        with self.timed_device_stage("decode"):
            frames = self.vae.streaming_decode_chunk(latent)
        expected = 12 if s["frames"] else 13
        if frames.shape[0] != expected:
            raise RuntimeError(f"Expected {expected} frames, found {frames.shape[0]}")
        with self.timed_device_stage("rgb8"):
            frames = frames[:, :, self.top:self.top + height, self.left:self.left + width]
            if not torch.isfinite(frames).all().item():
                raise RuntimeError("Non-finite pixels")
            rgb = frames.add(1).mul_(127.5).round_().clamp_(0, 255).to(torch.uint8)
            if not s["sr_scale"]:
                rgb = rgb.permute(0, 2, 3, 1).contiguous().cpu().numpy()
        s["frames"] += expected
        if s["sr_scale"]:
            self.send_superres(rgb, s["frames"] == 1 + 12*s["chunks"])
        else:
            self.emit(rgb)
            if s["frames"] == 97:
                s["rgb_prefix97_sha256"] = s["digest"].hexdigest()

    def emit(self, rgb):
        s = self.session
        if s["first_rgb8"] is None:
            s["first_rgb8"] = time.perf_counter() - s["start"]
        with self.trace_range("pipe_write"), s["timings"].stage("pipe_write"):
            data = memoryview(rgb).cast("B")
            if s["digest"] is not None:
                s["digest"].update(data)
            stream = s["proc"].stdin
            while data:
                data = data[stream.write(data):]
        s["emitted"] += len(rgb)
        s["rgb_emissions_s"].append(time.perf_counter() - s["start"])

    def send_superres(self, rgb, final):
        s = self.session
        if self.tiny_sr is not None:
            for frame in rgb.split(1):
                with self.timed_device_stage("tiny_sr4x"):
                    pixels = self.tiny_sr.upscale(frame)
                self.emit(pixels)
            return
        prior = s["sr_pending"]
        pending = torch.cat((prior, rgb)) if prior is not None else rgb
        count = len(pending) if final else len(pending) // WINDOW * WINDOW
        for start in range(0, count, WINDOW):
            with self.timed_device_stage("nanovsr_4x_forward"):
                restored = self.superres.forward(pending[start:min(start+WINDOW, count)])
            with self.timed_device_stage("nanovsr_pack_download"):
                with self.trace_range("nanovsr_pack_rgb8"):
                    packed, invalid = self.superres.pack_rgb8(restored, s["sr_scale"])
                with self.trace_range("nanovsr_download"):
                    pixels = self.superres.download_rgb8(packed)
            if invalid.item():
                raise RuntimeError("NanoVSR produced non-finite pixels")
            self.emit(pixels.numpy())
        s["sr_pending"] = pending[count:] if count < len(pending) else None

    def decode_on_media_stream(self, latent):
        with torch.inference_mode(), torch.cuda.stream(self.session["media_stream"]):
            # The producer's timed stage has waited for this particular latent, not the media stream.
            latent.record_stream(torch.cuda.current_stream())
            self.decode(latent)

    def advance(self, collect=False):
        s = self.session
        if s is None or s["generated"] >= s["chunks"]:
            raise ValueError("No chunk available")
        if s["mode"] == "native":
            raise ValueError("Use run so Rust owns the full GPU queue")
        t = time.perf_counter()
        if s["mode"] == "overlap" and len(s["pending"]) == 2:
            s["pending"].pop(0).result()
        self.trials.collect = collect
        try:
            with self.timed_device_stage("backbone"):
                latent = self.model.infer(self.request(**s["cond"])).video_latent[0]
        finally:
            self.trials.collect = False
        if s["mode"] == "stream":
            self.decode(latent)
        elif s["mode"] == "overlap":
            s["pending"].append(s["media_worker"].submit(self.decode_on_media_stream, latent))
        else:
            s["latents"].append(latent)
        s["blocks"].append(time.perf_counter() - t)
        s["generated"] += 1
        return s["generated"], s["chunks"]

    def run_native(self):
        s = self.session
        if s is None or s["mode"] != "native" or s["generated"]:
            raise ValueError("Expected a new native session")
        latents = {}
        trace = self.args.trace_chunk if s["name"].startswith("trace_") else None
        trace_end = min(trace + 1, s["chunks"] - 1) if trace is not None else None

        def calculate(seq):
            started = time.perf_counter()
            with torch.cuda.stream(self.engine.compute):
                if trace is not None and seq == trace - 1:
                    self.engine.compute.synchronize()
                    torch.cuda.profiler.start()
                with self.trace_range("backbone"):
                    latents[seq] = self.model.infer(self.request(**s["cond"])).video_latent[0]
                if seq == trace_end and not self.args.trace_media:
                    self.engine.compute.synchronize()
                    torch.cuda.profiler.stop()
            s["blocks"].append(time.perf_counter() - started)

        def decode(seq):
            with torch.cuda.stream(self.engine.media):
                latent = latents.pop(seq)
                latent.record_stream(self.engine.media)
                self.decode(latent)
                if seq == trace_end and self.args.trace_media:
                    self.engine.media.synchronize()
                    torch.cuda.profiler.stop()

        s["timings"].seconds["backbone_stream_elapsed"] = self.engine.run(s["chunks"], calculate, decode)
        s["generated"] = s["chunks"]
        return s["generated"], s["chunks"]

    def profile(self):
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            result = self.advance(collect=True)
        events = sorted(prof.key_averages(), key=lambda e: e.self_device_time_total, reverse=True)
        rows = [{"kernel": e.key, "self_device_ms": e.self_device_time_total / 1000, "calls": e.count}
                for e in events if e.self_device_time_total > 0]
        save(self.session["root"] / "kernel_profile.json", rows[:40])
        return result

    def finish(self):
        s = self.session
        if s is None or s["generated"] != s["chunks"]:
            raise ValueError("Session still has pending chunks")
        for work in s.get("pending", []):
            work.result()
        for latent in s["latents"]:
            self.decode(latent)
        if s["emitted"] != s["frames"] or s["sr_pending"] is not None:
            raise RuntimeError("Incomplete RGB output after the final chunk")
        with s["timings"].stage("mux_finish"):
            s["proc"].stdin.close()
            if s["proc"].wait() != 0:
                raise RuntimeError("FFmpeg encode failed")
        report = {k: s[k] for k in ("name", "mode", "kernel", "chunks", "frames", "blocks", "was_cached",
                                   "first_rgb8", "rgb_emissions_s", "dropped_layers", "active_layers")}
        report.update(seconds=s["timings"].seconds, wall_s=time.perf_counter() - s["start"],
                      rgb_sha256=s["digest"].hexdigest() if s["digest"] is not None else None,
                      peak_allocated=torch.cuda.max_memory_allocated(),
                      peak_reserved=torch.cuda.max_memory_reserved(),
                      driver_free_bytes_at_finish=torch.cuda.mem_get_info()[0],
                      allocator_headroom_gib=self.args.allocator_headroom_gib,
                      euler_schedule=list(reversed(self.model.timesteps)),
                      denoise_steps_per_body_chunk=len(self.model.timesteps) - 1)
        report.update(size_wh=self.args.size, padded_wh=self.resolution[::-1], output_wh=s["output_size"])
        report.update(output=str(s["output_path"]), fragmented_mp4=s["fragmented"])
        if s["sr_scale"]:
            if self.tiny_sr is not None:
                report["tiny_sr4x"] = {"precision": "FP16", "batch": 1, "output_scale": s["sr_scale"]}
            else:
                report["nanovsr"] = dict(self.superres.info, output_scale=s["sr_scale"])
        if self.case_name is not None:
            report["case"] = self.case_name
        if "rgb_prefix97_sha256" in s:
            report["rgb_prefix97_sha256"] = s["rgb_prefix97_sha256"]
        if s["kernel"].startswith("cpp"):
            report.update(cpp_calls=dict(self.cpp.calls), swiglu_fused=self.cpp.gated_exact)
            if s["kernel"] in ("cpp_nvfp4", "cpp_nvfp4_fused", "cpp_nvfp4_keepbf16"):
                report["nvfp4"] = self.fp4.report()
                if self.cpp.calls:
                    raise RuntimeError("Unexpected INT8 fallback in NVFP4 run")
            elif not {"quant_g64", "quant_g128"} <= self.cpp.calls.keys():
                raise RuntimeError("Both native group sizes must execute in a combined request")
        if self.kv is not None and self.kv.enabled:
            report["kv_calls"] = dict(self.kv.calls)
            if not self.kv.calls["reuse_static"]:
                raise RuntimeError("No packed K/V was reused")
        if s["kernel"] == "cpp_graph":
            report["graph"] = dict(self.video_graph.calls)
            if not self.video_graph.calls["replays"]:
                raise RuntimeError("No fixed-layout video graph was replayed")
        if s["mode"] == "native":
            a, r, size, g64, g128 = self.engine.stats()
            aa, rr, _, gg64, gg128 = s["engine_start"]
            if self.trials.native is not None and g64 + g128 == gg64 + gg128:
                raise RuntimeError("No native grouped GEMM ran within Rust's queue")
            report["gpu_engine"] = dict(arena_allocations=a-aa, arena_hits=r-rr, reserved_kv_bytes=size,
                                        gemm_g64=g64-gg64, gemm_g128=g128-gg128,
                                        shapes=[(*key, count) for key, count in self.engine.calls.items()])
        if s["mode"] != "native" and self.trials.native is not None:
            report["gemm_shapes"] = [(*key, count) for key, count in self.engine.calls.items()]
        save(s["root"] / "timings.json", report)
        self.cancel()
        return report

    def cancel(self):
        if self.session is not None:
            proc = self.session["proc"]
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if "media_worker" in self.session:
                self.session["media_worker"].shutdown(wait=True, cancel_futures=True)
            self.session = None
            self.model.reset()
            self.vae.streaming_decode_finish()
            if self.kv is not None:
                self.kv.reset()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("image", "audio", "long-audio", "prompt-file", "output"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--size", type=size_arg, default=(228, 512))
    p.add_argument("--steps", type=int, choices=sorted(SCHEDULES), default=3)
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--allocator-headroom-gib", type=float, default=2.0,
                   help="Keep this much device memory outside PyTorch for Rust KV and driver allocations")
    p.add_argument("--cpp-library", type=Path)
    p.add_argument("--cpp-quant-only", action="store_true")
    p.add_argument("--packed-kv", action="store_true")
    p.add_argument("--keep-fp32-norm", action="store_true")
    p.add_argument("--tile-plan", type=Path)
    p.add_argument("--compress-tiles", type=Path)
    p.add_argument("--trace-chunk", type=int, choices=range(8, 59), metavar="8..58")
    p.add_argument("--trace-media", action="store_true")
    p.add_argument("--short-from-long", action="store_true")
    p.add_argument("--gpu-engine", type=Path)
    p.add_argument("--native-tiles", type=Path)
    p.add_argument("--nano-checkpoint", type=Path, default=Path("nano_weights/nanovsr_226k.pth"))
    p.add_argument("--sr-weights", type=Path, help="Stream native TinySR4x after LightVAE")
    args = p.parse_args()
    if args.sr_weights is not None and not args.sr_weights.is_file():
        p.error("--sr-weights must name a TinySR4x checkpoint")
    if not math.isfinite(args.allocator_headroom_gib) or args.allocator_headroom_gib < 0:
        p.error("--allocator-headroom-gib must be finite and nonnegative")
    if args.gpu_engine and not (args.cpp_library and args.native_tiles and args.packed_kv):
        p.error("--gpu-engine requires --cpp-library, --native-tiles and --packed-kv")
    args.output.mkdir(parents=True, exist_ok=True)
    wire = sys.stdout

    def reply(payload):
        print(payload, file=wire, flush=True)

    with redirect_stdout(sys.stderr), torch.inference_mode():
        torch.set_num_threads(8)
        free, total = torch.cuda.mem_get_info()
        if free < 28 * GIB:
            raise RuntimeError(f"Need 28 GiB free; found {free / GIB:.2f} GiB")
        headroom = int(args.allocator_headroom_gib * GIB)
        if headroom >= free:
            raise RuntimeError(f"Allocator headroom {args.allocator_headroom_gib} GiB exceeds CUDA free memory")
        torch.cuda.set_per_process_memory_fraction((free - headroom) / total)
        worker = ResidentAvatar(args)
        reply("ready")
        try:
            for line in sys.stdin:
                words = line.strip().split()
                try:
                    if words == ["quit"]:
                        reply("ok bye")
                        break
                    if words == ["ping"]:
                        reply("ok pong")
                    elif len(words) == 2 and words[0] == "size":
                        worker.resize(size_arg(words[1]))
                        finish_cuda()
                        reply(f"ok size {words[1]}")
                    elif len(words) == 2 and words[0] == "case":
                        started = time.perf_counter()
                        worker.select_case(Path(words[1]))
                        reply(f"ok case {worker.case_name} {time.perf_counter() - started:.6f}")
                    elif len(words) == 2 and words[0] == "sr":
                        worker.select_sr(int(words[1]))
                        reply(f"ok sr {words[1]}")
                    elif len(words) in (5, 6) and words[0] == "start":
                        worker.start(*words[1:4], int(words[4]), *words[5:])
                        reply("ok started")
                    elif words == ["run"]:
                        i, total = worker.run_native()
                        reply(f"ok chunk {i} {total}")
                    elif words in (["advance"], ["profile"]):
                        i, total = worker.profile() if words[0] == "profile" else worker.advance()
                        reply(f"ok chunk {i} {total}")
                    elif words == ["finish"]:
                        result = worker.finish()
                        reply(f"ok finished {result['wall_s']:.6f}")
                    elif words == ["cancel"]:
                        worker.cancel()
                        reply("ok cancelled")
                    elif words == ["tune"] and worker.session is None:
                        rows = worker.trials.tune()
                        worker.base_tiles.update({
                            tuple(row["shape_m_n_k_group"]): tuple(row["selected"])
                            for row in rows if row["selected"] is not None
                        })
                        if worker.video_graph is not None:
                            worker.video_graph.entries.clear()
                        save(args.output / "matmul_tuning.json", rows)
                        reply("ok tuned")
                    elif len(words) == 3 and words[0] == "verify" and worker.session is None:
                        a, b = (json.loads((args.output / name / "timings.json").read_text())
                                for name in words[1:])
                        if a["rgb_sha256"] is None or (a["frames"], a["rgb_sha256"]) != (b["frames"], b["rgb_sha256"]):
                            raise RuntimeError("Output parity gate failed")
                        reply(f"ok identical {a['frames']} frames")
                    else:
                        raise ValueError("Unsupported command or wrong worker state")
                except Exception as exc:
                    worker.cancel()
                    reply(f"error {type(exc).__name__}: {str(exc).replace(chr(10), ' ')}")
        finally:
            worker.cancel()
            if worker.superres is not None:
                # Pinned copies record completion events on the Rust media stream.
                finish_cuda()
                worker.superres = None
            if worker.video_graph is not None:
                worker.video_graph.entries.clear()
            if worker.engine is not None:
                worker.engine.close()


if __name__ == "__main__":
    main()
