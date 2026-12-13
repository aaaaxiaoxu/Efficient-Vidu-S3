"""Keep the shared Vidu and TinySR4x pipeline resident for browser turns."""

import fcntl
import gc
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
import wave

import torch

from resident_avatar import ResidentAvatar
from run_avatar_gb10 import GIB


class TurnAvatar(ResidentAvatar):
    def supports_chunk_count(self, chunks):
        return 2 <= chunks <= 24


def audio_timeline(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (1, 2, 24000, "NONE"):
            raise ValueError("Expected a 24 kHz mono PCM16 WAV reply")
        samples = wav.getnframes()
        if not 0 < samples <= 12 * 24000:
            raise ValueError("Reply audio must be between zero and 12 seconds")
    return samples, max(2, (samples + 11999) // 12000)


class InteractiveWorker:
    def __init__(self, config):
        self.avatar = None
        self.scratch = None
        self.lock = None
        self.allocator_set = False
        self.kernel = "cpp_nvfp4_keepbf16" if config.quantization == "nvfp4" else "cpp_tiles"
        self.drop_layers = config.drop_layers
        config.gpu_lock.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.lock = config.gpu_lock.open("a+")
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            free, total = torch.cuda.mem_get_info()
            if free < 28 * GIB:
                raise RuntimeError(f"Vidu requires 28 GiB free CUDA memory, found {free / GIB:.2f} GiB")
            headroom = int(config.allocator_headroom_gib * GIB)
            if not 0 <= headroom < free:
                raise ValueError("CUDA allocator headroom must be smaller than free device memory")
            torch.cuda.set_per_process_memory_fraction((free - headroom) / total)
            self.allocator_set = True
            torch.set_num_threads(8)
            self.scratch = TemporaryDirectory(prefix="vidu-resident-")
            self.output = Path(self.scratch.name)
            build, tuning = config.build_dir, config.repo / "src" / "tuning"
            args = SimpleNamespace(
                image=config.image, prompt_file=config.prompt_file, output=self.output,
                weights=config.weights, steps=config.steps, size=config.size,
                allocator_headroom_gib=config.allocator_headroom_gib,
                cpp_library=build / "gb10_w8a8_ops.so", packed_kv=True,
                cpp_quant_only=False, keep_fp32_norm=False, trace_chunk=None,
                trace_media=False, short_from_long=False,
                tile_plan=tuning / "matmul_tuning.json", compress_tiles=tuning / "matmul_compress_tuning.json",
                gpu_engine=build / "libavatar_gpu_compute.so", native_tiles=tuning / "gb10_native_speed_tiles.json",
                sr_weights=config.sr_weights,
            )
            started = perf_counter()
            with torch.inference_mode():
                self.avatar = TurnAvatar(args)
                self.avatar.ffmpeg = config.ffmpeg
                torch.cuda.synchronize()
            self.load_s = perf_counter() - started
        except BaseException:
            self.close()
            raise

    def render(self, audio, destination):
        samples, chunks = audio_timeline(audio)
        avatar = self.avatar
        args = avatar.args
        started = perf_counter()
        finished = False
        with TemporaryDirectory(prefix="turn-", dir=self.output) as temporary, torch.inference_mode():
            args.output = Path(temporary)
            args.audio = args.long_audio = audio
            avatar.audio_cache.clear()
            try:
                avatar.start("avatar", "native", self.kernel, chunks, self.drop_layers,
                             output_path=destination, fragmented=True)
                avatar.run_native()
                result = avatar.finish()
                finished = True
            finally:
                try:
                    avatar.cancel()
                finally:
                    avatar.audio_cache.clear()
                    args.output = self.output
                    if not finished:
                        destination.unlink(missing_ok=True)
        elapsed = perf_counter() - started
        result.update(render_wall_s=elapsed, render_fps=result["frames"] / elapsed,
                      audio_input_s=samples / 24000, worker_load_s=self.load_s)
        return result

    def close(self):
        engine = None
        try:
            if self.avatar is not None:
                with torch.inference_mode():
                    self.avatar.cancel()
                    torch.cuda.synchronize()
                    engine, self.avatar.engine = self.avatar.engine, None
                    self.avatar = None
            if self.allocator_set:
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.set_per_process_memory_fraction(1.0)
                self.allocator_set = False
        finally:
            try:
                if engine is not None:
                    engine.close()
            finally:
                if self.scratch is not None:
                    self.scratch.cleanup()
                if self.lock is not None:
                    self.lock.close()
