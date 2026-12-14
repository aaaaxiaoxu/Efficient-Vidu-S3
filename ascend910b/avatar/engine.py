"""One resident Avatar Mini session, with one compute and one ordered media stream."""

import gc
import hashlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as now

import soundfile as sf
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .backbone import ViduS3DenseBackbone
from .conditioning import DacAudioVAE, Wav2Vec2Encoder, fit_audio, load_image
from .media import Media, event, verify
from .portrait import PortraitEncoder
from .scheduler import LocalScheduler, OutputBatch
from .sparse import Attention
from .utils import ViduS3AvatarBackboneRequest, ascend_avatar_acceleration

DEVICE = torch.device("npu:0")


def finish_stage(log, name, t):
    torch.npu.synchronize()
    log[name] = now() - t
    print("STAGE", name, round(log[name], 4), flush=True)


def move_dac(dac):
    # Materialize the static normalized weights once, before moving them to BF16.
    for layer in list(dac.encoder.modules()):
        if isinstance(layer, torch.nn.Conv1d):
            if torch.nn.utils.parametrize.is_parametrized(layer, "weight"):
                torch.nn.utils.parametrize.remove_parametrizations(layer, "weight")
            elif hasattr(layer, "weight_g"):
                torch.nn.utils.remove_weight_norm(layer)
    dac.encoder.to(device=DEVICE, dtype=torch.bfloat16)
    dac.to(DEVICE)


def npu_audio(dac, speech, wave, log, chunks=60):
    t = now()
    body = fit_audio(wave, chunks / 2)
    head = body.new_zeros(1, 2, 8000)
    # Exact same 25-token windows and 5-token overlaps as encode_audio_chunks.
    # First/last windows are shorter; keep them separate from all interior windows.
    tokens = [dac.encode(head), dac.encode(body[..., : 30 * 960])[..., :25]]
    for start in range(1, chunks - 1, 8):
        xs = torch.cat(
            [body[..., (i * 25 - 5) * 960 : (i * 25 + 30) * 960] for i in range(start, min(start + 8, chunks - 1))]
        )
        tokens.extend(dac.encode(xs)[..., 5:30].split(1))
    tokens.append(dac.encode(body[..., -30 * 960 :])[..., 5:30])
    latents = torch.cat(tokens, dim=2)
    finish_stage(log, "dac_s", t)
    t = now()
    speech_cond = speech(torch.cat([head, body], dim=-1)).transpose(1, 2)
    cond = torch.cat([latents, speech_cond], dim=1)
    if cond.shape != (1, 832, 8 + 25 * chunks) or not torch.isfinite(cond).all():
        raise ValueError("Invalid or misaligned audio features")
    finish_stage(log, "wav2vec_s", t)
    return cond


def read_driver(path, chunks):
    samples, rate = sf.read(path, always_2d=True, dtype="float32")
    if samples.shape[1] not in (1, 2) or len(samples) == 0:
        raise ValueError("Expected a nonempty mono or stereo recording")
    wave = torch.from_numpy(samples.T)[None]
    if rate != 48000:
        wave = torch.nn.functional.interpolate(
            wave, size=round(len(samples) * 48000 / rate), mode="linear", align_corners=False
        )
    length = chunks * 24000
    wave = wave[..., :length].clamp(-1.0, 1.0)
    return torch.nn.functional.pad(wave, (0, length - wave.size(-1)))


def read_text(path, text):
    with safe_open(str(path), framework="pt") as f:
        if (f.metadata() or {}).get("prompt_sha256") != hashlib.sha256(text.encode()).hexdigest():
            raise ValueError("Prompt cache is for a different prompt; run encode_prompt.py again")
        embedding, mask = f.get_tensor("embedding"), f.get_tensor("mask")
    if (
        embedding.ndim != 3
        or embedding.shape[0] != 1
        or embedding.shape[2] != 3584
        or embedding.dtype != torch.bfloat16
        or mask.shape != embedding.shape[:2]
        or not 1 <= mask.bool().sum().item() <= 4096
        or not torch.isfinite(embedding).all()
    ):
        raise ValueError("Invalid cached prompt")
    return embedding, mask


class StreamingWorker:
    def __init__(self, model, media, chunks, depth, sparse):
        self.model, self.media, self.chunks = model, media, chunks
        self.depth, self.sparse = depth, sparse
        self.media_stream = torch.npu.Stream()
        self.stats = {}

    def is_sleeping(self):
        return False

    @torch.inference_mode()
    def render(self, i, ready, z):
        torch.npu.set_device(0)
        with torch.npu.stream(self.media_stream):
            self.media_stream.wait_event(ready)
            self.media.consume(i, z[0])

    @torch.inference_mode()
    def execute_forward(self, reqs):
        if len(reqs) != 1:
            raise ValueError("One request at a time on a single 910B3")
        m = self.model
        req = reqs[0]
        inputs = req.extra["avatar_inputs"]
        compute = torch.npu.current_stream()
        lane = Attention(self.sparse)
        m.reset()
        m.runner = lane
        for i, b in enumerate(m.vidu_blocks):
            b.self_attention.vidu_runner = lane
            b.self_attention.vidu_layer = i
        pending = deque()
        rows = []
        latents = []
        start = now()
        try:
            with ThreadPoolExecutor(1) as pool:
                for i in range(self.chunks + 1):
                    # Graph capture at the eighth body window must not overlap a decoder launch.
                    if self.sparse and i == 8:
                        while pending:
                            pending.popleft().result()
                    if len(pending) >= self.depth:
                        pending.popleft().result()
                    a = event()
                    lane.begin(i)
                    z = m.infer(
                        ViduS3AvatarBackboneRequest(
                            resolution=(512, 256),
                            duration=self.chunks / 2,
                            seed=req.seed,
                            cond_video_latent=inputs["cond"],
                            audio_ref=inputs["audio_ref"],
                            speech_cond=inputs["speech_cond"],
                            mode="prefill" if i == 0 else "decode",
                            prompt=inputs["embedding"] if i == 0 else None,
                            prompt_mask=inputs["mask"] if i == 0 else None,
                        )
                    )
                    latents.append(z)
                    if i == 1:
                        z = torch.cat(latents, 2)
                    b = event()
                    rows.append((a, b))
                    if i:
                        pending.append(pool.submit(self.render, i, b, z))
                compute.synchronize()
                self.stats["dit_elapsed_s"] = now() - start
                while pending:
                    pending.popleft().result()
            self.stats["dit_ms"] = [a.elapsed_time(b) for a, b in rows]
            self.stats["dit_stream_s"] = sum(self.stats["dit_ms"]) / 1000
            self.stats["sparse_calls"] = lane.calls
            expected = max(0, self.chunks - 6) * 72 if self.sparse else 0
            if lane.calls != expected:
                raise RuntimeError(f"Expected {expected} sparse calls, got {lane.calls}")
            return OutputBatch(output=[torch.cat(latents, 2).cpu().contiguous()], fps=24)
        finally:
            torch.npu.synchronize()
            m.reset()
            m.runner = None
            for block in m.vidu_blocks:
                block.self_attention.vidu_runner = None
            lane.state = None


class Engine:
    @torch.inference_mode()
    def __init__(self, args):
        from wvae import LightWan2_2_VAE

        self.args = args
        self.loading = {}
        root = args.weights
        vidu = root / "vidu"
        prompt = args.prompt_file.read_text(encoding="utf-8").strip()
        embedding, mask = read_text(args.prompt_cache, prompt)
        self.tokens = int(mask.bool().sum())
        self.sparse = self.tokens == 117 and not args.dense
        print("ATTENTION", "sparse80" if self.sparse else "dense", self.tokens, flush=True)
        t = now()
        self.dac = DacAudioVAE(str(vidu / "audio_vae"), device="cpu").eval()
        move_dac(self.dac)
        self.speech = Wav2Vec2Encoder(str(root / "wav2vec2"), device=DEVICE).eval()
        finish_stage(self.loading, "audio_models_s", t)
        t = now()
        teacher = root / "Wan2.2_VAE.pth"
        student = vidu / "lightvae/decoder.safetensors"
        encoder = PortraitEncoder(teacher, student, device=DEVICE)
        image = load_image(args.portrait, size=(256, 512)).to(DEVICE)
        cond = encoder.encode(image)
        self.inputs = dict(prompt_name=prompt, embedding=embedding, mask=mask, cond=cond)
        reference = None
        if args.backend == "refiner":
            reference = encoder.encode(load_image(args.portrait, size=(512, 1024)).to(DEVICE))
        del encoder
        gc.collect()
        torch.npu.empty_cache()
        finish_stage(self.loading, "portrait_s", t)
        t = now()
        backbone = vidu / "avatar-mini/backbone"
        self.model = ViduS3DenseBackbone(
            path=backbone / ("bf16" if args.smooth_scales else "quantized"),
            device=DEVICE,
            gemm_backend="bf16" if args.smooth_scales else "int8",
            task="avatar",
        )
        if args.smooth_scales:
            from .smoothquant import convert

            convert(self.model, args.smooth_scales)
        finish_stage(self.loading, "backbone_s", t)
        t = now()
        vae = LightWan2_2_VAE(
            vae_path=str(teacher),
            student_ckpt=str(student),
            pruning_rate=0.75,
            use_ema=True,
            decoder_only=True,
            dtype=torch.bfloat16,
            device=DEVICE,
        )
        finish_stage(self.loading, "decoder_s", t)
        t = now()
        tiny = refiner = None
        if args.backend == "tinysr":
            from tiny_sr4x import TinySR4x

            weights = root / "tiny_sr4x.safetensors"
            self.loading["sr_sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
            tiny = TinySR4x()
            tiny.load_state_dict(load_file(str(weights)), strict=True)
            tiny.eval().requires_grad_(False).to(device=DEVICE, dtype=torch.float16)
        elif args.backend == "refiner":
            from .refiner import ViduS3DenseRefiner

            with ascend_avatar_acceleration():
                refiner = ViduS3DenseRefiner(
                    path=vidu / "refiner/avatar/quantized", task="avatar", gemm_backend="int8", device=DEVICE
                )
        self.media = Media(vae, tiny, refiner, reference, args.seed)
        self.compute = torch.npu.Stream()
        finish_stage(self.loading, "enhancer_s", t)
        torch.npu.empty_cache()

    @torch.inference_mode()
    def generate(self, path, chunks, driver_chunks):
        args = self.args
        frames = 1 + chunks * 12
        stats = dict(
            file=path.name,
            chunks=chunks,
            frames=frames,
            backend=args.backend,
            width=256 * self.media.scale,
            height=512 * self.media.scale,
            seed=args.seed,
            prompt_tokens=self.tokens,
            depth=args.depth,
        )
        worker = StreamingWorker(self.model, self.media, chunks, args.depth, self.sparse)
        sch = LocalScheduler(worker)
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        start = now()
        wave = read_driver(args.audio, driver_chunks)
        features = npu_audio(self.dac, self.speech, wave, stats, chunks=driver_chunks)
        finish_stage(stats, "audio_s", start)
        # Warm-up runs the same audio shapes but may emit just the first eight windows.
        audio = features[:, :64]
        self.media.start(path, start, audio, wave[..., : chunks * 24000])
        try:
            with torch.npu.stream(self.compute):
                sch.submit(args.seed, "0", dict(self.inputs, audio_ref=audio, speech_cond=features[:, 64:]))
                latent = sch.drain()["0"]
            stats.update(self.media.finish())
        except BaseException:
            self.media.video.abort()
            raise
        finally:
            if self.media.refiner is not None:
                self.media.refiner.reset()
            self.media.vae.streaming_decode_finish()
        if latent.shape != (1, 48, 1 + 3 * chunks, 32, 16) or not torch.isfinite(latent).all():
            raise RuntimeError("Wrong latent count or nonfinite latent")
        stats.update(worker.stats)
        stats.update(
            fps=frames / stats["mp4_s"],
            budget_s=frames / 24,
            margin_s=frames / 24 - stats["mp4_s"],
            peak_gib=torch.npu.max_memory_allocated() / 2**30,
            latent_sha256=hashlib.sha256(latent.view(torch.uint8).numpy()).hexdigest(),
        )
        if args.verify:
            stats.update(verify(path, frames, self.media.scale))
        return stats
