"""Batch-one Avatar Mini generation on the GB10 compute, decode and restore streams."""

from collections import Counter, deque
import hashlib
from time import perf_counter

import numpy as np
import torch

from run_avatar_gb10 import BODY_AUDIO_TOKENS, CHUNK_SAMPLES, FPS, HEAD_AUDIO_TOKENS, HEAD_SAMPLES


def prepare_audio(weights, driver):
    """Precompute the same rolling DAC/Wav2Vec2 conditions used by the streaming worker."""
    from engine.audio_vae import DacAudioVAE
    from engine.wav2vec import Wav2Vec2Encoder

    dac = DacAudioVAE(str(weights / "vidu/audio_vae"), device="cuda", dtype="bf16")
    wav = Wav2Vec2Encoder(str(weights / "wav2vec2"), device="cuda", dtype="bf16")
    stride = dac.downsampling_ratio
    if dac.sample_rate != 48000 or stride != 960:
        raise ValueError("Expected a 48 kHz DAC with 960-sample stride")
    lookahead = 5 * stride
    history_size = 3 * CHUNK_SAMPLES + HEAD_SAMPLES
    history = torch.zeros(1, 2, HEAD_SAMPLES)
    audio = torch.from_numpy(driver).view(1, 1, -1).expand(1, 2, -1)
    head = torch.cat((history, audio[..., :lookahead]), dim=-1)
    prefill = dac.encode(history), wav.encode(head)[:, :HEAD_AUDIO_TOKENS].transpose(1, 2)
    blocks = []
    for offset in range(0, len(driver), CHUNK_SAMPLES):
        x = audio[..., offset:offset + CHUNK_SAMPLES + lookahead]
        overlap = lookahead if offset else 0
        start = overlap // stride
        left = history[..., history.shape[-1] - overlap:]
        tokens = dac.encode(torch.cat((left, x), -1))[..., start:start + BODY_AUDIO_TOKENS]
        context = torch.cat((history, x), -1)
        start = round(history.shape[-1] / stride)
        speech = wav.encode(context)[:, start:start + BODY_AUDIO_TOKENS].transpose(1, 2)
        if tokens.shape[-1] != BODY_AUDIO_TOKENS or speech.shape[-1] != BODY_AUDIO_TOKENS:
            raise RuntimeError("Audio features did not cover a full chunk")
        blocks.append((tokens.contiguous().clone(), speech.contiguous().clone()))
        end = history.shape[-1] + CHUNK_SAMPLES
        history = context[..., max(0, end - history_size):end].clone()
    return prefill, blocks


class FrameQueue:
    """Bound in-flight frames. Only retain all host outputs for a requested MP4."""

    def __init__(self, worker, variant, sr, n, export=False):
        self.worker = worker
        self.variant = variant
        self.sr = sr
        self.pending = deque()
        self.credits = Counter()
        self.inputs = []
        self.invalid = []
        self.samples = {}
        self.checkpoints = {0: 6, n // 2: 7, n - 1: 8}
        width, height = worker.args.size
        scale = 1 if variant == "lr" else 4
        self.export = export
        if variant != "eager":
            self.pixels = torch.empty((n if export else 9, height * scale, width * scale, 3),
                                      dtype=torch.uint8, pin_memory=True)
        self.ready = [torch.cuda.Event(enable_timing=True) for _ in range(n)]

    def decode(self, latent):
        w = self.worker
        x = w.vae.streaming_decode_chunk(latent)
        width, height = w.args.size
        x = x[:, :, w.top:w.top + height, w.left:w.left + width]
        return x.add(1).mul_(127.5).round_().clamp_(0, 255).byte()

    def submit(self, frame, credits):
        while len(self.pending) >= credits:
            self.pending.popleft().synchronize()
        self.credits[credits] += 1
        i = len(self.inputs)
        self.inputs.append(frame)  # Hash after timing; also used by the isolated SR benchmark.
        slot = i if self.export else self.checkpoints.get(i, i % 6)
        if self.variant == "eager":
            result = self.sr.upscale(frame)[0]
            if i in self.checkpoints:
                self.samples[i] = result
        elif self.variant == "fused":
            result, bad = self.sr.upscale(frame)
            self.invalid.append(bad)
            self.pixels[slot].copy_(result[0], non_blocking=True)
        else:
            self.pixels[slot].copy_(frame[0].permute(1, 2, 0), non_blocking=True)
        self.ready[i].record()
        self.pending.append(self.ready[i])

    def validate(self):
        if len(self.inputs) != len(self.ready):
            raise RuntimeError(f"Received {len(self.inputs)} of {len(self.ready)} frames")
        if self.invalid and torch.stack(self.invalid).any().item():
            raise RuntimeError("Non-finite TinySR output")
        if self.variant != "eager":
            self.samples = {i: self.pixels[i if self.export else j].numpy().copy()
                            for i, j in self.checkpoints.items()}
        digest = hashlib.sha256()
        for i in range(0, len(self.inputs), 32):
            rgb = torch.cat(self.inputs[i:i + 32]).permute(0, 2, 3, 1).contiguous()
            digest.update(memoryview(rgb.cpu().numpy()))
        return digest.hexdigest()


def generate(w, features, ops, variant, sr, *, export=False):
    """Time prefill through final host RGB8, excluding audio preparation and encoding."""
    prefill, blocks = features
    chunks = len(blocks)
    count = 1 + 12 * chunks
    w.configure_request(variant, "native", "cpp_nvfp4_keepbf16", chunks)
    w.model.reset()
    w.vae.streaming_decode_finish()
    queue = FrameQueue(w, variant, sr, count, export)
    engine = w.engine
    latents, groups = {}, {}

    def infer(condition, **kw):
        dac, speech = condition
        return w.model.infer(w.request(audio_ref=dac, speech_cond=speech, seed=42,
                                       resolution=w.resolution, **kw)).video_latent[0]

    def calculate(seq):
        with torch.cuda.stream(engine.compute):
            latents[seq] = infer(blocks[seq])

    def decode_group(group):
        seq, part = divmod(group, 3)
        z = latents[seq]
        with torch.cuda.stream(engine.media):
            if part == 0:
                z.record_stream(engine.media)
            rgb = queue.decode(z[:, part:part + 1])
            if len(rgb) != 4:
                raise RuntimeError("Expected four frames per body latent")
            groups[group] = rgb
        if part == 2:
            del latents[seq]

    def submit_frame(index, credits):
        group, part = divmod(index - 1, 4)
        rgb = groups[group]
        with torch.cuda.stream(engine.restore):
            if part == 0:
                rgb.record_stream(engine.restore)
            queue.submit(rgb[part:part + 1], credits)
        if part == 3:
            del groups[group]

    start = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    ops.calls.clear()
    w.kv.norm_scale = ops.norm_scale
    w.fp4.gate_pack = ops.gate_pack
    try:
        t0 = perf_counter()
        with torch.cuda.stream(engine.compute):
            start.record()
            head = infer(prefill, prompt=w.hidden, prompt_mask=w.mask,
                         cond_video_latent=w.portrait, mode="prefill")
        with torch.cuda.stream(engine.media):
            engine.media.wait_stream(engine.compute)
            head.record_stream(engine.media)
            rgb = queue.decode(head)
            if len(rgb) != 1:
                raise RuntimeError("Expected one portrait head frame")
        with torch.cuda.stream(engine.restore):
            engine.restore.wait_stream(engine.media)
            rgb.record_stream(engine.restore)
            queue.submit(rgb, 2)
        # Lead only sets queue credits; there is no playout delay or rate limiter.
        engine.run(chunks, calculate, decode_group, submit=submit_frame,
                   lead_s=t0 + 1.0 - perf_counter())
        torch.cuda.synchronize()
        elapsed = perf_counter() - t0
    finally:
        w.kv.norm_scale = w.fp4.gate_pack = None
        w.model.reset()
        w.vae.streaming_decode_finish()

    digest = queue.validate()
    ready = np.array([start.elapsed_time(e) for e in queue.ready]) / 1000
    result = dict(frames=count, seconds=elapsed, fps=count / elapsed, lr_sha256=digest,
                  first_rgb_s=float(ready[0]), ready_s=ready.tolist(), credits=dict(queue.credits),
                  min_preroll_s=float(max(ready - np.arange(count) / FPS)),
                  nvfp4=w.fp4.report(), fusions=dict(ops.calls))
    return result, queue


def isolated_sr(w, inputs, variant, sr):
    queue = FrameQueue(w, variant, sr, len(inputs))
    torch.cuda.synchronize()
    with torch.cuda.stream(w.engine.restore):
        start = perf_counter()
        for frame in inputs:
            queue.submit(frame, 2)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
    return dict(frames=len(inputs), seconds=elapsed, fps=len(inputs) / elapsed,
                lr_sha256=queue.validate())
