"""Live audio adapter for the repository's resident RTX 5090 pipeline."""

import numpy as np
import torch
from engine.audio_vae import DacAudioVAE
from engine.wav2vec import Wav2Vec2Encoder
from PIL import Image
from run_avatar_gb10 import (
    BODY_AUDIO_TOKENS,
    CHUNK_SAMPLES,
    FPS,
    HEAD_SAMPLES,
    SAMPLE_RATE,
    write_avatar_watermark,
)
from worker import InteractiveWorker

OVERLAP = 5 * 960
FRAME = SAMPLE_RATE // FPS


class StudioWorker(InteractiveWorker):
    """All model operations run on the single GPU executor, never on the ASGI loop."""

    @torch.inference_mode()
    def __init__(self, config):
        super().__init__(config)
        try:
            self.device = torch.cuda.get_device_name()
            self.dac = DacAudioVAE(str(config.weights / "vidu/audio_vae"), device="cuda", dtype="bf16")
            self.speech = Wav2Vec2Encoder(str(config.weights / "wav2vec2"), device="cuda", dtype="bf16")
            if (self.dac.sample_rate, self.dac.downsampling_ratio) != (SAMPLE_RATE, 960):
                raise ValueError("Expected 48 kHz DAC with a 960-sample stride")
            self.default = config.image
            mark = self.output / "studio-watermark.png"
            write_avatar_watermark(mark, config.size[0] * 4)
            with Image.open(mark) as image:
                self.label = np.asarray(image.convert("RGBA"), dtype=np.uint16)
            self.configure()
            torch.cuda.synchronize()
        except BaseException:
            self.close()
            raise

    def configure(self):
        w = self.avatar
        # Same 3-step scheduler and W8A8/BF16 kernels as run_avatar.sh.
        dropped = w.configure_kernel("native", self.kernel, self.drop_layers)
        if (
            dropped
            or len(w.model.vidu_blocks) != 24
            or len(w.model.timesteps) != 4
            or w.fp4 is not None
            or w.sr_scale != 4
        ):
            raise RuntimeError("Expected 24 blocks, three steps, original precision and TinySR4x")

    @torch.inference_mode()
    def set_portrait(self, image):
        w = self.avatar
        path = self.default
        if image is not None:
            path = self.output / "portrait.png"
            image.save(path)
        elif w.args.image == path:
            return
        w.args.image = path
        try:
            w.resize(w.args.size)
            torch.cuda.synchronize()
        finally:
            if image is not None:
                path.unlink(missing_ok=True)

    def condition(self, history, pcm, first):
        # Each 500 ms body takes 25 tokens. Preserve 100 ms of DAC overlap on both sides.
        wave = torch.from_numpy(pcm.astype(np.float32)).div_(32768).view(1, 1, -1).expand(1, 2, -1)
        left = 0 if first else OVERLAP
        prefix = history[..., -left:] if left else history[..., :0]
        dac = self.dac.encode(torch.cat((prefix, wave), -1))
        dac = dac[..., left // 960 : left // 960 + BODY_AUDIO_TOKENS]
        context = torch.cat((history, wave), -1)
        start = round(history.shape[-1] / 960)
        speech = self.speech.encode(context)[:, start : start + BODY_AUDIO_TOKENS].transpose(1, 2)
        if dac.shape[-1] != BODY_AUDIO_TOKENS or speech.shape[-1] != BODY_AUDIO_TOKENS:
            raise RuntimeError("Audio conditioning lost alignment")
        end = history.shape[-1] + CHUNK_SAMPLES
        keep = HEAD_SAMPLES + 3 * CHUNK_SAMPLES
        return dac, speech, context[..., max(0, end - keep) : end].clone()

    def decode(self, latent, pcm, turn):
        w = self.avatar
        with torch.cuda.stream(w.engine.media):
            latent.record_stream(w.engine.media)
            frames = w.vae.streaming_decode_chunk(latent)
            width, height = w.args.size
            frames = frames[:, :, w.top : w.top + height, w.left : w.left + width]
            if len(frames) * FRAME != len(pcm) or not torch.isfinite(frames).all().item():
                raise RuntimeError("Invalid video output")
            rgb = frames.add(1).mul_(127.5).round_().clamp_(0, 255).byte()
            h, b = self.label.shape[:2]
            alpha = self.label[:, :, 3:]
            for i, frame in enumerate(rgb.split(1)):
                if turn.cancelled.is_set():
                    raise InterruptedError
                pixels = w.tiny_sr.upscale(frame)[0]
                area = pixels[-h - 10 : -10, -b - 10 : -10]
                area[:] = (area * (255 - alpha) + self.label[:, :, :3] * alpha + 127) // 255
                turn.emit(pixels, pcm[i * FRAME : (i + 1) * FRAME])

    @torch.inference_mode()
    def stream(self, turn):
        w = self.avatar
        w.model.reset()
        self.configure()
        history = torch.zeros(1, 2, HEAD_SAMPLES)
        first = True
        latents = {}

        def infer(dac, speech, **kw):
            return w.model.infer(
                w.request(audio_ref=dac, speech_cond=speech, resolution=w.resolution, seed=42, **kw)
            ).video_latent[0]

        def calculate(i):
            nonlocal history, first
            if turn.cancelled.is_set():
                raise InterruptedError
            with torch.cuda.stream(w.engine.compute):
                samples = batch[i]
                if first:
                    ahead = torch.from_numpy(samples[:OVERLAP].astype(np.float32)).div_(32768)
                    ctx = torch.cat((history, ahead.view(1, 1, -1).expand(1, 2, -1)), -1)
                    head = infer(
                        self.dac.encode(history),
                        self.speech.encode(ctx)[:, :8].transpose(1, 2),
                        prompt=w.hidden,
                        prompt_mask=w.mask,
                        cond_video_latent=w.portrait,
                        mode="prefill",
                    )
                dac, speech, history = self.condition(history, samples, first)
                latent = infer(dac, speech)
                pcm = samples[:CHUNK_SAMPLES]
                if first:
                    latent = torch.cat((head, latent), dim=1)
                    pcm = np.pad(pcm, (FRAME, 0))
                    first = False
                latents[i] = latent, pcm

        def decode(i):
            self.decode(*latents.pop(i), turn)

        try:
            for batch in turn.batches():
                w.engine.run(len(batch), calculate, decode)
        except InterruptedError:
            if not turn.cancelled.is_set():
                raise
        finally:
            w.model.reset()
            w.vae.streaming_decode_finish()
            w.kv.reset()

    def close(self):
        self.dac = self.speech = None
        super().close()
