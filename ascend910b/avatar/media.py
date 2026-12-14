"""Causal decode on the media stream, with bounded host encoding."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from time import perf_counter as now

import av
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .utils import ViduS3AvatarRefinerRequest, ascend_avatar_acceleration


def event():
    ev = torch.npu.Event(enable_timing=True)
    ev.record()
    return ev


def watermark(width):
    size = max(18, width // 32)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        font = ImageFont.load_default(size=size)
    name = "AI-generated"
    x, y, r, b = font.getbbox(name)
    tile = Image.new("RGBA", (r - x + 4, b - y + 4))
    ImageDraw.Draw(tile).text(
        (2 - x, 2 - y), name, font=font, fill=(255, 255, 255, 128), stroke_width=1, stroke_fill=(0, 0, 0, 92)
    )
    return np.asarray(tile, dtype=np.uint16)


class Video:
    def __init__(self, path, scale, waveform):
        self.path = path
        self.tmp = path.with_suffix(".partial.mp4")
        self.container = av.open(str(self.tmp), "w", options={"movflags": "+faststart"})
        self.v = self.container.add_stream("libx264", rate=24)
        self.v.width, self.v.height = 256 * scale, 512 * scale
        self.v.pix_fmt = "yuv420p"
        self.v.thread_count = 6
        self.v.options = {"preset": "ultrafast", "crf": "17"}
        self.pcm = torch.nn.functional.pad(waveform[0], (2000, 0)).contiguous().numpy()
        self.layout = "mono" if len(self.pcm) == 1 else "stereo"
        self.a = self.container.add_stream("aac", rate=48000)
        self.a.layout = self.layout
        self.a.bit_rate = 128000
        self.logo = watermark(self.v.width)
        self.count = 0
        self.t = 0.0
        self.ready = []
        self.pending = deque()
        self.pool = ThreadPoolExecutor(1)

    def write(self, rgb, start):
        t = now()
        h, w = self.logo.shape[:2]
        alpha = self.logo[:, :, 3:]
        area = rgb[-h - 10 : -10, -w - 10 : -10]
        area[:] = (area * (255 - alpha) + self.logo[:, :, :3] * alpha + 127) // 255
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts = self.count
        for packet in self.v.encode(frame):
            self.container.mux(packet)
            self.ready.append(now() - start)
        i = self.count * 2000
        data = np.ascontiguousarray(self.pcm[:, i : i + 2000])
        assert data.shape[-1] == 2000
        af = av.AudioFrame.from_ndarray(data, format="fltp", layout=self.layout)
        af.pts = i
        af.sample_rate = 48000
        af.time_base = Fraction(1, 48000)
        for packet in self.a.encode(af):
            self.container.mux(packet)
        self.count += 1
        self.t += now() - t

    def feed(self, frame, start):
        if len(self.pending) >= 12:
            self.pending.popleft().result()
        self.pending.append(self.pool.submit(self.write, frame, start))

    def close(self, start):
        self.pool.shutdown()
        for task in self.pending:
            task.result()
        t = now()
        for packet in self.v.encode():
            self.container.mux(packet)
            self.ready.append(now() - start)
        for packet in self.a.encode():
            self.container.mux(packet)
        self.container.close()
        self.t += now() - t
        if len(self.ready) != self.count or self.count * 2000 != self.pcm.shape[1]:
            raise RuntimeError("Encoded packet count or audio duration mismatch")
        self.tmp.replace(self.path)
        return dict(mp4_s=now() - start, encode_busy_s=self.t, packets=self.ready)

    def abort(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.container.close()


def verify(path, frames, scale):
    """Verify the complete export outside of the timed inference region."""
    with av.open(str(path)) as f:
        v, a = f.streams.video[0], f.streams.audio[0]
        if (v.width, v.height, v.average_rate, a.rate) != (256 * scale, 512 * scale, 24, 48000):
            raise ValueError("Unexpected video size, frame rate or sample rate")
        if v.codec_context.name != "h264" or a.codec_context.name != "aac":
            raise ValueError("Expected H.264 and AAC")
        count = samples = 0
        for packet in f.demux(v, a):
            for frame in packet.decode():
                if isinstance(frame, av.VideoFrame):
                    if frame.pts * frame.time_base != Fraction(count, 24):
                        raise ValueError(f"Unexpected video time at frame {count}")
                    count += 1
                else:
                    samples += frame.samples
        if count != frames or abs(samples - frames * 2000) > 1024:
            raise ValueError(f"Decoded {count} frames and {samples} audio samples")
    return dict(decoded_frames=count, decoded_audio_samples=samples)


class Media:
    def __init__(self, vae, tiny, refiner, reference, seed):
        self.vae = vae
        self.tiny = tiny
        self.refiner = refiner
        self.reference = reference
        self.seed = seed
        self.scale = 4 if tiny is not None else 2 if refiner is not None else 1

    def start(self, path, start, audio, wave):
        self.start_time = start
        if self.refiner is not None:
            self.refiner.reset()
        self.audio = audio
        self.vae.streaming_decode_finish()
        self.times = []
        self.events = []
        self.video = Video(path, self.scale, wave)

    @torch.inference_mode()
    def consume(self, i, latent):
        t0 = event()
        if self.refiner is not None:
            # The head is conditioning only. Align 25 audio tokens to each 12-frame body.
            offset = 8 + 25 * (i - 1)
            req = ViduS3AvatarRefinerRequest(
                video_latent=latent.unsqueeze(0),
                audio_ref=self.audio[..., offset : offset + 25],
                reference_latent=self.reference,
                latent_start=0 if i == 1 else 1 + (i - 1) * 3,
                seed=self.seed,
            )
            with ascend_avatar_acceleration():
                latent = self.refiner.infer(req)[0]
        t1 = event()
        frames = self.vae.streaming_decode_chunk(latent)
        t2 = event()
        factor = 2 if self.refiner is not None else 1
        if frames.shape != (13 if i == 1 else 12, 3, 512 * factor, 256 * factor):
            raise ValueError(f"Unexpected decoder output: {frames.shape}")
        if not torch.isfinite(frames).all().item():
            raise ValueError("Nonfinite LightVAE output")
        rgb = frames.add(1).mul_(127.5).round_().clamp_(0, 255).byte()
        t3 = event()
        for frame in rgb.split(1):
            if self.tiny is not None:
                out = self.tiny(frame.half().div_(255))
                if not self.times and not torch.isfinite(out).all().item():
                    raise ValueError("Nonfinite TinySR output")
                frame = out.clamp_(0, 1).mul_(255).round_().byte()
            pixels = frame[0].permute(1, 2, 0).contiguous().cpu().numpy()
            self.times.append(now() - self.start_time)
            self.video.feed(pixels, self.start_time)
        self.events.append((t0, t1, t2, t3, event()))

    def finish(self):
        self.vae.streaming_decode_finish()
        result = self.video.close(self.start_time)
        torch.npu.synchronize()
        rows = [
            dict(
                refiner_ms=a.elapsed_time(b) if self.refiner is not None else 0.0,
                vae_ms=b.elapsed_time(c),
                rgb_ms=c.elapsed_time(d),
                sr_readback_ms=d.elapsed_time(e),
            )
            for a, b, c, d, e in self.events
        ]
        packets = result["packets"]
        result.update(
            first_rgb_s=self.times[0],
            last_rgb_s=self.times[-1],
            first_packet_s=packets[0],
            last_packet_s=packets[-1],
            packet_min_start_s=max(t - i / 24 for i, t in enumerate(packets)),
            rgb_ready=self.times,
            media_chunks=rows,
        )
        for name in ("refiner", "vae", "rgb", "sr_readback"):
            result[name + "_s"] = sum(row[name + "_ms"] for row in rows) / 1000
        return result
