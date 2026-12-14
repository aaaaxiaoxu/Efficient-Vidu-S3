"""One native-resolution H.264/AAC timeline per answer, on the existing WebSocket."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from queue import Empty

import av
import numpy as np

from .media import FPS, RATE

TARGET_BPS = 8_000_000
MAX_BPS = 15_000_000
VIDEO_SIZE = (1152, 2048)


class Fragments:
    def __init__(self):
        self.data = bytearray()
        self.count = 0
        self.output = av.open(
            self,
            "w",
            format="mp4",
            options={
                "movflags": "empty_moov+default_base_moof+frag_keyframe+skip_trailer",
                "frag_duration": "125000",
                "max_interleave_delta": "40000",
                "flush_packets": "1",
            },
        )
        self.video = self.output.add_stream("libx264", rate=FPS)
        self.video.width, self.video.height = VIDEO_SIZE
        self.video.pix_fmt = "yuv420p"
        self.video.bit_rate = TARGET_BPS
        self.video.thread_count = 12
        self.video.codec_context.gop_size = FPS
        self.video.codec_context.max_b_frames = 0
        self.video.options = {
            "preset": "ultrafast",
            "tune": "zerolatency",
            "profile": "baseline",
            "level": "5.0",
            "maxrate": str(MAX_BPS),
            "bufsize": str(TARGET_BPS),
            "x264-params": "scenecut=0",
        }
        self.audio = self.output.add_stream("aac", rate=RATE)
        self.audio.layout = "mono"
        self.audio.bit_rate = 128000

    def write(self, data):
        self.data.extend(data)
        return len(data)

    def take(self):
        packet = bytes(self.data)
        self.data.clear()
        return packet

    def encode(self, picture, samples):
        if (picture.width, picture.height) != (self.video.width, self.video.height):
            raise ValueError("Unexpected TinySR4x frame geometry")
        if len(samples) != 2 * RATE // FPS:
            raise ValueError("Expected exactly one video frame of mono PCM")
        picture.pts, picture.time_base = self.count, Fraction(1, FPS)
        pcm = av.AudioFrame.from_ndarray(np.frombuffer(samples, "<i2")[None], format="s16", layout="mono")
        pcm.sample_rate, pcm.time_base = RATE, Fraction(1, RATE)
        pcm.pts = self.count * (RATE // FPS)
        for packet in self.video.encode(picture):
            self.output.mux(packet)
        for packet in self.audio.encode(pcm):
            self.output.mux(packet)
        self.count += 1
        return self.take()

    def close(self):
        try:
            if self.count:
                for stream in (self.video, self.audio):
                    for packet in stream.encode(None):
                        self.output.mux(packet)
        finally:
            self.output.close()
        return self.take()


async def stream_fragments(turn, send):
    # Preserve every generated frame. A slow connection backpressures the bounded
    # media queue, never the WebSocket receiver or the microphone.
    loop = asyncio.get_running_loop()
    # Keep mux.close behind any in-flight codec call, including on interruption.
    encoder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h264")
    mux = Fragments()
    try:
        while not turn.cancelled.is_set():
            try:
                picture, pcm = turn.frames.get_nowait()
            except Empty:
                if turn.rendered:
                    break
                await asyncio.sleep(0.005)
                continue
            fragment = await loop.run_in_executor(encoder, mux.encode, picture, pcm)
            if fragment:
                await send(turn, fragment)
    finally:
        close = loop.run_in_executor(encoder, mux.close)
        encoder.shutdown(wait=False)
        tail = await close
    if not turn.cancelled.is_set():
        if tail:
            await send(turn, tail)
        await send(turn, None)
