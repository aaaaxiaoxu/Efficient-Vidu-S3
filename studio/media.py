"""Audio conditioning and bounded output shared by both transports."""

from queue import Empty, Full, Queue
from threading import Event

import av
import numpy as np


class CallError(Exception):
    """A message that can safely be shown to the caller."""


RATE = 48000
PCM_CHUNK = RATE // 2
LOOK = RATE // 10
FPS = 24


def microphone_pcm(rate):
    """Convert 100 ms mono packets to the provider's 16 kHz PCM16 format."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000, frame_size=1600)

    def convert(pcm):
        if len(pcm) != rate // 10 * 2:
            raise CallError("麦克风音频格式错误。")
        if rate == 16000:
            return [pcm]
        frame = av.AudioFrame.from_ndarray(np.frombuffer(pcm, "<i2")[None], format="s16", layout="mono")
        frame.sample_rate = rate
        return [chunk.to_ndarray().tobytes() for chunk in resampler.resample(frame)]

    return convert


class Turn:
    """Bridge async Omni PCM input to one synchronous Rust/CUDA inference turn."""

    def __init__(self):
        self.cancelled = Event()
        self.audio = Queue()
        # Size in frames, not whole responses. Backpressure stops at the media worker.
        self.frames = Queue(maxsize=FPS)
        self.samples = bytearray()
        self.resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        self.received = 0
        self.finished = False
        self.rendered = False
        self.playing = False

    def push(self, data):
        if self.finished or self.cancelled.is_set():
            return
        frame = None
        if data:
            self.received += len(data)
            if self.received > 60 * 24000 * 2:
                raise ValueError("单次回复超过 60 秒")
            frame = av.AudioFrame.from_ndarray(np.frombuffer(data, "<i2")[None], format="s16", layout="mono")
            frame.sample_rate = 24000
        for chunk in self.resampler.resample(frame):
            self.samples.extend(chunk.to_ndarray().tobytes())
        size = (PCM_CHUNK + LOOK) * 2
        while len(self.samples) >= size or (frame is None and self.samples):
            part = bytes(self.samples[:size]).ljust(size, b"\x00")
            self.audio.put(np.frombuffer(part, "<i2"))
            del self.samples[: PCM_CHUNK * 2]
        if frame is None:
            self.finished = True
            self.audio.put(None)

    def batches(self):
        # Wait for the first piece, then overlap the remaining ready pieces in Rust.
        while not self.cancelled.is_set():
            item = self.audio.get(timeout=30)
            if item is None:
                break
            batch = [item]
            while len(batch) < 4:
                try:
                    item = self.audio.get_nowait()
                except Empty:
                    break
                if item is None:
                    yield batch
                    return
                batch.append(item)
            yield batch

    def emit(self, rgb, pcm):
        video = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv420p")
        while not self.cancelled.is_set():
            try:
                self.frames.put((video, pcm.tobytes()), timeout=0.1)
                return
            except Full:
                pass
        raise InterruptedError

    def cancel(self):
        self.cancelled.set()
        self.audio.put(None)
