"""Optional WebRTC transport. This module is never imported by single-port mode."""

import asyncio
import base64
from fractions import Fraction
from queue import Empty
from time import monotonic

import av
from aiortc import (
    AudioStreamTrack,
    RTCConfiguration,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
    VideoStreamTrack,
)
from aiortc.mediastreams import MediaStreamError

from .media import FPS, RATE, CallError

PACKET = RATE // 50


class Playout:
    def __init__(self, image, notify):
        self.idle = av.VideoFrame.from_image(image).reformat(format="yuv420p")
        self.current = self.idle
        self.notify = notify
        self.turn = None
        self.pending = b""
        self.start = None

    async def negotiate(self, ws, pc, ice):
        await ws.send_json({"type": "ice", "servers": ice})
        offer = await asyncio.wait_for(ws.receive_json(), 30)
        if offer.get("type") != "offer" or not 0 < len(offer.get("sdp", "")) < 65536:
            raise CallError("WebRTC 协商失败。")
        await pc.setRemoteDescription(RTCSessionDescription(sdp=offer["sdp"], type="offer"))
        self.mic = next((r.track for r in pc.getReceivers() if r.track and r.track.kind == "audio"), None)
        if not self.mic:
            raise CallError("未检测到麦克风音轨。")
        pc.addTrack(VoiceTrack(self))
        pc.addTrack(AvatarTrack(self))
        await pc.setLocalDescription(await pc.createAnswer())

    def stop(self):
        if self.turn:
            self.turn.cancel()
        self.turn = None
        self.current = self.idle
        self.pending = b""

    async def wait(self, offset):
        if self.start is None:
            self.start = monotonic()
        await asyncio.sleep(max(0, self.start + offset - monotonic()))

    def read_audio(self):
        size = PACKET * 2
        turn = self.turn
        if not turn or not (turn.rendered or turn.playing or turn.frames.qsize() >= FPS // 2):
            return bytes(size)
        if not turn.playing:
            turn.playing = True
            self.notify("speaking")
        while len(self.pending) < size:
            try:
                self.current, pcm = turn.frames.get_nowait()
            except Empty:
                tail, self.pending = self.pending, b""
                if turn.rendered:
                    self.stop()
                    self.notify("listening")
                return tail.ljust(size, b"\x00")
            self.pending += pcm
        data, self.pending = self.pending[:size], self.pending[size:]
        return data


class VoiceTrack(AudioStreamTrack):
    def __init__(self, out):
        super().__init__()
        self.out, self.count = out, 0

    async def recv(self):
        if self.readyState != "live":
            raise MediaStreamError
        await self.out.wait(self.count / RATE)
        frame = av.AudioFrame(format="s16", layout="mono", samples=PACKET)
        frame.planes[0].update(self.out.read_audio())
        frame.sample_rate = RATE
        frame.pts = self.count
        frame.time_base = Fraction(1, RATE)
        self.count += PACKET
        return frame


class AvatarTrack(VideoStreamTrack):
    def __init__(self, out):
        super().__init__()
        self.out, self.count = out, 0

    async def recv(self):
        if self.readyState != "live":
            raise MediaStreamError
        await self.out.wait(self.count / FPS)
        # Skip expired slots if the encoder is slow, rather than queuing late video.
        self.count = max(self.count, int((monotonic() - self.out.start) * FPS))
        frame = self.out.current
        frame.pts = self.count * (90000 // FPS)
        frame.time_base = Fraction(1, 90000)
        self.count += 1
        return frame


def peer(ice):
    return RTCPeerConnection(RTCConfiguration(iceServers=[RTCIceServer(**entry) for entry in ice]))


async def microphone(playout, send):
    # WebRTC negotiates Opus. Qwen takes mono 16 kHz s16le, 100 ms per message.
    converter = av.AudioResampler(format="s16", layout="mono", rate=16000, frame_size=1600)
    while True:
        incoming = await playout.mic.recv()
        incoming.pts = None
        for frame in converter.resample(incoming):
            pcm = frame.to_ndarray().tobytes()
            await send("input_audio_buffer.append", audio=base64.b64encode(pcm).decode("ascii"))
