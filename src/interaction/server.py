#!/usr/bin/env python3
"""Serve the push-to-talk Vidu S3 and TinySR4x browser demo on localhost."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from threading import Lock
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4
import wave


REPO = Path(__file__).resolve().parents[2]
TURN_ID = r"[a-f0-9-]{8,40}"
MAX_RECORDING = 12 * 1024**2
MAX_PROVIDER_RESPONSE = 32 * 1024**2
SYSTEM_PROMPT = "你正在进行实时语音对话。用用户的语言自然地回答一两句，只输出要说的话。"


class ProviderError(RuntimeError):
    pass


def request_provider(stage, url, data, content_type, api_key):
    headers = {"Content-Type": content_type}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        with urlopen(Request(url, data=data, headers=headers), timeout=60) as reply:
            body = reply.read(MAX_PROVIDER_RESPONSE + 1)
    except HTTPError as error:
        raise ProviderError(f"{stage} 接口返回 HTTP {error.code}") from error
    except (TimeoutError, URLError) as error:
        raise ProviderError(f"{stage} 接口连接失败或超时") from error
    if len(body) > MAX_PROVIDER_RESPONSE:
        raise ProviderError(f"{stage} 响应超过大小限制")
    return body


def transcribe(config, wav):
    boundary = uuid4().hex
    data = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{config.asr_model}\r\n"
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"input.wav\"\r\n"
        "Content-Type: audio/wav\r\n\r\n"
    ).encode() + wav.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    reply = request_provider("ASR", config.asr_url, data, f"multipart/form-data; boundary={boundary}", config.api_key)
    transcript = json.loads(reply)["text"].strip()
    if not transcript:
        raise ProviderError("ASR 没有识别到语音")
    return transcript


def generate_reply(config, transcript):
    data = {"model": config.chat_model, "messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": transcript},
    ]}
    reply = request_provider(
        "对话", config.chat_url, json.dumps(data).encode(), "application/json", config.api_key,
    )
    spoken = json.loads(reply)["choices"][0]["message"]["content"].strip()
    if not spoken:
        raise ProviderError("对话接口返回了空回复")
    return spoken


def synthesize(config, spoken, output):
    data = {"model": config.tts_model, "voice": config.voice, "input": spoken, "response_format": "wav"}
    output.write_bytes(request_provider(
        "TTS", config.tts_url, json.dumps(data).encode(), "application/json", config.api_key,
    ))


def normalize_audio(binary, source, output, limit):
    task = subprocess.run(
        [binary, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
         "-protocol_whitelist", "file,pipe", "-i", str(source), "-t", str(limit + 1),
         "-vn", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(output)],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=30,
    )
    if task.returncode:
        raise ValueError("录音或回复音频无法解码")
    with wave.open(str(output), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    if not 0.1 <= duration <= limit:
        raise ValueError(f"音频长度 {duration:.2f} 秒，允许范围为 0.1–{limit:g} 秒")
    return duration


def measure(stages, name, operation, *args):
    started = time.perf_counter()
    try:
        return operation(*args)
    finally:
        stages[name] = (time.perf_counter() - started) * 1000


class BenchServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, config, html, executor, worker):
        super().__init__(("127.0.0.1", config.port), Handler)
        self.config, self.html = config, html
        self.executor, self.worker = executor, worker
        self.busy = Lock()
        self.log_lock = Lock()

    def metrics(self, turn_id, updates=None):
        path = self.config.logs / f"{turn_id}.json"
        with self.log_lock:
            record = json.loads(path.read_text()) if path.exists() else {}
            if updates is not None:
                record.update(updates)
                pending = path.with_suffix(".tmp")
                pending.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
                pending.replace(path)
            return record

    def render_turn(self, turn_id, temporary, received):
        cfg = self.config
        stages = {}
        try:
            reply = temporary / "reply.source"
            if cfg.fixture_reply is not None:
                reply = cfg.fixture_reply
            else:
                audio = temporary / "user.wav"
                measure(stages, "recording_decode_ms", normalize_audio, cfg.ffmpeg, temporary / "recording", audio, 30)
                transcript = measure(stages, "asr_ms", transcribe, cfg, audio)
                spoken = measure(stages, "chat_ms", generate_reply, cfg, transcript)
                measure(stages, "tts_ms", synthesize, cfg, spoken, reply)
            driver = temporary / "driver.wav"
            duration = measure(stages, "reply_audio_prepare_ms", normalize_audio, cfg.ffmpeg, reply, driver, 12)
            self.metrics(turn_id, {"phase": "rendering", "stages": stages, "reply_audio_seconds": duration})
            result = measure(stages, "avatar_render_wall_ms", self.worker.render, driver, temporary / "video.mp4")
            self.metrics(turn_id, {
                "phase": "done", "stages": stages, "server_total_ms": (time.perf_counter() - received) * 1000,
                "render": result,
            })
        except (ProviderError, ValueError, subprocess.TimeoutExpired) as error:
            self.metrics(turn_id, {"phase": "error", "error": str(error), "stages": stages})
        except Exception as error:
            self.metrics(turn_id, {"phase": "error", "error": f"交互处理失败（{type(error).__name__}）", "stages": stages})


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def json_reply(self, status, value):
        self.reply(status, json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def is_local(self):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or origin in {f"http://{host}" for host in hosts})

    def do_GET(self):
        if not self.is_local():
            self.json_reply(403, {"error": "The voice demo is served on localhost"})
            return
        if self.path == "/":
            self.reply(200, self.server.html, "text/html; charset=utf-8")
            return
        matched = re.fullmatch(rf"/turn/({TURN_ID})/metrics", self.path)
        record = self.server.metrics(matched[1]) if matched else {}
        self.json_reply(200 if record else 404, record or {"error": "找不到该轮测试"})

    def read_body(self, limit):
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= limit:
            raise ValueError("请求为空或超过大小限制")
        payload = self.rfile.read(size)
        if len(payload) != size:
            raise ValueError("上传提前中断")
        return payload

    def do_POST(self):
        if not self.is_local():
            self.json_reply(403, {"error": "The voice demo is served on localhost"})
            return
        if self.path == "/turn":
            self.handle_turn()
            return
        matched = re.fullmatch(rf"/turn/({TURN_ID})/client-metrics", self.path)
        if not matched or not self.server.metrics(matched[1]):
            self.json_reply(404, {"error": "找不到该轮测试"})
            return
        try:
            raw = json.loads(self.read_body(8192))
            if not isinstance(raw, dict):
                raise ValueError("无效的浏览器计时")
        except (ValueError, TimeoutError):
            self.json_reply(400, {"error": "无效的浏览器计时"})
            return
        self.server.metrics(matched[1], {"client": raw})
        self.json_reply(200, {"ok": True})

    def handle_turn(self):
        turn_id = self.headers.get("X-Bench-Turn-ID") or uuid4().hex
        if not re.fullmatch(TURN_ID, turn_id):
            self.json_reply(400, {"error": "无效的测试编号"})
            return
        if not self.server.busy.acquire(blocking=False):
            self.json_reply(409, {"error": "上一轮仍在生成，请等它结束"})
            return
        received = time.perf_counter()
        try:
            if self.server.metrics(turn_id):
                self.json_reply(409, {"error": "测试编号已存在"})
                return
            self.connection.settimeout(30)
            try:
                recording = self.read_body(MAX_RECORDING)
            except (ValueError, TimeoutError) as error:
                self.json_reply(400, {"error": str(error)})
                return
            mode = "fixture" if self.server.config.fixture_reply is not None else "voice"
            self.server.metrics(turn_id, {"turn_id": turn_id, "phase": "accepted", "mode": mode,
                                          "upload_received_ms": (time.perf_counter() - received) * 1000})
            with tempfile.TemporaryDirectory(prefix="vidu-interaction-") as directory:
                temporary = Path(directory)
                (temporary / "recording").write_bytes(recording)
                future = self.server.executor.submit(self.server.render_turn, turn_id, temporary, received)
                try:
                    self.stream_video(turn_id, temporary / "video.mp4", future, received)
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass
                finally:
                    future.result()
        finally:
            self.server.busy.release()

    def stream_video(self, turn_id, path, future, received):
        while not (path.exists() and path.stat().st_size):
            if future.done():
                if not (path.exists() and path.stat().st_size):
                    record = self.server.metrics(turn_id)
                    self.json_reply(502, {"error": record.get("error", "没有收到视频输出")})
                    return
                break
            time.sleep(0.01)
        self.server.metrics(turn_id, {"first_video_bytes_ms": (time.perf_counter() - received) * 1000})
        self.send_response(200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("X-Turn-ID", turn_id)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        with path.open("rb") as stream:
            while True:
                data = stream.read(64 * 1024)
                if data:
                    self.wfile.write(data)
                elif future.done():
                    if stream.tell() >= os.fstat(stream.fileno()).st_size:
                        break
                else:
                    time.sleep(0.01)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Vidu weights directory")
    parser.add_argument("--image", type=Path, required=True, help="Starting portrait image")
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--sr-weights", type=Path, required=True, help="TinySR4x checkpoint")
    parser.add_argument("--size", default="288x512", help="Backbone width × height")
    parser.add_argument("--steps", type=int, choices=(2, 3), default=3, help="Denoising steps (default 3)")
    parser.add_argument("--quantization", choices=("official", "nvfp4"), default="official",
                        help="Backbone precision (default official W8A8 + BF16)")
    parser.add_argument("--drop-layers", default="", metavar="17,18,19",
                        help="One-based backbone layers to skip (default all 24 run)")
    parser.add_argument("--allocator-headroom-gib", type=float, default=6)
    parser.add_argument("--build-dir", type=Path,
                        default=Path(os.environ.get("VIDU_BUILD_DIR", REPO / "bin")))
    parser.add_argument("--gpu-lock", type=Path,
                        default=Path(os.environ.get("VIDU_GPU_LOCK", REPO / "runs" / "gpu.lock")))
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--logs", type=Path, default=Path("runs/interaction_metrics"))
    parser.add_argument("--fixture-reply", type=Path, help="Use a prepared reply WAV to time the avatar path")
    parser.add_argument("--ffmpeg", help="FFmpeg executable")
    parser.add_argument("--base-url", default=os.environ.get("VIDU_BENCH_BASE_URL"))
    for stage in ("asr", "chat", "tts"):
        parser.add_argument(f"--{stage}-url")
        parser.add_argument(f"--{stage}-model", default=os.environ.get(f"VIDU_BENCH_{stage.upper()}_MODEL"))
    parser.add_argument("--voice", default=os.environ.get("VIDU_BENCH_VOICE"))
    cfg = parser.parse_args()
    cfg.repo = REPO
    cfg.api_key = os.environ.get("VIDU_BENCH_API_KEY")
    try:
        cfg.size = tuple(map(int, cfg.size.lower().split("x")))
        if len(cfg.size) != 2 or any(axis < 16 or axis % 2 for axis in cfg.size):
            raise ValueError
    except ValueError:
        parser.error("--size must be an even width and height, such as 288x512")
    if cfg.drop_layers:
        layers = cfg.drop_layers.split(",")
        if len(set(layers)) != len(layers) or not all(re.fullmatch(r"[1-9]|1[0-9]|2[0-3]", layer) for layer in layers):
            parser.error("--drop-layers must list distinct backbone layers from 1 to 23, separated by commas")
    if not math.isfinite(cfg.allocator_headroom_gib) or cfg.allocator_headroom_gib < 0:
        parser.error("--allocator-headroom-gib must be finite and nonnegative")
    if not cfg.weights.is_dir():
        parser.error("--weights must point to the Vidu weights directory")
    for flag, path in (("--image", cfg.image), ("--prompt-file", cfg.prompt_file), ("--sr-weights", cfg.sr_weights)):
        if not path.is_file():
            parser.error(f"{flag} must point to a file")
    for name in ("libavatar_gpu_compute.so", "gb10_w8a8_ops.so"):
        if not (cfg.build_dir / name).is_file():
            parser.error(f"Missing {name}. Run scripts/build.sh first.")
    if cfg.fixture_reply is not None:
        if not cfg.fixture_reply.is_file():
            parser.error("--fixture-reply must be an audio file")
    else:
        for stage, endpoint in {"asr": "audio/transcriptions", "chat": "chat/completions", "tts": "audio/speech"}.items():
            key = f"{stage}_url"
            if not getattr(cfg, key) and cfg.base_url:
                setattr(cfg, key, f"{cfg.base_url.rstrip('/')}/{endpoint}")
            if not getattr(cfg, key) or not getattr(cfg, f"{stage}_model"):
                parser.error(f"Configure --{stage}-model with --base-url or --{stage}-url")
        if not cfg.voice:
            parser.error("Configure --voice for the TTS backend")
    cfg.ffmpeg = cfg.ffmpeg or shutil.which("ffmpeg")
    if not cfg.ffmpeg:
        parser.error("Install FFmpeg or provide --ffmpeg")
    cfg.logs.mkdir(mode=0o700, parents=True, exist_ok=True)
    html = Path(__file__).with_name("index.html").read_bytes()
    from worker import InteractiveWorker

    with ThreadPoolExecutor(max_workers=1) as executor:
        worker = executor.submit(InteractiveWorker, cfg).result()
        try:
            with BenchServer(cfg, html, executor, worker) as server:
                print(f"READY http://127.0.0.1:{cfg.port}  metrics={cfg.logs.resolve()}", flush=True)
                server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            executor.submit(worker.close).result()


if __name__ == "__main__":
    main()
