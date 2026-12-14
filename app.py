"""Vidu S3 Studio: one ASGI process, one resident GPU worker, one call at a time."""

import argparse
import asyncio
import base64
import hmac
import json
import os
import re
import secrets
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, nullcontext, suppress
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from starlette.middleware.gzip import GZipMiddleware

from studio.conversation import converse
from studio.fragments import MAX_BPS, TARGET_BPS
from studio.media import CallError
from studio.share import sharing

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "studio/web/dist"
VOICES = {"Tina": "甜甜", "Serena": "苏瑶", "Ryan": "甜茶", "Dylan": "晓东"}
DEFAULT_PERSONA = "你是一位自然、亲切的聊天伙伴。用对方的语言简短回答，每次一两句，像面对面聊天。"


def check_weights(root):
    if not root.is_absolute():
        raise ValueError("MODEL_PATH must be an absolute path on the server")
    missing = []

    def require(path):
        if not path.is_file() or not path.stat().st_size:
            missing.append(str(path.relative_to(root)))

    for name in (
        "Wan2.2_VAE.pth",
        "tiny_sr4x.safetensors",
        "wav2vec2/preprocessor_config.json",
        "vidu/lightvae/decoder.safetensors",
        "vidu/audio_vae/config.json",
        "vidu/audio_vae/model.safetensors",
    ):
        require(root / name)
    for component in ("vidu/avatar-mini/backbone/quantized", "wav2vec2", "t5gemma"):
        folder = root / component
        require(folder / "config.json")
        index = folder / "model.safetensors.index.json"
        if index.is_file():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if not shards:
                raise ValueError(f"Empty model index: {index}")
            for shard in shards:
                require(folder / shard)
        elif component == "wav2vec2" and (folder / "pytorch_model.bin").is_file():
            require(folder / "pytorch_model.bin")
        else:
            require(folder / "model.safetensors")
    if not any(
        (root / "t5gemma" / name).is_file() for name in ("tokenizer.json", "tokenizer.model", "spiece.model")
    ):
        missing.append("t5gemma/tokenizer.json or tokenizer.model")
    if missing:
        raise ValueError("Missing model files:\n  " + "\n  ".join(missing))
    config = json.loads((root / "vidu/avatar-mini/backbone/quantized/config.json").read_text())
    if config.get("num_layers") != 24:
        raise ValueError("Expected an Avatar Mini checkpoint with 24 blocks")


def settings(port=None, share=None, share_minutes=None):
    load_dotenv(ROOT / ".env", interpolate=False)
    env = os.environ.get
    if share is None:
        share = env("STUDIO_SHARE", "").strip().lower() in ("1", "true", "yes", "on")
    host = env("HOST", "127.0.0.1")
    transport = env("STUDIO_TRANSPORT", "websocket").strip().lower()
    # Previous installations used auto. Never silently open another media path.
    if transport == "auto":
        transport = "websocket"
    if transport not in ("websocket", "webrtc"):
        raise ValueError("STUDIO_TRANSPORT must be websocket or webrtc")
    cfg = SimpleNamespace(
        share=share,
        share_minutes=share_minutes,
        share_provider=env("STUDIO_SHARE_PROVIDER", "gradio").lower().strip(),
        share_origin="",
        instance_id=secrets.token_hex(16),
        generated_token=False,
        host=host,
        port=port or int(env("PORT", "7860")),
        token=env("STUDIO_TOKEN", ""),
        origin=env("STUDIO_ORIGIN", "").rstrip("/"),
        transport=transport,
        cert=env("TLS_CERTFILE", ""),
        keyfile=env("TLS_KEYFILE", ""),
        image=ROOT / "studio/portrait.png",
        prompt_file=ROOT / "studio/portrait.txt",
        ice=[],
        voice=env("OMNI_VOICE", "Tina"),
        repo=ROOT,
        size=(288, 512),
        steps=3,
        quantization="official",
        drop_layers="",
    )
    if not 0 < cfg.port < 65536 or not (WEB / "index.html").is_file():
        raise ValueError("Check PORT and run bash install.sh to build the frontend")
    if share_minutes is not None and (not share or not 1 <= share_minutes <= 4320):
        raise ValueError("--share-minutes requires --share and a duration of 1 to 4320 minutes")
    if cfg.share:
        if cfg.share_provider not in ("gradio", "cloudflare"):
            raise ValueError("STUDIO_SHARE_PROVIDER must be gradio or cloudflare")
        if cfg.origin or cfg.cert or cfg.keyfile or cfg.host not in ("127.0.0.1", "localhost"):
            raise ValueError(
                "Sharing requires a loopback host and no STUDIO_ORIGIN or TLS files. Use --no-share for a custom origin."
            )
        if transport != "websocket":
            raise ValueError("Sharing requires STUDIO_TRANSPORT=websocket")
        cfg.host = "127.0.0.1"
        if not cfg.token:
            cfg.token = secrets.token_urlsafe(18)
            cfg.generated_token = True
        if len(cfg.token.strip()) < 16:
            raise ValueError("Set STUDIO_TOKEN to at least 16 characters, or omit it for a temporary code")
    if transport == "webrtc":
        try:
            from aiortc import RTCIceServer
        except ImportError as err:
            raise ValueError(
                "WebRTC is optional. Run bash install.sh --webrtc or remove STUDIO_TRANSPORT=webrtc"
            ) from err
        cfg.ice = json.loads(env("ICE_SERVERS", "[]"))
        if not isinstance(cfg.ice, list):
            raise ValueError("ICE_SERVERS must be a JSON array")
        for entry in cfg.ice:
            try:
                RTCIceServer(**entry)
            except TypeError as err:
                raise ValueError("Invalid ICE_SERVERS entry") from err
    public = urlsplit(cfg.origin)
    if cfg.origin and (
        public.scheme != "https"
        or not public.hostname
        or public.path
        or public.query
        or public.fragment
        or public.username is not None
        or public.password is not None
    ):
        raise ValueError("STUDIO_ORIGIN must be the HTTPS origin without a path")
    if (cfg.cert or cfg.keyfile) and (
        not cfg.origin or not all(Path(f).is_file() for f in (cfg.cert, cfg.keyfile))
    ):
        raise ValueError("Set STUDIO_ORIGIN, TLS_CERTFILE and TLS_KEYFILE together for direct HTTPS")
    if host not in ("localhost", "127.0.0.1", "::1") and not cfg.origin:
        raise ValueError("Set STUDIO_ORIGIN to the actual browser HTTPS origin, not the bind address")
    if (cfg.origin or host not in ("localhost", "127.0.0.1", "::1")) and len(cfg.token.strip()) < 16:
        raise ValueError("Set STUDIO_TOKEN (at least 16 characters) to listen outside localhost")
    if env("PIPELINE", "rtx5090").lower() != "rtx5090":
        raise ValueError("Studio requires PIPELINE=rtx5090. Use the separate GB10 launcher for GB10.")
    cfg.api_key = env("DASHSCOPE_API_KEY", "").strip()
    if cfg.token and cfg.token.strip() == cfg.api_key:
        raise ValueError("Use a separate STUDIO_TOKEN, not your DashScope API key")
    if not cfg.api_key or cfg.api_key == "your_key" or not env("MODEL_PATH"):
        raise ValueError("Set MODEL_PATH and DASHSCOPE_API_KEY in .env")
    cfg.weights = Path(env("MODEL_PATH")).expanduser()
    check_weights(cfg.weights)
    cfg.sr_weights = cfg.weights / "tiny_sr4x.safetensors"
    cfg.model = env("OMNI_MODEL", "qwen3.5-omni-flash-realtime")
    cfg.endpoint = env("OMNI_ENDPOINT", "wss://dashscope.aliyuncs.com/api-ws/v1/realtime").rstrip("/")
    url = urlsplit(cfg.endpoint)
    if (
        url.scheme != "wss"
        or not (url.hostname or "").endswith(".aliyuncs.com")
        or url.username
        or url.password
        or url.query
        or url.fragment
        or url.path != "/api-ws/v1/realtime"
        or cfg.voice not in VOICES
        or not re.fullmatch(r"qwen[\w.-]+-realtime[\w.-]*", cfg.model)
    ):
        raise ValueError("Check the DashScope endpoint, model and voice in .env")
    if cfg.model.startswith("qwen3.8-") and not url.hostname.endswith(".maas.aliyuncs.com"):
        raise ValueError("OMNI_MODEL=qwen3.8 requires your workspace-specific OMNI_ENDPOINT")
    device = env("DEVICE", "cuda:0")
    if not re.fullmatch("cuda:[0-9]+", device):
        raise ValueError("DEVICE must be cuda:<index>")
    # The native runtime uses cuda:0. Remap one visible device before importing torch.
    visible = env("CUDA_VISIBLE_DEVICES")
    index = int(device.split(":")[1])
    if visible is not None and index >= len(visible.split(",")):
        raise ValueError("DEVICE is not in CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = visible.split(",")[index] if visible is not None else str(index)
    cfg.build_dir = Path(env("VIDU_BUILD_DIR", ROOT / "bin"))
    cfg.gpu_lock = Path(env("VIDU_GPU_LOCK", ROOT / "runs/gpu.lock"))
    cfg.allocator_headroom_gib = float(env("VIDU_ALLOCATOR_HEADROOM_GIB", "6"))
    cfg.ffmpeg = shutil.which("ffmpeg")
    upstream = Path(env("VIDU_UPSTREAM_DIR", ROOT / "upstream/Vidu-S3"))
    if (
        not cfg.ffmpeg
        or not (upstream / "engine").is_dir()
        or not all((cfg.build_dir / f).is_file() for f in ("gb10_w8a8_ops.so", "libavatar_gpu_compute.so"))
    ):
        raise ValueError("Missing FFmpeg, Vidu engine or native libraries. Run bash install.sh")
    sys.path[:0] = [str(ROOT / "src/runtime"), str(ROOT / "src/interaction"), str(upstream)]
    return cfg


def portrait(data, default):
    try:
        source = BytesIO(base64.b64decode(data, validate=True)) if data else default
        with Image.open(source, formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height > 16_000_000:
                raise ValueError("图片超过 1600 万像素")
            return ImageOps.fit(
                ImageOps.exif_transpose(image).convert("RGB"), (576, 1024), Image.Resampling.LANCZOS
            )
    except (OSError, ValueError, Image.DecompressionBombError) as err:
        raise CallError("请使用有效的 JPG、PNG 或 WebP 人像。") from err


def create_app(cfg):
    @asynccontextmanager
    async def lifespan(app):
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="vidu") as pool:

            async def execute(func, *args):
                return await asyncio.get_running_loop().run_in_executor(pool, func, *args)

            from studio.pipeline import StudioWorker

            app.state.execute = execute
            app.state.busy = False
            app.state.worker = await execute(StudioWorker, cfg)
            try:
                print(
                    "Vidu S3 Studio |",
                    app.state.worker.device,
                    "|",
                    cfg.transport,
                    flush=True,
                )
                if cfg.origin:
                    print(
                        "Studio URL:",
                        cfg.origin,
                        "(TLS)" if cfg.cert else "(reverse proxy required)",
                        flush=True,
                    )
                else:
                    browser_host = "[::1]" if cfg.host == "::1" else "127.0.0.1"
                    print(f"Local URL: http://{browser_host}:{cfg.port}", flush=True)
                    if cfg.share:
                        print(f"Starting temporary HTTPS sharing via {cfg.share_provider}...", flush=True)
                        if cfg.generated_token:
                            print("Temporary access code:", cfg.token, flush=True)
                        else:
                            print("Access code: use the configured STUDIO_TOKEN", flush=True)
                    elif cfg.transport != "webrtc":
                        print(
                            f"Remote client: ssh -N -L 127.0.0.1:{cfg.port}:{browser_host}:{cfg.port} user@host",
                            flush=True,
                        )
                async with (
                    sharing(cfg, getattr(app.state, "on_expire", None)) if cfg.share else nullcontext()
                ):
                    yield
            finally:
                await execute(app.state.worker.close)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    thumbnail = None
    if cfg.share:
        app.add_middleware(GZipMiddleware, minimum_size=1024)
        # Only the browser's idle poster is compressed; model input and live video stay unchanged.
        with BytesIO() as buf:
            portrait(None, cfg.image).save(buf, format="JPEG", quality=90)
            thumbnail = buf.getvalue()

    @app.get("/api/status")
    async def status():
        return {
            "share": cfg.share,
            "transport": cfg.transport,
            "targetBps": TARGET_BPS,
            "maxBps": MAX_BPS,
            "token": bool(cfg.token),
            "voices": VOICES,
            "defaultVoice": cfg.voice,
            "persona": DEFAULT_PERSONA,
            "device": app.state.worker.device,
            "pipeline": "rtx5090",
            "precision": "W8A8 + BF16",
            "steps": cfg.steps,
            "blocks": 24,
            "input": list(cfg.size),
            "output": [side * 4 for side in cfg.size],
            "fps": 24,
        }

    @app.get("/api/portrait")
    async def default_portrait():
        if thumbnail:
            return Response(thumbnail, media_type="image/jpeg")
        return FileResponse(cfg.image)

    @app.websocket("/call")
    async def call(ws: WebSocket):
        origin = ws.headers.get("origin")
        allowed = cfg.origin or f"{'https' if ws.url.scheme == 'wss' else 'http'}://{ws.headers.get('host')}"
        if cfg.share:
            origins = {f"http://127.0.0.1:{cfg.port}", f"http://localhost:{cfg.port}"}
            if cfg.share_origin:
                origins.add(cfg.share_origin)
            if origin not in origins:
                await ws.close(code=1008)
                return
        elif origin != allowed or (
            not cfg.token and urlsplit(allowed).hostname not in ("127.0.0.1", "localhost", "::1")
        ):
            await ws.close(code=1008)
            return
        await ws.accept()
        claimed = False
        try:
            init = await asyncio.wait_for(ws.receive_json(), 15)
            if cfg.share and init.get("type") == "share-probe":
                await ws.send_json({"instance": cfg.instance_id})
                return
            if not hmac.compare_digest(str(init.get("token", "")).encode(), cfg.token.encode()):
                raise CallError("访问口令不正确。")
            if app.state.busy:
                raise CallError("当前有其他通话，请稍后再试。")
            voice = init.get("voice", cfg.voice)
            if init.get("transport", cfg.transport) != cfg.transport:
                raise CallError("媒体传输方式不匹配，请刷新页面。")
            mic_rate = init.get("micRate", 16000)
            if type(mic_rate) is not int or mic_rate not in (
                8000,
                16000,
                22050,
                24000,
                32000,
                44100,
                48000,
                88200,
                96000,
            ):
                raise CallError("不支持当前麦克风采样率。")
            persona = str(init.get("persona", "")).strip() or DEFAULT_PERSONA
            if voice not in VOICES or len(persona) > 500:
                raise CallError("请检查音色和角色设定。")
            claimed = app.state.busy = True
            execute, worker = app.state.execute, app.state.worker
            upload = init.get("portrait")
            image = await execute(portrait, upload, cfg.image)
            await execute(worker.set_portrait, image if upload else None)
            await converse(ws, cfg, image, voice, persona, execute, worker, mic_rate)
        except WebSocketDisconnect:
            return
        except Exception as err:  # noqa: BLE001 - the WebSocket is the outer error boundary
            # Do not forward provider payloads, stack traces, paths or authentication headers.
            print(f"Call ended: {type(err).__name__}", flush=True)
            message = str(err) if isinstance(err, CallError) else "通话连接异常，请检查服务端配置和网络。"
            try:
                await ws.send_json({"type": "error", "message": message})
            except (RuntimeError, WebSocketDisconnect):
                pass
        finally:
            if claimed:
                app.state.busy = False
            if ws.client_state.name == "CONNECTED" and ws.application_state.name == "CONNECTED":
                await ws.close()

    app.mount("/", StaticFiles(directory=WEB, html=True), name="studio")
    return app


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Validate files and configuration, then exit")
    cli.add_argument(
        "--share",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Create a temporary access-code-protected public HTTPS link for this run",
    )
    cli.add_argument(
        "--share-minutes", type=int, help="Stop Studio N minutes after the public URL is verified"
    )
    cli.add_argument("--port", type=int)
    flags = cli.parse_args()
    try:
        config = settings(flags.port, flags.share, flags.share_minutes)
    except (ValueError, OSError, KeyError) as error:
        cli.error(str(error))
    if flags.check:
        print("Studio configuration and files OK (no inference or cloud call)")
    else:
        application = create_app(config)
        server = uvicorn.Server(
            uvicorn.Config(
                application,
                host=config.host,
                port=config.port,
                ws_max_size=5 * 1024**2,
                ws_per_message_deflate=False,
                access_log=False,
                ssl_certfile=config.cert or None,
                ssl_keyfile=config.keyfile or None,
            )
        )
        application.state.on_expire = lambda: setattr(server, "should_exit", True)
        with suppress(KeyboardInterrupt):
            server.run()
