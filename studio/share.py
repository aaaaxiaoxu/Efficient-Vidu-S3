"""Opt-in, process-scoped public HTTPS sharing of this Studio instance only."""

import asyncio
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import tarfile
import tempfile
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timedelta
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

# https://github.com/cloudflare/cloudflared/releases/tag/2026.12.0
VERSION = "2026.12.0"
DIGESTS = {
    "cloudflared-linux-amd64": "55a73f40dfac9bee4a3bde83d8e8ff9364ba35816c4921adca949dc4fb9ba3ef",
    "cloudflared-linux-arm64": "113022beb797eb4bb1fa4a32f451aac7ea013dbfad1a55ee22b59c424bf2d373",
    "cloudflared-darwin-amd64.tgz": "09d1bf18ac1659e14d008e4111be2e312b0227173ace39f96219c8e1fa3bf5a7",
    "cloudflared-darwin-arm64.tgz": "898c3fbb9660b56c1badc03e9cb978e9c503c206dc9ce611126da681de726d60",
}
QUICK_URL = re.compile(r"https://[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.trycloudflare\.com(?=\s|$|\|)")
# Pinned against gradio-app/gradio's tunneling.py (frpc-gradio-0.3).
GRADIO_DIGESTS = {
    "frpc_linux_amd64": "c791d1f047b41ff5885772fc4bf20b797c6059bbd82abb9e31de15e55d6a57c4",
    "frpc_linux_arm64": "823ced25104de6dc3c9f4798dbb43f20e681207279e6ab89c40e2176ccbf70cd",
    "frpc_darwin_amd64": "930f8face3365810ce16689da81b7d1941fda4466225a7bbcbced9a2916a6e15",
    "frpc_darwin_arm64": "dfac50c690aca459ed5158fad8bfbe99f9282baf4166cf7c410a6673fbc1f327",
}
GRADIO_URL = re.compile(r"https://[a-z0-9-]+\.(?:gradio\.live|gradio-live\.com)(?=\s|$|/)")


def _verified(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == digest


def download(cache, name, url, digest):
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = cache / name
    if not _verified(path, digest):
        print(f"Preparing {name} for sharing...", flush=True)
        with tempfile.TemporaryDirectory(dir=cache) as staging:
            pending = Path(staging) / name
            with urlopen(url, timeout=35) as reply, pending.open("wb") as output:
                while block := reply.read(1024 * 1024):
                    if output.tell() + len(block) > 64 * 1024**2:
                        raise RuntimeError("Unexpected share client download size")
                    output.write(block)
            if not _verified(pending, digest):
                raise RuntimeError("Share client checksum mismatch; refusing to run it")
            pending.chmod(0o700)
            pending.replace(path)
    return path


def platform_pair():
    machine = platform.machine().lower()
    return platform.system().lower(), {"x86_64": "amd64", "aarch64": "arm64"}.get(machine, machine)


def gradio_command(cfg, home):
    system, arch = platform_pair()
    name = f"frpc_{system}_{arch}"
    if name not in GRADIO_DIGESTS:
        raise RuntimeError("Unsupported share client platform")
    digest = GRADIO_DIGESTS[name]
    if override := os.getenv("STUDIO_FRPC_BIN"):
        exe = Path(override).expanduser().resolve()
        if not _verified(exe, digest) or not os.access(exe, os.X_OK):
            raise RuntimeError("STUDIO_FRPC_BIN must be the executable, verified Gradio FRP 0.3 client")
    else:
        exe = download(
            cfg.repo / "cache" / "frpc-0.3",
            name,
            f"https://cdn-media.huggingface.co/frpc-gradio-0.3/{name}",
            digest,
        )
    with urlopen("https://api.gradio.app/v3/tunnel-request", timeout=12) as reply:
        server = json.loads(reply.read(65536))[0]
    host, port = server["host"], int(server["port"])
    if (
        not re.fullmatch(r"(?:[a-z0-9-]+\.)*(?:gradio\.live|gradio-live\.com)", host)
        or not 1 <= port <= 65535
    ):
        raise RuntimeError("Unexpected Gradio share host")
    ca = home / "share-ca.pem"
    ca.write_text(server["root_ca"])
    return [
        str(exe),
        "http",
        "-n",
        secrets.token_hex(24),
        "-l",
        str(cfg.port),
        "-i",
        "127.0.0.1",
        "--uc",
        "--sd",
        "random",
        "--ue",
        "--server_addr",
        f"{host}:{port}",
        "--disable_log_color",
        "--tls_enable",
        "--tls_trusted_ca_file",
        str(ca),
    ]


def cloudflare_binary(cache, session):
    override = os.environ.get("CLOUDFLARED_BIN")
    installed = shutil.which(override or "cloudflared")
    if installed:
        return str(Path(installed).resolve())
    if override:
        raise RuntimeError("CLOUDFLARED_BIN must point to an executable cloudflared")
    system, arch = platform_pair()
    name = f"cloudflared-{system}-{arch}" + (".tgz" if system == "darwin" else "")
    if name not in DIGESTS:
        raise RuntimeError("Install cloudflared for this platform and set CLOUDFLARED_BIN")
    path = download(
        cache,
        name,
        f"https://github.com/cloudflare/cloudflared/releases/download/{VERSION}/{name}",
        DIGESTS[name],
    )
    if name.endswith(".tgz"):
        exe = session / "cloudflared"
        with tarfile.open(path, "r:gz") as archive:
            member = archive.getmember("cloudflared")
            if not member.isfile():
                raise RuntimeError("Unexpected cloudflared archive")
            with archive.extractfile(member) as src, exe.open("xb") as target:
                shutil.copyfileobj(src, target)
        exe.chmod(0o700)
        return str(exe)
    return str(path)


async def probe(origin, expected, timeout):
    """Check the app identity through /call without a key, a mic, or a paid turn."""
    address = origin.replace("http", "ws", 1) + "/call"
    try:
        async with asyncio.timeout(timeout):
            while True:
                try:
                    async with connect(
                        address, origin=origin, open_timeout=10, close_timeout=1, max_size=1024, proxy=None
                    ) as ws:
                        await ws.send('{"type":"share-probe"}')
                        if json.loads(await ws.recv()) == {"instance": expected}:
                            return
                except (OSError, WebSocketException, ValueError):
                    pass
                await asyncio.sleep(1)
    except TimeoutError:
        raise RuntimeError("Studio WebSocket did not become reachable") from None


def published_origin(line, provider):
    if provider == "gradio":
        match = GRADIO_URL.search(line) if "start proxy success" in line else None
    else:
        match = QUICK_URL.search(line)
    return match.group() if match else None


async def monitor(cfg, proc):
    # A registration alone isn't proof that WSS is reachable from the Internet.
    async with asyncio.timeout(45) as timer:
        while line := await proc.stdout.readline():
            text = line.decode(errors="replace").strip()
            if "status 429" in text:
                raise RuntimeError("The share provider rate-limited this request (HTTP 429)")
            origin = published_origin(text, cfg.share_provider)
            if not origin or origin == cfg.share_origin:
                continue
            first = not cfg.share_origin
            if first:
                timer.reschedule(None)
            cfg.share_origin = origin
            await probe(origin, cfg.instance_id, 45)
            if first and cfg.share_minutes:
                lifetime = timedelta(minutes=cfg.share_minutes)
                timer.reschedule(asyncio.get_running_loop().time() + lifetime.total_seconds())
                expires = (datetime.now().astimezone() + lifetime).isoformat(timespec="seconds")
                print(f"Share expires: {expires}", flush=True)
            print(f"Public URL: {origin}", flush=True)
            print("Keep Studio running. Stop with Ctrl+C to close public access.", flush=True)
        raise RuntimeError("The share helper exited. Check the network and the selected provider")


async def run_tunnel(cfg):
    local = f"http://127.0.0.1:{cfg.port}"
    # Never forward a different process if startup failed because the port was occupied.
    await probe(local, cfg.instance_id, 8)
    with tempfile.TemporaryDirectory(prefix="vidu-share-") as directory:
        home = Path(directory)
        if cfg.share_provider == "cloudflare":
            exe = await asyncio.to_thread(cloudflare_binary, cfg.repo / "cache" / VERSION, home)
            command = [
                exe,
                "tunnel",
                "--no-autoupdate",
                "--protocol",
                "http2",
                "--metrics",
                "127.0.0.1:0",
                "--url",
                local,
            ]
        else:
            command = await asyncio.to_thread(gradio_command, cfg, home)
        proc = await asyncio.create_subprocess_exec(
            *command,
            env={"HOME": directory, "PATH": os.defpath},
            cwd=directory,
            start_new_session=True,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            await monitor(cfg, proc)
        except TimeoutError:
            if not cfg.share_origin:
                raise RuntimeError("The share provider did not return a URL in time") from None
            print("Sharing time elapsed. Closing public access.", flush=True)
        finally:
            cfg.share_origin = ""
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), 4)
                except TimeoutError:
                    with suppress(ProcessLookupError):
                        proc.kill()
                    await proc.wait()


@asynccontextmanager
async def sharing(cfg, on_expire=None):
    async def supervise():
        try:
            await run_tunnel(cfg)
        except (OSError, RuntimeError, ValueError, TypeError, IndexError, tarfile.TarError, KeyError) as exc:
            reason = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
            if isinstance(exc, HTTPError):
                reason = f"HTTP {exc.code} requesting the share client or tunnel"
            hint = (
                "Check outbound HTTPS and TCP 7844."
                if cfg.share_provider == "cloudflare"
                else "Check Gradio access or try STUDIO_SHARE_PROVIDER=cloudflare."
            )
            state = "Stopping timed session." if cfg.share_minutes else "Local access is still active."
            print(f"Public sharing unavailable: {reason}. {state} {hint}", flush=True)
        if cfg.share_minutes and on_expire:
            on_expire()

    task = asyncio.create_task(supervise())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
