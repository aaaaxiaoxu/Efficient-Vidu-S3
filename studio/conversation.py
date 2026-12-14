"""Bridge DashScope to a single browser socket or an optional WebRTC session."""

import asyncio
import base64
import json
from contextlib import AsyncExitStack
from uuid import uuid4

from fastapi import WebSocketDisconnect
from websockets.asyncio.client import connect

from .fragments import stream_fragments
from .media import CallError, Turn, microphone_pcm


async def open_omni(stack, cfg, voice, persona):
    url = f"{cfg.endpoint}?model={cfg.model}"
    socket = await stack.enter_async_context(
        connect(
            url,
            additional_headers={"Authorization": f"Bearer {cfg.api_key}"},
            proxy=None,
            open_timeout=12,
            close_timeout=2,
            max_size=4 * 1024**2,
        )
    )

    async def send(kind, **values):
        await socket.send(json.dumps({"event_id": uuid4().hex, "type": kind, **values}))

    async def expect(kind):
        event = json.loads(await asyncio.wait_for(socket.recv(), 12))
        if event.get("code") == "Arrearage":
            raise CallError("百炼账户欠费或余额不足，无法开始真实对话。")
        if event.get("type") != kind:
            raise CallError("百炼会话未就绪，请检查模型、音色和业务空间。")

    await expect("session.created")
    await send(
        "session.update",
        session={
            "modalities": ["text", "audio"],
            "voice": voice,
            "instructions": persona,
            "input_audio_transcription": {"model": "qwen3-asr-flash-realtime"},
            "turn_detection": {"type": "server_vad", "silence_duration_ms": 500},
        },
    )
    await expect("session.updated")
    return socket, send


async def converse(ws, cfg, image, voice, persona, execute, worker, mic_rate=16000):
    direct = cfg.transport == "websocket"
    outbox = asyncio.Queue(maxsize=256)
    pending_media = asyncio.Semaphore(4)

    def status(value):
        outbox.put_nowait({"type": "state", "value": value})

    async def outgoing():
        sending = None
        while True:
            message = await outbox.get()
            if not isinstance(message, tuple):
                await ws.send_json(message)
                continue
            active, data = message
            pending_media.release()
            if active.cancelled.is_set():
                continue
            if data is None:
                await ws.send_json({"type": "end"})
                sending = None
            else:
                if sending is not active:
                    await ws.send_json({"type": "begin"})
                    sending = active
                await ws.send_bytes(data)

    pc = playout = active_reply = None
    tasks = set()
    renders = set()
    failures = asyncio.Queue()
    closed = asyncio.Event()
    response_id = None
    turn = None

    def connection_changed():
        if pc.connectionState in ("closed", "failed"):
            closed.set()
        elif pc.connectionState == "connected":
            status("listening")

    async def generate(active):
        await execute(worker.stream, active)
        active.rendered = True

    async def queue_fragment(active, fragment):
        await pending_media.acquire()
        await outbox.put((active, fragment))

    async def render(active):
        try:
            if direct:
                async with asyncio.TaskGroup() as group:
                    group.create_task(generate(active))
                    group.create_task(stream_fragments(active, queue_fragment))
            else:
                await generate(active)
        except Exception as exc:  # noqa: BLE001 - propagate all worker failures to the call owner
            if not active.cancelled.is_set():
                await failures.put(exc)

    def stop_reply(*, closing=False):
        nonlocal response_id, turn, active_reply
        if playout:
            playout.stop()
        elif active_reply:
            active_reply.cancel()
            if not closing:
                outbox.put_nowait({"type": "reset"})
        active_reply = None
        response_id, turn = None, None

    async def controls():
        convert = microphone_pcm(mic_rate) if direct else None
        while True:
            data = await ws.receive()
            if data["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(data["code"])
            if data.get("bytes") is not None:
                if convert is None:
                    raise CallError("麦克风音频格式错误。")
                for pcm in convert(data["bytes"]):
                    await send("input_audio_buffer.append", audio=base64.b64encode(pcm).decode("ascii"))
                continue
            message = json.loads(data["text"])
            if direct and message.get("type") == "ping":
                await outbox.put({"type": "pong", "at": message.get("at")})
                continue
            if message.get("type") not in ("text", "interrupt"):
                continue
            if response_id:
                await send("response.cancel")
            stop_reply()
            status("listening")
            if message["type"] == "text":
                text = str(message.get("text", "")).strip()
                if not 0 < len(text) <= 1000:
                    continue
                await send(
                    "conversation.item.create",
                    item={
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": text}],
                    },
                )
                await outbox.put({"type": "message", "id": uuid4().hex, "role": "user", "text": text})
                await send("response.create")
                status("thinking")

    async def responses():
        nonlocal response_id, turn, active_reply
        async for raw in socket:
            event = json.loads(raw)
            if event.get("code") == "Arrearage":
                raise CallError("百炼账户欠费或余额不足，无法继续对话。")
            kind = event["type"]
            if kind == "error":
                raise CallError("百炼未能完成本轮对话，请检查服务权限和配额。")
            if kind == "input_audio_buffer.speech_started":
                stop_reply()
                status("hearing")
            elif kind == "input_audio_buffer.speech_stopped":
                status("thinking")
            elif kind == "input_audio_buffer.committed" and event.get("item_id"):
                # ASR may finish after the first answer delta. Reserve the user's position first.
                item = event["item_id"]
                await outbox.put({"type": "message", "id": item, "role": "user", "text": "…"})
            elif kind.endswith(("input_audio_transcription.completed", "input_audio_transcription.failed")):
                item = event.get("item_id") or uuid4().hex
                await outbox.put(
                    {
                        "type": "message",
                        "id": item,
                        "role": "user",
                        "text": event.get("transcript") or "（未识别）",
                    }
                )
            elif kind == "response.created":
                stop_reply()
                response_id = event["response"]["id"]
                status("thinking")
            elif not response_id or event.get("response_id", response_id) != response_id:
                continue
            elif kind in (
                "response.audio_transcript.delta",
                "response.audio_transcript.done",
                "response.output_audio_transcript.delta",
                "response.output_audio_transcript.done",
            ):
                await outbox.put(
                    {
                        "type": "message",
                        "role": "assistant",
                        "id": response_id,
                        "append": kind.endswith(".delta"),
                        "text": event.get("transcript") or event.get("delta", ""),
                    }
                )
            elif kind in ("response.audio.delta", "response.output_audio.delta"):
                if turn is None:
                    turn = active_reply = Turn()
                    if playout:
                        playout.turn = turn
                    task = asyncio.create_task(render(turn))
                    renders.add(task)
                    task.add_done_callback(renders.discard)
                turn.push(base64.b64decode(event["delta"], validate=True))
            elif kind == "response.done" and event["response"].get("id") == response_id:
                result = event["response"].get("status")
                if result == "cancelled":
                    stop_reply()
                    status("listening")
                elif result != "completed" or not turn:
                    raise CallError("百炼没有返回完整语音。")
                else:
                    turn.push(None)
                    response_id, turn = None, None
        raise ConnectionError("Voice provider disconnected")

    try:
        if not direct:
            from .webrtc import Playout, microphone, peer

            playout = Playout(image, status)
            pc = peer(cfg.ice)
            pc.on("connectionstatechange", connection_changed)
            await playout.negotiate(ws, pc, cfg.ice)
        async with AsyncExitStack() as stack:
            socket, send = await open_omni(stack, cfg, voice, persona)
            tasks.add(asyncio.create_task(responses()))
            if direct:
                await ws.send_json({"type": "ready"})
            else:
                await ws.send_json({"type": "answer", "sdp": pc.localDescription.sdp})
                tasks.add(asyncio.create_task(microphone(playout, send)))
                tasks.add(asyncio.create_task(closed.wait()))
            tasks.update(asyncio.create_task(coro) for coro in (outgoing(), controls(), failures.get()))
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                result = task.result()
                if isinstance(result, Exception):
                    raise result
    finally:
        stop_reply(closing=True)
        waiting = list(tasks | renders)
        for task in waiting:
            task.cancel()
        await asyncio.gather(*waiting, return_exceptions=True)
        if pc:
            await pc.close()
