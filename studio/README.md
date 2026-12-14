# Vidu S3 Studio

Start a live video call with Vidu S3 Avatar Mini from a phone or desktop browser.
The GPU host runs Vidu, LightVAE and TinySR4x. Your own DashScope account supplies the
conversation, transcription and speech. There is no prerecorded or microphone-echo fallback.

## Set up the GPU host

Use the [RTX 5090 build environment](../README.md#build-rtx-5090) with Python 3.12 and
venv, Git, Node.js 22.12+ and npm. The worker requires at least 28 GiB of free GPU memory.
Prepare the [model files](../README.md#model-weights), including `tiny_sr4x.safetensors`.
The installer builds the pinned upstream runtime, native libraries and React client in
this checkout. It does not download model weights.

From the repository root on the GPU host:

```bash
bash install.sh
cp -n .env.example .env
chmod 600 .env
```

Edit these two values in `.env` on the server, or supply them through the environment:

```dotenv
MODEL_PATH=/absolute/path/to/weights
DASHSCOPE_API_KEY=your_key
```

Use a key with access to the configured realtime model and available quota.
The default is `qwen3.5-omni-flash-realtime` in Beijing. For a different workspace, set
`OMNI_MODEL` and `OMNI_ENDPOINT` together. The endpoint is the DashScope WSS address
ending in `/api-ws/v1/realtime`, without a query string. See [configuration](../.env.example).

## Start a call

```bash
bash start.sh --check
bash start.sh --share --share-minutes 30
```

The check validates local configuration and files without loading weights or testing
provider authentication. After startup, wait for **Public URL** in the terminal. Open it
on the client and enter the **Temporary access code**, **not** the DashScope key.
Choose a voice, keep the [included synthetic portrait](portrait.md) or upload an authorized
photo, select **开始通话**, and allow microphone access. Ask a question, wait for the
spoken reply, then ask a follow-up without reconnecting. You can interrupt a reply or
type in the conversation panel. One call is admitted per worker.

The public timer starts once Studio verifies the public WebSocket. At expiry Studio
and the relay exit. Stop both early with Ctrl+C. To share until stopped, omit
`--share-minutes 30`. For a private local session, use `bash start.sh --no-share`
and open the local URL **on that machine**.

## Access and privacy

- The page is public in share mode. A separate access code gates calls. Keep the terminal
  output private: anyone with the link and code can use your GPU and DashScope quota.
  Set a random `STUDIO_TOKEN` of at least 16 characters to supply your own code.
- The default share relay is Gradio. On first use Studio downloads a checksum-pinned FRP
  client. Alternatively run `STUDIO_SHARE_PROVIDER=cloudflare bash start.sh --share`.
  The host needs outbound access to the selected relay. A local URL alone does not
  indicate that a public connection succeeded.
- The relay terminates HTTPS and carries the call, including uploaded images. DashScope
  receives microphone audio, text and conversation settings, not the portrait. Calls can
  incur charges. For sensitive use, run your own HTTPS reverse proxy with WebSocket
  upgrades for `/call`, set `STUDIO_ORIGIN` to the exact HTTPS origin and set
  `STUDIO_TOKEN`. Disable sharing in this configuration.
- HTTPS/WSS is the default remote transport: the page, audio, controls and H.264/AAC
  share one browser-facing port. For optional WebRTC, run `bash install.sh --webrtc`,
  set `STUDIO_TRANSPORT=webrtc` and configure ICE for your network. WebRTC cannot be
  combined with the temporary link.

## Pipeline

Studio uses the RTX 5090 runtime, not automatic device-profile selection. The native Rust
queue and CUDA kernels run all 24 blocks with three denoising steps and official
W8A8 + BF16 weights, without NVFP4 conversion or pruning. The worker conditions speech
in half-second chunks with 100 ms lookahead. TinySR4x maps 288 × 512 to 1152 × 2048.
The WebSocket path encodes 24 fps H.264 at an 8 Mbps target and 15 Mbps maximum.
Browser playback FPS is not an offline inference benchmark.
