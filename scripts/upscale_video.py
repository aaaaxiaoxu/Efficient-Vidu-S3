#!/usr/bin/env python3
"""Upscale a constant-rate Vidu MP4 with TinySR4x and copy its audio stream."""

import argparse
from fractions import Fraction
from pathlib import Path
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "runtime"))


def upscale_video(source, output, weights, device, ffmpeg):
    import av
    import torch

    from tiny_sr4x import TinySR4xUpscaler

    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if source.suffix.lower() != ".mp4" or output.suffix.lower() != ".mp4":
        raise ValueError("Input and output must be MP4 video files")
    output.parent.mkdir(parents=True, exist_ok=True)
    model = TinySR4xUpscaler(weights, device)
    with av.open(str(source)) as container, TemporaryDirectory(dir=output.parent) as scratch:
        if not container.streams.video:
            raise ValueError("Input has no video stream")
        stream = container.streams.video[0]
        rate = stream.average_rate
        if rate is None or rate <= 0:
            raise ValueError("Input must have a known constant frame rate")
        width, height = stream.width, stream.height
        pending = Path(scratch) / "upscaled.mp4"
        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{4 * width}x{4 * height}",
            "-framerate", str(rate), "-i", "pipe:0", "-i", str(source),
            "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "copy",
            "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(pending),
        ]
        start = None
        count = 0
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin:
                for frame in container.decode(stream):
                    if frame.pts is None or frame.time_base is None or (frame.width, frame.height) != (width, height):
                        raise ValueError("Input must have timestamps and a fixed frame size")
                    pts = frame.pts * frame.time_base
                    if start is None:
                        start = pts
                    expected = Fraction(count, 1) / rate
                    if abs(pts - start - expected) > frame.time_base:
                        raise ValueError("Variable-frame-rate input is unsupported")
                    rgb = torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1)[None]
                    encoder.stdin.write(model.upscale(rgb).tobytes())
                    count += 1
            if encoder.wait() or count == 0:
                raise RuntimeError("FFmpeg failed to encode the upscaled video")
        os.link(pending, output)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sr-weights", type=Path, required=True, help="TinySR4x safetensors checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    args = parser.parse_args()
    if not args.ffmpeg:
        parser.error("Install FFmpeg or set --ffmpeg")
    count = upscale_video(args.input, args.output, args.sr_weights, args.device, args.ffmpeg)
    print(f"Wrote {count} frames to {args.output}")


if __name__ == "__main__":
    main()
