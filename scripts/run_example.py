"""Run a bundled Efficient Vidu-S3 project-page dialogue on the RTX 5090 launcher."""

import argparse
import json
import os
from pathlib import Path


def main():
    repo = Path(__file__).resolve().parents[1]
    examples = repo / "examples"
    cases = {case["id"]: case for case in json.loads((examples / "cases.json").read_text(encoding="utf-8"))}

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List the bundled cases and exit.")
    parser.add_argument("--case", choices=cases, default="atrium", help="Preset ID (default: atrium).")
    parser.add_argument("--weights", type=Path, default=Path("weights"), help="Model weight directory.")
    parser.add_argument("--output", type=Path, help="Output directory (default: runs/CASE).")
    args = parser.parse_args()

    if args.list:
        for case in cases.values():
            print(f"{case['id']:12} {case['name']} ({case['language']}, {case['chunks'] / 2:g}s)")
        return

    preset = cases[args.case]
    source = examples / "cases" / args.case
    portrait, audio, prompt = (source / name for name in ("portrait.png", "speech.wav", "prompt.txt"))
    for file in (portrait, audio, prompt):
        if not file.is_file():
            parser.error(f"Missing example input: {file}")

    output = args.output or Path("runs") / args.case
    os.execvp("bash", [
        "bash", str(repo / "scripts" / "run_avatar.sh"),
        str(args.weights), str(portrait), str(audio), str(prompt),
        str(output), "288x512", "3", str(preset["chunks"]),
    ])


if __name__ == "__main__":
    main()
