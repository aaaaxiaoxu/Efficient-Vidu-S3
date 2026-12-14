# SPDX-License-Identifier: Apache-2.0
# Adapted from the vLLM-Omni Vidu S3 text encoder loader.
"""Run T5Gemma once in a separate process; never bundle its weights in Git."""

import argparse
import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory


def load_t5gemma_weights(model, path: str) -> None:
    """Stream T5Gemma weights from safetensors shards into *model*.

    Uses ``T5GemmaEncoderModelTP.load_weights`` which handles the
    QKV/gate_up merging and ``encoder.*`` prefix stripping.
    """
    import glob

    import torch
    from safetensors import safe_open

    # Locate all safetensors shards in the checkpoint directory.
    shard_glob = os.path.join(path, "*.safetensors")
    shards = sorted(glob.glob(shard_glob))
    if not shards:
        raise FileNotFoundError(f"No safetensors found at {path}")

    def iter_weights():
        for shard in shards:
            with safe_open(shard, framework="pt") as f:
                for key in f.keys():
                    if key.startswith(("model.encoder.", "encoder.")):
                        yield key, f.get_tensor(key).to(torch.bfloat16)

    model.load_weights(iter_weights())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--prompt-file", type=Path, default=Path(__file__).with_name("prompt.txt"))
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new output path, or reuse the existing cached prompt.")
    text = args.prompt_file.read_text(encoding="utf-8").strip()
    if not text:
        p.error("The prompt must not be blank.")
    os.environ.setdefault("VLLM_OMNI_TARGET_DEVICE", "npu")
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch
    import torch_npu
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoTokenizer
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.diffusion.models.t5_encoder.t5_gemma_encoder import (
        T5GemmaEncoderModelTP,
    )

    model = args.weights.resolve() / "t5gemma"
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    tokens = tokenizer([text], padding=False, truncation=False, return_tensors="pt")
    length = tokens["input_ids"].shape[1]
    if not 1 <= length <= 4096:
        raise ValueError(f"Expected 1..4096 prompt tokens, got {length}")
    torch_npu.npu.set_device(0)
    with TemporaryDirectory() as temp, set_current_vllm_config(VllmConfig()), torch.no_grad():
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            backend="gloo",
            distributed_init_method=(Path(temp) / "rendezvous").as_uri(),
        )
        initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1, backend="gloo")
        config = AutoConfig.from_pretrained(str(model), local_files_only=True).encoder
        encoder = T5GemmaEncoderModelTP(config).to(device="npu:0", dtype=torch.bfloat16)
        encoder.eval().requires_grad_(False)
        load_t5gemma_weights(encoder, str(model))
        embedding = (
            encoder(input_ids=tokens["input_ids"].to("npu:0"), attention_mask=tokens["attention_mask"].to("npu:0"))
            .cpu()
            .contiguous()
        )
        if embedding.shape != (1, length, 3584) or not torch.isfinite(embedding).all():
            raise ValueError("Invalid T5Gemma embedding")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            path = Path(tmp) / "prompt.safetensors"
            save_file(
                {"embedding": embedding, "mask": tokens["attention_mask"]},
                str(path),
                metadata={"prompt_sha256": sha256(text.encode()).hexdigest()},
            )
            os.link(path, args.output)
        print(f"Prepared {length} tokens at {args.output}; attention: {'sparse' if length == 117 else 'dense'}")


if __name__ == "__main__":
    main()
