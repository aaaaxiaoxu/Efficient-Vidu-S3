"""Apply the RTX 5090 changes to a local checkout of the pinned Vidu S3 engine."""

import hashlib
from pathlib import Path
import sys


def adapt_attention(source):
    source = source.replace("from flash_attn import flash_attn_func\n", "")
    sage_import = "from sageattention import sageattn_qk_int8_pv_fp8_cuda, sageattn_qk_int8_pv_fp8_cuda_sm90\n"
    source = source.replace(sage_import, "")
    source = source.replace(
        "from torch import Tensor\n",
        '''from torch import Tensor

try:
    from flash_attn import flash_attn_func
except ImportError:
    # The upstream wheels are x86_64; PyTorch ships CUDA SDPA on aarch64.
    def flash_attn_func(q: Tensor, k: Tensor, v: Tensor, causal: bool = False) -> Tensor:
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal,
        ).transpose(1, 2).contiguous()
''',
    )
    return source.replace(
        "    capability =",
        f'''    try:
        {sage_import.rstrip()}
    except ImportError:
        if tensor_layout == "NHD":
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            return torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous()
        if tensor_layout == "HND":
            return torch.nn.functional.scaled_dot_product_attention(q, k, v)
        raise ValueError(f"Invalid attention tensor layout: {{tensor_layout}}") from None

    capability =''',
        1,
    )


def adapt_attention_import(source):
    return (
        source.replace("from flash_attn import flash_attn_func\n", "")
        .replace("from .attention import sage_attention", "from .attention import flash_attn_func, sage_attention")
    )


def flatten_rope_grids(source):
    source = source.replace(
        "WIDTHS: tl.constexpr, GRIDS: tl.constexpr,",
        "WIDTHS: tl.constexpr,\n    GRID_FRAMES: tl.constexpr, GRID_HEIGHTS: tl.constexpr, GRID_WIDTHS: tl.constexpr,",
    ).replace("len(GRIDS)", "len(GRID_FRAMES)")
    source = source.replace(
        "frames, height, width = GRIDS[i]",
        "frames = GRID_FRAMES[i]\n            height = GRID_HEIGHTS[i]\n            width = GRID_WIDTHS[i]",
    )
    source = source.replace(
        "    if tokens:\n        with",
        "    if tokens:\n        # Triton 3.4 indexes flat constexpr tuples in an unrolled loop.\n"
        "        frames, heights, widths_for_grids = map(tuple, zip(*grids))\n        with",
    )
    return (
        source.replace(
            "start, tokens, widths, grids, mode, pinned,",
            "start, tokens, widths, frames, heights, widths_for_grids,\n                mode, pinned,",
        ).replace("start, length, (dim,), (), mode,", "start, length, (dim,), (), (), (), mode,")
    )


ADAPTATIONS = (
    (
        "modules/attention.py",
        "696c16f02a1614c149b6cfdeb4761f5e413bc944b4b3c80015c5149d542061fe",
        "1a635ca990a504b76c5d9d1b2769cbb40f8f14bce83d3c661cc5900c0439f853",
        adapt_attention,
    ),
    (
        "modules/dense.py",
        "8edae046e5e1d08cacdc5f04311559f0e881b9fc1d010a096e86984966379235",
        "33f3759f8f2216fe78c7a9195847e7e32d49bc31f57afcd9c8bdad379ee279f1",
        adapt_attention_import,
    ),
    (
        "modules/moe.py",
        "0653fcc84f9c9bbd615c8cb3660060c81a78c827236506882719b205c76c9722",
        "c43584e315a500ba867e72bc4522ebe353e5e636334eed2a27d2433cf2277d4e",
        adapt_attention_import,
    ),
    (
        "triton_ops/rope.py",
        "4a5251872086c642222c90c9b26612eda29199ea3d4d9c0ff3dcb32032183c8e",
        "bc692c322ffd9ca171c6525bc56adef6b9938a01326e58137c8e286bc97b62f1",
        flatten_rope_grids,
    ),
)


def main(upstream):
    transformer = Path(upstream) / "engine" / "transformer"
    updates = {}
    for relative, original, adapted, transform in ADAPTATIONS:
        path = transformer / relative
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest == adapted:
            continue
        if digest != original:
            raise SystemExit(f"Unexpected source at {path}. Use the pinned official checkout.")
        replacement = transform(content.decode("utf-8")).encode("utf-8")
        if hashlib.sha256(replacement).hexdigest() != adapted:
            raise SystemExit(f"RTX 5090 adaptation differs from the tested source for {path}")
        updates[path] = replacement

    for path, replacement in updates.items():
        path.write_bytes(replacement)
    print(f"RTX 5090 adaptations ready in {upstream}")


if __name__ == "__main__":
    main(sys.argv[1])
