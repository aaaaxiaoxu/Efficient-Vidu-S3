# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (transformer/models/dense_backbone.py).
# Adapted for the single-NPU Avatar Mini pipeline (Ascend 910B3).
from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import torch
import torch.distributed as dist
from torch import Tensor, nn

from .layers import (
    AdaLN,
    CaptionEmbedding,
    GatedMLP,
    Int8Linear,
    RMSNorm,
    TimestepEmbedding,
    ViduS3BackboneBlock,
    move_adaln_to_device,
    vidu_attention,
)
from .rope import apply_rotary, temporal_rotary, video_rotary
from .utils import (
    ViduS3AvatarBackboneRequest,
    ascend_fast_mode,
    gather_sequence,
    heads_to_sequence,
    resolve_gpu_device,
    sequence_counts,
    sequence_to_heads,
    split_sequence,
)
from .weights import load_weights, resolve_checkpoint

HEAD_AUDIO, BODY_AUDIO, BODY_FRAMES = 8, 25, 3


@lru_cache(maxsize=4)
def rotation_matrix(widths, head_dim, device):
    # Each T/H/W group uses its own split-half rotation. Audio rotates only a prefix.
    matrix = torch.zeros(head_dim, head_dim, dtype=torch.float32, device="cpu")
    start = 0
    for width in widths:
        mid = start + width // 2
        end = start + width
        eye = torch.eye(width // 2, dtype=torch.float32, device="cpu")
        matrix[start:mid, mid:end] = eye
        matrix[mid:end, start:mid] = -eye
        start = end
    return matrix.to(device)


class PreparedRotary:
    """Expand FP32 phases once per window, sharing them across all layers and steps."""

    def __init__(self, phases, head_dim):
        self.phases = phases
        self.tokens = phases.cos.shape[0]
        self.fused = phases.cos.device.type == "npu" and self.tokens > 0 and head_dim == 128
        if self.fused:
            self.matrix = rotation_matrix(phases.widths, head_dim, phases.cos.device)
            sizes = [w // 2 for w in phases.widths]
            tail = head_dim - sum(phases.widths)

            def expand(table, fill):
                parts = [item for axis in table.split(sizes, dim=-1) for item in (axis, axis)]
                if tail:
                    parts.append(table.new_full((self.tokens, tail), fill))
                return torch.cat(parts, dim=-1)[None, :, None, :]

            self.cos = expand(phases.cos, 1.0)
            self.sin = expand(phases.sin, 0.0)

    def __call__(self, x):
        if not self.fused:
            return apply_rotary(x, self.phases)
        import torch_npu

        result = torch_npu.npu_rotary_mul(x[None].float(), self.cos, self.sin, "half", self.matrix)
        return result[0].to(x.dtype)


class ViduS3DenseBackbone(nn.Module):
    """Causal Mini backbone; the sparse kernels require 24 blocks, 32 heads and a 128-wide head."""

    ALLOWED_GEMM_BACKENDS = frozenset({"int8", "bf16"})
    DEFAULT_GEMM_BACKEND = "int8"

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        subfolder: str | None = None,
        device: str | int | torch.device | None = None,
        dtype: str | torch.dtype = "bf16",
        gemm_backend: str | None = None,
        task: str = "avatar",
        timesteps: Sequence[float] | None = None,
        sink_frame_num: int | None = None,
        kv_cache_max_frames: int | None = None,
        cp_group: dist.ProcessGroup | None = None,
        tp_group=None,
    ) -> None:
        super().__init__()
        if task != "avatar":
            raise ValueError("Only Avatar Mini is supported")
        avatar = task == "avatar"
        gemm_backend = self.DEFAULT_GEMM_BACKEND if gemm_backend is None else gemm_backend
        if gemm_backend not in self.ALLOWED_GEMM_BACKENDS:
            raise ValueError(f"Mini gemm_backend must be 'int8' or 'bf16', got {gemm_backend!r}")
        self.task, self.gemm_backend = task, gemm_backend
        self.device = resolve_gpu_device(device)
        if dtype != torch.bfloat16 and not (isinstance(dtype, str) and dtype.lower() == "bf16"):
            raise ValueError("Mini requires BF16 activations")
        self.dtype = torch.bfloat16
        if timesteps is None:
            timesteps = (0.0, 0.75, 0.953125, 1.0) if avatar else (0.0, 0.75, 1.0)
        self.timesteps = tuple(float(t) for t in timesteps)
        if (
            len(self.timesteps) < 2
            or self.timesteps[0] != 0
            or self.timesteps[-1] != 1
            or not all(s < t for s, t in zip(self.timesteps, self.timesteps[1:]))
        ):
            raise ValueError("Euler timesteps must strictly increase from 0 to 1")
        sink_frame_num = (4 if avatar else 1) if sink_frame_num is None else sink_frame_num
        kv_cache_max_frames = (19 if avatar else 7) if kv_cache_max_frames is None else kv_cache_max_frames
        chunk_frames = BODY_FRAMES if avatar else 1
        if (
            not 1 <= sink_frame_num < kv_cache_max_frames
            or (sink_frame_num - 1) % chunk_frames
            or (kv_cache_max_frames - sink_frame_num) % chunk_frames
        ):
            raise ValueError("KV cache must retain the head plus whole chunks, with a nonempty rolling window")
        self.sink_chunks = 1 + (sink_frame_num - 1) // chunk_frames
        self.window_chunks = (kv_cache_max_frames - sink_frame_num) // chunk_frames

        if path is None:
            raise ValueError("Mini requires a checkpoint path")
        config, self.path = resolve_checkpoint(path, subfolder)
        hidden, heads = config["hidden_size"], config["num_attention_heads"]
        depth, ffn = config["num_layers"], config["ffn_hidden_size"]
        if (depth, hidden, heads, ffn, config["video_channels"]) != (24, 4096, 32, 10880, 48):
            raise ValueError("Expected the 24-layer Avatar Mini checkpoint")
        if cp_group is not None or tp_group is not None:
            raise ValueError("The streaming backend runs on one NPU")
        self.num_heads = heads
        cp_size = dist.get_world_size(cp_group) if cp_group is not None else 1
        if heads % cp_size:
            raise ValueError("Attention heads must be divisible by the CP group size")
        self.cp_group = cp_group = cp_group if cp_size > 1 else None
        reference_embeddings = 0
        if avatar:
            self.dac_channels = config["dac_channels"]
            self.speech_channels = config["speech_channels"]
            reference_embeddings = config.get("reference_embeddings", 0)
            if reference_embeddings and reference_embeddings < 4:
                raise ValueError("Avatar identity embeddings must cover the main video and three references")
            self.rope_interpolate_factor = config["rope_interpolate_factor"]
            if not math.isfinite(self.rope_interpolate_factor) or self.rope_interpolate_factor <= 0:
                raise ValueError("rope_interpolate_factor must be positive and finite")
        with torch.device("meta"):
            self.patch_embed = nn.Sequential(
                nn.Linear(config["video_channels"], hidden, dtype=self.dtype),
                RMSNorm(hidden, dtype=self.dtype),
            )
            if avatar:
                self.a_embed = nn.Sequential(
                    nn.Linear(
                        self.dac_channels + self.speech_channels,
                        hidden,
                        dtype=self.dtype,
                    ),
                    RMSNorm(hidden, dtype=self.dtype),
                )
            self.c_embed = CaptionEmbedding(
                config["text_dim"],
                hidden,
                config["caption_length"],
                dtype=self.dtype,
                buffer_dtype=self.dtype,
            )
            self.timestep_embed = TimestepEmbedding(hidden, fp32_silu=avatar, dtype=self.dtype)
            self.vidu_blocks = nn.ModuleList(
                DenseBlock(
                    hidden,
                    heads,
                    ffn,
                    avatar=avatar,
                    last=i == depth - 1,
                    quantized=gemm_backend == "int8",
                    dtype=self.dtype,
                    cp_group=cp_group,
                    tp_group=tp_group,
                    reference_embeddings=reference_embeddings,
                )
                for i in range(depth)
            )
            self.final_layer = FinalLayer(hidden, config["video_channels"], dtype=self.dtype)
        load_weights(self, self.path)
        precompute_device = self.device if ascend_fast_mode(self.device) else torch.device("cpu")
        if precompute_device.type == "npu":
            move_adaln_to_device(self.device, self.timestep_embed, (*self.vidu_blocks, self.final_layer))
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            embeddings = tuple(
                self.timestep_embed(torch.tensor([time], dtype=self.dtype, device=precompute_device))
                for time in self.timesteps
            )
            for block in self.vidu_blocks:
                block.precompute_adaln(embeddings)
            self.final_layer.precompute_adaln(embeddings)
        self.timestep_embed = None
        self.to(self.device, non_blocking=precompute_device.type == "npu").eval().requires_grad_(False)
        if avatar and self.device.type == "npu" and gemm_backend == "int8":
            from time import monotonic

            torch.npu.synchronize()
            start = monotonic()
            projections = [mod for mod in self.modules() if isinstance(mod, Int8Linear)]
            for mod in projections:
                mod.prepare_w8a8()
            torch.npu.synchronize()
            print("W8A8_READY", len(projections), "layers", round(monotonic() - start, 4), "seconds", flush=True)
            if len(projections) != 238:
                raise RuntimeError("Expected 238 W8A8 projections")
        self.reset()

    @torch.inference_mode()
    def infer(self, request: ViduS3AvatarBackboneRequest) -> Tensor:
        with torch.autocast(self.device.type, enabled=False):
            return self._infer_impl(request)

    def _infer_impl(self, request: ViduS3AvatarBackboneRequest) -> Tensor:
        prefill = request.mode == "prefill"
        channels = self.patch_embed[0].in_features
        head_dim = self.patch_embed[0].out_features // self.num_heads
        if prefill:
            head = request.cond_video_latent
            grid = tuple(size // 16 for size in request.resolution)
            if head is None or head.shape != (1, channels, 1, *grid) or min(grid) < 1:
                raise ValueError(f"cond_video_latent must have shape [1,{channels},1,{grid[0]},{grid[1]}]")
            generator = torch.Generator(device="cpu").manual_seed(request.seed)
            chunk, frames, cache = 0, 1, ()
        else:
            grid, generator = self.grid, self.generator
            if generator is None:
                raise RuntimeError("Mini Avatar requires a prefill before decode")
            chunk, frames, cache = self.chunk_index, BODY_FRAMES, self.cache

        caption = self.prepare_caption(request, prefill)
        dac, audio = self.prepare_audio(request, chunk)
        if len(request.references) > 3:
            raise ValueError("Mini accepts at most three references")
        refs, ref_grids = [], []
        for ref in request.references:
            if ref.ndim != 5 or ref.shape[:3] != (1, channels, 1):
                raise ValueError(f"Reference must have shape [1,{channels},1,h,w]")
            ref_grids.append(tuple(ref.shape[2:]))
            refs.append(ref[0, :, 0].flatten(1).T.to(self.device, self.dtype))
        ref_rope = video_rotary(ref_grids, 0, head_dim, self.device, mode="exp2", pinned=True) if refs else None
        reference_ids = torch.tensor(
            [index for index, shape in enumerate(ref_grids, 1) for _ in range(math.prod(shape))],
            device=self.device,
            dtype=torch.long,
        )

        height, width = grid
        clock_layer = 0
        history_frames = sum(len(part.video[clock_layer].key) for part in cache) // (height * width)
        history_audio = sum(len(part.audio[clock_layer].key) for part in cache)
        runner = self.runner
        fast = runner.active
        if fast and (
            (history_frames, history_audio, frames, height, width, len(caption), len(dac))
            != (19, 158, 3, 32, 16, 117, 25)
            or refs
        ):
            raise ValueError("Unexpected fixed-window shape for AscendC attention")
        if fast and runner.memo:
            video_rope, history_rope, audio_rope, audio_history_rope = runner.memo.values()
        else:
            history_rope = video_rotary([(history_frames, height, width)], 0, head_dim, self.device, mode="exp2")
            video_rope = video_rotary(
                [(frames, height, width)],
                history_frames,
                head_dim,
                self.device,
                mode="exp2",
            )
            audio_rope = temporal_rotary(
                history_audio,
                len(dac),
                head_dim // 4,
                self.device,
                mode="exp2",
                interpolation=self.rope_interpolate_factor,
            )
            audio_history_rope = temporal_rotary(
                0,
                history_audio,
                head_dim // 4,
                self.device,
                mode="exp2",
                interpolation=self.rope_interpolate_factor,
            )

            video_rope = PreparedRotary(video_rope, head_dim)
            history_rope = PreparedRotary(history_rope, head_dim)
            audio_rope = PreparedRotary(audio_rope, head_dim)
            audio_history_rope = PreparedRotary(audio_history_rope, head_dim)
            if fast:
                runner.init_rotors(dict(vid=video_rope, hist=history_rope, aud=audio_rope, past=audio_history_rope))
        caption_counts = sequence_counts(len(caption), self.cp_group)
        caption_tokens = (
            None if fast and runner.cond_cache else self.c_embed(split_sequence(caption, self.cp_group))
        )
        audio_tokens = self.a_embed(split_sequence(audio, self.cp_group))
        reference_tokens = self.patch_embed(split_sequence(torch.cat(refs), self.cp_group)) if refs else None
        conditions, new_audio = [], []
        if fast and caption_tokens is None:
            # Static buffers contain fresh audio on each replay. The caption is
            # immutable until the request supplies a new prompt.
            if runner.state is None:
                audio_in = torch.empty_like(audio_tokens)
                prior = torch.empty((24, 2, 158, 32, 128), dtype=audio_tokens.dtype, device=audio_tokens.device)
                ag = torch.npu.NPUGraph()
                with torch.npu.graph(ag, stream=torch.npu.current_stream()):
                    aa = audio_in
                    prepared = []
                    for j, block in enumerate(self.vidu_blocks):
                        _, aa, _, condition, raw = block(
                            block.prepare_conditions,
                            None,
                            aa,
                            None,
                            [KV(prior[j, 0], prior[j, 1])],
                            audio_rope,
                            audio_history_rope,
                            None,
                            reference_ids,
                            caption_counts,
                        )
                        prepared.append((condition, raw))
                runner.state = (audio_in, prior, ag, prepared)
            audio_in, prior, ag, prepared = runner.state
            audio_in.copy_(audio_tokens)
            for j in range(24):
                torch.cat([part.audio[j].key for part in cache], out=prior[j, 0])
                torch.cat([part.audio[j].value for part in cache], out=prior[j, 1])
            ag.replay()
            for j, (condition, raw) in enumerate(prepared):
                runner.history(
                    j,
                    [part.video[j].key for part in cache],
                    [part.video[j].value for part in cache],
                    condition,
                    self.vidu_blocks[j].self_attention.r_embed.weight[0],
                )
                conditions.append(condition)
                new_audio.append(KV(raw.key.clone(), raw.value.clone()))
        else:
            for i, block in enumerate(self.vidu_blocks):
                caption_tokens, audio_tokens, reference_tokens, condition, raw_audio = block(
                    block.prepare_conditions,
                    caption_tokens,
                    audio_tokens,
                    reference_tokens,
                    [part.audio[i] for part in cache],
                    audio_rope,
                    audio_history_rope,
                    ref_rope,
                    reference_ids,
                    caption_counts,
                )
                # The window and positions are fixed for every denoising step in this chunk.
                if cache:
                    if fast:
                        runner.history(
                            i,
                            [part.video[i].key for part in cache],
                            [part.video[i].value for part in cache],
                            condition,
                            block.self_attention.r_embed.weight[0],
                        )
                    else:
                        hk, hv = (torch.cat(parts) for parts in zip(*(part.video[i] for part in cache)))
                        hk = history_rope(hk)
                        if block.self_attention.r_embed is not None:
                            hk = hk + block.self_attention.r_embed.weight[0]
                        condition = condition._replace(history=KV(hk, hv))
                conditions.append(condition)
                new_audio.append(raw_audio)
        # Sink KV is clean (t=0). Rolling KV comes from the last noisy evaluation.
        if prefill:
            video = head[0, :, 0].flatten(1).T.to(self.device, self.dtype)
            video = split_sequence(video, self.cp_group)
            _, new_video = self(video, 0, conditions, video_rope, write=True)
        else:
            video = torch.randn(
                (frames * height * width, channels),
                generator=generator,
                device="cpu",
                dtype=torch.float32,
            )
            video = video.to(self.device, self.dtype).float()
            video = split_sequence(video, self.cp_group)
            in_sink = chunk < self.sink_chunks
            for step in range(len(self.timesteps) - 1, 0, -1):
                s, t = self.timesteps[step - 1], self.timesteps[step]
                velocity, new_video = self(
                    video.to(self.dtype), step, conditions, video_rope, write=not in_sink and step == 1
                )
                video = video + velocity * (s - t)
            video = video.to(self.dtype)
            if in_sink:
                _, new_video = self(video, 0, conditions, video_rope, write=True)

        cache = (*cache, ChunkKV(new_video, new_audio))
        if len(cache) > self.sink_chunks + self.window_chunks:
            cache = cache[: self.sink_chunks] + cache[-self.window_chunks :]
        self.cache, self.chunk_index = cache, chunk + 1
        self.grid, self.prompt, self.generator = grid, caption, generator
        video = gather_sequence(
            video,
            sequence_counts(frames * height * width, self.cp_group),
            self.cp_group,
        )
        video = video.reshape(frames, height, width, channels).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
        return video

    def forward(
        self,
        video,
        step: int,
        conditions,
        video_rope,
        *,
        write: bool,
    ):
        video = self.patch_embed(video)
        saved = []
        for i, (block, condition) in enumerate(zip(self.vidu_blocks, conditions)):
            video, kv = block(
                block.forward_avatar,
                video,
                step,
                condition,
                video_rope,
            )
            if write:
                saved.append(kv)
        return self.final_layer(video, step), saved

    def reset(self) -> None:
        self.cache: tuple[ChunkKV, ...] = ()
        self.chunk_index = 0
        self.grid = self.prompt = self.generator = None

    def prepare_caption(
        self,
        request: ViduS3AvatarBackboneRequest,
        prefill: bool,
    ) -> Tensor:
        prompt, mask = request.prompt, request.prompt_mask
        if prompt is None:
            if not prefill and mask is None:
                return self.prompt
            raise ValueError("Mini requires a prompt on prefill and whenever a mask is supplied")
        if prompt.ndim == 3 and prompt.shape[0] == 1:
            prompt = prompt[0]
        text_dim = self.c_embed.y_proj.in_features
        if prompt.ndim != 2 or prompt.shape[1] != text_dim:
            raise ValueError(f"Mini prompt must have shape [1,T,{text_dim}] or [T,{text_dim}]")
        if mask is not None:
            if mask.ndim == 2 and mask.shape[0] == 1:
                mask = mask[0]
            prompt = prompt[mask.to(device=prompt.device, dtype=torch.bool)]
        if not 0 < len(prompt) <= len(self.c_embed.y_embedding):
            raise ValueError("Prompt length is outside the checkpoint's caption capacity")
        return prompt.to(self.device, self.dtype, copy=True)

    def prepare_audio(self, request: ViduS3AvatarBackboneRequest, chunk: int) -> tuple[Tensor, Tensor]:
        features = []
        for value, channels in (
            (request.audio_ref, self.dac_channels),
            (request.speech_cond, self.speech_channels),
        ):
            if value is None or value.ndim != 3 or value.shape[:2] != (1, channels):
                raise ValueError(f"Mini requires aligned DAC and Wav2Vec features shaped [1,{channels},T]")
            features.append(value[0].T)
        dac, speech = features
        if len(dac) != len(speech):
            raise ValueError("DAC and Wav2Vec must be aligned to the same token grid")
        count = HEAD_AUDIO if chunk == 0 else BODY_AUDIO
        if len(dac) != count:
            start = 0 if chunk == 0 else HEAD_AUDIO + (chunk - 1) * BODY_AUDIO
            if (len(dac) - HEAD_AUDIO) % BODY_AUDIO or len(dac) < start + count:
                raise ValueError(f"Chunk {chunk} needs {count} audio tokens or an aligned 8+25N timeline")
            dac, speech = dac[start : start + count], speech[start : start + count]
        dac = dac.to(self.device, self.dtype)
        return dac, torch.cat((dac, speech.to(self.device, self.dtype)), dim=-1)


class KV(NamedTuple):
    key: Tensor
    value: Tensor


class ChunkKV(NamedTuple):
    video: list[KV | None]
    audio: list[KV | None]


class Conditions(NamedTuple):
    reference: KV | None
    audio: KV
    caption: KV
    history: KV | None = None


class DenseAttention(nn.Module):
    def __init__(
        self,
        hidden: int,
        heads: int,
        *,
        avatar: bool,
        last: bool,
        quantized: bool,
        dtype: torch.dtype,
        cp_group=None,
        reference_embeddings: int = 0,
    ):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        self.cp_group = cp_group
        self.local_heads = heads // (dist.get_world_size(cp_group) if cp_group is not None else 1)
        self.head_start = self.local_heads * (dist.get_rank(cp_group) if cp_group is not None else 0)
        linear = Int8Linear if quantized else nn.Linear
        self.x_qkv = linear(hidden, 3 * hidden, bias=False, dtype=dtype)
        if avatar:
            self.a_qkv = linear(hidden, 3 * hidden, bias=False, dtype=dtype)
        self.c_qkv = nn.Linear(hidden, 3 * hidden, bias=False, dtype=dtype)
        self.q_layernorm, self.k_layernorm = (
            RMSNorm(self.head_dim, dtype=dtype),
            RMSNorm(self.head_dim, dtype=dtype),
        )
        if avatar:
            self.a_q_layernorm, self.a_k_layernorm = (
                RMSNorm(self.head_dim, dtype=dtype),
                RMSNorm(self.head_dim, dtype=dtype),
            )
        self.c_q_layernorm, self.c_k_layernorm = (
            RMSNorm(self.head_dim, dtype=dtype),
            RMSNorm(self.head_dim, dtype=dtype),
        )
        self.x_proj = linear(hidden, hidden, bias=False, dtype=dtype)
        if avatar:
            self.a_proj = linear(hidden, hidden, bias=False, dtype=dtype)
        self.c_proj = None if last else nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        self.r_embed = (
            nn.Embedding(reference_embeddings, self.head_dim, dtype=dtype) if reference_embeddings else None
        )

    @staticmethod
    def attend(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """SDPA over ``[batch, tokens, heads, head_dim]``.

        The call sites pass the checkpoint layout ``[tokens, heads, head_dim]``
        with an added batch axis.  ``F.scaled_dot_product_attention`` expects
        ``[batch, heads, tokens, head_dim]``, so the two middle axes are
        swapped here and swapped back on the result.
        """
        out = vidu_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return out.transpose(1, 2)

    def prepare_conditions(
        self,
        caption,
        audio,
        reference,
        history,
        audio_rope,
        history_rope,
        ref_rope,
        reference_ids,
        caption_counts,
    ):
        shape = (self.heads, 3, self.head_dim)
        runner = self.vidu_runner
        fast = runner.active
        layer = self.vidu_layer
        if fast and layer in runner.cond_cache:
            ck, cv = runner.cond_cache[layer]
            caption_out = None
        else:
            cqkv = sequence_to_heads(self.c_qkv(caption).unflatten(-1, shape), caption_counts, self.cp_group)
            cq, ck, cv = cqkv.unbind(-2)
            cq, ck, cv = self.c_q_layernorm(cq), self.c_k_layernorm(ck), cv.contiguous()
            caption_out = None
            if self.c_proj is not None:
                out = self.attend(cq[None], ck[None], cv[None])[0]
                caption_out = self.c_proj(heads_to_sequence(out, caption_counts, self.cp_group).flatten(1))

            if fast:
                runner.cond_cache[layer] = (ck, cv)
        audio_counts = sequence_counts(audio_rope.tokens, self.cp_group)
        aqkv = sequence_to_heads(self.a_qkv(audio).unflatten(-1, shape), audio_counts, self.cp_group)
        aq, ak, av = aqkv.unbind(-2)
        aq, ak, av = self.a_q_layernorm(aq), self.a_k_layernorm(ak), av.contiguous()
        raw_audio = KV(ak, av)
        if fast:
            oq, ok = torch.empty_like(aq), torch.empty_like(ak)
            runner.rotors["aud"]((aq, ak), oq, ok, runner.zero, 1)
            audio_kv = KV(ok, av)
            hk = torch.cat([part.key for part in history])
            hist = torch.empty_like(hk)
            runner.rotors["past"]((hk,), hist, hist, runner.zero, 0)
            keys = torch.cat((hist, ok, ck))
            vs = [part.value for part in history]
            values = torch.cat((*vs, av, cv))
            import torch_npu

            out = torch_npu.npu_fusion_attention(
                oq,
                keys,
                values,
                32,
                "TND",
                scale=128**-0.5,
                pre_tockens=2147483647,
                next_tockens=2147483647,
                sparse_mode=0,
                atten_mask=None,
                actual_seq_qlen=(len(oq),),
                actual_seq_kvlen=(len(keys),),
                sync=True,
            )[0]
        else:
            aq, ak = audio_rope(aq), audio_rope(ak)
            audio_kv = KV(ak, av)
            keys, values = [ak, ck], [av, cv]
            if history:
                hk, hv = (torch.cat(parts) for parts in zip(*history))
                keys.insert(0, history_rope(hk))
                values.insert(0, hv)
            out = self.attend(aq[None], torch.cat(keys)[None], torch.cat(values)[None])[0]
        audio_out = self.a_proj(heads_to_sequence(out, audio_counts, self.cp_group).flatten(1))

        reference_out, ref_kv = None, None
        if reference is not None:
            ref_counts = sequence_counts(ref_rope.cos.shape[0], self.cp_group)
            rqkv = sequence_to_heads(self.x_qkv(reference).unflatten(-1, shape), ref_counts, self.cp_group)
            rq, rk, rv = rqkv.unbind(-2)
            rq = apply_rotary(self.q_layernorm(rq), ref_rope)
            rk, rv = apply_rotary(self.k_layernorm(rk), ref_rope), rv.contiguous()
            if self.r_embed is not None:
                identity = self.r_embed(reference_ids).unsqueeze(1)
                rq, rk = rq + identity, rk + identity
            ref_kv = KV(rk, rv)
            out = self.attend(rq[None], rk[None], rv[None])[0]
            reference_out = self.x_proj(heads_to_sequence(out, ref_counts, self.cp_group).flatten(1))
        return (
            caption_out,
            audio_out,
            reference_out,
            Conditions(ref_kv, audio_kv, KV(ck, cv)),
            raw_audio,
        )

    def forward(self, video, conditions: Conditions, video_rope):
        counts = sequence_counts(video_rope.tokens, self.cp_group)
        qkv = self.x_qkv(video).unflatten(-1, (self.heads, 3, self.head_dim))
        if self.vidu_runner.active:
            assert self.cp_group is None
            q, k, v = self.vidu_runner.split(qkv)
        else:
            q, k, v = sequence_to_heads(qkv, counts, self.cp_group).unbind(-2)
        q, k, v = self.q_layernorm(q), self.k_layernorm(k), v.contiguous()
        current = KV(k, v)
        if self.vidu_runner.active:
            out = self.vidu_runner.fused(self.vidu_layer, q, k, v, conditions)
            return self.x_proj(out.flatten(1)), current
        q, k = video_rope(q), video_rope(k)
        identity = None if self.r_embed is None else self.r_embed.weight[0]
        if identity is not None:
            q, k = q + identity, k + identity
        keys, values = [], []
        if conditions.reference is not None:
            keys.append(conditions.reference.key)
            values.append(conditions.reference.value)
        if conditions.history is not None:
            keys.append(conditions.history.key)
            values.append(conditions.history.value)
        keys.extend((k, conditions.audio.key, conditions.caption.key))
        values.extend((v, conditions.audio.value, conditions.caption.value))
        import mindiesd

        out = mindiesd.attention_forward(
            q[None],
            torch.cat(keys)[None],
            torch.cat(values)[None],
            scale=128**-0.5,
            opt_mode="manual",
            op_type="fused_attn_score",
            layout="BSND",
        )[0]
        return self.x_proj(heads_to_sequence(out, counts, self.cp_group).flatten(1)), current


class DenseBlock(ViduS3BackboneBlock):
    def __init__(
        self,
        hidden: int,
        heads: int,
        ffn: int,
        *,
        avatar: bool,
        last: bool,
        quantized: bool,
        dtype: torch.dtype,
        cp_group=None,
        tp_group=None,
        reference_embeddings: int = 0,
    ):
        super().__init__()
        self.avatar = avatar
        self.self_attention = DenseAttention(
            hidden,
            heads,
            avatar=avatar,
            last=last,
            quantized=quantized,
            dtype=dtype,
            cp_group=cp_group,
            reference_embeddings=reference_embeddings,
        )
        self.x_adamod = AdaLN(hidden, fp32_silu=avatar, dtype=dtype)
        if avatar:
            self.a_adamod = AdaLN(hidden, fp32_silu=avatar, dtype=dtype)
        self.c_adamod = AdaLN(hidden, fp32_silu=avatar, dtype=dtype)
        self.x_mlp = GatedMLP(hidden, ffn, quantized=quantized, dtype=dtype, tp_group=tp_group)
        if avatar:
            self.a_mlp = GatedMLP(hidden, ffn, quantized=quantized, dtype=dtype, tp_group=tp_group)
        self.c_mlp = None if last else GatedMLP(hidden, ffn, quantized=quantized, dtype=dtype, tp_group=tp_group)
        self.norm = RMSNorm(hidden, affine=False)

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        self.register_buffer(
            "x_modulation",
            torch.stack([torch.cat(self.x_adamod(time), dim=0) for time in embeddings]),
            persistent=False,
        )
        if self.avatar:
            self.register_buffer(
                "a_modulation",
                torch.cat(self.a_adamod(embeddings[0]), dim=0),
                persistent=False,
            )
            self.a_adamod = None
        self.register_buffer(
            "c_modulation",
            torch.cat(self.c_adamod(embeddings[0]), dim=0),
            persistent=False,
        )
        self.x_adamod = self.c_adamod = None

    def prepare_conditions(
        self,
        caption,
        audio,
        reference,
        history,
        audio_rope,
        history_rope,
        ref_rope,
        reference_ids,
        caption_counts,
    ):
        cs, cg, cms, cmg = self.c_modulation.unbind(0)
        audio_attn_scale, ag, ams, amg = self.a_modulation.unbind(0)
        reference_input = None
        if reference is not None:
            rs, rg, rms, rmg = self.x_modulation[0].unbind(0)
            reference_input = self.norm(reference) * rs
        cx, ax, rx, conditions, raw_audio = self.self_attention.prepare_conditions(
            None if caption is None else self.norm(caption) * cs,
            self.norm(audio) * audio_attn_scale,
            reference_input,
            history,
            audio_rope,
            history_rope,
            ref_rope,
            reference_ids,
            caption_counts,
        )
        if self.c_mlp is not None and cx is not None:
            caption = caption + self.norm(cx) * cg
            caption = caption + self.norm(self.c_mlp(self.norm(caption) * cms)) * cmg
        audio = audio + self.norm(ax) * ag
        audio = audio + self.norm(self.a_mlp(self.norm(audio) * ams)) * amg
        if reference is not None:
            reference = reference + self.norm(rx) * rg
            reference = reference + self.norm(self.x_mlp(self.norm(reference) * rms)) * rmg
        return caption, audio, reference, conditions, raw_audio

    def forward_avatar(self, video, step: int, conditions, video_rope):
        scale, gate, mlp_scale, mlp_gate = self.x_modulation[step].unbind(0)
        attended, kv = self.self_attention(self.norm(video) * scale, conditions, video_rope)
        video = video + self.norm(attended) * gate
        video = video + self.norm(self.x_mlp(self.norm(video) * mlp_scale)) * mlp_gate
        return video, kv


class FinalLayer(nn.Module):
    def __init__(self, hidden: int, video_channels: int, *, dtype: torch.dtype):
        super().__init__()
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden, dtype=dtype))
        self.linear = nn.Linear(hidden, video_channels, dtype=dtype)
        self.norm = RMSNorm(hidden, affine=False)

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        self.register_buffer(
            "scale",
            torch.cat([1 + self.adaln_modulation(time) for time in embeddings]),
            persistent=False,
        )
        self.adaln_modulation = None

    def forward(self, video: Tensor, step: int) -> Tensor:
        return self.linear(self.norm(video) * self.scale[step])
