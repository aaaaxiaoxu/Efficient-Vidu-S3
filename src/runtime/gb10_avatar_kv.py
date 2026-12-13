"""Keep each Avatar attention layer's packed K/V once per causal body chunk."""

from collections import Counter

import torch
from torch.nn import functional as F


class PackedAvatarKV:
    def __init__(self):
        from engine.transformer.modules.dense import (
            Conditions, DenseAttention, DenseBlock, KV, RMSNorm, apply_rotary, sage_attention,
        )

        original = DenseAttention.forward
        ops = torch.ops.gb10_w8a8
        native = ops.pack_video_kv
        self.enabled = False
        self.fast_norm = False
        self.turbo = False
        self.fuse = False
        self.norm_scale = None
        self.reserve = None
        self.graph_staged = None
        self.layers = {}
        self.caption = {}
        self.calls = Counter()

        def forward(layer, video, conditions, history, video_rope, history_rope):
            if not self.enabled or layer.cp_group is not None or layer.head_dim != 128:
                return original(layer, video, conditions, history, video_rope, history_rope)

            q, k, v = layer.x_qkv(video).unflatten(-1, (layer.heads, 3, 128)).unbind(-2)
            q, k, v = layer.q_layernorm(q), layer.k_layernorm(k), v.contiguous()
            identity = None if layer.r_embed is None else layer.r_embed.weight[0]
            if self.fuse:
                q = ops.query_rope(q.contiguous(), video_rope.cos, video_rope.sin, identity)
            else:
                q = apply_rotary(q, video_rope)
                if identity is not None:
                    q = q + identity

            key, value, past = (self.stage(layer, video, conditions, history, video_rope, history_rope)
                                if self.graph_staged is None else self.graph_staged[layer])
            native(key, value, [k], [v], video_rope.cos, video_rope.sin, past, identity)
            out = sage_attention(q[None], key[None], value[None])[0]
            return layer.x_proj(out.flatten(1)), KV(k, v)

        DenseAttention.forward = forward
        original_conditions = DenseBlock.prepare_conditions

        def prepare(layer, caption, audio, reference, history, audio_rope, history_rope,
                    ref_rope, reference_ids, caption_counts):
            if not self.turbo or reference is not None or layer.self_attention.cp_group is not None:
                return original_conditions(layer, caption, audio, reference, history, audio_rope, history_rope,
                                           ref_rope, reference_ids, caption_counts)
            saved = self.caption.get(layer)
            if saved is None:
                result = original_conditions(layer, caption, audio, reference, history, audio_rope, history_rope,
                                             ref_rope, reference_ids, caption_counts)
                self.caption[layer] = (result[0], result[3].caption)
                return result

            # In Mini Avatar, the caption branch attends only to itself and is fixed for the request.
            caption, ck = saved
            a = layer.self_attention
            aas, ag, ams, amg = layer.a_modulation.unbind(0)
            q, k, v = a.a_qkv(layer.norm(audio) * aas).unflatten(-1, (a.heads, 3, a.head_dim)).unbind(-2)
            q, k, v = a.a_q_layernorm(q), a.a_k_layernorm(k), v.contiguous()
            raw = KV(k, v)
            q, k = apply_rotary(q, audio_rope), apply_rotary(k, audio_rope)
            keys, values = [k, ck.key], [v, ck.value]
            if history:
                hk, hv = (torch.cat(parts) for parts in zip(*history))
                keys.insert(0, apply_rotary(hk, history_rope))
                values.insert(0, hv)
            out = sage_attention(q[None], torch.cat(keys)[None], torch.cat(values)[None])[0]
            audio = audio + layer.norm(a.a_proj(out.flatten(1))) * ag
            audio = audio + layer.norm(layer.a_mlp(layer.norm(audio) * ams)) * amg
            self.calls["caption_layers_reused"] += 1
            return caption, audio, None, Conditions(None, KV(k, v), ck), raw

        DenseBlock.prepare_conditions = prepare
        original_block = DenseBlock.forward

        def block(layer, video, step, conditions, history, video_rope, history_rope):
            if not self.fuse or layer.self_attention.cp_group is not None:
                return original_block(layer, video, step, conditions, history, video_rope, history_rope)
            scale, gate, mlp_scale, mlp_gate = layer.x_modulation[step].unbind(0)
            a = self.norm_scale(video, scale) if self.norm_scale else layer.norm(video) * scale
            attended, kv = layer.self_attention(a, conditions, history, video_rope, history_rope)
            video = ops.residual(video, layer.norm(attended), gate)
            h = self.norm_scale(video, mlp_scale) if self.norm_scale else layer.norm(video) * mlp_scale
            video = ops.residual(video, layer.norm(layer.x_mlp(h)), mlp_gate)
            self.calls["residual_fused"] += 2
            return video, kv

        DenseBlock.forward = block
        original_norm = RMSNorm.forward

        def norm(layer, x):
            if self.fast_norm and x.is_cuda and x.dtype == torch.bfloat16 and (
                layer.weight is None or layer.weight.dtype == x.dtype
            ):
                # CUDA RMSNorm still accumulates in FP32 without materializing a full FP32 input.
                self.calls["bf16_rms_norm"] += 1
                return F.rms_norm(x, (x.shape[-1],), layer.weight, eps=1e-6)
            return original_norm(layer, x)

        RMSNorm.forward = norm

    def stage(self, layer, hint, conditions, history, video_rope, history_rope):
        entry = self.layers.get(layer)
        if entry is not None and entry[0] is conditions and entry[1] is video_rope:
            self.calls["reuse_static"] += 1
            total, past = entry[4:6]
            return entry[2][:total], entry[3][:total], past

        refs = conditions.reference
        reference_len = len(refs.key) if refs is not None else 0
        past = reference_len + len(history_rope.cos)
        after = past + len(video_rope.cos)
        audio_end = after + len(conditions.audio.key)
        total = audio_end + len(conditions.caption.key)
        reused = entry is not None and entry[2].shape[0] >= total
        if reused:
            key_storage, value_storage = entry[2:4]
        elif self.reserve is not None:
            key_storage, value_storage = self.reserve(layer, total, layer.heads, hint)
        else:
            key_storage = hint.new_empty((total, layer.heads, 128))
            value_storage = torch.empty_like(key_storage)
        key, value = key_storage[:total], value_storage[:total]
        if refs is not None:
            key[:reference_len].copy_(refs.key)
            value[:reference_len].copy_(refs.value)
        prefix = keep = 0
        if self.turbo and reused and refs is None and entry[0].reference is None:
            # Reuse only the prefix whose absolute RoPE positions are unchanged.
            for old, current in zip(entry[6], history):
                if old is not current:
                    break
                keep += 1
                prefix += len(current.key)
            self.calls["retained_history_tokens"] += prefix
        if keep < len(history):
            tail = history[keep:]
            identity = None if layer.r_embed is None else layer.r_embed.weight[0]
            torch.ops.gb10_w8a8.pack_video_kv(
                key, value, [part.key for part in tail], [part.value for part in tail],
                history_rope.cos[prefix:], history_rope.sin[prefix:], reference_len + prefix, identity,
            )
        key[after:audio_end].copy_(conditions.audio.key)
        value[after:audio_end].copy_(conditions.audio.value)
        if not (self.turbo and reused and entry[0].caption is conditions.caption and entry[7] == audio_end):
            key[audio_end:].copy_(conditions.caption.key)
            value[audio_end:].copy_(conditions.caption.value)
        self.layers[layer] = (conditions, video_rope, key_storage, value_storage, total, past, tuple(history), audio_end)
        self.calls["pack_static"] += 1
        return key, value, past

    def reset(self):
        self.layers.clear()
        self.caption.clear()
        self.calls.clear()
