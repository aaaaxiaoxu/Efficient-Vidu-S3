"""Replay only the fixed-layout video forward; each new causal window is staged first."""

from collections import Counter
from typing import NamedTuple

import torch


class Entry(NamedTuple):
    layout: tuple
    graph: torch.cuda.CUDAGraph
    video: torch.Tensor
    phases: tuple
    output: tuple
    executable: int


class AvatarVideoGraph:
    def __init__(self, model, kv, launch):
        self.model, self.kv = model, kv
        self.forward = model.forward
        self.launch = launch
        self.attention = tuple(block.self_attention for block in model.vidu_blocks)
        self.enabled = False
        self.entries = {}
        self.calls = Counter()
        model.forward = self

    def __call__(self, video, step, conditions, cache, video_rope, history_rope, *, write):
        window = self.model.sink_chunks + self.model.window_chunks
        if not (self.enabled and self.model.chunk_index > window and len(cache) == window
                and step in (1, 2) and self.model.cp_group is None):
            return self.forward(video, step, conditions, cache, video_rope, history_rope, write=write)

        stage = {
            layer: self.kv.stage(layer, video, cond, [chunk.video[i] for chunk in cache], video_rope, history_rope)
            for i, (layer, cond) in enumerate(zip(self.attention, conditions, strict=True))
        }
        layout = (video.shape, video.dtype, video_rope.cos.shape, video_rope.widths, write,
                  tuple((k.data_ptr(), v.data_ptr(), k.shape, past) for k, v, past in stage.values()))
        item = self.entries.get(step)
        if item is not None and item.layout != layout:
            self.calls["layout_miss"] += 1
            return self.forward(video, step, conditions, cache, video_rope, history_rope, write=write)
        if item is None:
            fixed = torch.empty_like(video)
            cos, sin, widths = video_rope
            phases = type(video_rope)(cos.clone(), sin.clone(), widths)
            fixed.copy_(video)
            graph = torch.cuda.CUDAGraph()
            self.kv.graph_staged = stage
            try:
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    output = self.forward(fixed, step, conditions, cache, phases, history_rope, write=write)
                finally:
                    graph.capture_end()
            finally:
                self.kv.graph_staged = None
            item = self.entries[step] = Entry(layout, graph, fixed, phases, output, graph.raw_cuda_graph_exec())
            self.calls["captures"] += 1
        else:
            item.video.copy_(video)
            item.phases.cos.copy_(video_rope.cos)
            item.phases.sin.copy_(video_rope.sin)
        # The captured forward contains no random ops; the seeded noise is prepared outside it.
        self.launch(item.executable)
        self.calls["replays"] += 1
        velocity, current = item.output
        # A future replay overwrites the graph outputs, but not the causal window.
        return velocity, [type(kv)(kv.key.clone(), kv.value.clone()) for kv in current] if write else []
