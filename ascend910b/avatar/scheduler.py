"""Embedded SGLang Diffusion scheduler. No HTTP, ZMQ services or child workers."""

import time
from collections import deque

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.managers.scheduler import (
    BatchAdmissionController,
    OutputBatch,
    Req,
    Scheduler,
)


class AvatarConfig:
    def supports_dynamic_batching(self):
        return True

    def supports_batching_image_conditioning(self):
        return True

    def supports_sequential_multi_output_inference(self):
        return False

    def supports_sequential_dit_inference(self):
        return False

    def supports_native_grouped_requests(self):
        return True

    def estimate_request_cost(self, r):
        return r.width * r.height * r.num_frames * r.num_inference_steps

    def supports_dynamic_batching_for_request(self, r):
        return (r.width, r.height, r.num_inference_steps) == (256, 512, 3) and r.num_frames % 12 == 1


class Args:
    pipeline_config = AvatarConfig()
    batching_mode = "dynamic"
    batching_config = None
    model_path = "Vidu-S3/Avatar-Mini-256x512"

    def has_layerwise_offload_components(self):
        return False


class LocalScheduler(Scheduler):
    """Use SGLang's admission, compatibility, grouped dispatch and result split in process."""

    def __init__(self, worker):
        cap, delay = 1, 0.0
        a = self.server_args = Args()
        a.batching_max_size = self._batching_max_size = cap
        a.batching_delay_ms = delay
        self._batching_delay_s = delay / 1000.0
        self._batch_admission = BatchAdmissionController(a, gpu_id=0)
        self.worker = worker
        self.metrics = None
        self._async_output_save = self._batch_metrics_enabled = False
        self.waiting_queue = deque()
        self.dispatches = []
        self.request_handlers = {Req: self._handle_generation}

    def submit(self, seed, ident, inputs):
        sp = SamplingParams(
            prompt=inputs["prompt_name"],
            request_id=ident,
            width=256,
            height=512,
            num_frames=1 + 12 * self.worker.chunks,
            num_inference_steps=3,
            fps=24,
            seed=seed,
            num_outputs_per_prompt=1,
        )
        req = Req(sampling_params=sp)
        req.extra["avatar_inputs"] = inputs
        self.waiting_queue.append((ident.encode(), req, time.monotonic()))

    def drain(self):
        results = {}
        while self.waiting_queue:
            batch = self.get_next_batch_to_run()
            if not batch:
                time.sleep(0.0001)
                continue
            self.dispatches.append([r.request_id for _, r in batch])
            out = self._dispatch_items(batch)
            if isinstance(out, OutputBatch):
                out = [out]
            assert len(out) == len(batch)
            for (ident, req), item in zip(batch, out):
                if item.error:
                    raise RuntimeError(item.error)
                results[ident.decode()] = item.output[0]
        return results
