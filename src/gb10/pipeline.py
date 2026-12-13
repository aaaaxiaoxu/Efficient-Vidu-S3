"""Batch-one Avatar Mini generation on the GB10 compute, decode and restore streams."""

import torch

from run_avatar_gb10 import BODY_AUDIO_TOKENS, CHUNK_SAMPLES, FPS, HEAD_AUDIO_TOKENS, HEAD_SAMPLES


def prepare_audio(weights, driver):
    """Precompute the same rolling DAC/Wav2Vec2 conditions used by the streaming worker."""
    from engine.audio_vae import DacAudioVAE
    from engine.wav2vec import Wav2Vec2Encoder

    dac = DacAudioVAE(str(weights / "vidu/audio_vae"), device="cuda", dtype="bf16")
    wav = Wav2Vec2Encoder(str(weights / "wav2vec2"), device="cuda", dtype="bf16")
    stride = dac.downsampling_ratio
    if dac.sample_rate != 48000 or stride != 960:
        raise ValueError("Expected a 48 kHz DAC with 960-sample stride")
    lookahead = 5 * stride
    history_size = 3 * CHUNK_SAMPLES + HEAD_SAMPLES
    history = torch.zeros(1, 2, HEAD_SAMPLES)
    audio = torch.from_numpy(driver).view(1, 1, -1).expand(1, 2, -1)
    head = torch.cat((history, audio[..., :lookahead]), dim=-1)
    prefill = dac.encode(history), wav.encode(head)[:, :HEAD_AUDIO_TOKENS].transpose(1, 2)
    blocks = []
    for offset in range(0, len(driver), CHUNK_SAMPLES):
        x = audio[..., offset:offset + CHUNK_SAMPLES + lookahead]
        overlap = lookahead if offset else 0
        start = overlap // stride
        left = history[..., history.shape[-1] - overlap:]
        tokens = dac.encode(torch.cat((left, x), -1))[..., start:start + BODY_AUDIO_TOKENS]
        context = torch.cat((history, x), -1)
        start = round(history.shape[-1] / stride)
        speech = wav.encode(context)[:, start:start + BODY_AUDIO_TOKENS].transpose(1, 2)
        if tokens.shape[-1] != BODY_AUDIO_TOKENS or speech.shape[-1] != BODY_AUDIO_TOKENS:
            raise RuntimeError("Audio features did not cover a full chunk")
        blocks.append((tokens.contiguous().clone(), speech.contiguous().clone()))
        end = history.shape[-1] + CHUNK_SAMPLES
        history = context[..., max(0, end - history_size):end].clone()
    return prefill, blocks
