// Capture 100 ms of mono audio per WebSocket message.
class PCM16 extends AudioWorkletProcessor {
  samples = new Int16Array(sampleRate / 10)
  length = 0
  process(inputs) {
    const input = inputs[0]?.[0]
    if (input) {
      for (const value of input) {
        this.samples[this.length++] = Math.round(Math.min(1, Math.max(-1, value)) * 32767)
        if (this.length === this.samples.length) {
          this.port.postMessage(this.samples.buffer, [this.samples.buffer])
          this.samples = new Int16Array(sampleRate / 10)
          this.length = 0
        }
      }
    }
    return true
  }
}
registerProcessor('studio-pcm16', PCM16)
