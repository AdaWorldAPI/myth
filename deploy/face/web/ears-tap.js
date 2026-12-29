// Hands the sound of the microphone to the page, 512 samples at a time.
registerProcessor('tap', class extends AudioWorkletProcessor {
    #frame = new Float32Array(512);
    #filled = 0;
    process([[sound]]) {
        for (const v of sound ?? []) {
            this.#frame[this.#filled++] = v;
            if (this.#filled === this.#frame.length) {
                this.port.postMessage(this.#frame, [this.#frame.buffer]);
                [this.#frame, this.#filled] = [new Float32Array(512), 0];
            }
        }
        return true;
    }
});
