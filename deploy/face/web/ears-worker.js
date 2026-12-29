// Writes down what was said: Moonshine tiny, English. It runs beside the page, so
// the face goes on moving meanwhile. Everything comes from this site.
import { env, pipeline } from './ears/transformers.min.js';

env.allowRemoteModels = false;
env.allowLocalModels = true;
env.useBrowserCache = false; // the browser keeps files anyway
env.localModelPath = new URL('./', import.meta.url).pathname;
env.backends.onnx.wasm.wasmPaths = new URL('./ears/', import.meta.url).href;
env.backends.onnx.wasm.numThreads = 1; // more need headers that this site does not send

try {
    const write = await pipeline('automatic-speech-recognition', 'ears', { dtype: 'q8', device: 'wasm' });
    let last = Promise.resolve();
    onmessage = ({ data }) => {
        const { sound, of } = data;
        last = last.then(() => write(sound)).then(({ text }) => text.trim(), () => '').then((text) => postMessage({ text, of }));
    };
    postMessage({ ready: true });
} catch (e) {
    postMessage({ error: String(e.message ?? e) });
}
