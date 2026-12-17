// The inference worker of the face witness: the same wasm module as the
// page. Its start function sees a worker scope, installs the message handler
// and posts { type: 'ready' }.
import init from './pkg/face_landmarker_witness.js';

init().catch((e) => {
    self.postMessage({ type: 'error', id: 0, message: 'worker failed to load: ' + e });
});
