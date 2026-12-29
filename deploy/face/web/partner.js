// Somebody who answers a face with a face of their own. The readings go to one
// address, a frame a message; what comes back is shown instead of a copy.
//
// Little-endian. There: 52 scores as f32 in the landmarker's order and one byte
// for where the eyes look (0 not known, 1 at the place looked at during the tap,
// 3 away); nothing for nobody in view. Back: 52 scores and the width of the pupils, all f32.
//
// The key is in the fragment of the page's address, which no browser sends to a
// server, and goes out only as a subprotocol to that one address.
const CHANNELS = 52;

/// How far the mouth is open at a score of `jawOpen`, as read on the pictures:
/// 0.07 on the one with parted lips, 0.87 on the one with the jaw dropped.
const gap = (jaw) => (jaw < 0.07 ? jaw * 1.6 : 0.112 + (jaw - 0.07) * 0.56);

const AGAIN_MS = 3000;

/// What a key looks like. Anything else would make the browser refuse the
/// connection with an exception.
const KEY = /^[A-Za-z0-9_-]{24,}$/;

export function meet(address, says) {
    const key = new URLSearchParams(location.hash.slice(1)).get('partner');
    if (!address || !key) return null;
    if (!KEY.test(key)) {
        says('The camera picture stays in your browser. The key in the address is not one, so the page only mirrors.');
        return null;
    }
    says(`The camera picture stays in your browser. How your face moves, 52 numbers a frame, goes to ${new URL(address).host}, because you opened the page with its key.`);
    let socket;
    let answer = null;
    let names = [];
    let sent;
    const open = () => {
        socket = new WebSocket(address, ['face', key]);
        socket.binaryType = 'arraybuffer';
        socket.onmessage = ({ data }) => {
            const face = new Float32Array(data);
            if (face.length !== CHANNELS + 1 || !names.length) return;
            answer = Object.fromEntries(names.map((name, i) => [name, face[i]]));
            answer.mouthGap = gap(answer.jawOpen);
        };
        // Gone: the page mirrors until they are back.
        socket.onclose = () => { answer = null; sent = undefined; setTimeout(open, AGAIN_MS); };
    };
    open();
    return {
        answers: () => answer,
        sees(scores) {
            if (scores === sent || socket.readyState !== WebSocket.OPEN) return;
            sent = scores;
            if (!scores) return socket.send(new ArrayBuffer(0));
            names = Object.keys(scores).slice(0, CHANNELS);
            const message = new DataView(new ArrayBuffer(CHANNELS * 4 + 1));
            names.forEach((name, i) => message.setFloat32(i * 4, scores[name], true));
            message.setUint8(CHANNELS * 4, scores.gaze ?? 0);
            socket.send(message);
        },
    };
}
