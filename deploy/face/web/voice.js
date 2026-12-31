// Plays what the responder says, one sentence after the other, and knows what the mouth
// does at each moment of it.
//
// A message, little-endian: the number below, the length of what follows in JSON (`rate`,
// and `mouth` as [ms, jaw, pursed, wide] from which moment on), then the samples as i16.
const SOUND = 0x56494f58;

export const isSound = (data) => data instanceof ArrayBuffer && data.byteLength > 8 && new DataView(data).getUint32(0, true) === SOUND;

/// A message taken apart: `{ rate, mouth, sound }`.
export function sentence(data) {
    const long = new DataView(data).getUint32(4, true);
    const { rate, mouth } = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 8, long)));
    return { rate, mouth, // A copy, since the samples may begin at an odd byte.
        sound: Float32Array.from(new Int16Array(data.slice(8 + long, data.byteLength - (data.byteLength - 8 - long) % 2)), (v) => v / 32768) };
}

/// What the mouth does `ms` after a sentence began: `[jaw, pursed, wide]`. Lips are on their
/// way to the next sound before it is heard, and the picture takes a moment: measured, 45 were
/// 50 too few.
const EARLY_MS = 100;
export function lips(mouth, ms) {
    const next = mouth.findIndex(([from]) => from > ms + EARLY_MS);
    return (mouth[(next < 0 ? mouth.length : next) - 1] ?? [0, 0, 0, 0]).slice(1);
}

/// The face with a speaking mouth. A smile stays in it.
export function speaking(face, [jaw, pursed, wide]) {
    // An open mouth smiles less: with a full smile every vowel would show clenched teeth.
    const smile = (n) => Math.max((0.75 - 0.6 * Math.min(1, 3 * jaw)) * (face[n] ?? 0), 0.7 * wide);
    return {
        ...face, jawOpen: jaw, mouthGap: 0.42 * jaw, mouthPucker: pursed, mouthRollLower: 0, mouthRollUpper: 0,
        mouthSmileLeft: smile('mouthSmileLeft'), mouthSmileRight: smile('mouthSmileRight'),
        mouthUpperUpLeft: 0, mouthUpperUpRight: 0,
    };
}

/// Sound needs a tap first: `wake` is to be called in one, and `ready` once it may play.
export function voice(ready) {
    let [context, awake] = [undefined, false];
    let line = []; // what is played and what waits: { from, to, mouth } in seconds
    const now = () => line.find((s) => context.currentTime >= s.from && context.currentTime < s.to);
    return {
        wake() {
            context ??= new AudioContext();
            // A telephone call or a lost pair of headphones may stop it at any time.
            if (awake && context.state === 'running') return;
            context.resume().then(() => {
                if (!awake) ready();
                awake = true;
            }, () => {});
        },
        /// Another sentence, after all that wait.
        play(data) {
            if (!awake) return;
            const { rate, mouth, sound } = sentence(data);
            const buffer = context.createBuffer(1, sound.length, rate);
            buffer.copyToChannel(sound, 0);
            line = line.filter((s) => s.to > context.currentTime);
            const from = Math.max(context.currentTime + 0.03, ...line.map((s) => s.to + 0.12));
            const source = context.createBufferSource();
            source.buffer = buffer;
            source.connect(context.destination);
            source.start(from);
            line.push({ from, to: from + buffer.duration, mouth });
        },
        /// What the mouth does now, or null while nothing is said.
        mouth() {
            const s = context && now();
            return s ? lips(s.mouth, (context.currentTime - (context.outputLatency || 0) - s.from) * 1000) : null;
        },
        /// Whether something is said or about to be; a moment longer, for the echo of the room.
        busy: () => Boolean(context) && line.some((s) => s.to + 0.35 > context.currentTime),
    };
}
