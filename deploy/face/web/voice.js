// Plays what the responder says, one sentence after the other, and knows what the mouth
// does at each moment of it.
//
// A message, little-endian: the number below, the length of what follows in JSON (`rate`,
// and `mouth` as [ms, jaw, pursed, wide] from which moment on; `song` if it is one, its words or true), then the samples as i16.
const SOUND = 0x56494f58;

export const isSound = (data) => data instanceof ArrayBuffer && data.byteLength > 8 && new DataView(data).getUint32(0, true) === SOUND;

/// A message taken apart: `{ rate, mouth, sound, song }`.
export function sentence(data) {
    const long = new DataView(data).getUint32(4, true);
    const { rate, mouth, song = false } = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 8, long)));
    return { rate, mouth, song, // A copy, since the samples may begin at an odd byte.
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

/// A song that somebody wants to end goes on for so long, in seconds, and gets softer all the while.
export const FADES = 1.5;
/// How much of it is left so long after that.
export const left = (s) => (s <= 0 ? 1 : s >= FADES ? 0 : (1 + Math.cos((Math.PI * s) / FADES)) / 2);

/// How loud this sound is about here. Out of the loudspeaker it comes back a little later, so what was just before counts too.
export function loudAbout(sound, rate, s) {
    const part = Math.round(0.05 * rate);
    const level = (from) => Math.sqrt(sound.subarray(Math.max(0, from), Math.max(0, from + part)).reduce((sum, v) => sum + v * v, 0) / part);
    return Math.max(...[0, 1, 2, 3, 4, 5].map((k) => level(Math.round(s * rate) - k * part)));
}

/// Sound needs a tap first: `wake` is to be called in one, and `ready` once it may play.
export function voice(ready) {
    let [context, awake] = [undefined, false];
    let line = []; // what is played and what waits: { from, to, mouth } in seconds, and of a song its sound and since when it fades
    const now = () => line.find((s) => context.currentTime >= s.from && context.currentTime < s.to);
    const song = () => { const s = context && now(); return s?.sound ? s : null; };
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
            const { rate, mouth, sound, song } = sentence(data);
            const buffer = context.createBuffer(1, sound.length, rate);
            buffer.copyToChannel(sound, 0);
            line = line.filter((s) => s.to > context.currentTime);
            const from = Math.max(context.currentTime + 0.03, ...line.map((s) => s.to + 0.12));
            const source = context.createBufferSource();
            source.buffer = buffer;
            const gain = context.createGain();
            source.connect(gain).connect(context.destination);
            source.start(from);
            line.push({ from, to: from + buffer.duration, mouth, ...(song ? { song, sound, rate, source, gain, fades: Infinity } : {}) });
        },
        /// What the mouth does now, or null while nothing is said.
        mouth() {
            const s = context && now();
            if (!s) return null;
            const heard = context.currentTime - (context.outputLatency || 0);
            return lips(s.mouth, (heard - s.from) * 1000).map((v) => (s.sound ? v * left(heard - s.fades) : v));
        },
        /// The words of the song that is heard and that nobody ended yet, true if it has none, false without one.
        sings: () => { const s = song(); return s?.fades === Infinity && s.song; },
        /// How loud that song is just now, null without one.
        plays() {
            const s = song();
            return s?.fades === Infinity ? loudAbout(s.sound, s.rate, context.currentTime - s.from) : null;
        },
        /// Somebody wants the song to end: it fades. Gives whether there was one.
        fades() {
            const s = song();
            if (s?.fades !== Infinity) return false;
            s.fades = context.currentTime;
            s.gain.gain.setValueCurveAtTime(Float32Array.from({ length: 64 }, (_, i) => left((i / 63) * FADES)), s.fades, FADES);
            s.to = Math.min(s.to, s.fades + FADES);
            s.source.stop(s.to + 0.05);
            return true;
        },
        /// Whether one fades: then somebody has something to say.
        fading: () => { const s = song(); return Boolean(s) && s.fades !== Infinity; },
        /// Whether something is said or about to be; a moment longer, for the echo of the room.
        busy: () => Boolean(context) && line.some((s) => s.to + 0.35 > context.currentTime),
    };
}
