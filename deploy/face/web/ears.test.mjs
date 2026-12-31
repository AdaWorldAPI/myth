// node --test
import assert from 'node:assert/strict';
import test from 'node:test';
import { Cutter, ears, FRAME } from './ears.js';

/// Sound of this loudness for so many frames: a voice, or a room.
let phase = 0;
const sound = (loud, frames) => Array.from({ length: frames }, () => Float32Array.from({ length: FRAME }, () => loud * Math.SQRT2 * Math.sin(phase++ * 0.3)));

/// All that is taken for something said, in frames.
function cuts(...parts) {
    const cutter = new Cutter();
    return parts.flat().map((f) => cutter.hears(f)).filter(Boolean).map((s) => s.length / FRAME);
}
const [room, pause, word] = [sound(0.003, 60), sound(0.003, 40), sound(0.05, 30)];

test('what is said comes whole, with its soft beginning, once it is over', () => {
    const cutter = new Cutter();
    assert.ok(room.every((f) => !cutter.hears(f) && !cutter.speaking));
    assert.ok(word.every((f) => !cutter.hears(f)) && cutter.speaking);
    const said = pause.map((f) => cutter.hears(f)).filter(Boolean);
    assert.equal(said.length, 1);
    assert.equal(said[0].length, (10 + 30 + 22) * FRAME);
    assert.ok(!cutter.speaking);
});

test('two sentences are two, and a short stop within one ends nothing', () => {
    assert.equal(cuts(room, word, pause, word, pause).length, 2);
    assert.equal(cuts(room, word, sound(0.003, 15), word, pause).length, 1);
});

test('a room is not a voice, quiet or loud, nor is a click', () => {
    assert.deepEqual(cuts(sound(0.003, 500)), []);
    assert.deepEqual(cuts(sound(0.02, 500)), []);
    assert.deepEqual(cuts(room, sound(0.3, 4), pause), []);
});

test('a voice is heard in a loud room too', () => {
    assert.equal(cuts(sound(0.02, 1500), sound(0.12, 30), sound(0.02, 40)).length, 1);
});

test('a room that gets loud is taken for a voice only until it is known', () => {
    const cutter = new Cutter();
    sound(0.05, 1500).forEach((f) => cutter.hears(f));
    assert.ok(!cutter.speaking);
    const said = [...sound(0.3, 30), ...sound(0.05, 40)].map((f) => cutter.hears(f)).filter(Boolean);
    assert.deepEqual(said.map((s) => s.length / FRAME), [10 + 30 + 22]);
});

test('somebody who does not stop is written down in pieces of 20 seconds', () => {
    const pieces = cuts(room, Array.from({ length: 30 }, () => [...sound(0.05, 40), ...sound(0.003, 5)]).flat());
    assert.deepEqual(pieces, [620, 620]);
});

test('beside a voice the room is no voice, so a sentence ends', () => {
    const cutter = new Cutter();
    const restless = Array.from({ length: 12 }, () => [...sound(0.008, 8), ...sound(0.002, 6)]).flat();
    [...room, ...sound(0.06, 30)].forEach((f) => cutter.hears(f));
    assert.ok(restless.findIndex((f) => cutter.hears(f)) < 30);
});

test('a responder that hears gets the sound, and nothing while the page speaks', async () => {
    const [taps, states, out] = [[], [], []];
    Object.defineProperty(globalThis, 'navigator', { value: { mediaDevices: { getUserMedia: async () => ({ getTracks: () => [] }) } }, configurable: true });
    globalThis.Worker = class { constructor() { assert.fail('no model is needed here'); } };
    globalThis.AudioContext = class {
        audioWorklet = { addModule: async () => {} };
        createMediaStreamSource = () => ({ connect() {} });
        async resume() {}
        close() {}
    };
    globalThis.AudioWorkletNode = class {
        port = {};
        constructor() { taps.push(this.port); }
    };
    let [deaf, there] = [false, true];
    const far = { sound: (s) => there && out.push(s.length) > 0, quiet: () => out.push('quiet') };
    const hearing = ears((s) => states.push(s), () => assert.fail('it tells that itself'), () => deaf, () => far);
    await hearing.start();
    const comes = (n) => sound(0.001, n).forEach((data) => taps[0].onmessage({ data }));
    comes(5);
    deaf = true;
    comes(5);
    deaf = false;
    comes(1);
    assert.deepEqual(out, [2 * FRAME, 2 * FRAME, 'quiet'], 'a whisper is sent like all else; half of two is not kept');
    there = false;
    comes(4);
    there = true;
    comes(2);
    assert.deepEqual(states, ['loading', 'listening', 'lost', 'listening']);
    hearing.stop();
    comes(2);
    assert.equal(out.length, 4);
});

test('what was forgotten is not heard later', () => {
    const cutter = new Cutter();
    [...room, ...word].forEach((f) => cutter.hears(f));
    cutter.forget();
    assert.ok(pause.every((f) => !cutter.hears(f)));
});

test('stopped and started again while the model loads, there is one model and it is heard', async () => {
    const [workers, taps, heard] = [[], [], []];
    const now = { mediaDevices: { getUserMedia: async () => ({ getTracks: () => [] }) } };
    Object.defineProperty(globalThis, 'navigator', { value: now, configurable: true });
    globalThis.Worker = class {
        constructor() { workers.push(this); }
        terminate() {}
        postMessage({ of }) { this.onmessage({ data: { text: 'hello', of } }); }
    };
    globalThis.AudioContext = class {
        audioWorklet = { addModule: async () => {} };
        createMediaStreamSource = () => ({ connect() {} });
        async resume() {}
        close() {}
    };
    globalThis.AudioWorkletNode = class {
        port = {};
        constructor() { taps.push(this.port); }
    };
    const settle = () => new Promise((done) => setTimeout(done, 5));
    const hearing = ears(() => {}, (text) => heard.push(text));
    hearing.start();
    await settle();
    hearing.stop();
    hearing.start();
    await settle();
    // Whichever loads first, the others come later.
    for (const worker of workers.toReversed()) {
        worker.onmessage({ data: { ready: true } });
        await settle();
    }
    assert.deepEqual([workers.length, taps.length], [1, 1]);
    for (const data of [...room, ...word, ...pause]) taps[0].onmessage({ data });
    assert.deepEqual(heard, ['hello']);
    // One that did not load is asked for again.
    const again = ears(() => {}, () => {});
    again.start();
    await settle();
    workers[1].onmessage({ data: { error: 'no' } });
    await settle();
    again.start();
    await settle();
    assert.equal(workers.length, 3);
});
