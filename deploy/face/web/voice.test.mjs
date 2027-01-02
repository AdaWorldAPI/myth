// node --test
import assert from 'node:assert/strict';
import test from 'node:test';
import { FADES, isSound, left, lips, loudAbout, sentence, speaking, voice } from './voice.js';

test('a sentence is taken apart, and a face is no sound', () => {
    const head = new TextEncoder().encode('{"rate":24000,"mouth":[[0,0,0,0],[180,0.5,0,0.1]]}  '.slice(0, 50));
    const data = new ArrayBuffer(8 + head.length + 4);
    const view = new DataView(data);
    view.setUint32(0, 0x56494f58, true);
    view.setUint32(4, head.length, true);
    new Uint8Array(data).set(head, 8);
    view.setInt16(8 + head.length, 16384, true);
    view.setInt16(10 + head.length, -32768, true);
    assert.ok(isSound(data) && !isSound(new Float32Array(70).buffer) && !isSound('1'));
    const s = sentence(data);
    assert.deepEqual([s.rate, [...s.sound]], [24000, [0.5, -1]]);
    assert.deepEqual([lips(s.mouth, 0), lips(s.mouth, 100), lips(s.mouth, 9999)], [[0, 0, 0], [0.5, 0, 0.1], [0.5, 0, 0.1]]);
    assert.deepEqual(lips([], 5), [0, 0, 0]);
});

test('it plays whatever length the text before the samples has', () => {
    for (const more of ['', ' ']) {
        const head = new TextEncoder().encode('{"rate":24000,"mouth":[[0,0.25,0,0]]}' + more);
        const data = new ArrayBuffer(8 + head.length + 4);
        new DataView(data).setUint32(4, head.length, true);
        new Uint8Array(data).set(head, 8);
        new DataView(data).setInt16(8 + head.length, -16384, true);
        assert.deepEqual([...sentence(data).sound], [-0.5, 0]);
    }
});

test('a speaking mouth keeps its smile and what is above it', () => {
    const face = speaking({ browInnerUp: 0.7, mouthSmileLeft: 0.8, mouthSmileRight: 0.4, mouthPucker: 0.3 }, [0.5, 0, 0.1]);
    assert.deepEqual([face.browInnerUp, face.mouthPucker], [0.7, 0]);
    assert.ok(face.mouthSmileLeft > 0.1 && face.mouthSmileLeft < 0.3, 'less of it while the mouth is open');
    assert.equal(speaking({ mouthSmileLeft: 0.8 }, [0, 0, 0]).mouthSmileLeft.toFixed(2), '0.60');
    assert.ok(face.mouthGap > 0.15);
});

/// A browser's sound, as far as `voice` needs one, with a clock that only goes when told to.
const context = () => {
    const c = { currentTime: 0, state: 'running', outputLatency: 0, resume: () => Promise.resolve(), stopped: null, curve: null,
        createBuffer: (_, n, rate) => ({ duration: n / rate, copyToChannel() {} }),
        createBufferSource: () => ({ connect: (to) => to, start() {}, stop(at) { c.stopped = at; } }),
        createGain: () => ({ connect: (to) => to, gain: { setValueCurveAtTime(curve, at, long) { c.curve = { curve, at, long }; } } }) };
    return c;
};
const message = (head, samples) => {
    let text = JSON.stringify(head);
    if (text.length % 2) text += ' ';
    const data = new ArrayBuffer(8 + text.length + 2 * samples);
    new DataView(data).setUint32(4, text.length, true);
    new Uint8Array(data).set(new TextEncoder().encode(text), 8);
    for (let i = 0; i < samples; i++) new DataView(data).setInt16(8 + text.length + 2 * i, i % 2 ? 8000 : -8000, true);
    return data;
};

test('a song fades when somebody wants that, lips and all, and a sentence does not', async () => {
    const c = context();
    globalThis.AudioContext = function () { return c; };
    const v = voice(() => {});
    v.wake();
    await new Promise((done) => setImmediate(done));
    const mouth = [[0, 0.5, 0, 0]];
    v.play(message({ rate: 1000, mouth }, 2000));
    c.currentTime = 1;
    assert.deepEqual([v.sings(), v.fades(), v.plays()], [false, false, null]);
    v.play(message({ rate: 1000, mouth, song: 'Fog.' }, 20000));
    c.currentTime = 6;
    assert.ok(v.sings() === 'Fog.' && v.busy() && Math.abs(v.plays() - 8000 / 32768) < 0.01 && v.mouth()[0] === 0.5);
    assert.deepEqual([v.fades(), v.fades()], [true, false], 'once');
    assert.ok(!v.sings() && v.fading() && v.plays() === null);
    assert.ok(c.curve.curve[0] === 1 && c.curve.curve[63] < 1e-6 && c.curve.curve.every((g, i, all) => !i || g <= all[i - 1]), 'softer and softer');
    c.currentTime = 6 + FADES / 2;
    assert.equal(v.mouth()[0].toFixed(2), '0.25');
    c.currentTime = 6 + FADES + 0.4;
    assert.ok(v.mouth() === null && !v.fading() && !v.busy() && c.stopped < 7.6);
    assert.deepEqual([left(-1), left(FADES)], [1, 0]);
    assert.equal(loudAbout(new Float32Array(100), 1000, 5), 0, 'behind the end');
});
