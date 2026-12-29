// node --test
import assert from 'node:assert/strict';
import test from 'node:test';
import { Cutter, FRAME } from './ears.js';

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

test('what was forgotten is not heard later', () => {
    const cutter = new Cutter();
    [...room, ...word].forEach((f) => cutter.hears(f));
    cutter.forget();
    assert.ok(pause.every((f) => !cutter.hears(f)));
});
