// node --test deploy/face/web/own.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { learn, own, share, STEPS } from './own.js';

/// Somebody with a beard, a phone held low and a weak smile: brows read higher the
/// further the head tilts, a smile reaches 0.14, an open mouth 0.47.
const NAMES = ['browInnerUp', 'browDownLeft', 'mouthSmileLeft', 'mouthUpperUpLeft', 'jawOpen', 'mouthPucker', 'eyeBlinkLeft', 'mouthGap'];
let seed = 7;
const noise = (a) => { seed = (seed * 16807) % 2147483647; return a * (seed / 2147483647 - 0.5); };
const face = (nod, turn, does = {}) => {
    const rest = { browInnerUp: 0.3 + 0.02 * nod, browDownLeft: 0.1, mouthSmileLeft: 0.02, mouthUpperUpLeft: 0.01, jawOpen: 0.02, mouthPucker: 0.1, eyeBlinkLeft: 0.35, mouthGap: 0.01 };
    const s = {};
    for (const n of NAMES) s[n] = Math.max(0, rest[n] + (does[n] ?? 0) + noise(0.01));
    return { ...s, nod, turn };
};
const many = (n, f) => Array.from({ length: n }, (_, i) => f(i));
const STRONGEST = [{ mouthSmileLeft: 0.12 }, { mouthUpperUpLeft: 0.3 }, { jawOpen: 0.45, mouthGap: 0.2 }, { browInnerUp: 0.35 }, { browDownLeft: 0.4 }, { mouthPucker: 0.5 }];
const calm = () => many(60, (i) => face(20 * Math.sin(i / 6), 15 * Math.cos(i / 5), i % 25 === 3 ? { eyeBlinkLeft: 0.5 } : {}));
const steps = () => [calm(), ...STRONGEST.map((does) => many(20, () => face(5, 0, does)))];
const known = learn(steps());

test('one list of readings per step', () => assert.equal(steps().length, STEPS.length));

test('at rest nothing shows, at any angle', () => {
    for (const nod of [-18, -9, 0, 9, 18]) {
        const s = own(face(nod, 0), known);
        for (const n of NAMES.filter((n) => n !== 'eyeBlinkLeft')) assert.ok(share(s, n, known) < 0.12, `${n} ${share(s, n, known)} at ${nod}`);
        assert.ok(s.eyeBlinkLeft < 0.16, 'an open eye is open');
    }
    // And without learning it does show: the brows of this face read 0.66.
    assert.ok(face(18, 0).browInnerUp > 0.6);
});

test('the strongest is full strength, half of it is half', () => {
    for (const does of STRONGEST) {
        for (const [n, v] of Object.entries(does)) {
            assert.ok(share(own(face(0, 0, { [n]: v }), known), n, known) > 0.9, n);
            const half = share(own(face(0, 0, { [n]: v / 2 }), known), n, known);
            assert.ok(half > 0.35 && half < 0.65, `${n} ${half}`);
        }
    }
});

test('lowered brows show from below, where they read as raised', () => {
    const s = own(face(18, 0, { browDownLeft: 0.4 }), known);
    assert.ok(share(s, 'browDownLeft', known) > 0.9 && share(s, 'browInnerUp', known) < 0.12);
});

test('a blink still closes the eye', () => assert.ok(own(face(0, 0, { eyeBlinkLeft: 0.5 }), known).eyeBlinkLeft > 0.55));

test('an expression that cannot be read is named, not blown up', () => {
    const s = steps();
    s[1] = many(20, () => face(5, 0));
    const k = learn(s);
    assert.ok(k.unread.includes('mouthSmileLeft') && !k.unread.includes('jawOpen'));
    assert.ok(share(own(face(0, 0), k), 'mouthSmileLeft', k) < 0.05);
});

test('a head that was held still teaches no slope', () => {
    const s = steps();
    s[0] = many(60, () => face(noise(0.6), noise(0.6)));
    const k = learn(s);
    for (const nod of [-20, 20]) assert.ok(Math.abs(own(face(nod, 0), k).jawOpen) < 0.05);
});

test('no face at rest, nothing learned; nothing learned, nothing changed', () => {
    assert.equal(learn([[], ...steps().slice(1)]), null);
    const s = face(0, 0);
    assert.equal(own(s, null), s);
    assert.deepEqual(Object.keys(own(s, known)), Object.keys(s));
});
