// node --test deploy/face/web/picture.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { along, closest, fade, onTheWay, part, PARTS, REST, traits } from './picture.js';
import { onPhotos } from './own.js';

const list = JSON.parse(fs.readFileSync(new URL('./photos/list.json', import.meta.url)));
const faces = list.filter((p) => !p.whole);
const parts = Object.fromEntries(Object.entries(PARTS).map(([name, p]) => [name, part(p, list)]));
/// Of which photograph there is most in this part of the face.
const shows = (which, reads, gap = 0) => {
    const p = parts[which];
    const [a, b, t] = closest(p.all, p.of(traits(reads, gap, [0, 0, 0])), p.pairs);
    return list[p.from[t < 0.5 ? a : b]].name;
};

test('the reading of a photograph shows that photograph', () => {
    for (const [name, p] of Object.entries(parts)) {
        assert.ok(p.from.every((i) => i >= 0), name);
        p.all.forEach((now, i) => {
            const [a, b, t] = closest(p.all, now, p.pairs);
            const shown = p.all[t < 0.5 ? a : b];
            // Some are as good as the same: the faintest raised brows and a calm face.
            assert.ok(Math.hypot(...shown.map((v, k) => v - now[k])) < 0.05, `${name}: ${list[p.from[i]].name}`);
        });
    }
});

test('each part of the face is on its own', () => {
    const smile = list.find((p) => p.name === 'smile 4');
    const reads = { ...smile.reads, eyeBlinkLeft: 0.8, eyeBlinkRight: 0.8, browInnerUp: 0.6 };
    assert.equal(shows('mouth', reads, smile.gap), 'smile 4');
    assert.match(shows('eyes', reads, smile.gap), /^eyes closed/);
    assert.match(shows('brows', reads, smile.gap), /^brows \d$/);
    assert.deepEqual(['mouth', 'brows', 'eyes'].map((p) => shows(p, {})), ['calm', 'calm', 'calm']);
    assert.equal(shows('eyes', { eyeBlinkLeft: 0.6 }), 'wink');
});

test('every photograph is square, on its sheet, and the faces come first', () => {
    for (const p of list) {
        for (const [x, y, size] of [[p.x, p.y, p.size], p.whole ?? [0, 0, 1]]) {
            assert.ok(x >= 0 && y >= 0 && x + size <= 1536 && y + size <= 1024, p.name);
        }
        assert.ok(fs.existsSync(new URL(`./photos/${p.sheet}.webp`, import.meta.url)));
    }
    assert.ok(list.slice(0, faces.length).every((p) => !p.whole));
    for (const name of ['upright', 'chin on hand', 'resting', 'leaning in']) assert.ok(list.some((p) => p.whole && p.name === name));
});

test('a laugh that fades does not pass by clenched teeth', () => {
    const p = parts.mouth;
    const [laugh, ee] = ['laugh', 'ee'].map((n) => p.from.findIndex((i) => list[i].name === n));
    const names = (not) => {
        let was;
        return Array.from({ length: 101 }, (_, k) => {
            was = closest(p.all, p.all[laugh].map((v, i) => v + (p.all[0][i] - v) * k / 100), p.pairs, was, not);
            return list[p.from[was[was[2] < 0.5 ? 0 : 1]]].name;
        });
    };
    assert.ok(!names(ee).includes('ee') && names(ee).at(-1) === 'calm');
    assert.equal(list[p.from[closest(p.all, p.all[ee], p.pairs)[0]]].name, 'ee', 'while speaking it is there');
});

test('two that are almost as close do not flicker', () => {
    const on = (now, was) => closest([[0], [1]], [now], [], was)[0];
    assert.deepEqual([on(0.51, [0, 0, 0]), on(0.51), on(0.6, [0, 0, 0])], [0, 1, 1]);
});

test('a movement goes on without steps', () => {
    for (const [name, p] of Object.entries(parts)) {
        for (const series of PARTS[name].series) {
            const steps = ['calm', ...series].map((n) => p.all[p.from.findIndex((i) => list[i].name === n)]);
            let before, was;
            for (let k = 0; k <= 500; k++) {
                const at = k / 500 * (steps.length - 1);
                const i = Math.min(steps.length - 2, Math.floor(at));
                was = closest(p.all, steps[i].map((v, n) => v + (steps[i + 1][n] - v) * (at - i)), p.pairs, was);
                const now = p.all[was[0]].map((v, n) => v + (p.all[was[1]][n] - v) * was[2]);
                if (before) assert.ok(Math.hypot(...now.map((v, n) => v - before[n])) < 0.06, `${series[0]} ${at}`);
                before = now;
            }
        }
    }
});

test('a fade is over soon, however often it is drawn, and always the whole of a picture', () => {
    for (const ms of [4, 16, 50, 200]) {
        let now = new Map([[0, 1]]);
        for (let t = 0; t < 400; t += ms) {
            now = fade(now, new Map([[1, 0.25], [2, 0.75]]), ms, 70);
            assert.ok(Math.abs([...now.values()].reduce((a, b) => a + b) - 1) < 1e-9);
        }
        assert.ok(!now.has(0) && Math.abs(now.get(2) - 0.75) < 0.01, `${ms}`);
    }
});

test('going along with the head leaves no edge free', () => {
    for (const off of [[0, 0, 0], [9, 0, 0], [-9, 9, 9], [4, -7, -9], [99, 99, 99]]) {
        const { x, y, turned, size } = along(off);
        // The corners of the screen, seen from the picture.
        for (const [a, b] of [[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]]) {
            const [u, v] = [a - x, b - y];
            assert.ok(Math.abs(u * Math.cos(turned) + v * Math.sin(turned)) <= size / 2 + 1e-9, `${off}`);
            assert.ok(Math.abs(v * Math.cos(turned) - u * Math.sin(turned)) <= size / 2 + 1e-9, `${off}`);
        }
    }
    assert.equal(along([0, 0, 0]).size, 1);
});

test('left alone the head goes down, and comes up when somebody is back', () => {
    let at = 0;
    for (let i = 0; i < 100; i++) {
        const next = onTheWay(at, 100, false);
        assert.ok(next >= at);
        at = next;
    }
    assert.equal(at, REST);
    let ms = 0;
    for (; at > 0; ms += 50) at = onTheWay(at, 50, true);
    assert.ok(ms > 1500 && ms < 2000, `${ms}`);
    assert.equal(onTheWay(0, 1e6, true), 0);
    assert.equal(onTheWay(0, 1e6, false), REST);
});

test('a jaw dropped by the responder opens the mouth as far for a learned person as for anybody', () => {
    const known = { rest: { mouthGap: [0, 0, 0, 0, 0], jawOpen: [0, 0, 0, 0, 0] } };
    for (const [jaw, name] of [[0, 'calm'], [0.29, 'mouth 3'], [0.68, 'mouth 5'], [0.87, 'mouth 5']]) {
        for (const who of [null, known]) {
            const face = onPhotos({ jawOpen: jaw }, who);
            assert.equal(shows('mouth', face, face.mouthGap), name, `${jaw}`);
        }
    }
});

test('the strongest of a learned person shows the strongest photograph', () => {
    const rest = Object.fromEntries(['mouthSmileLeft', 'mouthSmileRight', 'mouthGap', 'browInnerUp'].map((n) => [n, [0, 0, 0, 0, 0]]));
    const most = onPhotos({ mouthSmileLeft: 0.56, mouthSmileRight: 0.56, mouthGap: 0.56, browInnerUp: 0.88 }, { rest });
    assert.deepEqual([most.mouthSmileLeft, most.mouthGap, most.browInnerUp].map((v) => v.toFixed(2)), ['0.95', '0.32', '0.98']);
    const s = { mouthSmileLeft: 0.56, mouthGap: 0.1 };
    assert.deepEqual(onPhotos(s, null), s);
});

test('a chin on the hand stays there while somebody speaks and comes up after it', () => {
    let at = 0;
    for (let k = 0; k < 100; k++) at = onTheWay(at, 100, true, true);
    assert.equal(at, 2);
    assert.ok(onTheWay(at, 300, true) < 2 && onTheWay(at, 5000, true) === 0);
});
