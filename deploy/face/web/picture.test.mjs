// node --test deploy/face/web/picture.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { closest, onTheWay, REST, still, traits } from './picture.js';
import { onPhotos } from './own.js';

const list = JSON.parse(fs.readFileSync(new URL('./photos/list.json', import.meta.url)));
const faces = list.filter((p) => !p.whole);
const all = faces.map((p) => traits(p.reads, p.gap, p.lean));
const shows = (reads, gap = 0, lean = [0, 0, 0]) => faces[closest(all, traits(reads, gap, lean))].name;

test('the reading of a photograph shows that photograph', () => {
    faces.forEach((p, i) => assert.equal(faces[closest(all, all[i])].name, p.name));
    assert.equal(shows({}), 'calm');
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

test('from each step to the next nothing else is seen in between', () => {
    for (const name of ['smile', 'lids', 'brows', 'mouth']) {
        const steps = faces.filter((p, i) => i === 0 || new RegExp(`^${name} \\d$`).test(p.name));
        assert.ok(steps.length > 3);
        for (const [i, b] of steps.slice(1).entries()) {
            const a = steps[i];
            const seen = Array.from({ length: 51 }, (_, k) => {
                const part = (from, to) => (from ?? 0) + ((to ?? 0) - (from ?? 0)) * k / 50;
                const reads = Object.fromEntries(Object.keys({ ...a.reads, ...b.reads }).map((n) => [n, part(a.reads[n], b.reads[n])]));
                return shows(reads, part(a.gap, b.gap));
            });
            // Some are as good as the same: the faintest raised brows and a calm face.
            const at = (n) => all[faces.findIndex((p) => p.name === n)];
            const same = (n, m) => Math.hypot(...at(n).map((v, k) => v - at(m)[k])) < 0.1;
            const others = [...new Set(seen)].filter((n) => n !== a.name && n !== b.name && !same(n, a.name) && !same(n, b.name));
            assert.deepEqual([others, seen[0], seen.at(-1)], [[], a.name, b.name]);
        }
    }
});

test('half a wink and a smile that is over are seen as what they are', () => {
    assert.ok(shows({ eyeBlinkLeft: 0.32 }).startsWith('wink'));
    const smile = faces.findIndex((p) => p.name === 'smile 1');
    assert.equal(faces[closest(all, traits({ eyeSquintLeft: 0.35, eyeSquintRight: 0.35 }, 0, [0, 0, 0]), smile)].name, 'calm');
});

test('two that are almost as close do not flicker', () => {
    assert.equal(closest([[0], [1]], [0.51], 0), 0);
    assert.equal(closest([[0], [1]], [0.51], undefined), 1);
    assert.equal(closest([[0], [1]], [0.6], 0), 1);
});

test('only where the head stays may one fade into the other', () => {
    const p = (name) => list.find((q) => q.name === name);
    assert.ok(still(p('calm'), p('smile 5')) && still(p('calm'), p('upright')));
    assert.ok(!still(p('calm'), p('left 15')) && !still(p('upright'), p('chin on hand')) && !still(undefined, p('calm')));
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
            assert.equal(shows(face, face.mouthGap), name, `${jaw}`);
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
