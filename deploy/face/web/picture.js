// A face made of photographs that are shown as they are. The photograph closest to
// the reading is on the screen; a new one fades in over the last. Nothing is bent,
// painted or recoloured: a photograph is only cut out of its sheet and scaled evenly,
// so that its face is as large as the others.
//
// `photos/list.json` says for each photograph where on its sheet it is, how the head
// leans (turn, nod and tilt in degrees from upright) and what the landmarker reads on
// it. The ones with a `whole` show more than the face; they are for somebody who is
// left alone, see `onTheWay`.

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v || 0));
const ramp = (v, lo, hi) => clamp((v - lo) / (hi - lo), 0, 1);

/// What of a reading makes one photograph look unlike another, on a scale on which 1
/// is the whole way.
export function traits(scores, mouthGap, lean) {
    const s = (n) => scores[n] ?? 0;
    const [turn, nod, tilt] = lean;
    const shut = ['Left', 'Right'].map((d) => ramp(s('eyeBlink' + d), 0.08, 0.7));
    // Closed eyes read as looking down.
    const open = 1 - Math.max(...shut);
    const both = (a, b) => (s(a) + s(b)) / 2;
    return [
        clamp(s('mouthSmileLeft') / 0.95, 0, 1), clamp(s('mouthSmileRight') / 0.95, 0, 1),
        0.6 * ramp(both('mouthUpperUpLeft', 'mouthUpperUpRight'), 0.1, 0.7),
        0.35 * ramp(both('eyeSquintLeft', 'eyeSquintRight'), 0.3, 0.6),
        0.85 * shut[0], 0.85 * shut[1],
        0.5 * (ramp(s('eyeBlinkLeft') - s('eyeBlinkRight'), 0.12, 0.3) - ramp(s('eyeBlinkRight') - s('eyeBlinkLeft'), 0.12, 0.3)),
        ramp(s('browInnerUp'), 0.05, 0.98), ramp(s('browOuterUpLeft') - s('browOuterUpRight'), 0.35, 0.85),
        ramp(both('browDownLeft', 'browDownRight'), 0.2, 0.45),
        1.2 * Math.sqrt(clamp(((mouthGap || 0) - 0.005) / 0.315, 0, 1.2)), // closed lips read up to 0.005
        1.1 * ramp(s('mouthPucker'), 0.55, 0.95),
        0.7 * open * ramp(both('eyeLookInLeft', 'eyeLookOutRight'), 0.25, 0.75),
        0.7 * open * ramp(both('eyeLookInRight', 'eyeLookOutLeft'), 0.25, 0.8),
        0.7 * open * ramp(both('eyeLookUpLeft', 'eyeLookUpRight'), 0.25, 0.4),
        0.7 * open * ramp(both('eyeLookDownLeft', 'eyeLookDownRight'), 0.15, 0.3),
        clamp(turn / 14, -1.8, 1.8), clamp(nod / 10, -1.8, 1.8), clamp(tilt / 12, -1.3, 1.3),
    ];
}

const apart = (a, b) => Math.hypot(...a.map((v, i) => v - b[i]));

/// How much closer another photograph must be to take over: without it two that are
/// equally close would flicker.
const HOLD = 0.03;

/// Which photograph to show for `now`, when `shown` is on the screen.
export function closest(all, now, shown) {
    const d = all.map((t) => apart(t, now));
    const best = d.indexOf(Math.min(...d));
    return shown !== undefined && d[shown] - d[best] < HOLD ? shown : best;
}

/// How long nobody has to pay attention before the head goes down. Chosen, not measured.
export const PATIENCE_MS = 10000;

/// Where the way ends that begins at the mirror (0): with the head on the arms. Until 1
/// the picture draws back from the face, until 2 the chin is on the hand.
export const REST = 3;
const DOWN = [2200, 4500, 1]; // milliseconds for each part
const UP = [1100, 700];

/// The way goes on from `at` for `ms`: down while nobody pays attention, up at once when
/// somebody does.
export function onTheWay(at, ms, attention) {
    if (attention) {
        const from = Math.min(at, 2);
        const first = Math.max(0, from - 1) * UP[1];
        return ms < first ? from - ms / UP[1] : Math.max(0, Math.min(from, 1) - (ms - first) / UP[0]);
    }
    for (let part = Math.floor(at); part < REST; part++) {
        const left = (part + 1 - at) * DOWN[part];
        if (ms < left) return at + ms / DOWN[part];
        [at, ms] = [part + 1, ms - left];
    }
    return REST;
}

/// Whether the head is in the same place on both. Only then one may fade into the
/// other; otherwise two faces would be seen at once.
export function still(a, b) {
    if (!a || !b) return false;
    const near = (p) => !p.whole || p.name === 'upright';
    return near(a) && near(b) && Math.max(...a.lean.map((v, i) => Math.abs(v - b.lean[i]))) < 2;
}

const FADE_MS = 120;

/// The photographs, ready to be drawn on this canvas.
export async function picture(canvas) {
    const get = async (file) => {
        const r = await fetch('./photos/' + file);
        if (!r.ok) throw new Error(`${r.url}: HTTP ${r.status}`);
        return r;
    };
    const list = await (await get('list.json')).json();
    const sheets = Object.fromEntries(await Promise.all([...new Set(list.map((p) => p.sheet))].map(
        async (name) => [name, await createImageBitmap(await (await get(name + '.webp')).blob())])));
    const [upright, chin, resting, back] = ['upright', 'chin on hand', 'resting', 'leaning in'].map((name) => list.findIndex((p) => p.name === name));
    const all = list.filter((p) => !p.whole).map((p) => traits(p.reads, p.gap, p.lean)); // they come first in the list
    const g = canvas.getContext('2d', { alpha: false });
    let [way, now, drawn] = [0, 0, ''];
    let layers = []; // what is on the screen, the newest last
    // A phone may take the memory of a page in the background and give it back empty.
    canvas.addEventListener('contextrestored', () => { drawn = ''; });

    /// Draw what `traits` gives, `ms` after the last time. Gives the name of the photograph.
    return (wanted, ms, attention) => {
        way = onTheWay(way, ms, attention);
        now += ms;
        const shown = layers.at(-1)?.i;
        let next;
        if (way >= 2) next = attention ? back : resting;
        else if (way > 1) next = attention ? back : chin;
        else if (way > 0) next = upright;
        else next = closest(all, wanted, shown < all.length ? shown : undefined);
        if (next !== shown) layers.push({ i: next, since: now, fade: still(list[shown], list[next]) ? FADE_MS : 0 });
        const share = (l) => (l.fade ? clamp((now - l.since) / l.fade, 0, 1) : 1);
        // Below one that is all there nothing is seen.
        layers = layers.slice(layers.findLastIndex((l, k) => share(l) === 1 || k === 0));
        const size = Math.round(canvas.clientWidth * Math.min(devicePixelRatio, 2));
        const what = [size, way, ...layers.flatMap((l, k) => [l.i, k ? share(l) : 1])].join();
        if (what === drawn) return list[next].name;
        drawn = what;
        if (canvas.width !== size || canvas.height !== size) canvas.width = canvas.height = size;
        g.imageSmoothingQuality = 'high';
        layers.forEach((l, k) => {
            const p = list[l.i];
            g.globalAlpha = k ? share(l) : 1;
            // The upright one begins as close as the mirror and draws back.
            const t = clamp(way, 0, 1);
            const out = l.i === upright ? t * t * (3 - 2 * t) : 1;
            const [x, y, w] = [p.x, p.y, p.size].map((v, i) => (p.whole ? v + (p.whole[i] - v) * out : v));
            g.drawImage(sheets[p.sheet], x, y, w, w, 0, 0, size, size);
        });
        return list[next].name;
    };
}
