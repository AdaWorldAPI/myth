// A face made of photographs that are shown as they are. Nothing is bent, painted or
// recoloured: a photograph is only cut out of its sheet and scaled evenly, so that its
// face is as large as the others.
//
// While the head is upright the mouth, the brows and the eyes each come from a photograph
// of their own, cut out with a soft edge: so an eye can close over a smile. A movement was
// photographed in steps, and two neighbours are so alike that a mix of them looks like the
// photograph between them. That way it goes on without steps. The picture as a whole follows
// the head a little; when it leans further, a photograph of that takes over.
//
// `photos/list.json` says for each photograph where on its sheet it is, how the head
// leans (turn, nod and tilt in degrees from upright) and what the landmarker reads on
// it. The ones with a `whole` show more than the face; they are for somebody who is
// left alone, see `onTheWay`.

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v || 0));
const ramp = (v, lo, hi) => clamp((v - lo) / (hi - lo), 0, 1);
const smooth = (v) => { const t = clamp(v, 0, 1); return t * t * (3 - 2 * t); };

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
        0.9 * ramp(both('mouthRollLower', 'mouthRollUpper'), 0.15, 0.45),
    ];
}

const apart = (a, b) => Math.hypot(...a.map((v, i) => v - b[i]));

/// How much closer another photograph must be to take over: without it two that are
/// equally close would flicker.
const HOLD = 0.03;

const steps = (name, n) => Array.from({ length: n }, (_, i) => `${name} ${i + 1}`);

/// What of the face comes from a photograph of its own: which of the traits say which one,
/// the movements in steps, each from the calm face on, and what else there is. `cut` is
/// where it is in the photograph, from left to right and from top to bottom, and how wide
/// its soft edge is there: beside it, above and below. What is around them never changes, so
/// the shoulders keep still while the mouth speaks.
/// `ms` is how long most of the way to another photograph takes; lids are quick.
export const PARTS = {
    mouth: {
        by: [0, 1, 2, 10, 11, 19], series: [steps('smile', 5), steps('mouth', 5)], more: ['laugh', 'smirk', 'ee', 'oh', 'oo', 'bitten'], ms: 110,
        cut: [0.2, 0.8, 0.5, 0.87], edge: [0.1, 0.06, 0.05],
    },
    brows: { by: [7, 8, 9], series: [steps('brows', 5)], more: ['brows down', 'one brow'], ms: 120, twice: true, cut: [0.27, 0.76, 0.24, 0.455], edge: [0.06, 0.08, 0.03] },
    eyes: {
        by: [3, 4, 5, 6, 12, 13, 14, 15], series: [[...steps('lids', 3), 'eyes closed']], ms: 40,
        more: ['eyes closed firmly', 'wink', 'look left', 'look right', 'look up', 'look down', 'down right', 'smile 5', 'laugh', 'warm lowered'],
        cut: [0.3, 0.73, 0.425, 0.535], edge: [0.05, 0.02, 0.04],
    },
};
const LEAN = [16, 17, 18];
/// The same with flushed cheeks, where there is a photograph of it.
const WARM = { calm: 'warm calm', 'smile 3': 'warm smile', 'smile 4': 'warm smile', 'smile 5': 'warm smile', laugh: 'warm laugh' };
/// Where they are on the face. Hair and shoulders are never as on another photograph.
const CHEEKS = { cut: [0.24, 0.76, 0.33, 0.84], edge: [0.1, 0.12, 0.12] };
/// The strongest brows a closing eye goes with. Those higher up bring the lashes of the open eye along.
const HIGHEST = 0.6;

/// The part `by` of all photographs it can come from, ready for `closest`.
export function part({ by, series, more }, list) {
    const names = ['calm', ...series.flat(), ...more];
    const from = names.map((n) => list.findIndex((p) => p.name === n));
    const of = (all) => by.map((i) => all[i]);
    return {
        from, of, all: from.map((i) => of(traits(list[i].reads, list[i].gap, list[i].lean))),
        pairs: series.flatMap((way) => way.map((n, i) => [i ? names.indexOf(way[i - 1]) : 0, names.indexOf(n)])),
    };
}

/// What to show for `now`: `[a, b, t]`, so much of the photograph `b` over `a`. `was` is the
/// one before. A photograph that is on no way is `[a, a, 0]`. The one numbered `not` is left out.
export function closest(all, now, pairs = [], was, not = -1) {
    const on = ([a, b]) => {
        const way = all[b].map((v, i) => v - all[a][i]);
        const long = way.reduce((s, v) => s + v * v, 0);
        const t = long ? clamp(way.reduce((s, v, i) => s + v * (now[i] - all[a][i]), 0) / long, 0, 1) : 0;
        return { at: [a, b, t], far: Math.hypot(...way.map((v, i) => all[a][i] + v * t - now[i])) };
    };
    const every = [...pairs.map(on), ...all.map((p, i) => ({ at: [i, i, 0], far: i === not ? Infinity : apart(p, now) }))];
    const best = every.reduce((x, y) => (y.far < x.far ? y : x));
    const same = was && every.find(({ at }) => at[0] === was[0] && at[1] === was[1]);
    return same && same.far - best.far < HOLD ? same.at : best.at;
}

/// How much there is of the second photograph `t` of the way from the first. As much as the way: a mix that
/// waits at each photograph and hurries between them makes a slow smile go in as many jerks as it has steps.
/// A brow is drawn sharply and could be seen `twice` half-way, so it hurries a little.
export const shareOf = (t, twice = false) => (twice ? (t + smooth(t)) / 2 : t);

/// What is shown goes to `goal` in two steps, so it begins and ends gently: `now` and `on` are what is shown
/// and what is on its way, both changed. `long` says how long each step takes, by place.
export function glide(now, on, goal, ms, long) {
    // In small steps, or a slow phone would get another movement than a quick one.
    const parts = Math.max(1, Math.ceil(ms / 12));
    for (let k = 0; k < parts; k++) {
        for (let i = 0; i < goal.length; i++) {
            const step = 1 - Math.exp(-ms / parts / long(i));
            on[i] += (goal[i] - on[i]) * step;
            now[i] += (on[i] - now[i]) * step;
        }
    }
}

/// How long each step of `glide` has to be, in ms, when a new face comes only every `gap` ms: long enough that
/// nobody sees when one came.
export const longEnough = (gap) => clamp(0.6 * gap, 38, 130);

/// The gap to go by when one was just `gap` ms: up at once, down slowly, for a connection that was bad for a moment
/// will be so again.
export const gapNow = (before, gap) => (gap > before ? Math.min(gap, 400) : before + (gap - before) * 0.04);

/// How much of each photograph is on the screen, `ms` after `now` was. `wanted` is what
/// shall be there, most of it after `long`; both add up to 1.
export function fade(now, wanted, ms, long) {
    const step = 1 - Math.exp(-ms / long);
    const next = new Map([...now].map(([i, v]) => [i, v * (1 - step)]));
    for (const [i, v] of wanted) next.set(i, (next.get(i) ?? 0) + v * step);
    // What can't be seen any more is gone.
    for (const [i, v] of next) if (v < 0.004 && !wanted.has(i)) next.delete(i);
    const sum = [...next.values()].reduce((a, b) => a + b, 0);
    return new Map([...next].map(([i, v]) => [i, v / sum]));
}

/// How the picture as a whole goes along with a head that is `off` degrees (turn, nod, tilt)
/// from the one in the photograph: to the side and down in shares of its size, turned in
/// radians by `much` of the tilt, and as much larger as it must be to leave no edge free.
/// Chosen, not measured.
export function along(off, much = 0.5) {
    const [x, y] = [clamp(off[0], -9, 9) * 0.003, clamp(off[1], -9, 9) * -0.003];
    const turned = clamp(off[2], -9, 9) * much * Math.PI / 180;
    return { x, y, turned, size: (Math.cos(turned) + Math.abs(Math.sin(turned))) * (1 + 2 * Math.max(Math.abs(x), Math.abs(y))) };
}

/// How long nobody has to pay attention before the head goes down. Chosen, not measured.
export const PATIENCE_MS = 10000;

/// Where the way ends that begins at the mirror (0): with the head on the arms. Until 1
/// the picture draws back from the face, until 2 the chin is on the hand.
export const REST = 3;
const DOWN = [2200, 4500, 1]; // milliseconds for each part
const UP = [1100, 700];

/// The way goes on from `at` for `ms`: down while nobody pays attention, up at once when
/// somebody does. With `rests` the chin goes on the hand and stays there.
export function onTheWay(at, ms, attention, rests = false) {
    if (attention && rests && at <= 2) {
        const first = Math.max(0, 1 - at) * DOWN[0];
        return ms < first ? at + ms / DOWN[0] : 2;
    }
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

const FADE_MS = 70;
/// One breath, and how much larger the picture is at its height. Chosen, not measured.
const BREATH_MS = 4600;
const BREATH = 0.006;
/// A photograph is as large as this on its sheet.
const SIZE = 512;

/// A soft-edged hole of the shape of `cut`, as large as a photograph.
function hole({ cut: [left, right, top, bottom], edge: [beside, above, below] }) {
    const mask = new ImageData(SIZE, SIZE);
    for (let i = 0; i < SIZE * SIZE; i++) {
        const [x, y] = [(i % SIZE) / SIZE, Math.floor(i / SIZE) / SIZE];
        mask.data[4 * i + 3] = 255 * smooth((x - left) / beside) * smooth((right - x) / beside) * smooth((y - top) / above) * smooth((bottom - y) / below);
    }
    const c = new OffscreenCanvas(SIZE, SIZE);
    c.getContext('2d').putImageData(mask, 0, 0);
    return c;
}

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
    const [calm, upright, chin, resting, back] = ['calm', 'upright', 'chin on hand', 'resting', 'leaning in'].map((name) => list.findIndex((p) => p.name === name));
    // One upright photograph stands for all of them.
    const heads = list.flatMap((p, i) => (i === calm || (!p.whole && Math.hypot(...p.lean) > 2) ? [i] : []));
    const leans = heads.map((i) => { const all = traits(list[i].reads, list[i].gap, list[i].lean); return LEAN.map((k) => all[k]); });
    const parts = Object.values(PARTS).map((p) => ({ ...p, ...part(p, list), spoken: part(p, list).from.indexOf(list.findIndex((q) => q.name === 'ee')), hole: p.cut && hole(p), was: undefined, shown: new Map() }));
    const warm = new Map(Object.entries(WARM).map(([a, b]) => [a, b].map((n) => list.findIndex((p) => p.name === n))));
    const cheeks = hole(CHEEKS);
    let flushed = 0;
    const [face, piece] = [0, 1].map(() => new OffscreenCanvas(SIZE, SIZE).getContext('2d'));
    const g = canvas.getContext('2d', { alpha: false });
    const calmly = matchMedia('(prefers-reduced-motion: reduce)').matches;
    let [way, breath, drawn, made, gone, head] = [0, 0, '', '', 0, undefined];
    // A phone may take the memory of a page in the background and give it back empty.
    for (const c of [canvas, face.canvas, piece.canvas]) c.addEventListener('contextrestored', () => { drawn = made = ''; });

    /// A mix of photographs, one over the other: each covers what is its share of all below it.
    const mix = (to, shown) => {
        let below = 0;
        to.globalCompositeOperation = 'source-over';
        for (const [i, v] of shown) {
            const p = list[i];
            to.globalAlpha = v / (below += v);
            to.drawImage(sheets[p.sheet], p.x, p.y, p.size, p.size, 0, 0, SIZE, SIZE);
        }
        to.globalAlpha = 1;
    };

    /// Puts the face for these traits on `face`. Gives what it is made of.
    const make = (reading, ms, { flush = 0, speaks = false }) => {
        const at = closest(leans, LEAN.map((k) => reading[k]), [], head && [head[0], head[0], 0]);
        const turned = head?.[0] !== at[0];
        head = at;
        if (heads[at[0]] !== calm) {
            if (turned) mix(face, new Map([[heads[at[0]], 1]]));
            made = '';
            return list[heads[at[0]]].name;
        }
        const now = [...reading];
        now[7] = Math.min(now[7], 1 - (1 - HIGHEST) * Math.min(1, 2 * Math.max(now[4], now[5])));
        for (const p of parts) {
            // Teeth that are set together belong to a sound. Without one they are a grimace, and a laugh
            // on its way out would pass by it.
            p.was = closest(p.all, p.of(now), p.pairs, p.was, speaks ? -1 : p.spoken);
            const [a, b, t] = p.was;
            const v = shareOf(t, p.twice);
            const wanted = new Map(a === b ? [[p.from[a], 1]] : [[p.from[a], 1 - v], [p.from[b], v]].filter(([, v]) => v > 0));
            // After a photograph of a turned head there is nothing to fade from.
            if (p.by.includes(0)) {
                for (const [i, v] of [...wanted]) {
                    if (!flush || !warm.has(i)) continue;
                    wanted.set(i, v * (1 - flush));
                    wanted.set(warm.get(i), (wanted.get(warm.get(i)) ?? 0) + v * flush);
                }
            }
            // Lips that speak have no time.
            p.shown = turned || !p.shown.size ? wanted : fade(p.shown, wanted, ms, speaks && p.by.includes(0) ? 28 : p.ms);
        }
        flushed += (flush - flushed) * (1 - Math.exp(-ms / 900));
        const what = flushed.toFixed(2) + parts.map((p) => [...p.shown].map(([i, v]) => `${i} ${v.toFixed(3)}`)).join('|');
        if (what !== made) {
            made = what;
            mix(face, new Map([[calm, 1]]));
            const over = (shown, cut, much = 1) => {
                mix(piece, shown);
                piece.globalCompositeOperation = 'destination-in';
                piece.drawImage(cut, 0, 0);
                face.globalAlpha = much;
                face.drawImage(piece.canvas, 0, 0);
                face.globalAlpha = 1;
            };
            if (flushed > 0.01) over(new Map([[warm.get(calm), 1]]), cheeks, flushed);
            for (const p of parts) over(p.shown, p.hole);
        }
        const most = parts.map((p) => list[[...p.shown].reduce((x, y) => (y[1] > x[1] ? y : x))[0]].name);
        return [...new Set(most.filter((n) => n !== 'calm'))].join(', ') || 'calm';
    };

    /// Draw what `traits` gives, `lean` being turn, nod and tilt in degrees, `ms` after the
    /// last time. `more` says how flushed the cheeks are (`flush`, 0 to 1), whether the mouth
    /// speaks (`speaks`), whether the chin rests on the hand (`rests`), and whether the lean is
    /// the face's own (`own`): then it stays small and no other photograph is needed for it.
    /// Gives the names of the photographs.
    return (reading, lean, ms, attention, more = {}) => {
        way = onTheWay(way, ms, attention, more.rests);
        if (more.own) reading = reading.map((v, i) => (LEAN.includes(i) ? 0 : v));
        breath = calmly ? 0 : (breath + ms / BREATH_MS) % 1;
        const only = way > 1 && more.rests ? chin : way >= 2 ? (attention ? back : resting) : way > 1 ? (attention ? back : chin) : upright;
        let name = list[only].name;
        if (way === 0 || gone < 0.99) name = way === 0 ? make(reading, ms, more) : name;
        // Between the face and the upright photograph the head stays, so one may fade into the other.
        gone = way > 1 || (way > 0 && head && heads[head[0]] !== calm) ? 1 : gone + ((way > 0 ? 1 : 0) - gone) * (1 - Math.exp(-ms / FADE_MS));
        const size = Math.round(canvas.clientWidth * Math.min(devicePixelRatio, 2));
        const off = head ? lean.map((v, i) => v - list[heads[head[0]]].lean[i]) : lean;
        const go = along(off.map((v) => v * (1 - gone)), more.own ? 0.75 : 0.5);
        const large = go.size * (1 + BREATH * (1 - Math.cos(2 * Math.PI * breath)) / 2);
        const what = [size, way, made || name, gone.toFixed(3), (go.x * size).toFixed(1), (go.y * size).toFixed(1), (go.turned * size).toFixed(1), (large * size).toFixed(1)].join();
        if (what === drawn) return name;
        drawn = what;
        if (canvas.width !== size || canvas.height !== size) canvas.width = canvas.height = size;
        g.imageSmoothingQuality = 'high';
        g.setTransform(large * Math.cos(go.turned), large * Math.sin(go.turned), -large * Math.sin(go.turned), large * Math.cos(go.turned), (0.5 + go.x) * size, (0.5 + go.y) * size);
        g.globalAlpha = 1;
        if (gone > 0.01) {
            const p = list[only];
            // The upright one begins as close as the mirror and draws back.
            const out = only === upright ? smooth(way) : 1;
            const [x, y, w] = [p.x, p.y, p.size].map((v, i) => v + (p.whole[i] - v) * out);
            g.drawImage(sheets[p.sheet], x, y, w, w, -size / 2, -size / 2, size, size);
        }
        g.globalAlpha = 1 - gone;
        if (gone < 0.99) g.drawImage(face.canvas, -size / 2, -size / 2, size, size);
        return name;
    };
}
