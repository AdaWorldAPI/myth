// What a face reads as differs from person to person and with the angle of the
// camera: a beard hides a smile, and seen from below the brows look raised. Here
// the page learns one face: how it reads at rest, at every angle it was seen
// from, and how far each expression goes. Then a full smile is a full smile,
// whatever number the landmarker has for it.

/// What each step asks for. The first is the face at rest; the others are the
/// strongest the person can do. The eyes come last, and a `bell` says when it is over: nobody
/// reads with closed eyes.
export const STEPS = [
    { say: 'Keep a calm face. Slowly move your head up, down, left and right.', ms: 8000 },
    { say: 'Smile as wide as you can, lips closed.', ms: 3500 },
    { say: 'Laugh and show your teeth.', ms: 3500 },
    { say: 'Open your mouth as wide as you can.', ms: 3500 },
    { say: 'Raise your eyebrows as high as you can.', ms: 3500 },
    { say: 'Pull your eyebrows down and together.', ms: 3500 },
    { say: 'Purse your lips for a kiss.', ms: 3500 },
    { say: 'Wink with your left eye and hold it.', ms: 2500 },
    { say: 'Wink with your right eye and hold it.', ms: 2500 },
    { say: 'Close both eyes until you hear a tone.', ms: 3000, bell: true },
];
/// The time to read a step and to get there; not measured.
export const READY_MS = 1500;

/// The channels that are learned, and the number each has at full strength.
const FULL = {
    mouthSmileLeft: 0.56, mouthSmileRight: 0.56, mouthUpperUpLeft: 0.745, mouthUpperUpRight: 0.745,
    mouthGap: 0.56, jawOpen: 0.87, mouthPucker: 1,
    browInnerUp: 0.88, browOuterUpLeft: 0.95, browOuterUpRight: 0.95, browDownLeft: 0.36, browDownRight: 0.36,
};
const LIDS = ['eyeBlinkLeft', 'eyeBlinkRight'];
/// The steps that belong to them, in the order of `LIDS`, and the one for both.
const WINKS = [7, 8];
const BOTH = 9;
/// Neither have these; their rest becomes that of the face on the page, which is
/// the number here. Where the eyes look is among them: in the first step they stay
/// on the screen while the head moves, so that is what looking at the page reads as.
const REST = {
    eyeLookUpLeft: 0.14, eyeLookUpRight: 0.11, eyeLookDownLeft: 0.05, eyeLookDownRight: 0.07,
    eyeLookInLeft: 0.01, eyeLookInRight: 0.15, eyeLookOutLeft: 0.18, eyeLookOutRight: 0.03,
    eyeSquintLeft: 0.42, eyeSquintRight: 0.17, eyeWideLeft: 0, eyeWideRight: 0,
    mouthStretchLeft: 0, mouthStretchRight: 0, mouthFrownLeft: 0, mouthFrownRight: 0,
    mouthShrugLower: 0.04, mouthRollLower: 0, mouthRollUpper: 0, mouthLeft: 0, mouthRight: 0,
};
/// What an open eye may read as before it counts as half shut.
const OPEN_EYE = 0.1;
/// An expression that moves its channel by less than this share of full
/// strength cannot be told from noise.
const LEAST = 0.04;

const DEGREES = 20;
const pose = (s, seen) => ['nod', 'turn'].flatMap((axis, i) => {
    const [lo, hi, middle] = seen[i];
    const at = Math.min(hi, Math.max(lo, Number.isFinite(s[axis]) ? s[axis] : middle)); // no guess beyond what was seen
    return [(at - middle) / DEGREES, ((at - middle) / DEGREES) ** 2];
});

const sorted = (v) => [...v].sort((a, b) => a - b);
const quantile = (v, q) => sorted(v)[Math.round((v.length - 1) * q)];
const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;

/// Least squares of `y` over the columns of `x`, about their means. An angle that
/// was hardly varied gets hardly any slope.
function fit(x, y) {
    const middle = x[0].map((_, i) => mean(x.map((r) => r[i])));
    const base = mean(y);
    const rows = x.map((r) => r.map((v, i) => v - middle[i]));
    const n = middle.length;
    const m = middle.map((_, i) => [...middle.map((_, j) => mean(rows.map((r) => r[i] * r[j])) + (i === j ? 0.002 : 0)), mean(rows.map((r, k) => r[i] * (y[k] - base)))]);
    for (let i = 0; i < n; i++) { // the matrix is positive definite: no pivots needed
        for (let k = 0; k < n; k++) {
            if (k === i) continue;
            const f = m[k][i] / m[i][i];
            for (let j = i; j <= n; j++) m[k][j] -= f * m[i][j];
        }
    }
    const slope = m.map((r, i) => r[n] / r[i]);
    return [base - slope.reduce((a, b, i) => a + b * middle[i], 0), ...slope];
}
const at = (f, x) => f[0] + x.reduce((a, b, i) => a + b * f[i + 1], 0);

/// Learn a face from the readings of every step, in the order of `STEPS`.
/// `null` if the face at rest was hardly seen.
export function learn(steps) {
    const calm = steps[0].filter((s) => Number.isFinite(s.nod) && Number.isFinite(s.turn));
    if (calm.length < 12) return null;
    const seen = ['nod', 'turn'].map((axis) => {
        const v = calm.map((s) => s[axis]);
        return [quantile(v, 0.02), quantile(v, 0.98), quantile(v, 0.5)];
    });
    const known = { seen, rest: {}, noise: {}, top: {}, shut: {}, unread: [] };
    for (const name of [...Object.keys(FULL), ...LIDS, ...Object.keys(REST)]) {
        const read = calm.filter((s) => Number.isFinite(s[name]));
        if (read.length < 12) continue;
        // A blink or a twitch is not the face at rest.
        const limit = quantile(read.map((s) => s[name]), 0.5) + 0.35 * (FULL[name] ?? 1);
        const still = LIDS.includes(name) ? read.filter((s) => s[name] <= limit) : read;
        const x = still.map((s) => pose(s, seen));
        const rest = fit(x, still.map((s) => s[name]));
        const off = still.map((s, i) => s[name] - at(rest, x[i]));
        known.rest[name] = rest;
        known.noise[name] = Math.sqrt(mean(off.map((v) => v * v)));
        if (LIDS.includes(name)) {
            // How far this eye goes when it is closed. Not everybody can wink, so that only counts if it went as far.
            const far = (s) => (s?.length >= 4 ? quantile(s.map((r) => (r[name] ?? 0) - at(rest, pose(r, seen))), 0.6) : 0);
            const [both, wink] = [far(steps[BOTH]), far(steps[WINKS[LIDS.indexOf(name)]])];
            const shut = wink > 0.7 * both && both > 0 ? (both + wink) / 2 : Math.max(both, wink);
            if (shut >= Math.max(0.06, 2 * known.noise[name])) known.shut[name] = shut;
        }
        if (!FULL[name]) continue;
        // A wink pulls at the mouth and the brows, too, and is no smile.
        const reach = steps.slice(1, WINKS[0]).filter((s) => s.length >= 5)
            .map((s) => quantile(s.map((r) => (r[name] ?? 0) - at(rest, pose(r, seen))), 0.8));
        const top = Math.max(0, ...reach);
        if (top >= Math.max(LEAST * FULL[name], 4 * known.noise[name])) known.top[name] = top;
        else known.unread.push(name);
    }
    return known;
}

/// The readings as if the person's face were the one on the page: at rest nothing
/// shows, and their strongest is full strength. The order of the names stays.
export function own(scores, known) {
    if (!scores || !known) return scores;
    const x = pose(scores, known.seen);
    const next = { ...scores };
    for (const [name, rest] of Object.entries(known.rest)) {
        if (!Number.isFinite(scores[name])) continue;
        if (known.shut?.[name]) {
            // Nobody closes them as far each time.
            const [over, all] = [scores[name] - at(rest, x) - known.noise[name], 0.85 * known.shut[name] - known.noise[name]];
            next[name] = Math.min(1, Math.max(0, over / Math.max(0.03, all)));
            continue;
        }
        if (LIDS.includes(name)) {
            next[name] = Math.max(0, scores[name] - Math.max(0, at(rest, x) - OPEN_EYE));
            continue;
        }
        const over = Math.max(0, scores[name] - at(rest, x) - known.noise[name]);
        if (name in REST) {
            next[name] = Math.min(1, over + REST[name]);
            continue;
        }
        const top = known.top[name];
        next[name] = Math.min(FULL[name], top ? over / (top - known.noise[name]) * FULL[name] : over);
    }
    return next;
}

/// How far each eye is closed, 0 to 1, whatever it reads as: heavy lids and a phone held low read as 0.12 to 0.35
/// when they are open and 0.45 when they are closed, wide eyes as 0.05 and 0.85. What an eye reads as three
/// quarters of the time is open, and the farthest it goes is closed. That goes on all the time, for somebody who gets
/// tired has other lids than an hour ago; a learned face is only where it begins. Chosen: how fast it goes.
export function lids() {
    let [eyes, from] = [{}, undefined];
    return (scores, ms, known) => {
        if (!scores) return scores;
        if (from !== known || !eyes[LIDS[0]]) {
            eyes = Object.fromEntries(LIDS.map((name) => [name, known?.shut?.[name] ? { open: 0.15, shut: 0.95 } : { open: 0.3, shut: 0.45 }]));
            from = known;
        }
        const next = { ...scores };
        const dt = Math.min(Math.max(0, ms), 1000) / 1000;
        for (const [name, eye] of Object.entries(eyes)) {
            const read = scores[name];
            if (!Number.isFinite(read)) continue;
            const share = () => Math.min(1, Math.max(0, (read - eye.open) / (0.85 * (eye.shut - eye.open)))); // nobody closes them as far each time
            const step = 0.1 * dt * (share() > 0.6 ? 0.25 : 1) * (read > eye.open ? 0.75 : -0.25);
            eye.open = Math.min(0.6, Math.max(0, eye.open + step));
            eye.shut = Math.max(0.4, eye.open + 0.11, read > eye.shut ? (eye.shut + read) / 2 : eye.shut - 0.0005 * dt);
            next[name] = share();
        }
        return next;
    };
}

/// What the landmarker reads on the photographs at full strength, where that is not what
/// `FULL` has. `FULL` stays as it is: whoever answers has learned faces on that scale.
const PHOTOS = {
    mouthSmileLeft: 0.95, mouthSmileRight: 0.95, mouthUpperUpLeft: 0.86, mouthUpperUpRight: 0.86,
    mouthGap: 0.32, browInnerUp: 0.98, browDownLeft: 0.5, browDownRight: 0.5,
};

/// How far the mouth is open at a score of `jawOpen`, as read on the photographs:
/// 0.13 at 0.29, 0.24 at 0.54, 0.32 at 0.68.
const gap = (jaw) => jaw * 0.46;

/// A face on the scale of a learned person, on that of the photographs. A responder sends
/// no opening of the mouth; it follows from the jaw.
export function onPhotos(scores, known) {
    const next = { ...scores };
    if (!('mouthGap' in scores)) next.mouthGap = gap(scores.jawOpen ?? 0);
    if (!known) return next;
    for (const [name, full] of Object.entries(PHOTOS)) {
        if (known.rest[name] && Number.isFinite(scores[name])) next[name] = scores[name] / FULL[name] * full;
    }
    return next;
}

/// What the landmarker reads of a faint smile on the photographs is already high: 0.5 of the
/// second of five. A face that says how far its muscles are drawn is brought onto that scale.
export function drawn(scores) {
    const next = { ...scores };
    for (const [names, power] of [[['mouthSmileLeft', 'mouthSmileRight'], 0.62], [['browInnerUp', 'browOuterUpLeft', 'browOuterUpRight'], 0.75], [['browDownLeft', 'browDownRight'], 0.8]]) {
        for (const n of names) if (next[n] > 0) next[n] = next[n] ** power;
    }
    return next;
}

/// How strong an expression is, `0..=1` of the person's own strongest.
export const share = (scores, name, known) => (known?.rest[name] && FULL[name] ? scores[name] / FULL[name] : scores[name]);

const PLACE = 'face-page.own.2';

/// What was learned stays in this browser.
export function remember(known) {
    try { localStorage.setItem(PLACE, JSON.stringify(known)); } catch { /* it lasts until the page is closed */ }
}

export function recall() {
    try {
        const known = JSON.parse(localStorage.getItem(PLACE));
        return known?.rest && known.seen?.length === 2 ? known : null;
    } catch { return null; }
}
