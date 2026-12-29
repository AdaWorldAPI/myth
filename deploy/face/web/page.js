// Starts the landmarker, moves the picture with its scores and keeps the
// readings up to date. All of it runs in this page. The readings are an a2ui
// surface, rendered here by the same Rust the server uses.
import startMirror from './pkg/face_landmarker_witness.js';
import startPanel, { Panel } from './panel/face_page.js';
import { meet } from './partner.js';
import { mix, picture } from './picture.js';

const box = document.getElementById('readings');
const status = document.getElementById('witness-status');
const canvas = document.getElementById('picture');
// On a phone the readings would lie over the person's own face: a tap opens them.
box.firstElementChild.open = matchMedia('(min-width: 60rem) and (min-height: 32rem)').matches;

const mirrored = new URLSearchParams(location.search).get('mirror') !== '0';
canvas.classList.toggle('mirrored', mirrored);

startMirror().catch((e) => { status.textContent = 'The mirror did not load: ' + e; });

/// Somebody who answers with a face of their own, if there is one.
const partner = meet(document.body.dataset.partner, (line) => { document.getElementById('privacy').textContent = line; });

/// How long the picture takes to go most of the way to a new reading: short
/// enough not to be seen as delay, long enough to hide the steps between.
const GLIDE_MS = 45;
/// What the head reads as upright on the pictures themselves.
const UPRIGHT = 6;

function move(draw) {
    const flat = (m, t) => [m.laugh, m.open, ...m.smile, ...m.shut, ...t];
    let now = flat(mix({}, 0), [0, 0, 0]);
    let last = performance.now();
    const frame = (time) => {
        const scores = window.__mythFaceScores;
        partner?.sees(scores);
        if (scores) {
            const face = partner?.answers() ?? scores;
            const goal = flat(mix(face, face.mouthGap), [scores.turn, scores.nod - UPRIGHT, scores.tilt].map((v) => v || 0));
            const step = 1 - Math.exp(-Math.max(0, time - last) / GLIDE_MS);
            now = now.map((v, i) => v + (goal[i] - v) * step);
        }
        last = time;
        const [laugh, open, sl, sr, el, er, ...turned] = now;
        draw({ laugh, open, smile: [sl, sr], shut: [el, er] }, turned);
        requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
}
picture(canvas).then(move).catch((e) => { status.textContent = 'The picture did not load: ' + e; });

await startPanel();
const panel = new Panel();
const channels = Panel.channels();
let shown;

function refresh() {
    const scores = window.__mythFaceScores;
    if (scores === shown) return;
    shown = scores;
    box.classList.toggle('away', !scores);
    if (!scores) return;
    box.hidden = false;
    const next = document.createElement('template');
    next.innerHTML = panel.show(Float32Array.from(channels, (c) => scores[c] ?? NaN));
    // Only the fields change; the button stays, so a click is never lost.
    for (const field of next.content.querySelectorAll('[data-field-pos]')) {
        const old = box.querySelector(`[data-field-pos="${field.dataset.fieldPos}"]`);
        if (old && old.innerHTML !== field.innerHTML) old.innerHTML = field.innerHTML;
    }
}
setInterval(refresh, 100);

/// A phone left alone while somebody makes faces at it would switch its screen
/// off. The browser gives the lock back whenever the page is hidden.
async function stayAwake() {
    if (document.visibilityState !== 'visible') return;
    await navigator.wakeLock?.request('screen').catch(() => {}); // refused on a low battery
}
document.addEventListener('visibilitychange', stayAwake);
stayAwake();

box.addEventListener('click', (e) => {
    const button = e.target.closest('[data-action-ordinal]');
    const next = button && panel.act(Number(button.dataset.actionOrdinal), location.search);
    if (next) location.search = next;
});
// A tap on the panel is not the "I look into the camera" tap.
box.addEventListener('pointerdown', (e) => e.stopPropagation());
