// Starts the landmarker, moves the picture with its scores and keeps the
// readings up to date. All of it runs in this page. The readings are an a2ui
// surface, rendered here by the same Rust the server uses.
import startMirror from './pkg/face_landmarker_witness.js';
import startPanel, { Panel } from './panel/face_page.js';
import { meet } from './partner.js';
import { flat, LENGTH, mix, picture, unflat } from './picture.js';
import { ears, present } from './ears.js';
import { learn, own, READY_MS, recall, remember, share, STEPS } from './own.js';

const box = document.getElementById('readings');
const status = document.getElementById('witness-status');
const canvas = document.getElementById('picture');
// On a phone the readings would lie over the person's own face: a tap opens them.
box.firstElementChild.open = matchMedia('(min-width: 60rem) and (min-height: 32rem)').matches;

const mirrored = new URLSearchParams(location.search).get('mirror') !== '0';
canvas.classList.toggle('mirrored', mirrored);

startMirror().catch((e) => { status.textContent = 'The mirror did not load: ' + e; });

/// Somebody who answers with a face of their own, if there is one.
let heard = () => {}; // until there is something to show it in
let answered = () => {};
const partner = meet(document.body.dataset.partner, (line) => { document.getElementById('privacy').textContent = line; }, (gone) => heard(gone), (text) => answered(text));

/// How long the picture takes to go most of the way to a new reading: short
/// enough not to be seen as delay, long enough to hide the steps between.
const GLIDE_MS = 45;
/// What the head reads as upright on the pictures themselves.
const UPRIGHT = -4;

/// What the page knows of this person's face, and the readings seen through it.
let known = recall();
let raw, seen;
/// When the last readings came. A phone may need a second for one, and then the face
/// on the page is that late, whoever answers.
const came = [];
function readings() {
    const scores = window.__mythFaceScores;
    if (scores !== raw) {
        [raw, seen] = [scores, own(scores, known)];
        if (came.push(performance.now()) > 11) came.shift();
    }
    return seen;
}

function move(draw) {
    let now = Array(LENGTH + 3).fill(0);
    let last = performance.now();
    const frame = (time) => {
        const scores = readings();
        partner?.sees(scores);
        if (scores) {
            const face = partner?.answers() ?? scores;
            const goal = [...flat(mix(face, face.mouthGap)), ...[scores.turn, scores.nod - (known?.seen[0][2] ?? UPRIGHT), scores.tilt].map((v) => v || 0)];
            const step = 1 - Math.exp(-Math.max(0, time - last) / GLIDE_MS);
            now = now.map((v, i) => v + (goal[i] - v) * step);
        }
        last = time;
        draw(unflat(now), now.slice(LENGTH));
        requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
}
picture(canvas).then(move).catch((e) => { status.textContent = 'The picture did not load: ' + e; });

await startPanel();
const panel = new Panel();
const channels = Panel.channels();
let shown;

/// Where the eyes look is known from the first tap on. Only somebody who answers
/// needs it, so only then the page asks.
const ask = document.getElementById('meet');
const pace = document.getElementById('pace');
let met = !partner;

function refresh() {
    const scores = readings();
    if (scores === shown) return;
    shown = scores;
    box.classList.toggle('away', !scores);
    if (!scores) return;
    if (!met) ask.hidden = met = scores.gaze > 0;
    box.hidden = false;
    if (came.length > 10) pace.textContent = `Your face is read every ${((came[10] - came[0]) / 10000).toFixed(2)} s.`;
    const next = document.createElement('template');
    next.innerHTML = panel.show(Float32Array.from(channels, (c) => share(scores, c, known) ?? NaN));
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

/// Learning a face: the page asks, the person does, a step at a time. Nothing
/// counts while no face is in view.
const lesson = document.getElementById('learn');
const [line, bar] = [lesson.querySelector('p'), lesson.querySelector('progress')];
const [start, stop] = lesson.querySelectorAll('button');
let course = 0;

/// `then` is what the first button does.
let then;
function say(text, first, second, next = teach) {
    then = next;
    line.textContent = text;
    for (const [button, label] of [[start, first], [stop, second]]) {
        button.hidden = !label;
        button.textContent = label ?? '';
    }
    bar.hidden = Boolean(first);
    lesson.hidden = false;
}

/// Says something that ends what is being learned or told.
function instead(...what) {
    course++;
    say(...what);
}

async function teach() {
    const mine = ++course;
    const steps = [];
    for (const [i, { say: what, ms }] of STEPS.entries()) {
        say(`${i + 1} of ${STEPS.length}: ${what}`, null, 'Stop');
        const heard = [];
        let [spent, last, before] = [0, window.__mythFaceScores, performance.now()];
        while (spent < READY_MS + ms) {
            const now = await new Promise(requestAnimationFrame);
            if (mine !== course) return;
            const scores = window.__mythFaceScores;
            if (scores) spent += Math.min(now - before, 200); // a hidden page does not count
            before = now;
            bar.value = Math.max(0, spent - READY_MS) / ms;
            if (scores && scores !== last && spent > READY_MS) heard.push(scores);
            last = scores;
        }
        steps.push(heard);
    }
    const next = learn(steps);
    if (!next) return say('I saw too little of your calm face. Try again?', 'Again', 'Close');
    known = next;
    raw = undefined;
    remember(known);
    const missed = Panel.captions().filter((_, i) => known.unread.includes(channels[i]));
    say(missed.length ? `Learned. I could not read: ${missed.join(', ')}. More light may help.` : 'Learned. This is your face now.', 'Again', 'Close');
}

function rest() {
    course++;
    lesson.hidden = true;
}
start.addEventListener('click', () => then());
stop.addEventListener('click', rest);

/// The second button of the panel; the first changes the page's address.
const LEARN = 1;
box.addEventListener('click', (e) => {
    const button = e.target.closest('[data-action-ordinal]');
    if (!button) return;
    const ordinal = Number(button.dataset.actionOrdinal);
    const next = panel.act(ordinal, location.search);
    if (next) location.search = next;
    else if (ordinal === LEARN) teach();
});

/// Telling a partner what is behind a face: a feeling is picked, then the face that
/// goes with it is shown. What they make of a face stands in the heading.
const feeling = document.getElementById('feeling');
const [head, field, list, note] = ['summary', 'input', 'datalist', 'p'].map((tag) => feeling.querySelector(tag));
const [show, memory] = feeling.querySelectorAll('button');
const SAY_MS = 1500;

heard = (gone) => {
    if (gone === true) instead('Everything about you is deleted.', 'Good', null, rest);
    if (gone === false) instead('It could not be deleted now. Please try again in a moment.', 'Close', null, rest);
    const names = [...partner.feelings().keys()].sort();
    if (list.childElementCount !== names.length) {
        list.replaceChildren(...names.map((value) => Object.assign(document.createElement('option'), { value })));
    }
    feeling.hidden = !names.length;
};

/// The question they asked, and on which connection. It stays while the person is at it.
let [question, asked] = [0, 0];

function guess() {
    if (feeling.hidden) return;
    const at = feeling.firstElementChild.open && (field.value || document.activeElement === field);
    if (partner.asks()) [question, asked] = [partner.asks(), partner.line()];
    else if (!at || partner.line() !== asked) question = 0;
    const n = partner.behind();
    const name = [...partner.feelings()].find(([, v]) => v === Math.abs(n))?.[0];
    const text = question ? 'What was behind that face?' : name ? `I think: ${n < 0 ? 'the opposite of ' : ''}${name}` : 'What is behind your face?';
    if (head.textContent !== text) head.textContent = text;
    show.textContent = question ? 'Answer' : 'Show it';
    memory.textContent = partner.known() ? 'Forget me' : 'Remember me';
    const count = partner.remembered();
    if (!partner.known()) note.textContent = 'I forget what you show me when you go.';
    else note.textContent = Number.isNaN(count) ? 'My memory of you is not open.' : `I remember ${count} of your faces.`;
}
if (partner) {
    heard();
    setInterval(guess, 200);
}

async function tell() {
    const name = field.value.trim();
    const number = partner.feelings().get(name);
    if (!number) return instead('Pick one of the feelings in the list first.', 'Close', null, rest);
    if (question) {
        const to = question;
        [question, field.value] = [0, ''];
        feeling.firstElementChild.open = false;
        if (partner.line() === asked && partner.explains(number, to)) return instead(`Thank you. That was ${name}.`, 'Good', null, rest);
        return instead('The connection is gone, so I did not get it.', 'Close', null, rest);
    }
    const line = partner.line();
    const lost = () => instead('The connection is gone, so I did not get it. Please try again in a moment.', 'Again', 'Close', tell);
    if (!line) return lost();
    const mine = ++course;
    feeling.firstElementChild.open = false; // it lies over the person's own face
    say(`Show it now: ${name}`, null, 'Stop');
    let [spent, before, said] = [0, performance.now(), false];
    while (spent < READY_MS + SAY_MS && mine === course) {
        const now = await new Promise(requestAnimationFrame);
        if (mine === course && partner.line() !== line) return lost();
        if (window.__mythFaceScores) spent += Math.min(now - before, 200);
        before = now;
        bar.value = Math.max(0, spent - READY_MS) / SAY_MS;
        if (!said && spent > READY_MS) [said] = [true, partner.says(number)];
    }
    if (said) partner.says(0);
    if (mine === course) say(`I have seen it: ${name}. Show me again later and I will know it.`, 'Again', 'Close', tell);
}

function rememberMe() {
    if (partner.known()) return instead('Delete everything I know about you?', 'Delete', 'Keep', () => { rest(); partner.forget(); });
    instead(`Shall I remember you? ${partner.host} then keeps the faces you explain from now on: 52 numbers each, what you said, and how it was for me. No picture, no name. You can have it deleted here at any time.`, 'Remember me', 'Not now', () => { rest(); partner.keep(); });
}
show.addEventListener('click', tell);
// The list offers only what fits the text that is there.
field.addEventListener('focus', () => { field.value = ''; });
memory.addEventListener('click', rememberMe);

/// Talking: what the person says is written down here, in the page, and only the text
/// goes to the partner.
const talk = document.getElementById('talk');
const [mouth, words] = [talk.querySelector('button'), talk.querySelector('p')];
const DOES = { off: '', loading: 'One moment, I am getting my ears…', listening: 'I am listening.', speaking: 'I hear you…', writing: 'I hear you…' };
if (partner && await present()) {
    let [on, does, last] = [false, '', []];
    const show = () => {
        const text = [...last, does].filter(Boolean).join('\n');
        if (words.textContent !== text) words.textContent = text;
    };
    const hearing = ears((how) => {
        does = DOES[how] ?? how;
        if (!(how in DOES) || how === 'off') on = false;
        mouth.textContent = on ? 'Stop' : 'Talk';
        show();
    }, (text) => {
        last = [`You: ${text}`];
        if (!partner.tells(text)) last.push('The connection is gone, so I did not get it.');
        show();
    });
    answered = (text) => {
        last = [...last.slice(-1), text];
        show();
    };
    mouth.addEventListener('click', () => {
        on = !on;
        if (on) hearing.start();
        else hearing.stop();
    });
    // Nobody listens in a page that is not looked at.
    document.addEventListener('visibilitychange', () => { if (on && document.visibilityState !== 'visible') hearing.stop(); });
    setInterval(() => {
        talk.hidden = !partner.listens() && !on;
    }, 200);
}

// A tap on these is not the "I look into the camera" tap.
for (const place of [box, lesson, feeling, talk]) place.addEventListener('pointerdown', (e) => e.stopPropagation());

// The first time, offer it as soon as there is a face.
if (!known) {
    const offer = setInterval(() => {
        if (!window.__mythFaceScores) return;
        clearInterval(offer);
        if (!course) say('Every face is different. Shall I learn yours? It takes 40 seconds and stays in this browser.', 'Learn my face', 'Not now');
    }, 500);
}
