// Starts the landmarker, moves the picture with its scores and keeps the
// readings up to date. All of it runs in this page. The readings are an a2ui
// surface, rendered here by the same Rust the server uses.
import startMirror from './pkg/face_landmarker_witness.js';
import startPanel, { Panel } from './panel/face_page.js';
import { meet } from './responder.js';
import { PATIENCE_MS, picture, traits } from './picture.js';
import { ears, present } from './ears.js';
import { learn, onPhotos, own, READY_MS, recall, remember, share, STEPS } from './own.js';

const box = document.getElementById('readings');
const status = document.getElementById('witness-status');
const canvas = document.getElementById('picture');
const lesson = document.getElementById('learn');
const feeling = document.getElementById('feeling');
const talk = document.getElementById('talk');
// On a phone the readings would lie over the person's own face: a tap opens them.
box.firstElementChild.open = matchMedia('(min-width: 60rem) and (min-height: 32rem)').matches;

const mirrored = new URLSearchParams(location.search).get('mirror') !== '0';
canvas.classList.toggle('mirrored', mirrored);

startMirror().catch((e) => { status.textContent = 'The mirror did not load: ' + e; });

/// The service that computes the drawn face, if there is one.
let heard = () => {}; // until there is something to show it in
let answered = () => {};
const responder = meet(document.body.dataset.responder, (line) => { document.getElementById('privacy').textContent = line; }, (gone) => heard(gone), (text) => answered(text));

/// How long the picture takes to go most of the way to a new reading: short
/// enough not to be seen as delay, long enough to hide the steps between.
const GLIDE_MS = 45;
/// What the head reads as upright on the photographs themselves.
const UPRIGHT = -6;
/// What `gaze` says when the eyes look away from the face on the page.
const AWAY = 3;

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
    let now = [...traits({}, 0, [0, 0, 0]), 0, 0, 0]; // and the lean itself
    let last = performance.now();
    let [met, alone] = [false, 0];
    const frame = (time) => {
        const scores = readings();
        responder?.sees(scores);
        if (scores) {
            const face = onPhotos(responder?.answers() ?? scores, known);
            const lean = [scores.turn, scores.nod - (known?.seen[0][2] ?? UPRIGHT), scores.tilt].map((v) => v || 0);
            const goal = [...traits(face, face.mouthGap, lean), ...lean];
            const step = 1 - Math.exp(-Math.max(0, time - last) / GLIDE_MS);
            now = now.map((v, i) => v + (goal[i] - v) * step);
        }
        // A hidden page draws nothing, and that time does not count.
        const ms = Math.min(Math.max(0, time - last), 200);
        last = time;
        met ||= Boolean(scores);
        // Who talks, reads a question here or answers one looks away from the face, but not from the page.
        const busy = !lesson.hidden || talk.classList.contains('on') || (!feeling.hidden && feeling.firstElementChild.open);
        alone = !met || (scores && (busy || scores.gaze !== AWAY)) ? 0 : alone + ms;
        canvas.dataset.shows = draw(now.slice(0, -3), now.slice(-3), ms, alone < PATIENCE_MS);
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
let met = !responder;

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

/// Labelling a face: a feeling is picked, then the face that
/// goes with it is shown. What they make of a face stands in the heading.
const [head, field, list, note] = ['summary', 'input', 'datalist', 'p'].map((tag) => feeling.querySelector(tag));
const [show, memory] = feeling.querySelectorAll('button');
const SAY_MS = 1500;

heard = (gone) => {
    if (gone === true) instead('Everything about you is deleted.', 'Good', null, rest);
    if (gone === false) instead('It could not be deleted now. Please try again in a moment.', 'Close', null, rest);
    const names = [...responder.feelings().keys()].sort();
    if (list.childElementCount !== names.length) {
        list.replaceChildren(...names.map((value) => Object.assign(document.createElement('option'), { value })));
    }
    feeling.hidden = !names.length;
};

/// The question they asked, and on which connection. It stays while the person is at it.
let [question, asked] = [0, 0];

/// A moment of the game they would like a feeling for, on the same terms.
let [moment, happened] = [null, 0];
/// What stood out in it, by its number.
const MOMENTS = [, 'I got you', 'You got me', 'That was close', 'I found something', 'I lost something', 'We did that together'];

function guess() {
    if (feeling.hidden) return;
    const at = feeling.firstElementChild.open && (field.value || document.activeElement === field);
    if (responder.asks()) [question, asked] = [responder.asks(), responder.line()];
    else if (!at || responder.line() !== asked) question = 0;
    if (!at || (moment && responder.line() !== happened)) [moment, happened] = [responder.moment(), responder.line()];
    const n = responder.behind();
    const name = [...responder.feelings()].find(([, v]) => v === Math.abs(n))?.[0];
    const text = question ? 'What was behind that face?' : moment ? `${MOMENTS[moment.what] ?? 'Something happened'}! What does that feel like?` : name ? `I think: ${n < 0 ? 'the opposite of ' : ''}${name}` : 'What is behind your face?';
    if (head.textContent !== text) head.textContent = text;
    show.textContent = question || moment ? 'Answer' : 'Show it';
    memory.textContent = responder.known() ? 'Forget me' : 'Remember me';
    const count = responder.remembered();
    if (!responder.known()) note.textContent = 'I forget what you show me when you go.';
    else note.textContent = Number.isNaN(count) ? 'My memory of you is not open.' : `I remember ${count} of your faces.`;
}
if (responder) {
    heard();
    setInterval(guess, 200);
}

/// The mode. In the second the meter fills; once it is full the third begins by itself.
const ways = document.getElementById('ways');
const progress = ways.querySelector('meter');
if (responder) {
    ways.addEventListener('change', (e) => responder.use(Number(e.target.value)));
    ways.addEventListener('pointerdown', (e) => e.stopPropagation());
    ways.querySelector(`[value="${responder.way()}"]`).checked = true;
    setInterval(() => {
        ways.hidden = !responder.line();
        progress.hidden = responder.way() !== 2 || Number.isNaN(responder.progress());
        if (!progress.hidden) progress.value = responder.progress();
    }, 200);
}

/// What the figure is after, by its number.
const AFTER = [, 'Going for you', 'Getting out of here', 'Getting health', 'Getting armor', 'Getting a weapon', 'Getting ammo', 'Looking for you'];

/// The same in words, with where it comes from.
function planned({ after, sure, seen, learned }) {
    const eyes = ['', ' You see me.', ' You do not see me.'][seen] ?? '';
    const known = `I have seen ${learned} of your moves.`;
    if (!AFTER[after]) return `I am in the game.${eyes}\nI am still watching how you play, and the game moves me. ${known}`;
    return `${AFTER[after]}.${eyes}\nI do what you did, ${Math.round(sure * 100)} % sure. ${known}`;
}

/// The game, if the service has one.
const game = document.getElementById('game');
const [join, state] = [game.querySelector('button'), game.querySelector('p')];
if (responder) {
    let [wanted, since] = [false, 0];
    join.addEventListener('click', () => {
        [wanted, since] = [!wanted, performance.now()];
        responder.plays(wanted);
    });
    setInterval(() => {
        const now = responder.game();
        game.hidden = !now && !wanted;
        join.textContent = wanted ? 'Stop playing' : 'Play';
        // Asked for and still not on the way: somebody else is in it.
        const taken = now === 1 && performance.now() - since > 2000;
        const text = !wanted ? '' : now === 3 ? (responder.plan() ? planned(responder.plan()) : 'I am in the game.') : taken ? 'Somebody else is playing. Stop and try again later.' : 'Looking for the game…';
        // What changes every moment is not to be read out each time.
        state.ariaLive = responder.plan() ? 'off' : 'polite';
        if (state.textContent !== text) state.textContent = text;
    }, 200);
}

async function tell() {
    const name = field.value.trim();
    const number = responder.feelings().get(name);
    if (!number) return instead('Pick one of the feelings in the list first.', 'Close', null, rest);
    if (question) {
        const to = question;
        [question, field.value] = [0, ''];
        feeling.firstElementChild.open = false;
        if (responder.line() === asked && responder.explains(number, to)) return instead(`Thank you. That was ${name}.`, 'Good', null, rest);
        return instead('The connection is gone, so I did not get it.', 'Close', null, rest);
    }
    if (moment) {
        const { number: which } = moment;
        [moment, field.value] = [null, ''];
        feeling.firstElementChild.open = false;
        if (responder.line() === happened && responder.felt(number, which)) return instead(`Thank you. That feels like ${name}.`, 'Good', null, rest);
        return instead('The connection is gone, so I did not get it.', 'Close', null, rest);
    }
    const line = responder.line();
    const lost = () => instead('The connection is gone, so I did not get it. Please try again in a moment.', 'Again', 'Close', tell);
    if (!line) return lost();
    const mine = ++course;
    feeling.firstElementChild.open = false; // it lies over the person's own face
    say(`Show it now: ${name}`, null, 'Stop');
    let [spent, before, said] = [0, performance.now(), false];
    while (spent < READY_MS + SAY_MS && mine === course) {
        const now = await new Promise(requestAnimationFrame);
        if (mine === course && responder.line() !== line) return lost();
        if (window.__mythFaceScores) spent += Math.min(now - before, 200);
        before = now;
        bar.value = Math.max(0, spent - READY_MS) / SAY_MS;
        if (!said && spent > READY_MS) [said] = [true, responder.says(number)];
    }
    if (said) responder.says(0);
    if (mine === course) say(`I have seen it: ${name}. Show me again later and I will know it.`, 'Again', 'Close', tell);
}

function rememberMe() {
    if (responder.known()) return instead('Delete everything I know about you?', 'Delete', 'Keep', () => { rest(); responder.forget(); });
    instead(`Shall I remember you? ${responder.host} then keeps the faces you explain from now on: 52 numbers each, what you said, and the state of the service at that moment. If you play, also what you went for in which situation. No picture, no name. You can have it deleted here at any time.`, 'Remember me', 'Not now', () => { rest(); responder.keep(); });
}
show.addEventListener('click', tell);
// The list offers only what fits the text that is there.
field.addEventListener('focus', () => { field.value = ''; });
memory.addEventListener('click', rememberMe);

/// Talking: what the person says is written down here, in the page, and only the text
/// goes to the responder.
const [mouth, words] = [talk.querySelector('button'), talk.querySelector('p')];
const DOES = { off: '', loading: 'One moment, I am getting my ears…', listening: 'I am listening.', speaking: 'I hear you…', writing: 'I hear you…' };
if (responder && await present()) {
    let [on, does, last] = [false, '', []];
    const show = () => {
        const text = [...last, does].filter(Boolean).join('\n');
        if (words.textContent !== text) words.textContent = text;
    };
    const hearing = ears((how) => {
        does = DOES[how] ?? how;
        if (!(how in DOES) || how === 'off') on = false;
        mouth.textContent = on ? 'Stop' : 'Talk';
        talk.classList.toggle('on', on);
        show();
    }, (text) => {
        last = [`You: ${text}`];
        if (!responder.tells(text)) last.push('The connection is gone, so I did not get it.');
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
        talk.hidden = !responder.listens() && !on;
    }, 200);
}

// A tap on these is not the "I look into the camera" tap.
for (const place of [box, lesson, feeling, talk, game]) place.addEventListener('pointerdown', (e) => e.stopPropagation());

// The first time, offer it as soon as there is a face.
if (!known) {
    const offer = setInterval(() => {
        if (!window.__mythFaceScores) return;
        clearInterval(offer);
        if (!course) say('Every face is different. Shall I learn yours? It takes 40 seconds and stays in this browser.', 'Learn my face', 'Not now');
    }, 500);
}
