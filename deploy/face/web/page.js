// Starts the landmarker, moves the picture with its scores and keeps the
// readings up to date. All of it runs in this page. The readings are an a2ui
// surface, rendered here by the same Rust the server uses.
import startMirror from './pkg/face_landmarker_witness.js';
import startPanel, { Panel } from './panel/face_page.js';
import { meet, returns } from './responder.js';
import { gapNow, glide, longEnough, PARTS, PATIENCE_MS, picture, traits } from './picture.js';
import { ears, present } from './ears.js';
import { back, brought, list, missing, turns } from './chats.js';
import { speaking, voice } from './voice.js';
import { drawn, learn, lids, onPhotos, own, READY_MS, recall, remember, share, STEPS } from './own.js';

const box = document.getElementById('readings');
const status = document.getElementById('witness-status');
const canvas = document.getElementById('picture');
const lesson = document.getElementById('learn');
const memory = document.getElementById('memory');
const talk = document.getElementById('talk');
/// Everything that is not the two of them, behind one button.
const [menu, more] = ['menu', 'more'].map((id) => document.getElementById(id));
const opens = (is) => { more.classList.toggle('open', is); menu.ariaExpanded = String(is); };
menu.addEventListener('click', () => opens(!more.classList.contains('open')));
// On a phone the readings would lie over the person's own face: a tap opens them.
box.firstElementChild.open = !document.body.dataset.responder && matchMedia('(min-width: 60rem) and (min-height: 32rem)').matches;

const mirrored = new URLSearchParams(location.search).get('mirror') !== '0';
canvas.classList.toggle('mirrored', mirrored);

/// Without a camera the two write to each other, and what was said stays to be read.
const letters = Boolean(document.body.dataset.responder) && new URLSearchParams(location.search).get('camera') === '0';
if (letters) document.getElementById('witness-setup').hidden = true;
else startMirror().catch((e) => { status.textContent = 'The mirror did not load: ' + e; });

/// The service that computes the drawn face, if there is one.
let heard = () => {}; // until there is something to show it in
let answered = () => {};
let understood = () => {};
const says = voice(() => responder?.hears());
/// What somebody's chat asks for, before the address is read for anything else.
returns();
let wish = brought();
const responder = meet(document.body.dataset.responder, (line) => { document.getElementById('privacy').textContent = line; }, (gone) => heard(gone), (text) => answered(text), (sound) => { if (!letters || talk.classList.contains('on')) says.play(sound); }, (what) => understood(what), { open: document.body.dataset.guest, asks: true, writes: letters });
document.body.classList.toggle('meets', Boolean(responder));
document.body.classList.toggle('writes', letters);
// A browser plays no sound before the first tap or key.
// Who writes does not want to be talked to aloud, unless they talk themselves.
if (responder && !letters) for (const first of ['pointerup', 'click', 'keydown']) addEventListener(first, () => says.wake(), true); // before any button keeps it to itself

/// Somebody wants the song to end: it fades, and whoever sings it knows. A tap on the face does that, and so does a word.
const fades = () => {
    const was = says.fades();
    if (was) responder?.ended();
    return was;
};
canvas.addEventListener('pointerup', fades);

/// The same with a camera, or without one. What is behind the # goes along.
const way = document.getElementById('other');
way.hidden = !responder;
way.textContent = letters ? 'With the camera' : 'Only write';
way.addEventListener('click', (e) => {
    e.preventDefault();
    const query = new URLSearchParams(location.search);
    query.set('camera', '0');
    // The plain address knows what the camera needs.
    if (letters) query.delete('camera');
    location.assign(`./${letters && !query.has('models') ? '' : `?${query}`}${location.hash}`);
});

/// The page as an app with a window and an icon of its own, where whoever serves it lays a manifest beside it, with a
/// name and icons. The browser says when it can be installed; one that never does shows no button.
///
/// On an iPhone or iPad no page can ask, and an app there shares nothing with the browser. So it gets no manifest: then
/// the address goes along as it is, and that has the key in it.
const ABOUT = './app/manifest.json';
const APPLE = 'standalone' in navigator;
const install = document.getElementById('install');
if (matchMedia('(pointer: coarse)').matches) install.textContent = 'Home screen';
fetch(ABOUT).then((r) => (r.ok ? r.json() : null)).then((app) => {
    if (!app) return;
    document.title = app.name;
    if (APPLE) {
        for (const [name, content] of [['apple-mobile-web-app-capable', 'yes'], ['apple-mobile-web-app-title', app.name]]) document.head.append(Object.assign(document.createElement('meta'), { name, content }));
        install.hidden = navigator.standalone || !responder;
    }
    for (const [rel, href] of [...(APPLE ? [] : [['manifest', ABOUT]]), ['icon', app.icons[0].src], ['apple-touch-icon', app.icons[0].src]]) {
        document.querySelector(`link[rel="${rel}"]`)?.remove();
        document.head.append(Object.assign(document.createElement('link'), { rel, href }));
    }
}).catch(() => {}); // then it is a page and no app
let offer = null;
addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    offer = e;
    install.hidden = false;
});
install.addEventListener('click', () => {
    if (APPLE) {
        give();
        return instead('Tap Share in your browser, then "Add to Home Screen".', 'Done', null, () => { rest(); hide(); });
    }
    install.hidden = true;
    offer?.prompt();
    offer = null;
});
addEventListener('appinstalled', () => {
    install.hidden = true;
    responder?.installed();
});

/// What of the traits is the mouth, and what the lids.
const [LIPS, LIDS] = [PARTS.mouth.by, [3, 4, 5, 6]].map((all) => new Set(all));
/// What the head reads as upright on the photographs themselves.
const UPRIGHT = -6;
/// What `gaze` says when the eyes look away from the face on the page.
const AWAY = 3;

/// What the page knows of this person's face, and the readings seen through it.
let known = recall();
let raw, seen;
const eyes = lids();
/// When the last readings came. A phone may need a second for one, and then the face
/// on the page is that late, whoever answers.
const came = [];
function readings() {
    const scores = window.__mythFaceScores;
    if (scores !== raw) {
        const time = performance.now();
        [raw, seen] = [scores, eyes(own(scores, known), time - (came.at(-1) ?? time), known)];
        if (came.push(time) > 11) came.shift();
    }
    return seen;
}

function move(draw) {
    let now = [...traits({}, 0, [0, 0, 0]), 0, 0, 0]; // and the lean itself
    let last = performance.now();
    let [met, alone, own, mouth] = [false, 0, null, null];
    const on = [...now]; // what is on its way, see `glide`
    let [heardOf, at, gap] = [null, performance.now(), 33];
    const frame = (time) => {
        const scores = readings();
        responder?.sees(scores);
        own = responder?.own();
        // One with a life of its own goes on, also while nobody is seen.
        if (scores || (own && responder.answers())) {
            // A face that moves by itself is not on the scale of this person.
            let face = own ? drawn(onPhotos(responder.answers() ?? {}, null)) : onPhotos(responder?.answers() ?? scores, known);
            mouth = says.mouth();
            if (mouth) face = speaking(face, mouth);
            const lean = own ? own.head : [scores.turn, scores.nod - (known?.seen[0][2] ?? UPRIGHT), scores.tilt].map((v) => v || 0);
            const goal = [...traits(face, face.mouthGap, lean), ...lean];
            const from = own ? responder.answers() : scores;
            if (from !== heardOf) [heardOf, at, gap] = [from, time, gapNow(gap, Math.min(time - at, 1000))];
            const long = longEnough(gap);
            // Lips that speak have no time, and lids have less than the rest.
            glide(now, on, goal, Math.min(Math.max(0, time - last), 200), (i) => (mouth && LIPS.has(i) ? 12 : LIDS.has(i) ? 0.55 * long : long));
        }
        // A hidden page draws nothing, and that time does not count.
        const ms = Math.min(Math.max(0, time - last), 200);
        last = time;
        met ||= Boolean(scores);
        // Who talks, reads a question here or answers one looks away from the face, but not from the page.
        const busy = !lesson.hidden || more.classList.contains('open') || talk.classList.contains('on') || talk.matches(':has(input:focus)') || says.busy();
        alone = !met || (scores && (busy || scores.gaze !== AWAY)) ? 0 : alone + ms;
        canvas.dataset.shows = draw(now.slice(0, -3), now.slice(-3), ms, alone < PATIENCE_MS, { own: Boolean(own), flush: own?.flush, rests: own?.rests && !mouth, speaks: Boolean(mouth) });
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
    if (letters || document.visibilityState !== 'visible') return;
    await navigator.wakeLock?.request('screen').catch(() => {}); // refused on a low battery
}
document.addEventListener('visibilitychange', stayAwake);
stayAwake();

/// Readings go out with each picture that is drawn, and a hidden page draws none. Without this their last face would stay
/// there for whoever looks at it, for as long as they are away.
document.addEventListener('visibilitychange', () => {
    const away = document.visibilityState !== 'visible';
    if (away) window.__mythFaceScores = null;
    responder?.hides(away);
});

/// Learning a face: the page asks, the person does, a step at a time. Nothing
/// counts while no face is in view.
const [line, bar] = [lesson.querySelector('p'), lesson.querySelector('progress')];
const [start, stop, third, google] = lesson.querySelectorAll('button');
/// Whether the service takes Google accounts.
let accounts = false;
let course = 0;

/// `then` is what the first button does, `other` what the second does.
let [then, other] = [null, null];
function say(text, first, second, next = teach, last = rest) {
    [then, other] = [next, last];
    line.textContent = text;
    for (const [button, label] of [[start, first], [stop, second]]) {
        button.hidden = !label;
        button.textContent = label ?? '';
    }
    bar.hidden = Boolean(first);
    wants({});
    third.hidden = google.hidden = form.hidden = supposed.hidden = true;
    opens(false);
    lesson.hidden = false;
}

/// What she guesses, one by one.
const supposed = document.getElementById('supposed');

/// The name and the password as a browser knows them, so that it offers to keep them and fills them in.
const form = document.getElementById('login');

/// What is to be typed beside what was said, each with its line.
const [asks, word] = ['asks', 'word'].map((id) => document.getElementById(id));
function wants(lines) {
    for (const field of [asks, word]) {
        const text = lines[field.id];
        field.parentElement.hidden = !text;
        field.previousElementSibling.textContent = text ?? '';
        field.value = '';
    }
}
for (const field of [asks, word]) field.addEventListener('keydown', (e) => { if (e.key === 'Enter') then(); });

/// Says something that ends what is being learned or told.
function instead(...what) {
    course++;
    say(...what);
}

/// Two short tones, for somebody with closed eyes.
function bell() {
    try {
        const sound = new AudioContext();
        for (const [from, high] of [[0, 660], [0.16, 880]]) {
            const [tone, loud] = [new OscillatorNode(sound, { frequency: high }), new GainNode(sound, { gain: 0 })];
            const at = sound.currentTime + from;
            loud.gain.setValueAtTime(0, at);
            loud.gain.linearRampToValueAtTime(0.2, at + 0.02);
            loud.gain.linearRampToValueAtTime(0, at + 0.14);
            tone.connect(loud).connect(sound.destination);
            tone.start(at);
            tone.stop(at + 0.15);
        }
        setTimeout(() => sound.close(), 600);
    } catch { /* then they open them when they like */ }
}

async function teach() {
    const mine = ++course;
    const steps = [];
    for (const [i, { say: what, ms, bell: rings }] of STEPS.entries()) {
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
        if (rings) bell();
    }
    const next = learn(steps);
    if (!next) return say('I saw too little of your calm face. Try again?', 'Again', 'Close');
    known = next;
    raw = undefined;
    remember(known);
    responder?.learned();
    const missed = Panel.captions().filter((_, i) => known.unread.includes(channels[i]));
    say(missed.length ? `Learned. I could not read: ${missed.join(', ')}. More light may help.` : 'Learned. This is your face now.', 'Again', 'Close');
}

function rest() {
    course++;
    lesson.hidden = true;
}
start.addEventListener('click', () => then());
stop.addEventListener('click', () => other());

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

/// What is stored of the person, and only if they want that.
const [keep, link, lets, latch, linked, guessing] = ['keep', 'link', 'share', 'lock', 'chats', 'guesses'].map((what) => memory.querySelector(`[value="${what}"]`));
const [stored, looked, chatting, guessed] = ['saved', 'shared', 'chats', 'guessed'].map((id) => document.getElementById(id));
heard = (gone) => {
    if (gone === true) instead('Everything about you is deleted.', 'Good', null, rest);
    if (gone === false) instead('It could not be deleted now. Please try again in a moment.', 'Close', null, rest);
};
const STORES = 'your typical expressions as numbers, what you did when the face did something, and everything we both say, as text, with what it was about, how it was for me and what you smiled at. Also what I guess about you from that, up to 63 guesses, always marked as guesses, which you can see and delete one by one. If you play, also what you went for in which situation. No picture, no sound, no name.';
const yes = () => { rest(); responder.keep(); };
keep.addEventListener('click', () => {
    if (!responder.known()) return instead(`Shall I remember you? ${responder.host} then stores ${STORES} You can have it deleted here at any time.`, 'Remember me', 'Not now', yes);
    const now = responder.agreedToLess() ? 'Until now I stored the last 512 things we said. From now on I would store all of it. Shall I?' : 'I remember you, but not what we say. Shall I?';
    instead(`${now} ${responder.host} then stores ${STORES}`, 'Yes', 'Not now', yes);
});

/// What she guesses about the person, with a button for each that takes it out.
const SUPPOSED = 'You never told me this, I only guess it from what you said or how your face moved. If one is wrong, tell me: then I do not think it again. If you delete one, it is gone, and one day I might guess it anew.';
function supposes(text) {
    const all = responder.guesses() ?? [];
    instead(text ?? (all.length ? SUPPOSED : 'I guess nothing about you.'), 'Close', null, rest);
    supposed.replaceChildren(...all.map(({ at, text, from, face, so }) => {
        const [item, what, why, off] = ['li', 'span', 'small', 'button'].map((tag) => document.createElement(tag));
        what.textContent = text;
        const said = so === true ? 'You said that it is so.' : so === false ? 'You said that it is not so.' : '';
        why.textContent = [from ? `From: \u201c${from}\u201d` : face && 'Your smile can show whether it is so.', said].filter(Boolean).join(' ');
        [off.type, off.className, off.textContent, off.ariaLabel] = ['button', 'fieldview-action', 'Delete', `Delete: ${text}`];
        off.addEventListener('click', async () => {
            const mine = course;
            supposed.querySelectorAll('button').forEach((b) => { b.disabled = true; });
            const gone = await responder.drops(at);
            // They may be somewhere else by now.
            if (mine === course) supposes(gone ? null : 'It could not be deleted now. Please try again in a moment.');
        });
        what.append(why);
        item.append(what, off);
        return item;
    }));
    supposed.hidden = !all.length;
}
guessing.addEventListener('click', () => supposes());

/// Whether the face is close to the person: it asks for that itself, and here it can be changed.
const [nears, close] = [memory.querySelector('[value="near"]'), document.getElementById('close')];
nears.addEventListener('click', () => responder.nears(false));

/// This browser and what is stored are two things: one can go without the other.
const unlink = () => instead('Shall I forget everything about you, or shall only this browser forget who you are?', 'Delete everything', 'Only this browser', () => {
    instead('Delete everything I know about you?', 'Delete', 'Keep', () => { rest(); responder.forget(); });
}, () => {
    give();
    instead(`What I know stays, and only your link opens it. ${HOW} Without it nobody can open what I know or have it deleted any more, you neither.`, 'I saved it. Unlink', 'Cancel', () => { rest(); hide(); responder.unlink(); }, () => { rest(); hide(); });
});
link.addEventListener('click', unlink);

/// A page cannot save a bookmark by itself. So the link is where the browser takes it from: in the address, and
/// copied as well. A long tap on it gives the browser's own menu.
const mark = document.getElementById('bookmark');
const HOW = matchMedia('(display-mode: standalone)').matches ? 'It is copied: paste it into the address bar of a browser and save it there as a bookmark.' : 'It is in the address bar now, and copied: save this page as a bookmark.';
const plain = location.href;
const give = () => {
    history.replaceState(null, '', responder.bookmark());
    navigator.clipboard?.writeText(responder.bookmark()).catch(() => {}); // the address has it all the same
};
const hide = () => history.replaceState(null, '', plain);
mark.addEventListener('click', (e) => {
    e.preventDefault();
    instead('So that you come back to me in any browser: shall yours keep the login, like for other pages, or do you want a link? Either opens what I know about you, so give it to nobody.', 'Keep the login', 'A link', () => {
        instead('Any name will do, it stays in your browser.', 'Keep it', 'Back', () => {
            const name = called.value.trim();
            if (!name) return called.focus();
            pass.value = responder.login();
            form.requestSubmit();
            rest();
            keeps(name);
        }, () => mark.click());
        logs('-');
    }, () => {
        give();
        instead(`Your link back to me. ${HOW}`, 'I saved it', null, () => { rest(); hide(); });
    });
    google.hidden = !accounts;
});

/// A word of theirs, so that whoever else sits at this browser is a stranger.
const WORD = 'One word with at least four letters that is not in the question.';
let setting = false;
function sets(why = '') {
    instead(`${why}Shall I ask you something before I know you, whenever you come back? You write the question, I ask it aloud, and one word of your answer opens. Whoever sits there hears the question, so it should tell nothing, and be one that others cannot answer.`, 'Lock it', 'Cancel', () => {
        const [question, answer] = [asks.value.trim(), word.value.trim()];
        if (!question || !answer) return;
        setting = true;
        responder.locks(question, answer);
        rest();
    });
    wants({ asks: 'Your question, like "Which smell takes you back?"', word: `The word that counts. ${WORD}` });
}
function answers() {
    instead('I ask you my question. Say the answer, or type it here.', 'Open', 'Close', () => {
        if (!word.value.trim()) return;
        responder.opens(word.value.trim());
        rest();
    });
    wants({ word: 'Your answer' });
    responder.asksAgain();
}
latch.addEventListener('click', () => {
    const { is } = responder.lock();
    if (is === 1) return answers();
    if (is !== 2) return sets();
    instead('Shall I lock now, or not ask you any more when you come back?', 'Lock now', 'Never ask', () => { rest(); responder.shuts(); }, () => { rest(); responder.unlocked(); });
});
/// Waits for what became of a word.
function told15() {
    const { is } = responder.lock();
    if (!setting || (is !== 2 && is !== 3)) return;
    setting = false;
    if (is === 3) return sets('That did not work. ');
    instead('From now on I ask you when you come back. I keep the word so that nobody can read it, me neither: if you forget it, all that is left is to have everything deleted.' + (responder.chats()?.names.length ? ' It does not stop the chats that share this memory: those you end with their own button.' : ''), 'Good', null, rest);
}

/// Who somebody wants to be in a browser that knows nobody. Nothing goes out before they have said so.
const [called, pass] = ['name', 'pass'].map((id) => document.getElementById(id));
/// Shows the form for a login; `line` is the password of a new one.
function logs(line) {
    form.hidden = false;
    pass.parentElement.hidden = Boolean(line);
    pass.value = line ?? '';
    pass.autocomplete = line ? 'new-password' : 'current-password';
    called.focus();
}
/// Has the browser keep it. One that cannot be asked to offers it by itself when a form with a password is sent.
async function keeps(name) {
    try {
        if (window.PasswordCredential) await navigator.credentials.store(new PasswordCredential({ id: name, name, password: responder.login() }));
    } catch { /* they said no, and may use the link */ }
}
function welcome() {
    instead(wish ? `Hello. ${wish.name} wants to share what I remember of you. Who are you?` : 'Hello. Who would you like to be here?', 'Sign up', 'Sign in', signUp, signIn);
    third.textContent = 'Anonymous';
    third.hidden = false;
    google.hidden = !accounts;
}
function signUp() {
    instead(`Then I know you again. Any name will do, it stays in your browser. ${responder.host} stores ${STORES} You can have it deleted here at any time.`, 'Sign up', 'Back', () => {
        const name = called.value.trim();
        if (!name) return called.focus();
        rest();
        responder.keep();
        pass.value = responder.login(); // for a browser that looks at what is sent
        form.requestSubmit();
        keeps(name);
    }, welcome);
    logs('-');
}
async function signIn() {
    instead('Your browser can fill this in. A link you saved works as the password, too.', 'Sign in', 'Back', () => {
        if (!responder.signsIn(pass.value)) return instead('That is no login of mine.', 'Again', 'Back', signIn, welcome);
        form.requestSubmit();
        rest();
    }, welcome);
    logs();
    try {
        const kept = window.PasswordCredential && await navigator.credentials.get({ password: true, mediation: 'optional' });
        if (kept && !form.hidden && responder.signsIn(kept.password)) rest();
    } catch { /* they type it */ }
}
form.addEventListener('submit', (e) => e.preventDefault());
for (const field of [called, pass]) field.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter') return;
    e.preventDefault();
    then();
});
third.addEventListener('click', () => { rest(); responder.anonymous(); });
if (responder?.waits()) welcome();

/// Signing in with a Google account, where the service takes one.
if (responder) fetch('./google').then(({ status }) => {
    accounts = status === 204;
    if (!third.hidden) google.hidden = !accounts;
}).catch(() => {}); // then there are the other ways
const WHO = 'Google learns that you use this page. I learn a number that stands for your account here, and neither your name nor your e-mail address.';
google.addEventListener('click', () => {
    const text = responder.known() ? `Then your Google account leads you back to me in any browser. ${WHO}` : `Then I know you again wherever you sign in with Google. ${WHO} ${responder.host} stores ${STORES} You can have it deleted here at any time.`;
    instead(text, 'Go to Google', 'Back', async () => {
        const go = await responder.google(wish ?? {});
        if (go) location.href = go;
        else instead('That does not work now. Please try again in a moment.', 'Close', null, responder.known() ? rest : welcome);
    }, responder.known() ? () => mark.click() : welcome);
});
const BACK = {
    connected: 'From now on your Google account leads you back to me, in any browser.',
    taken: 'That Google account leads to other memories already, so I left everything as it was.',
    failed: 'Signing in with Google did not work.',
};
if (BACK[responder?.came()]) instead(BACK[responder.came()], 'Good', null, () => (responder.waits() ? welcome() : rest()));

/// Another program may look on, for this visit only and never by itself.
lets.addEventListener('click', () => {
    if (responder.shared()) return responder.share(false);
    instead(`Shall another program be allowed to look on? Until you go or stop it, who has the key for that at ${responder.host} can read how your face moves, what we say in this visit, also what we said before now, and how it is for me with you. Never a picture, and nothing from other visits.`, 'Allow it', 'No', () => { rest(); responder.share(true); });
});

/// Their chats elsewhere may share what is stored, until they end that here.
const MAY = 'It can then look around in everything I remember of you: what we said, what it was about and how it was for me. It can tell me something for you, and delete nothing. My guesses about you it does not get. What it reads there goes to whoever runs it. You can end that here at any time.';
linked.addEventListener('click', () => {
    const { names, at } = responder.chats() ?? { names: [], at: [] };
    if (names.length) return instead(`${list(names)} can look around in what I remember of you. Shall I end that, for all of them? What they told me stays.`, 'End it', 'Leave it', () => { rest(); responder.endsChats(); });
    const address = `${at[0]}/mcp`;
    instead(`In Claude or ChatGPT, add this as a connector:\n${address}`, 'Copy', 'Close', () => { navigator.clipboard?.writeText(address).catch(() => {}); rest(); });
});

/// One of them wants it now.
function wishes() {
    const says = turns();
    const over = () => { clearInterval(waits); wish = null; };
    const leaves = (grant) => { const to = back(wish, grant); over(); location.assign(to); };
    const waits = setInterval(() => {
        const now = says(missing(responder, wish));
        if (now === null || now === 'choice') return;
        if (now === 'late') return instead(`${wish.name} wants to share what I remember of you, but I cannot open that just now. Is this page open twice?`, 'Close', null, () => { over(); rest(); });
        if (now === 'key') {
            instead(`${wish.name} wants to share what I remember of you, but in this browser I do not know you. Open my page here with the link you have for it, let me remember you, and then sign in again.`, 'Close', null, rest);
            return over();
        }
        if (now === 'who') return instead(`${wish.name} wants to share what I remember of you, but I do not know you here. Shall I remember you from now on? ${responder.host} then stores ${STORES} If I know you already, close this, sign in here and begin again there.`, 'Remember me', 'No', yes, () => { over(); rest(); });
        if (now === 'lock') return answers();
        if (now === 'no') {
            instead(`Somebody at ${wish.at} wants to share what I remember of you. I do not know that address, so I tell it nothing.`, 'Good', null, rest);
            return over();
        }
        instead(`${wish.name} wants to share what I remember of you, for the chats you have there. ${MAY}`, 'Allow it', 'No', async () => {
            const grant = await responder.allows(wish.at);
            if (grant) return leaves(grant);
            says.again(); // not this time
        }, () => leaves(null));
    }, 250);
}
if (wish) wishes();

/// What is so at this moment, and not what somebody chose.
function told() {
    const [known, saved, looks] = [responder.known(), responder.saved(), responder.shared()];
    const what = responder.talked() ? 'how we get on and what we say' : responder.agreedToLess() ? 'how we get on, and what we said until now. Nothing new before you agree again' : 'how we get on, and not what we say';
    const { is, tries, wait } = responder.lock();
    const locked = known && is === 1;
    const closed = wait ? `Locked. Too many wrong answers: in ${wait > 6 ? `${Math.ceil(wait / 6)} hours` : `${wait * 10} minutes`} I ask again.` : `Locked. Until you answer my question I do not know you, and keep nothing.${tries < 5 ? ` Tries left: ${tries}.` : ''}`;
    return {
        locked,
        saved: known && saved === true,
        latch: locked ? (wait ? '' : 'Answer') : known && saved ? (is === null ? '' : is === 2 ? 'Lock' : 'Secret word') : '',
        text: locked ? closed : !known ? 'I do not know you, and save nothing.' : saved === null ? 'One moment…' : saved ? `Saved: ${what}.` : 'I cannot open what is saved. Is this page open twice?',
        keep: !known ? 'Remember me' : !responder.talked() && saved ? 'Store what we say' : '',
        link: known ? 'Unlink' : '',
        looks,
        on: !looks ? 'Nobody looks on.' : `Another program may look on${looks > 0 ? `: visit ${looks}` : ''}.`,
        share: looks ? 'Stop' : 'Share',
        guesses: known && !locked ? responder.guesses()?.length ?? 0 : 0,
        near: Boolean(known && !locked && responder.near()),
        names: known && !locked && responder.chats()?.at.length ? responder.chats().names : null,
    };
}
if (responder) {
    const put = (at, text) => { if (at.textContent !== text) at.textContent = text; };
    setInterval(() => {
        memory.hidden = !responder.line();
        const now = told();
        stored.classList.toggle('saved', now.saved);
        stored.classList.toggle('locked', now.locked);
        told15();
        looked.classList.toggle('shared', Boolean(now.looks));
        guessed.hidden = !now.guesses;
        close.hidden = !now.near;
        close.classList.toggle('shared', now.near);
        put(guessed.lastElementChild, `I guess ${now.guesses === 1 ? 'one thing' : `${now.guesses} things`} about you.`);
        chatting.hidden = !now.names;
        chatting.classList.toggle('shared', Boolean(now.names?.length));
        put(chatting.lastElementChild, now.names?.length ? `Your chats share this memory: ${list(now.names)}.` : 'None of your chats shares this memory.');
        mark.hidden = !now.saved;
        if (now.saved && mark.href !== responder.bookmark()) mark.href = responder.bookmark();
        put(stored.lastElementChild, now.text);
        put(looked.lastElementChild, now.on);
        for (const [button, name] of [[keep, now.keep], [latch, now.latch], [link, now.link], [lets, now.share], [guessing, now.guesses ? 'Look' : ''], [nears, now.near ? 'Just friends' : ''], [linked, !now.names ? '' : now.names.length ? 'End' : 'Connect']]) {
            button.hidden = !name;
            put(button, name);
        }
    }, 300);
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

/// Talking: a responder with ears hears it by itself, see `ears.js`. For any other, what the person
/// says is written down here, in the page, and only the text goes there. Who would rather write does that, with or
/// without talking, and is answered in the same way.
const [mouth, words, writes] = [talk.querySelector('button'), talk.querySelector('p'), talk.querySelector('input')];
/// Who wrote nothing for so long is not about to say something any more.
const WRITES_MS = 5000;
const DOES = { off: '', loading: 'One moment, I am getting my ears…', listening: 'I am listening.', speaking: 'I hear you…', writing: 'I hear you…', lost: 'The connection is gone. I am looking for it…' };
if (responder) {
    const here = await present();
    // What was said last by each, what to know beside it, and whether it is only that somebody listens.
    let [on, does, calm, theirs, its, trouble, sings] = [false, '', true, '', '', '', false];
    // What was said stays, where the two write to each other.
    const all = document.getElementById('said');
    all.hidden = !letters;
    const notes = (who, text) => {
        if (!letters) return;
        const low = all.scrollHeight - all.scrollTop - all.clientHeight < 80;
        all.append(Object.assign(document.createElement('li'), { className: who, textContent: text }));
        if (low || who === 'theirs') all.scrollTop = all.scrollHeight;
    };
    const show = () => {
        const field = calm && does && !writes.hidden;
        const text = [...(letters ? [] : [theirs && `You: ${theirs}`, sings ? '' : its, typeof sings === 'string' && `♪ ${sings}`]), sings && 'Tap the face and the song fades.', trouble, field ? '' : does].filter(Boolean).join('\n');
        if (words.textContent !== text) words.textContent = text;
        const hint = field ? does : mouth.hidden || letters ? 'Write…' : 'Or write…';
        if (writes.placeholder !== hint) writes.placeholder = hint;
    };
    const tells = (text) => {
        fades();
        const went = responder.tells(text);
        // It may be their word.
        [theirs, its, trouble] = [responder.lock().is === 1 ? '…' : text, '', went ? '' : 'The connection is gone, so I did not get it.'];
        if (went) notes('theirs', theirs);
        show();
        return went;
    };
    const hearing = ears((how) => {
        if (!responder.listensItself()) responder.speaks(how === 'speaking');
        [does, calm] = [DOES[how] ?? how, ['off', 'listening', 'speaking', 'writing'].includes(how)];
        if (!(how in DOES) || how === 'off') on = false;
        mouth.textContent = on ? 'Stop' : 'Talk';
        talk.classList.toggle('on', on);
        show();
    }, tells, () => says.busy() && !says.fading(), () => (responder.listensItself() ? responder : null), { plays: says.plays, fades });
    understood = (what) => {
        if (!on) return;
        if (typeof what === 'string') {
            [theirs, its, trouble] = [what, '', ''];
            notes('theirs', what);
        }
        [does, calm] = [DOES[{ 1: 'speaking', 2: 'writing' }[what] ?? 'listening'], true];
        show();
    };
    answered = (text) => {
        // What is said without an answer in between stands alone.
        [theirs, its, trouble] = [its ? '' : theirs, text, ''];
        notes('its', text);
        show();
    };
    mouth.addEventListener('click', () => {
        on = !on;
        if (letters && on) says.wake();
        if (on) hearing.start();
        else hearing.stop();
    });
    // Who writes is listened to like who speaks, so nobody begins to talk meanwhile.
    let pause = 0;
    const writing = (is) => {
        clearTimeout(pause);
        if (is) pause = setTimeout(writing, WRITES_MS, false);
        responder.speaks(is);
    };
    writes.addEventListener('input', () => writing(Boolean(writes.value.trim())));
    writes.addEventListener('blur', () => writing(false));
    writes.form.addEventListener('submit', (e) => {
        e.preventDefault();
        const text = writes.value.trim();
        if (!text) return;
        writing(false);
        if (tells(text)) writes.value = '';
    });
    // Nobody listens in a page that is not looked at.
    document.addEventListener('visibilitychange', () => { if (on && document.visibilityState !== 'visible') hearing.stop(); });
    setInterval(() => {
        mouth.hidden = !(responder.listensItself() || (here && responder.listens())) && !on;
        writes.hidden = !responder.listens() && document.activeElement !== writes;
        talk.hidden = mouth.hidden && writes.hidden;
        menu.classList.toggle('shared', Boolean(responder.shared()));
        if (sings !== says.sings()) {
            sings = says.sings();
            show();
        }
    }, 200);
}

// A tap on these is not the "I look into the camera" tap.
for (const place of [box, lesson, memory, talk, game, menu, more]) place.addEventListener('pointerdown', (e) => e.stopPropagation());
// Beside it, it closes.
addEventListener('pointerdown', () => opens(false));

// The first time, offer it as soon as there is a face.
if (!known) {
    const offer = setInterval(() => {
        if (!window.__mythFaceScores || wish) return;
        clearInterval(offer);
        if (!course) say('Every face is different. Shall I learn yours? It takes a minute and stays in this browser.', 'Learn my face', 'Not now');
    }, 500);
}
