// A service that computes the drawn face instead of a copy. The readings go to one
// address, a frame a message; what comes back is shown instead of a copy.
//
// Little-endian. There: 52 scores as f32 in the landmarker's order, then turn, nod and tilt
// of the head in degrees, f32 (only to a responder that sends its own head), and one byte
// for where the eyes look (0 not known, 1 at the place looked at during the tap,
// 3 away); nothing for nobody in view; two bytes, an i16, for the feeling the person
// says is behind their face from now on, 0 for none; three, an i16 and a number, for
// the feeling behind the face that question was about;
// five for the game: 1, 1 or 0 for in or out, and three zeros; or 2, an i16 and a u16, for
// the feeling that went with the moment of that number.
// Back: 52 scores, the width of the pupils, the feeling taken to be behind the person's
// face (0 for none known), how many such sayings are stored (NaN if none ever are), the
// number of an open question (0 for none): what was behind the face just now, whether
// words are taken (1), how far the two know each other (0 to 1), how it is with a
// game (0 there is none, 1 not in it, 2 on the way, 3 in it), the number of a moment of the
// game that has no feeling yet (0 for none) and what stood out in it, what their figure in
// the game is after (1 to 7, 0 for whatever the game does by itself), how sure that is (0.5
// not at all, up to 1), whether the one in sight sees it (0 nobody is, 1 yes, 2 no) and how
// much was learned of how the person plays, all f32; and once, as a text, the names of the feelings, a number, a tab and a name on each line.
//
// A responder with a head of its own sends five more: its turn, nod and tilt in degrees, how
// flushed its cheeks are (0 to 1) and whether its chin rests on its hand (1). Then the face on
// the page moves by itself and not with the person's head.
//
// Four bytes that begin with 8 say whether the person speaks just now (1 or 0), with 9 that
// this page can play sound, with 10 that what is said may be stored too. Sound comes as one
// message for each sentence, see `voice.js`.
//
// To a responder that takes words, what the person says goes as a text. The answer comes
// as one too, as a JSON string, so it begins with a quotation mark.
//
// One that hears says so with 2 instead of 1 for words. Then the sound goes there while the
// person has the microphone on: 11, three zeros and samples as i16, 16000 a second; 12 and three
// zeros say that nothing follows for now. Back comes a JSON array: [1] somebody speaks, [2] it is being
// written down, [0] it was nothing, or the text that was heard.
//
// Four bytes that begin with 13 say that another program may look at this visit (1) or may not any
// more (0), as from the start. The answer is 13, 1 or 0 and the number of the visit there as u16. It
// ends with the connection and is never asked for again by itself.
//
// Four bytes that begin with 16 say that the page is in the background (1), so that nothing is known of the person, or there
// again (0), or that the person writes and there is no camera (2), which comes again every few seconds. That is something else than an empty message: then the camera looks and sees nobody. 17, 1 and two zeros say that
// the person's face was learned anew here: how far it usually goes has to be found out again, and nothing else is forgotten.
//
// Four bytes, 18 and three zeros, say that the person ended a song before its time, and it fades. Only after a sound that says it is
// a song.
//
// What is stored of a person may be locked with a word of theirs. Then a responder says so as 15, how it is (0 there is no
// word, 1 locked, 2 open, 3 that word was not taken), how many tries are left and for how many tens of minutes none is
// taken. Until the word came it treats them as a stranger. A JSON object with a ticket says that it was right; the
// connection ends, and the next one is open with the ticket as one more subprotocol. It is never stored, so the
// page asks again when it is loaded again. What the page sends for it are texts that begin with the sign 1.
//
// An object with `near` says whether it is close to the person. It asks for that itself, and a nod or a yes is enough; `near on`
// and `near off` after the sign 1 change it from here.
//
// An object with `chats` has the names of the clients that may share what is stored, and with `at` from where one can sign
// in, see `chats.js`; without it there is no such thing there. `grant` is the answer to who wants to allow one more.
//
// An object with `guesses` has what it supposes about the person without having been told, `{ at, text, from, face, so }` each: the
// words of theirs it has that from, null if it is their face that can answer it, which `face` says, and whether they said
// that it is so, null if nothing. They may have one taken out:
// after the sign 1 `guess off` and its `at`. The next such object with `gone` says whether that worked.
//
// Sayings are stored between two visits only if the person wants it. Then this
// page makes up a code, keeps it in this browser and sends it along as another
// subprotocol. One byte asks to delete everything; an empty text says it is done.
//
// The key is in the fragment of the page's address, which no browser sends to a
// server, and goes out only as a subprotocol to that one address. So does the code in the
// link somebody can save as a bookmark (`me`): in the query it would stand in the logs of
// every server on the way, and whoever reads those could open what is stored.
//
// `#guest=<key>` is a link that is open to everybody, on a page or in a game. Its key says where it is, so the
// responder knows where somebody comes from. Who has a key of their own, in the address or from an earlier visit,
// keeps it and only tells the responder about the link; nobody becomes a guest by following one.
//
// A page that `asks` connects to nobody by itself in a browser that knows nobody: first the person says whether they sign
// up, sign in or stay anonymous. Signing in takes one line, `login()`, that the browser keeps as a password: the key, who
// they are and what they agreed to. So whoever signs in elsewhere comes back as they were.
//
// A responder may also take a Google account for that: then `/google` of this page says 204, and `/google/begin` takes a
// JSON object, `agreed` or the `code` and `ticket` of who connects an account with what is stored, and gives the address
// to `go` to. They come back with `#me` like with a link, or with `#google` and what became of it.
import { isSound } from './voice.js';

const CHANNELS = 52;

const AGAIN_MS = 3000;

/// Who writes sends no readings. So that the line stays, this comes every so often.
const WRITES_MS = 15000;
/// The scores as the landmarker names them and in its order, for a page that never has any.
const pair = (name) => [`${name}Left`, `${name}Right`];
export const SCORES = ['_neutral', ...pair('browDown'), 'browInnerUp', ...pair('browOuterUp'), 'cheekPuff', ...['cheekSquint', 'eyeBlink', 'eyeLookDown', 'eyeLookIn', 'eyeLookOut', 'eyeLookUp', 'eyeSquint', 'eyeWide'].flatMap(pair),
    'jawForward', 'jawLeft', 'jawOpen', 'jawRight', 'mouthClose', ...pair('mouthDimple'), ...pair('mouthFrown'), 'mouthFunnel', 'mouthLeft', ...pair('mouthLowerDown'), ...pair('mouthPress'), 'mouthPucker', 'mouthRight',
    'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower', 'mouthShrugUpper', ...pair('mouthSmile'), ...pair('mouthStretch'), ...pair('mouthUpperUp'), ...pair('noseSneer')];

/// What a key looks like. Anything else would make the browser refuse the
/// connection with an exception.
const KEY = /^[A-Za-z0-9_-]{24,}$/;

const PLACE = 'face-page.responder.1';
/// What a code of `code()` looks like.
const CODE = /^[A-Za-z0-9_-]{32}$/;
/// Whether what is said may be stored: only for who agreed to that. Who has a 1 there agreed to the last 512 things and
/// not to everything.
const TALK = 'face-page.talk.1';
const EVERYTHING = '2';
/// The key, for a browser that knows somebody: the plain address is enough there, so an icon or a link somewhere else
/// needs no key in it.
const KEPT = 'face-page.key';
/// Whether the page was installed as an app. That begins at the plain address, so it needs the key also when nobody is
/// remembered.
const APP = 'face-page.app';
/// Somebody stays anonymous in this tab.
const NOBODY = 'face-page.anonymous';
/// Who is a guest in this tab, and what they agreed to: a browser that knows somebody else.
const GUEST = 'face-page.guest';
/// What stood in the address when somebody left for Google.
const WAY = 'face-page.way';

/// Every place in this browser that holds a code, whatever it was called when it was stored.
const places = () => Object.keys(localStorage).filter((k) => /^face-page\.\w+\.1$/.test(k) && CODE.test(localStorage.getItem(k)));

/// The names as they are sent, by name.
export const named = (text) => new Map(text.split('\n').filter(Boolean).map((l) => l.split('\t')).map(([n, name]) => [name, Number(n)]));

/// Who is back from Google gets the address they left with again, before anything reads it: the key, the game and what a
/// chat asked for.
export function returns() {
    const link = new URLSearchParams(location.hash.slice(1));
    if (!link.has('me') && !link.has('google')) return;
    try {
        for (const [name, v] of new URLSearchParams(sessionStorage.getItem(WAY) ?? '')) if (!link.has(name)) link.append(name, v);
        sessionStorage.removeItem(WAY);
        history.replaceState(null, '', `#${link}`);
    } catch { /* then the plain address has to do */ }
}

export function code() {
    const bytes = crypto.getRandomValues(new Uint8Array(24));
    return btoa(String.fromCharCode(...bytes)).replaceAll('+', '-').replaceAll('/', '_');
}

/// `says` is told what happens to the readings, `news` whenever something else is to
/// be shown: names came, or everything was deleted (`true`) or was not (`false`).
/// `answered` gets the answers in words, `sounds` the messages with sound, `heard` what a responder
/// with ears says about what it hears.
/// `writes` is a page without a camera. `open` is the key for whoever brings none, and `asks` whether somebody new is asked who they want to be first.
export function meet(address, says, news = () => {}, answered = () => {}, sounds = null, heard = () => {}, { open: everybody = '', asks: first = false, writes = false } = {}) {
    // The key counts, not what it is called: links from before stay valid.
    // What a game gives along in its link is no key, nor is who somebody is, though both may look like one.
    const link = new URLSearchParams(location.hash.slice(1));
    const came = link.get('google');
    const none = ['game', 'guest', 'me', 'said', 'google'];
    const given = [...link].filter(([name, v]) => v && !none.includes(name)).map(([, v]) => v);
    try { if (!given.length) given.push(...[localStorage.getItem(KEPT)].filter(Boolean)); } catch { /* no storage, no key */ }
    const whence = KEY.test(link.get('guest')) ? link.get('guest') : null;
    if (!given.length && whence) given.push(whence);
    if (!given.length && KEY.test(everybody)) given.push(everybody);
    if (!address || !given.length) return null;
    let key = given.find((v) => KEY.test(v));
    if (!key) {
        says('The camera picture stays in your browser. The key in the address is not one, so the page only mirrors.');
        return null;
    }
    const goes = writes ? `There is no camera on here. What you write goes to ${new URL(address).host}, because you opened the page with its key.` : `The camera picture stays in your browser. How your face moves, 52 numbers a frame, goes to ${new URL(address).host}, because you opened the page with its key.`;
    let socket;
    let answer = null;
    let names = writes ? SCORES : [];
    let sent;
    let feelings = new Map();
    let [behind, remembered, asks, words, deleting, wait, times] = [0, NaN, 0, false, false, AGAIN_MS, 0];
    let mine = null;
    let progress = NaN;
    let [game, moment, joined, plan] = [0, null, false, null];
    let [own, plays, talk, speaking, hearing] = [null, false, false, false, false];
    // Whether what is stored is open there, null until that is known; whether they agreed to less; and the number of the
    // visit for another program, 0 while it is not shared.
    let [saved, less, shared] = [null, false, 0];
    // How it is with the lock, and what shows that the word was given to this page.
    let hidden = false; // whether the page is in the background
    let [lock, ticket] = [{ is: null, tries: 0, wait: 0 }, null];
    // Whose chats share what is stored, null while nobody can say; and who waits for a grant.
    let [chats, granted] = [null, null];
    // Whether it is close to the person, null where there is no such thing or nobody can say.
    let near = null;
    // What it guesses about the person, null while nobody can say, and who waits for one of them to be gone.
    let [guesses, leaving] = [null, []];
    try {
        mine = localStorage.getItem(PLACE) ?? localStorage.getItem(places()[0] ?? PLACE);
        talk = Boolean(mine) && localStorage.getItem(TALK) === EVERYTHING;
        less = Boolean(mine) && localStorage.getItem(TALK) === '1';
    } catch { /* no storage, nobody to remember */ }
    // They came by their bookmark. If this browser knows somebody else, that one stays known here.
    let [me, said] = [link.get('me'), link.get('said')];
    try { if (!me) [me, said] = (sessionStorage.getItem(GUEST) ?? '').split('.'); } catch { /* nobody is a guest */ }
    if (!CODE.test(me)) me = null;
    const guest = Boolean(me && mine && me !== mine);
    /// Writes down who they are and what they agreed to: for a guest until the tab is closed, without storage not at all.
    const store = () => {
        try {
            if (guest) return mine ? sessionStorage.setItem(GUEST, `${mine}.${talk ? EVERYTHING : ''}`) : sessionStorage.removeItem(GUEST);
            if (!mine) return [...places(), TALK, ...(localStorage.getItem(APP) ? [] : [KEPT])].forEach((p) => localStorage.removeItem(p));
            localStorage.setItem(PLACE, mine);
            localStorage.setItem(KEPT, key);
            if (talk) localStorage.setItem(TALK, EVERYTHING);
            else if (!less) localStorage.removeItem(TALK);
        } catch { /* until the page is closed */ }
    };
    if (me && me !== mine) [mine, talk, less] = [me, said === EVERYTHING, false];
    if (mine) store();
    if (came || link.has('me')) {
        // Out of the address again: nobody who looks at it or at the list of pages visited is to have it.
        ['me', 'said', 'google'].forEach((name) => link.delete(name));
        history.replaceState(null, '', `#${link}`);
    }
    let waits = first && !mine;
    try { if (sessionStorage.getItem(NOBODY)) waits = false; } catch { /* then they are asked again */ }
    const open = () => {
        [wait, times] = [AGAIN_MS, times + 1];
        socket = new WebSocket(address, ['face', key, ...(mine ? [mine, ...(ticket ? [ticket] : [])] : [])]);
        socket.binaryType = 'arraybuffer';
        socket.onopen = () => {
            if (whence && whence !== key) socket.send(`\u0001from\n${whence}`);
            if (joined) tellGame();
            if (plays) tell(9, true);
            if (talk) tell(10, true);
            if (hidden || writes) tellState();
        };
        socket.onmessage = ({ data }) => {
            if (data === '') {
                [deleting, mine, talk, less, ticket] = [false, null, false, false, null];
                store();
                return news(true);
            }
            if (data[0] === '"') return answered(JSON.parse(data));
            if (data[0] === '{') {
                const is = JSON.parse(data);
                if (is.chats) chats = { names: is.chats, at: is.at ?? [] };
                if (is.guesses) guesses = is.guesses;
                if ('near' in is) near = is.near;
                if ('gone' in is) leaving.shift()?.(is.gone);
                if ('grant' in is) {
                    granted?.(is.grant);
                    granted = null;
                }
                if (!is.ticket) return;
                ticket = is.ticket;
                if (lock.is === 1) wait = 0; // it ends now, and the next one is open
                return;
            }
            if (data[0] === '[') return heard(JSON.parse(data)[0]);
            if (typeof data === 'string') {
                feelings = named(data);
                return news();
            }
            if (data.byteLength === 4) {
                const [what, on, low, high] = new Uint8Array(data);
                // Without a number it is shared all the same, and that is what has to be seen.
                if (what === 13) shared = on ? low + 256 * high || -1 : 0;
                if (what === 15) lock = { is: on, tries: low, wait: high };
                return;
            }
            if (isSound(data)) return sounds?.(data);
            const face = new Float32Array(data);
            if (face.length <= CHANNELS) return;
            [behind, remembered, asks, words] = [face[CHANNELS + 1] || 0, face[CHANNELS + 2] ?? NaN, face[CHANNELS + 3] || 0, face[CHANNELS + 4] >= 1];
            saved = !Number.isNaN(remembered);
            if ((face[CHANNELS + 4] === 2) !== hearing) {
                hearing = !hearing;
                says(hearing ? `${goes} While Talk is on, your voice goes there too; it is written down there, and the sound is not kept. What is said may go on to a provider of a language model, which finds the words for the answers.` : goes);
            }
            progress = face[CHANNELS + 5] ?? NaN;
            game = face[CHANNELS + 6] || 0;
            moment = face[CHANNELS + 7] ? { number: face[CHANNELS + 7], what: face[CHANNELS + 8] } : null;
            plan = face.length > CHANNELS + 12 && game === 3 ? { after: face[CHANNELS + 9], sure: face[CHANNELS + 10], seen: face[CHANNELS + 11], learned: face[CHANNELS + 12] } : null;
            own = face.length > CHANNELS + 17 ? { head: [...face.slice(CHANNELS + 13, CHANNELS + 16)], flush: face[CHANNELS + 16], rests: face[CHANNELS + 17] === 1 } : null;
            if (!names.length) return;
            answer = Object.fromEntries(names.map((name, i) => [name, face[i]]));
        };
        // Gone: the page mirrors until they are back.
        socket.onclose = () => {
            if (deleting) news(false);
            [answer, sent, behind, remembered, asks, words, deleting, progress] = [null, undefined, 0, NaN, 0, false, false, NaN];
            [game, moment, plan, own, speaking] = [0, null, null, null, false];
            [saved, shared, lock, chats, guesses] = [null, 0, { is: null, tries: 0, wait: 0 }, null, null];
            near = null;
            leaving.splice(0).forEach((done) => done(false));
            granted?.(null);
            granted = null;
            setTimeout(open, wait);
        };
    };
    /// In the background, without a camera, or there.
    const tellState = () => socket.send(new Uint8Array([16, hidden ? 1 : writes ? 2 : 0, 0, 0]));
    const tell = (what, on) => socket.send(new Uint8Array([what, on ? 1 : 0, 0, 0]));
    const tellGame = () => socket.send(new Uint8Array([1, joined ? 1 : 0, 0, 0, 0]));
    /// Connects now, or once more as somebody else.
    const begin = () => {
        if (!socket) {
            waits = false;
            says(goes);
            return open();
        }
        wait = 0;
        socket.close();
    };
    if (waits) says('The camera picture stays in your browser, and nothing else goes anywhere before you have chosen who you want to be here.');
    else begin();
    const ready = () => socket?.readyState === WebSocket.OPEN;
    if (writes) setInterval(() => { if (ready()) tellState(); }, WRITES_MS);
    return {
        host: new URL(address).host,
        answers: () => answer,
        /// Every feeling with a name, by name.
        feelings: () => feelings,
        /// What they take to be behind the face in view, 0 if they do not know.
        behind: () => behind,
        /// How many sayings they remember, NaN if they keep nothing.
        remembered: () => remembered,
        /// How far the two know each other, 0 to 1; NaN if it is not sent.
        progress: () => progress,
        /// The number of the question they ask, 0 for none.
        asks: () => asks,
        /// This feeling was behind the face that question was about; whether it went out.
        explains(feeling, question) {
            if (ready()) socket.send(new Uint8Array([feeling & 255, (feeling >> 8) & 255, question]));
            return ready();
        },
        /// How it is with a game: 0 there is none, 1 they are not in it, 2 on the way, 3 in it.
        game: () => game,
        /// Go into the game or out of it. After a lost connection it is asked for again.
        plays(on) {
            joined = on;
            if (ready()) tellGame();
        },
        /// A moment of the game without a feeling yet, `{ number, what }`, or null.
        moment: () => moment,
        /// What their figure is after, `{ after, sure, seen, learned }`, or null outside of a
        /// game and where it is not sent.
        plan: () => plan,
        /// This feeling went with the moment of that number; whether it went out.
        felt(feeling, number) {
            if (ready()) socket.send(new Uint8Array([2, feeling & 255, (feeling >> 8) & 255, number & 255, number >> 8]));
            return ready();
        },
        /// How its head is and more, `{ head, flush, rests }`, or null if it has none of its own.
        own: () => own,
        /// This page plays sound from now on.
        hears() {
            plays = true;
            if (ready()) tell(9, true);
        },
        /// The person begins or stops to speak.
        speaks(on) {
            if (on === speaking || !ready()) return;
            speaking = on;
            tell(8, on);
        },
        /// Whether it hears by itself.
        listensItself: () => hearing && ready(),
        /// The next of what the microphone hears, 16000 a second; whether it went out.
        sound(samples) {
            // A line that does not get rid of it would hear everything later and later.
            if (!hearing || !ready() || socket.bufferedAmount > 64000) return false;
            const message = new DataView(new ArrayBuffer(4 + 2 * samples.length));
            message.setUint8(0, 11);
            samples.forEach((v, i) => message.setInt16(4 + 2 * i, Math.max(-1, Math.min(1, v)) * 32767, true));
            socket.send(message);
            return true;
        },
        /// The person ended the song that is heard, and it fades.
        ended() { if (ready()) tell(18, false); },
        /// Nothing follows for now.
        quiet() {
            if (hearing && ready()) tell(12, false);
        },
        /// Whether what is said may be stored too.
        talked: () => talk,
        /// Whether they take words. To somebody who does not, none may be sent.
        listens: () => words && ready(),
        /// The person said this; whether it went out.
        tells(text) {
            if (words && ready()) socket.send(text);
            return words && ready();
        },
        /// The connection there is, by number, 0 while there is none. What was said on
        /// another one may not have arrived.
        line: () => (ready() ? times : 0),
        /// Whether this person asked to be remembered.
        known: () => Boolean(mine),
        /// Whether what is stored of them is there and open; null while nobody can say.
        saved: () => (mine ? saved : false),
        /// Whether they agreed to less being stored than now would be.
        agreedToLess: () => less,
        /// The address of this page for them, in any browser: what opens what is stored of them.
        bookmark() {
            const way = new URLSearchParams({ key, ...(mine ? { me: mine } : {}), ...(talk ? { said: EVERYTHING } : {}) });
            return `${location.origin}${location.pathname}${location.search}#${way}`;
        },
        /// The page is an app in this browser from now on.
        installed() {
            try { localStorage.setItem(APP, '1'); localStorage.setItem(KEPT, key); } catch { /* then it only mirrors */ }
        },
        /// How it is with a word of theirs, `{ is, tries, wait }`: null where there are no locks, 0 there is none, 1 what is stored is locked, 2 it is open, 3
        /// a word was not taken; how many more answers may be wrong; and for how many tens of minutes none is taken.
        lock: () => lock,
        /// Ask for this word with this question from now on, when somebody comes with this code.
        locks(question, word) {
            // One that knows no locks would take it for something that was said.
            if (!ready() || lock.is === null) return;
            lock = { ...lock, is: 0 }; // what was so with the one before is no answer to this one
            socket.send(`\u0001set\n${question.replaceAll('\n', ' ')}\n${word}`);
        },
        /// Ask for none any more.
        unlocked() { if (ready()) socket.send('\u0001off'); },
        /// Be a stranger until the word comes again.
        shuts() {
            ticket = null;
            wait = 0;
            if (ready()) socket.send('\u0001lock');
        },
        /// Ask the question once more.
        asksAgain() { if (ready()) socket.send('\u0001ask'); },
        /// This is the answer, for who rather types it.
        opens(word) { if (ready()) socket.send(`\u0001word\n${word.replaceAll('\n', ' ')}`); },
        /// Another program may look at this visit, or may not any more.
        share(on) { if (ready()) tell(13, on); },
        /// The number of this visit for it, -1 if it has none, 0 while nobody may look.
        shared: () => shared,
        /// Whether it is close to the person; null where there is no such thing or nobody can say.
        near: () => near,
        /// It is, or is not any more.
        nears(on) { if (ready() && near !== null) socket.send(on ? '\u0001near on' : '\u0001near off'); },
        /// Whose chats share what is stored, `{ names, at }`; null where there is no such thing or nobody can say.
        chats: () => chats,
        /// One more may, that signs in at this address. Gives the grant, or null.
        allows(at) {
            granted?.(null);
            if (!ready() || !chats) return Promise.resolve(null);
            socket.send(`\u0001chat\n${at}`);
            return new Promise((done) => { granted = done; });
        },
        /// None of them may any more.
        endsChats() { if (ready() && chats) socket.send('\u0001chats off'); },
        /// What is guessed about the person, `{ at, text, from, face, so }` each; null where there is no such thing or nobody can say.
        guesses: () => guesses,
        /// The one there is to be taken out. Gives whether it is gone.
        drops(at) {
            if (!ready() || !guesses) return Promise.resolve(false);
            socket.send(`\u0001guess off\n${at}`);
            return new Promise((done) => { leaving.push(done); });
        },
        /// This feeling is behind the face from now on; 0 for nothing more said.
        says(feeling) {
            if (ready()) socket.send(new Int16Array([feeling]));
        },
        /// Be somebody they remember, from now on, with what is said.
        keep() {
            if (mine) {
                [talk, less] = [true, false];
                store();
                return ready() && tell(10, true);
            }
            [mine, talk] = [code(), true];
            store();
            begin();
        },
        /// Whether nobody is asked yet who they want to be, so that nothing goes out.
        waits: () => waits,
        /// Be nobody, until this tab is closed.
        anonymous() {
            try { sessionStorage.setItem(NOBODY, '1'); } catch { /* until the page is closed */ }
            begin();
        },
        /// What signs this person in, here and elsewhere.
        login: () => [key, mine, talk ? EVERYTHING : ''].join('.'),
        /// Be whoever this signs in, a `login()` or a `bookmark()`; whether it is one.
        signsIn(line) {
            let [theirs, who, agreed] = line.trim().split('.');
            if (line.includes('#')) {
                const way = new URLSearchParams(line.trim().split('#')[1]);
                [theirs, who, agreed] = ['key', 'me', 'said'].map((n) => way.get(n));
            }
            if (!KEY.test(theirs) || !CODE.test(who)) return false;
            // The key in the address comes first when the page is opened again, also on the way back from Google.
            const old = [...link].filter(([name, v]) => v === key && v !== theirs && !none.includes(name));
            old.forEach(([name]) => link.set(name, theirs));
            if (old.length) history.replaceState(null, '', `#${link}`);
            [key, mine, talk, less, ticket] = [theirs, who, agreed === EVERYTHING, false, null];
            store();
            begin();
            return true;
        },
        /// Where to sign in with Google: as somebody new, who agreed, or to come back that way from now on. Null if that
        /// cannot be done now. `more` is to stand in the address again when they are back.
        async google(more = {}) {
            const body = JSON.stringify(mine ? { code: mine, ticket } : { agreed: true });
            const answer = await fetch('./google/begin', { method: 'POST', body }).catch(() => null);
            const go = answer?.ok ? (await answer.json()).go : null;
            if (!go?.startsWith('https://accounts.google.com/')) return null;
            try { sessionStorage.setItem(WAY, new URLSearchParams([...link, ...Object.entries(more)])); } catch { /* see where it is read */ }
            return go;
        },
        /// What became of that, if they are just back: `connected`, `taken` by somebody else's memories, or `failed`.
        came: () => came,
        /// This browser does not know any more who they are. What is stored stays, for who has the code.
        unlink() {
            [mine, talk, less, ticket] = [null, false, false, null];
            store();
            wait = 0;
            socket.close();
        },
        /// Have everything deleted; `news` says how it went.
        forget() {
            if (!ready()) return news(false);
            deleting = true;
            socket.send(new Uint8Array(1));
        },
        /// The page goes into the background, or is there again. Until then nobody knows what the person does.
        hides(on) {
            hidden = on;
            sent = undefined;
            if (ready()) tellState();
        },
        /// Their face was learned anew. What is stored about how far it usually goes, and whether it answers, was read
        /// the old way.
        learned() { if (ready()) tell(17, true); },
        sees(scores) {
            if (writes || hidden || scores === sent || !ready()) return;
            sent = scores;
            if (!scores) return socket.send(new ArrayBuffer(0));
            names = Object.keys(scores).slice(0, CHANNELS);
            const head = own && ['turn', 'nod', 'tilt'].map((n) => scores[n] ?? NaN);
            const last = CHANNELS * 4 + (head ? 12 : 0);
            const message = new DataView(new ArrayBuffer(last + 1));
            head?.forEach((v, i) => message.setFloat32(CHANNELS * 4 + i * 4, v, true));
            names.forEach((name, i) => message.setFloat32(i * 4, scores[name], true));
            message.setUint8(last, scores.gaze ?? 0);
            socket.send(message);
        },
    };
}
