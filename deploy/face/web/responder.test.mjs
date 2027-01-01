// node --test
import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { code, meet, named, returns } from './responder.js';

const KEY = 'abcdefghijklmnopqrstuvwx';
const PLACE = 'face-page.responder.1';
const KEPT = 'face-page.key';

/// A page with a responder whose every connection is kept in `lines`.
function page(stored = {}, name = 'responder', key = KEY, tab = {}) {
    const lines = [];
    globalThis.location = { hash: `#${name}=` + key, origin: 'https://face.example', pathname: '/', search: '?view=measure' };
    globalThis.history = { replaceState: (_, __, to) => { location.hash = to; } };
    // As in a browser: the names of what is stored are the keys of the object.
    globalThis.localStorage = new Proxy(stored, {
        get: (all, name) => ({
            getItem: (k) => all[k] ?? null,
            setItem: (k, v) => { all[k] = String(v); },
            removeItem: (k) => { delete all[k]; },
        })[name],
    });
    globalThis.sessionStorage = { getItem: (k) => tab[k] ?? null, setItem: (k, v) => { tab[k] = String(v); }, removeItem: (k) => { delete tab[k]; } };
    globalThis.WebSocket = class {
        static OPEN = 1;
        readyState = 1;
        sent = [];
        constructor(url, protocols) { this.protocols = protocols; lines.push(this); }
        send(m) { this.sent.push(m); }
        close() { this.readyState = 3; this.onclose(); }
    };
    const news = [];
    const waits = [];
    globalThis.setTimeout = (f, ms) => { waits.push(ms); f(); };
    const [answers, lines2, told] = [[], [], []];
    const responder = meet('wss://service.example/face', (line) => lines2.push(line), (gone) => news.push(gone), (text) => answers.push(text), null, (what) => told.push(what));
    return { responder, lines, news, waits, stored, answers, says: lines2, told };
}
const names = Array.from({ length: 52 }, (_, i) => (i === 25 ? 'jawOpen' : 'c' + i));
const seen = Object.fromEntries(names.map((n) => [n, 0.5]));
const face = (...more) => ({ data: Float32Array.from([...Array(52).fill(0.25), ...more]).buffer });

test('an answer is shown, with or without what came to it later', () => {
    const { responder, lines: [line] } = page();
    responder.sees(seen);
    line.onmessage(face(0.4));
    assert.equal(responder.answers().c3, 0.25);
    assert.deepEqual([responder.behind(), responder.remembered()], [0, NaN]);
    line.onmessage(face(0.4, -145, 7));
    assert.deepEqual([responder.behind(), responder.remembered()], [-145, 7]);
});

test('names come as a text and a feeling goes out as two bytes', () => {
    const { responder, lines: [line], news } = page();
    line.onmessage({ data: '1\tJoy (a, b)\n145\tPlay\n' });
    assert.deepEqual([...responder.feelings()], [['Joy (a, b)', 1], ['Play', 145]]);
    assert.equal(news.length, 1);
    responder.says(145);
    assert.deepEqual([...new Uint8Array(line.sent[0].buffer)], [145, 0]);
    assert.equal(named('').size, 0);
});

test('a question has a number and the answer says which one it is to', () => {
    const { responder, lines: [line] } = page();
    line.onmessage(face(0.4, 0, NaN));
    assert.equal(responder.asks(), 0);
    line.onmessage(face(0.4, 0, NaN, 2));
    assert.equal(responder.asks(), 2);
    assert.equal(responder.explains(-145, 2), true);
    assert.deepEqual([...line.sent[0]], [111, 255, 2]);
    line.readyState = 3;
    assert.equal(responder.explains(145, 2), false);
    line.close();
    assert.equal(responder.asks(), 0);
});

test('words go only to a responder that takes them, and an answer is no name', () => {
    const { responder, lines: [line], news, answers } = page();
    line.onmessage(face(0.4, 0, NaN, 0));
    assert.deepEqual([responder.listens(), responder.tells('hello'), line.sent.length], [false, false, 0]);
    line.onmessage(face(0.4, 0, NaN, 0, 1));
    assert.deepEqual([responder.listens(), responder.tells('hello'), line.sent], [true, true, ['hello']]);
    line.onmessage({ data: JSON.stringify('1\tHi, "you"') });
    assert.deepEqual([answers, news.length, responder.feelings().size], [['1\tHi, "you"'], 0, 0]);
    line.close();
    assert.deepEqual([responder.listens(), responder.tells('hello')], [false, false]);
});

test('sound goes only to a responder that hears, and the page says that it does', () => {
    const { responder, lines: [line], says, told, news } = page();
    line.onmessage(face(0.4, 0, NaN, 0, 1));
    assert.deepEqual([responder.listensItself(), responder.sound(new Float32Array(4)), line.sent.length, says.length], [false, false, 0, 1]);
    line.onmessage(face(0.4, 0, NaN, 0, 2));
    line.onmessage(face(0.4, 0, NaN, 0, 2));
    assert.ok(responder.listens() && responder.listensItself());
    assert.ok(says.length === 2 && says[1].includes('your voice goes there'));
    assert.ok(responder.sound(Float32Array.from([0, 0.5, -1, 2])));
    assert.deepEqual([...new Uint8Array(line.sent[0].buffer)].slice(0, 6), [11, 0, 0, 0, 0, 0]);
    assert.deepEqual([...new Int16Array(line.sent[0].buffer, 4)], [0, 16383, -32767, 32767]);
    responder.quiet();
    assert.deepEqual([...line.sent[1]], [12, 0, 0, 0]);
    for (const data of ['[1]', '[2]', '["Hello, you."]']) line.onmessage({ data });
    assert.deepEqual([told, news.length], [[1, 2, 'Hello, you.'], 0]);
    line.bufferedAmount = 100000;
    assert.ok(!responder.sound(new Float32Array(4)), 'what is not getting out would be heard later and later');
});

test('another connection has another number, and none has none', () => {
    const { responder, lines } = page();
    assert.equal(responder.line(), 1);
    lines[0].close();
    assert.equal(responder.line(), 2);
    lines[1].readyState = 3;
    assert.equal(responder.line(), 0);
});

test('nobody is known who did not ask for it', () => {
    const { responder, lines, stored, waits } = page();
    assert.deepEqual([lines[0].protocols, responder.known()], [['face', KEY], false]);
    responder.keep();
    assert.match(stored[PLACE], /^[A-Za-z0-9_-]{32}$/);
    assert.deepEqual([lines[1].protocols, responder.known(), waits], [['face', KEY, stored[PLACE]], true, [0]]);
    assert.notEqual(code(), code());
    assert.deepEqual(page(stored).lines[0].protocols[2], stored[PLACE]);
});

test('no mode is sent, also if one was stored before, and closeness is not words', () => {
    const { responder, lines } = page({ 'face-page.way.1': '3' });
    lines[0].onopen();
    assert.deepEqual(lines[0].sent, []);
    lines[0].onmessage(face(0.4, 0, NaN, 0, 1));
    assert.deepEqual([responder.progress(), responder.listens()], [NaN, true]);
    lines[0].onmessage(face(0.4, 0, NaN, 0, 0, 1));
    assert.deepEqual([responder.progress(), responder.listens()], [1, false]);
    lines[0].close();
    assert.deepEqual(responder.progress(), NaN);
});

test('a moment of the game has a number, and going in is asked for again', () => {
    const { responder, lines } = page();
    lines[0].onopen();
    lines[0].onmessage(face(0.4, 0, NaN, 0, 0, 0));
    assert.deepEqual([responder.game(), responder.moment()], [0, null], 'a responder without a game');
    lines[0].onmessage(face(0.4, 0, NaN, 0, 0, 0, 1, 0, 0));
    responder.plays(true);
    lines[0].onmessage(face(0.4, 0, NaN, 0, 0, 0, 3, 300, 2));
    assert.deepEqual([responder.game(), responder.moment()], [3, { number: 300, what: 2 }]);
    assert.equal(responder.felt(-145, 300), true);
    assert.deepEqual(lines[0].sent.map((m) => [...m]), [[1, 1, 0, 0, 0], [2, 111, 255, 44, 1]]);
    lines[0].close();
    assert.deepEqual([responder.game(), responder.moment()], [0, null]);
    lines[1].onopen();
    responder.plays(false);
    assert.deepEqual(lines[1].sent.map((m) => [...m]), [[1, 1, 0, 0, 0], [1, 0, 0, 0, 0]]);
});

test('what the figure is after is known only in a game, and an older responder does not say', () => {
    const { responder, lines } = page();
    const at = (...more) => { lines[0].onmessage(face(0.4, 0, NaN, 0, 0, 0, ...more)); return responder.plan(); };
    assert.equal(at(3, 0, 0), null);
    assert.deepEqual(at(3, 0, 0, 4, 0.75, 2, 40), { after: 4, sure: 0.75, seen: 2, learned: 40 });
    assert.equal(at(1, 0, 0, 0, 0, 0, 0), null);
    at(3, 0, 0, 0, 0.5, 0, 3);
    lines[0].close();
    assert.equal(responder.plan(), null);
});

test('a responder with a head of its own gets the head of the person, an older one does not', () => {
    const { responder, lines: [line] } = page();
    responder.sees({ ...seen, gaze: 1, turn: 4, nod: -6 });
    assert.deepEqual([responder.own(), line.sent.at(-1).byteLength], [null, 209]);
    line.onmessage(face(0.4, 0, NaN, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 3, -2, 5, 0.5, 1));
    assert.deepEqual(responder.own(), { head: [3, -2, 5], flush: 0.5, rests: true });
    responder.sees({ ...seen, jawOpen: 0.6, gaze: 1, turn: 4, nod: -6 });
    const m = line.sent.at(-1);
    assert.deepEqual([m.byteLength, m.getFloat32(208, true), m.getFloat32(212, true), m.getFloat32(216, true), m.getUint8(220)], [221, 4, -6, NaN, 1]);
    line.close();
    assert.equal(responder.own(), null);
});

test('it is told that somebody speaks, that sound can play, and what may be stored', () => {
    const { responder, lines, stored } = page();
    responder.speaks(true);
    responder.speaks(true);
    responder.speaks(false);
    responder.hears();
    assert.deepEqual(lines[0].sent.map((m) => [...m]), [[8, 1, 0, 0], [8, 0, 0, 0], [9, 1, 0, 0]]);
    assert.equal(responder.talked(), false);
    responder.keep();
    lines[1].onopen();
    assert.deepEqual([responder.talked(), lines[1].sent.map((m) => [...m])], [true, [[9, 1, 0, 0], [10, 1, 0, 0]]]);
    lines[1].onmessage({ data: '' });
    assert.deepEqual([responder.talked(), stored], [false, {}], 'both go');
    // Who agreed to less before is asked again and stays the same person.
    const before = page({ [PLACE]: 'x'.repeat(32) });
    assert.deepEqual([before.responder.known(), before.responder.talked()], [true, false]);
    before.responder.keep();
    assert.deepEqual([before.stored[PLACE], before.responder.talked(), [...before.lines[0].sent[0]]], ['x'.repeat(32), true, [10, 1, 0, 0]]);
});

test('links and codes from before the names changed stay valid', () => {
    const before = 'x'.repeat(32);
    const { responder, lines: [line], stored } = page({ 'face-page.earlier.1': before, 'face-page.way.1': '2' }, 'earlier');
    assert.deepEqual([line.protocols, responder.known()], [['face', KEY, before], true]);
    line.onmessage({ data: '' });
    assert.deepEqual([responder.known(), stored], [false, { 'face-page.way.1': '2' }], 'only the code goes');
    assert.equal(page({}, 'responder', 'short').responder, null);
});

test('deleted is what they say is deleted, and nothing else', () => {
    const { responder, lines: [line], news, stored, lines } = page({ [PLACE]: 'x'.repeat(32) });
    responder.forget();
    assert.deepEqual([line.sent[0].length, stored[PLACE].length], [1, 32]);
    line.close(); // without a word
    assert.deepEqual([news, responder.known()], [[false], true]);
    responder.forget();
    lines[1].onmessage({ data: '' });
    lines[1].close();
    assert.deepEqual([news, responder.known(), stored], [[false, true], false, {}]);
    assert.deepEqual(lines[2].protocols, ['face', KEY]);
});

test('another program looks on only for as long as it is allowed, and a new connection does not allow it', () => {
    const { responder, lines } = page();
    lines[0].onopen();
    assert.deepEqual([responder.shared(), lines[0].sent], [0, []], 'never by itself');
    responder.share(true);
    assert.deepEqual([...lines[0].sent[0]], [13, 1, 0, 0]);
    assert.equal(responder.shared(), 0, 'it is so once the responder says so');
    lines[0].onmessage({ data: Uint8Array.from([13, 1, 44, 1]).buffer });
    assert.equal(responder.shared(), 300);
    lines[0].onmessage({ data: Uint8Array.from([13, 1, 0, 0]).buffer });
    assert.equal(responder.shared(), -1, 'without a number it is shared, too');
    responder.share(false);
    lines[0].onmessage({ data: Uint8Array.from([13, 0, 0, 0]).buffer });
    assert.equal(responder.shared(), 0);
    lines[0].onmessage({ data: Uint8Array.from([13, 1, 1, 0]).buffer });
    lines[0].close();
    lines[1].onopen();
    assert.deepEqual([responder.shared(), lines[1].sent], [0, []]);
});

test('saved is what is open there, and nothing before anybody can say', () => {
    const none = page();
    none.lines[0].onmessage(face(0.4, 0, NaN));
    assert.equal(none.responder.saved(), false);
    const { responder, lines } = page({ [PLACE]: 'x'.repeat(32) });
    assert.equal(responder.saved(), null);
    lines[0].onmessage(face(0.4, 0, NaN));
    assert.equal(responder.saved(), false, 'known, but it did not open');
    lines[0].onmessage(face(0.4, 0, 0));
    assert.equal(responder.saved(), true);
    lines[0].close();
    assert.equal(responder.saved(), null);
});

test('who agreed to the last 512 things is asked before everything is stored', () => {
    const TALK = 'face-page.talk.1';
    const { responder, lines, stored } = page({ [PLACE]: 'x'.repeat(32), [TALK]: '1' });
    lines[0].onopen();
    assert.deepEqual([responder.talked(), responder.agreedToLess(), lines[0].sent], [false, true, []]);
    responder.keep();
    assert.deepEqual([responder.talked(), responder.agreedToLess(), stored[TALK], [...lines[0].sent[0]]], [true, false, '2', [10, 1, 0, 0]]);
    const again = page(stored);
    again.lines[0].onopen();
    assert.deepEqual([...again.lines[0].sent[0]], [10, 1, 0, 0]);
});

test('a browser can forget who they are, and a bookmark brings them back in any', () => {
    const mine = 'y'.repeat(32);
    const { responder, lines, stored } = page({ [PLACE]: mine, 'face-page.talk.1': '2' });
    const link = new URL(responder.bookmark());
    assert.deepEqual([link.origin, link.search], ['https://face.example', '?view=measure']);
    assert.ok(!(link.pathname + link.search).includes(mine) && link.hash.includes(mine), 'behind the #, so in no log');
    responder.unlink();
    assert.deepEqual([responder.known(), stored, lines[1].protocols, lines[0].sent], [false, {}, ['face', KEY], []], 'nothing is deleted there');
    const comes = (stored, hash = link.hash, tab = {}) => page(stored, hash.slice(1, hash.indexOf('=')), hash.slice(hash.indexOf('=') + 1), tab);
    const other = comes({});
    assert.deepEqual([other.lines[0].protocols, other.stored], [['face', KEY, mine], { [PLACE]: mine, [KEPT]: KEY, 'face-page.talk.1': '2' }], 'with what they agreed to');
    assert.equal(location.hash, `#key=${KEY}`, 'and it is out of the address again');
    // Who had agreed to less has not agreed to more by it.
    const less = page({ [PLACE]: mine, 'face-page.talk.1': '1' }).responder.bookmark();
    assert.equal(comes({}, new URL(less).hash).responder.talked(), false);
    // At somebody else's computer: that one stays known there.
    const theirs = { [PLACE]: 'z'.repeat(32), 'face-page.talk.1': '2' };
    const tab = {};
    const guest = comes({ ...theirs }, link.hash, tab);
    assert.deepEqual([guest.lines[0].protocols[2], guest.stored], [mine, theirs]);
    const again = page({ ...theirs }, 'key', KEY, tab);
    assert.deepEqual([again.lines[0].protocols[2], again.responder.talked()], [mine, true], 'the page was loaded again');
    guest.lines[0].onmessage({ data: '' });
    assert.deepEqual([guest.stored, tab], [theirs, {}]);
    guest.responder.keep();
    assert.deepEqual(guest.stored, theirs, 'whatever the guest does');
    assert.equal(page({ ...theirs }).lines[0].protocols[2], theirs[PLACE], 'in another tab it is theirs');
    assert.equal(comes({}, `#key=${KEY}&me=short`).responder.known(), false);
});

test('what a game gives along is no key', () => {
    const context = 'A'.repeat(60);
    globalThis.location = { hash: `#game=${context}` };
    assert.equal(meet('wss://service.example/face', () => {}), null);
    assert.deepEqual(page({}, `game=${context}&key`).lines[0].protocols, ['face', KEY]);
});

/// A name that is there twice stops the whole page before it begins, and no other test reads that file.
test('no name of the page is taken twice', () => {
    const text = readFileSync(new URL('./page.js', import.meta.url), 'utf8');
    const lists = [...text.matchAll(/^import (.+?) from/gm)].flatMap(([, what]) => what.replace(/[{}]/g, ',').split(','));
    const own = [...text.matchAll(/^(?:const|let|function|async function) +(?:[[{]([^\]}]+)[\]}]|([\w$]+))/gm)].flatMap(([, many, one]) => (many ?? one).split(','));
    const names = [...lists, ...own].map((n) => n.trim()).filter(Boolean);
    assert.ok(names.includes('share') && names.includes('keep') && names.length > 40, String(names.length));
    assert.deepEqual(names.filter((n, i) => names.indexOf(n) !== i), []);
});

test('a browser that knows somebody needs no key in the address, and any other does', () => {
    const bare = (stored) => { page(stored); globalThis.location = { ...location, hash: '' }; return meet('wss://service.example/face', () => {}); };
    const { stored, responder } = page();
    assert.equal(stored[KEPT], undefined, 'nobody asked for that');
    responder.keep();
    assert.equal(stored[KEPT], KEY);
    const then = { ...stored };
    responder.unlink();
    assert.deepEqual(stored, {});
    assert.equal(bare(then).known(), true);
    assert.equal(bare({}), null);
    // Who was known before this, too, from the next visit on.
    const before = page({ [PLACE]: 'x'.repeat(32), 'face-page.talk.1': '1' });
    assert.deepEqual([before.stored[KEPT], before.stored['face-page.talk.1']], [KEY, '1']);
});

test('the page as an app keeps its key, also when nobody is remembered any more', () => {
    const { stored, responder } = page();
    responder.installed();
    responder.keep();
    responder.unlink();
    assert.deepEqual(stored, { [KEPT]: KEY, 'face-page.app': '1' });
    page(stored);
    globalThis.location = { ...location, hash: '' };
    assert.equal(meet('wss://service.example/face', () => {}).known(), false, 'it opens, and knows nobody');
});

test('what is stored is locked with a word, and a ticket that is never stored opens it', () => {
    const { lines, stored, responder } = page({ [PLACE]: 'x'.repeat(32) });
    const state = (...bytes) => new Uint8Array([15, ...bytes]).buffer;
    responder.locks('Which smell?', 'cinnamon');
    assert.ok(!lines[0].sent.some((m) => typeof m === 'string'), 'it has said nothing of locks');
    const texts = () => lines.at(-1).sent.splice(0).filter((m) => typeof m === 'string');
    lines[0].onmessage({ data: state(1, 3, 0) });
    assert.deepEqual(responder.lock(), { is: 1, tries: 3, wait: 0 });
    texts();
    responder.asksAgain();
    responder.opens('my\nanswer');
    assert.deepEqual(texts(), ['\u0001ask', '\u0001word\nmy answer']);
    lines[0].onmessage({ data: '{"ticket":"good"}' });
    lines[0].onclose();
    assert.deepEqual(lines.at(-1).protocols, ['face', KEY, 'x'.repeat(32), 'good']);
    assert.ok(!JSON.stringify(stored).includes('good'), 'loaded again, it is asked for again');
    lines.at(-1).onmessage({ data: state(2, 5, 0) });
    responder.locks('Which\nsmell?', 'cinnamon');
    responder.unlocked();
    responder.shuts();
    assert.deepEqual(texts(), ['\u0001set\nWhich smell?\ncinnamon', '\u0001off', '\u0001lock']);
    lines.at(-1).onclose();
    assert.deepEqual(lines.at(-1).protocols, ['face', KEY, 'x'.repeat(32)], 'locked');
});

test('chats share what is stored only where there is such a thing, and a grant comes to who waits for it', async () => {
    const { lines, responder } = page({ [PLACE]: 'x'.repeat(32) });
    const texts = () => lines.at(-1).sent.splice(0).filter((m) => typeof m === 'string');
    texts();
    assert.equal(responder.chats(), null);
    assert.equal(await responder.allows('https://mcp.example'), null);
    responder.endsChats();
    assert.deepEqual(texts(), [], 'it would take that for something that was said');
    lines[0].onmessage({ data: '{"chats":["Claude"],"at":["https://mcp.example"]}' });
    assert.deepEqual(responder.chats(), { names: ['Claude'], at: ['https://mcp.example'] });
    assert.equal(lines.length, 1, 'that is no ticket');
    const grant = responder.allows('https://mcp.example');
    lines[0].onmessage({ data: '{"grant":"good"}' });
    assert.equal(await grant, 'good');
    responder.endsChats();
    assert.deepEqual(texts(), ['\u0001chat\nhttps://mcp.example', '\u0001chats off']);
    const lost = responder.allows('https://mcp.example');
    lines[0].close();
    assert.equal(await lost, null, 'nobody waits forever');
    assert.equal(responder.chats(), null);
});

test('what is guessed can be seen and taken out, and each who waits hears of their own', async () => {
    const { lines, responder } = page({ [PLACE]: 'x'.repeat(32) });
    const texts = () => lines.at(-1).sent.splice(0).filter((m) => typeof m === 'string');
    texts();
    assert.equal(responder.guesses(), null);
    assert.equal(await responder.drops(4), false);
    assert.deepEqual(texts(), [], 'it would take that for something that was said');
    const [sea, owl] = [{ at: 4, text: 'They miss the sea.', from: 'I grew up at a harbour.', so: null }, { at: 7, text: 'They like it quiet.', from: 'I work at night.', so: true }];
    lines[0].onmessage({ data: JSON.stringify({ guesses: [owl, sea] }) });
    assert.deepEqual(responder.guesses(), [owl, sea]);
    const [first, second] = [responder.drops(4), responder.drops(7)];
    assert.deepEqual(texts(), ['\u0001guess off\n4', '\u0001guess off\n7']);
    lines[0].onmessage({ data: JSON.stringify({ guesses: [owl], gone: true }) });
    lines[0].onmessage({ data: JSON.stringify({ guesses: [owl], gone: false }) });
    assert.deepEqual([await first, await second, responder.guesses()], [true, false, [owl]]);
    const lost = responder.drops(7);
    lines[0].close();
    assert.deepEqual([await lost, responder.guesses()], [false, null], 'nobody waits forever');
});

test('a link for guests lets a stranger in, and takes nothing from who has a key', () => {
    const link = 'guest-link-of-one-of-the-games';
    const from = (line) => line.sent.filter((m) => typeof m === 'string');
    // A stranger comes with the key of the link, and may be remembered with it.
    const guest = page({}, 'guest', link);
    guest.lines[0].onopen();
    assert.deepEqual([guest.lines[0].protocols, from(guest.lines[0])], [['face', link], []]);
    guest.responder.keep();
    assert.equal(guest.stored[KEPT], link);
    // Somebody known keeps theirs, in the browser too, and says where they come from.
    const known = { [PLACE]: 'x'.repeat(32), [KEPT]: KEY };
    const friend = page({ ...known }, 'guest', link);
    friend.lines[0].onopen();
    assert.deepEqual([friend.lines[0].protocols, from(friend.lines[0])], [['face', KEY, 'x'.repeat(32)], [`\u0001from\n${link}`]]);
    assert.deepEqual(friend.stored, known);
    // Who was a guest and gets a key of their own has that from then on.
    const now = page({ ...guest.stored });
    assert.deepEqual([now.lines[0].protocols[1], now.stored[KEPT]], [KEY, KEY]);
    // What is no key opens nothing.
    page({}, 'guest', 'short');
    assert.equal(meet('wss://service.example/face', () => {}), null);
});

test('a new browser connects to nobody before somebody has said who they want to be', () => {
    const everybody = 'the-key-that-everybody-has';
    const comes = (stored = {}, tab = {}, hash = '') => {
        page({}, 'x', 'y');
        globalThis.location = { ...location, hash };
        const before = page(stored, 'x', 'y', tab); // sets up what is stored, and is no key
        globalThis.location = { ...location, hash };
        const says = [];
        before.lines.length = 0;
        const responder = meet('wss://service.example/face', (line) => says.push(line), () => {}, () => {}, null, () => {}, { open: everybody, asks: true });
        return { responder, lines: before.lines, stored, tab, says };
    };
    const signed = comes();
    assert.ok(signed.responder.waits() && !signed.lines.length && signed.says[0].includes('nothing else goes anywhere'));
    signed.responder.sees(seen);
    signed.responder.keep();
    const mine = signed.stored[PLACE];
    assert.deepEqual([signed.lines[0].protocols, signed.responder.waits()], [['face', everybody, mine], false]);
    // The same browser the next time, and another one with the login.
    assert.equal(comes({ ...signed.stored }).lines.length, 1);
    const other = comes();
    for (const none of ['', 'nonsense', `${everybody}.short.2`]) assert.ok(!other.responder.signsIn(none));
    assert.ok(!other.lines.length && other.responder.signsIn(signed.responder.login()));
    assert.deepEqual([other.lines[0].protocols[2], other.responder.talked()], [mine, true]);
    // A friend comes back as one, whatever address they sign in at; and with the link, too.
    const friend = page({ [PLACE]: 'f'.repeat(32), 'face-page.talk.1': '2' });
    const [login, link] = [friend.responder.login(), friend.responder.bookmark()];
    for (const line of [login, link]) {
        const at = comes();
        assert.ok(at.responder.signsIn(line));
        assert.deepEqual(at.lines[0].protocols, ['face', KEY, 'f'.repeat(32)]);
    }
    // Anonymous is until the tab is closed, and nothing is kept in the browser.
    const nobody = comes();
    nobody.responder.anonymous();
    assert.deepEqual([nobody.lines[0].protocols, nobody.stored], [['face', everybody], {}]);
    assert.ok(!comes({}, nobody.tab).responder.waits() && comes().responder.waits());
});

test('who signs in with another key than the one in the address keeps it, also when the page is opened again', async () => {
    const [other, who, before] = [`${'o'.repeat(20)}-and-more`, 'm'.repeat(32), globalThis.fetch];
    const first = page({}, 'responder', `${KEY}&guest=${KEY}`);
    assert.ok(!first.responder.signsIn('nonsense'));
    assert.equal(location.hash, `#responder=${KEY}&guest=${KEY}`);
    assert.ok(first.responder.signsIn(`${other}.${who}.`));
    const hash = location.hash;
    assert.equal(hash, `#responder=${other}&guest=${KEY}`, 'and the guest link is another matter');
    const again = page(first.stored, 'responder', hash.slice('#responder='.length));
    assert.deepEqual(again.lines[0].protocols, ['face', other, who]);
    assert.equal(first.stored['face-page.key'], other);
    // To Google and back.
    globalThis.fetch = async () => ({ ok: true, json: async () => ({ go: 'https://accounts.google.com/x' }) });
    try { await again.responder.google(); } finally { globalThis.fetch = before; }
    location.hash = '#google=connected';
    returns();
    assert.equal(new URLSearchParams(location.hash.slice(1)).get('responder'), other);
    // The plain address stays plain.
    const plain = page({ 'face-page.key': KEY }, 'x', '');
    location.hash = '';
    assert.ok(plain.responder.signsIn(`${other}.${who}.`));
    assert.equal(location.hash, '');
});

test('who went to Google comes back as themselves, with the key they left with', async () => {
    const [friend, before] = [page(), globalThis.fetch];
    const asked = [];
    const there = 'https://accounts.google.com/o/oauth2/v2/auth?state=a';
    globalThis.fetch = async (at, { body }) => { asked.push([at, JSON.parse(body)]); return { ok: true, json: async () => ({ go: there }) }; };
    try {
        assert.equal(await friend.responder.google(), there);
        friend.responder.keep();
        const mine = friend.stored[PLACE];
        friend.lines.at(-1).onmessage?.({ data: '{"ticket":"good"}' });
        await friend.responder.google();
        assert.deepEqual(asked, [['./google/begin', { agreed: true }], ['./google/begin', { code: mine, ticket: 'good' }]]);
        globalThis.fetch = async () => ({ ok: true, json: async () => ({ go: 'https://elsewhere.example/' }) });
        assert.equal(await friend.responder.google(), null, 'nowhere else');
        globalThis.fetch = async () => ({ ok: false });
        assert.equal(await friend.responder.google(), null);
        // A chat that asks for something gets its answer also by this way.
        const asks = page();
        globalThis.fetch = async () => ({ ok: true, json: async () => ({ go: there }) });
        await asks.responder.google({ chat: 'a question', at: 'https://chats.example' });
        location.hash = `#me=${'g'.repeat(32)}`;
        returns();
        const link = new URLSearchParams(location.hash.slice(1));
        assert.deepEqual([link.get('chat'), link.get('at'), link.get('responder')], ['a question', 'https://chats.example', KEY]);
    } finally { globalThis.fetch = before; }
    // They come back: to the plain address, which knows neither the key nor the game.
    const code = 'g'.repeat(32);
    const comes = (hash, way) => {
        const tab = { 'face-page.way': way };
        page({}, 'x', 'y', tab);
        location.hash = hash;
        returns();
        const now = location.hash;
        return [now, tab];
    };
    const [hash, tab] = comes(`#me=${code}&said=2`, `key=${KEY}&game=3`);
    const back = page({}, hash.slice(1).split('=')[0], hash.slice(hash.indexOf('=') + 1));
    assert.deepEqual([back.lines[0].protocols, back.responder.talked(), tab], [['face', KEY, code], true, {}]);
    for (const how of ['connected', 'taken', 'failed']) {
        const [to] = comes(`#google=${how}`, `key=${KEY}`);
        const now = page({}, 'google', to.slice('#google='.length));
        assert.deepEqual([now.responder.came(), now.responder.known(), now.lines[0].protocols], [how, false, ['face', KEY]]);
    }
});

test('whether it is close is what the service says, and can be changed from here', () => {
    const { responder, lines } = page();
    const line = lines.at(-1);
    line.sent.splice(0);
    responder.nears(false);
    assert.deepEqual([responder.near(), line.sent], [null, []], 'there may be no such thing');
    line.onmessage({ data: '{"near":true}' });
    responder.nears(false);
    assert.deepEqual([responder.near(), line.sent], [true, ['\u0001near off']]);
    line.onmessage({ data: '{"near":false}' });
    assert.equal(responder.near(), false);
});

test('a face that was learned anew is told, if somebody is there to hear it', () => {
    const { responder, lines } = page();
    lines.at(-1).sent.splice(0);
    responder.learned();
    assert.deepEqual(lines.at(-1).sent.map((m) => [...new Uint8Array(m.buffer ?? m)]), [[17, 1, 0, 0]]);
    lines.at(-1).close();
    assert.doesNotThrow(() => responder.learned());
});

test('a page in the background says so, and not that nobody is there', () => {
    const { responder, lines } = page();
    const out = () => lines.at(-1).sent.splice(0).map((m) => [...new Uint8Array(m.buffer ?? m)]).map((m) => (m.length > 4 ? 'a face' : m));
    responder.sees(seen);
    responder.hides(true);
    responder.sees(null);
    responder.sees({ ...seen });
    assert.deepEqual(out(), ['a face', [16, 1, 0, 0]], 'nothing else while it is there');
    // The line was lost meanwhile, as on a phone.
    lines.at(-1).close();
    lines.at(-1).onopen();
    assert.deepEqual(out(), [[16, 1, 0, 0]]);
    responder.hides(false);
    responder.sees(null);
    responder.sees(seen);
    assert.deepEqual(out(), [[16, 0, 0, 0], [], 'a face']);
});
