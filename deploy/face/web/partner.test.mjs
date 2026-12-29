// node --test
import assert from 'node:assert/strict';
import test from 'node:test';
import { code, meet, named } from './partner.js';

const KEY = 'abcdefghijklmnopqrstuvwx';
const PLACE = 'face-page.partner.1';

/// A page with a partner whose every connection is kept in `lines`.
function page(stored = {}) {
    const lines = [];
    globalThis.location = { hash: '#partner=' + KEY };
    globalThis.localStorage = {
        getItem: (k) => stored[k] ?? null,
        setItem: (k, v) => { stored[k] = v; },
        removeItem: (k) => { delete stored[k]; },
    };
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
    const partner = meet('wss://her.example/face', () => {}, (gone) => news.push(gone));
    return { partner, lines, news, waits, stored };
}
const names = Array.from({ length: 52 }, (_, i) => (i === 25 ? 'jawOpen' : 'c' + i));
const seen = Object.fromEntries(names.map((n) => [n, 0.5]));
const face = (...more) => ({ data: Float32Array.from([...Array(52).fill(0.25), ...more]).buffer });

test('an answer is shown, with or without what came to it later', () => {
    const { partner, lines: [line] } = page();
    partner.sees(seen);
    line.onmessage(face(0.4));
    assert.equal(partner.answers().c3, 0.25);
    assert.deepEqual([partner.behind(), partner.remembered()], [0, NaN]);
    line.onmessage(face(0.4, -145, 7));
    assert.deepEqual([partner.behind(), partner.remembered()], [-145, 7]);
});

test('names come as a text and a feeling goes out as two bytes', () => {
    const { partner, lines: [line], news } = page();
    line.onmessage({ data: '1\tJoy (a, b)\n145\tPlay\n' });
    assert.deepEqual([...partner.feelings()], [['Joy (a, b)', 1], ['Play', 145]]);
    assert.equal(news.length, 1);
    partner.says(145);
    assert.deepEqual([...new Uint8Array(line.sent[0].buffer)], [145, 0]);
    assert.equal(named('').size, 0);
});

test('a question has a number and the answer says which one it is to', () => {
    const { partner, lines: [line] } = page();
    line.onmessage(face(0.4, 0, NaN));
    assert.equal(partner.asks(), 0);
    line.onmessage(face(0.4, 0, NaN, 2));
    assert.equal(partner.asks(), 2);
    assert.equal(partner.explains(-145, 2), true);
    assert.deepEqual([...line.sent[0]], [111, 255, 2]);
    line.readyState = 3;
    assert.equal(partner.explains(145, 2), false);
    line.close();
    assert.equal(partner.asks(), 0);
});

test('another connection has another number, and none has none', () => {
    const { partner, lines } = page();
    assert.equal(partner.line(), 1);
    lines[0].close();
    assert.equal(partner.line(), 2);
    lines[1].readyState = 3;
    assert.equal(partner.line(), 0);
});

test('nobody is known who did not ask for it', () => {
    const { partner, lines, stored, waits } = page();
    assert.deepEqual([lines[0].protocols, partner.known()], [['face', KEY], false]);
    partner.keep();
    assert.match(stored[PLACE], /^[A-Za-z0-9_-]{32}$/);
    assert.deepEqual([lines[1].protocols, partner.known(), waits], [['face', KEY, stored[PLACE]], true, [0]]);
    assert.notEqual(code(), code());
    assert.deepEqual(page(stored).lines[0].protocols[2], stored[PLACE]);
});

test('how they are with somebody is told when it changes and on every new connection', () => {
    const { partner, lines, stored } = page();
    lines[0].onopen();
    assert.deepEqual([partner.way(), lines[0].sent], [1, []], 'a mirror needs no word');
    partner.be(2);
    partner.be(2);
    partner.be(7);
    assert.deepEqual([partner.way(), lines[0].sent.map((m) => [...m])], [2, [[2, 0, 0, 0]]]);
    lines[0].onmessage(face(0.4, 0, NaN, 0));
    assert.equal(partner.close(), NaN);
    lines[0].onmessage(face(0.4, 0, NaN, 0, 0.5));
    assert.equal(partner.close(), 0.5);
    lines[0].close();
    lines[1].onopen();
    assert.deepEqual([[...lines[1].sent[0]], partner.close()], [[2, 0, 0, 0], NaN]);
    assert.equal(page(stored).partner.way(), 2);
    assert.equal(page({ 'face-page.way.1': 'x' }).partner.way(), 1);
});

test('deleted is what they say is deleted, and nothing else', () => {
    const { partner, lines: [line], news, stored, lines } = page({ [PLACE]: 'x'.repeat(32) });
    partner.forget();
    assert.deepEqual([line.sent[0].length, stored[PLACE].length], [1, 32]);
    line.close(); // without a word
    assert.deepEqual([news, partner.known()], [[false], true]);
    partner.forget();
    lines[1].onmessage({ data: '' });
    lines[1].close();
    assert.deepEqual([news, partner.known(), stored], [[false, true], false, {}]);
    assert.deepEqual(lines[2].protocols, ['face', KEY]);
});
