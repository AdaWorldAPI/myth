// node --test
import assert from 'node:assert/strict';
import test from 'node:test';
import { back, brought, list, missing, turns } from './chats.js';

const at = 'https://mcp.example';
function address(hash) {
    globalThis.location = { hash, pathname: '/', search: '?view=measure' };
    globalThis.history = { replaceState: (_, __, to) => { location.hash = to.slice(to.indexOf('#') + 1 || to.length); location.now = to; } };
}

test('a question comes along once and leaves the rest of the address as it was', () => {
    address(`#responder=key&chat=a%2Bb&at=${encodeURIComponent(at)}&name=Cla%0Aude`);
    assert.deepEqual(brought(), { chat: 'a+b', at, name: 'Cla ude' });
    assert.equal(location.now, '/?view=measure#responder=key');
    address(`#chat=x&at=${at}`);
    assert.equal(brought().name, 'A program without a name');
    assert.equal(location.now, '/?view=measure', 'no empty fragment');
    for (const none of ['', '#responder=key', '#chat=x', `#at=${at}`]) {
        address(none);
        assert.equal(brought(), null);
        assert.equal(location.now, undefined, 'nothing changes');
    }
});

test('they go back with the grant, and a no goes without one', () => {
    assert.equal(back({ chat: 'a+b', at }, 'g&1'), `${at}/signed?ask=a%2Bb&grant=g%261`);
    assert.equal(back({ chat: 'a+b', at }, null), `${at}/signed?ask=a%2Bb`);
});

test('nobody is asked before they are known, open and sent from an address that is known', () => {
    const so = (change) => {
        const is = { waits: false, line: 1, known: true, lock: { is: 0 }, chats: { names: [], at: [at] }, ...change };
        return missing(Object.fromEntries(Object.entries(is).map(([k, v]) => [k, () => v])), { at });
    };
    assert.equal(missing(null, { at }), 'key');
    assert.equal(so({}), '');
    assert.equal(so({ waits: true, line: 0, known: false }), 'choice');
    assert.equal(so({ line: 0 }), 'wait');
    assert.equal(so({ known: false, chats: null }), 'who');
    assert.equal(so({ lock: { is: 1 }, chats: null }), 'lock');
    assert.equal(so({ chats: null }), 'wait');
    for (const other of [[], ['https://evil.example'], [`${at}.evil.example`]]) assert.equal(so({ chats: { names: [], at: other } }), 'no');
});

test('a question is asked once, and again if something took its place', () => {
    const says = turns();
    const waits = (n) => Array.from({ length: n }, () => says('wait')).filter((x) => x !== null);
    assert.deepEqual([says('who'), says('who'), says(''), says('')], ['who', null, '', null]);
    assert.deepEqual(waits(39), []);
    assert.equal(says(''), null, 'a short break changes nothing: the question is still there');
    assert.deepEqual(waits(100), ['late'], 'said once');
    assert.deepEqual([says(''), says('')], ['', null], 'and then the question comes back');
    says.again();
    assert.equal(says(''), '');
});

test('the names are told as one would', () => {
    assert.deepEqual([[], ['A'], ['A', 'B', 'A'], ['A', 'B', 'C']].map(list), ['', 'A', 'A (2) and B', 'A, B and C']);
});
