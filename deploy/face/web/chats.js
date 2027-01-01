// The chats somebody has elsewhere, with Claude or ChatGPT, and that may share what the responder remembers of them. They
// sign in there; whoever asks for that sends the person here, with its question in the fragment of the address:
// `chat` is what it wants back as it is, `at` its own address, and `name` what the client calls itself.
//
// The person decides here. The responder then gives a grant, good once and for a minute and only for an address it knows,
// and the person takes that back with them. So nobody can be sent somewhere else from here, and no code is typed.

const OURS = ['chat', 'at', 'name'];

/// The question somebody brought along, or null. It goes out of the address, for it is good once.
export function brought() {
    const link = new URLSearchParams(location.hash.slice(1));
    const [chat, at, name] = OURS.map((n) => link.get(n));
    if (!chat || !at) return null;
    OURS.forEach((n) => link.delete(n));
    history.replaceState(null, '', `${location.pathname}${location.search}${link.size ? `#${link}` : ''}`);
    const plain = (name ?? '').replace(/[\p{C}\s]+/gu, ' ').trim().slice(0, 60);
    return { chat, at, name: plain || 'A program without a name' };
}

/// Where the person goes back to, with the grant or, without one, with a no.
export function back({ chat, at }, grant) {
    return `${at}/signed?${new URLSearchParams({ ask: chat, ...(grant ? { grant } : {}) })}`;
}

/// What stands between the question and the person: `key`, `choice`, `who`, `lock`, `wait`, `no` if this is no address the responder
/// knows, or nothing, then it can be asked.
export function missing(responder, { at }) {
    if (!responder) return 'key';
    if (responder.waits()) return 'choice'; // who they want to be: the page asks that by itself
    if (!responder.line()) return 'wait';
    if (!responder.known()) return 'who';
    if (responder.lock().is === 1) return 'lock';
    if (!responder.chats()) return 'wait'; // it says so once what is stored is open
    return responder.chats().at.includes(at) ? '' : 'no';
}

/// Claude, ChatGPT and Claude: `Claude (2) and ChatGPT`.
export function list(names) {
    const many = new Map();
    names.forEach((n) => many.set(n, (many.get(n) ?? 0) + 1));
    const all = [...many].map(([n, k]) => (k > 1 ? `${n} (${k})` : n));
    return all.length > 1 ? `${all.slice(0, -1).join(', ')} and ${all.at(-1)}` : all[0] ?? '';
}
