# Face mirror page

The camera picture on one side, a face that does what yours does on the other.
Everything runs in the visitor's browser; the server hands out files.

- `web/picture.js` shows a face made of photographs, as they are. Mouth, brows and
  eyes each come from a photograph of their own, cut out with a soft edge, so an
  eye closes over a smile. A movement was photographed in steps; neighbours fade
  into each other by as much as the reading says, so it goes on without steps. The
  picture as a whole follows the head a little and breathes (not if the visitor
  asked for less motion). When the head leans further, a photograph of that takes
  over at once, or two faces would be seen. Nothing is bent, painted or recoloured.
  Flushed cheeks and a lowered smile are photographs too.
  Test: `node --test deploy/face/web/picture.test.mjs`.
- `web/photos/` holds the sheets, of a generated person who does not exist, and
  `list.json`: per photograph its square on the sheet (`x`, `y`, `size`), how the
  head leans from upright (turn, nod, tilt in degrees), how far the mouth is open
  (`gap`) and what the landmarker reads on it (`reads`). A photograph with a
  `whole` shows more than the face. The numbers of two smiles in between are set
  by hand, so that the steps are even; the landmarker reads .60 on both. Those of
  the sheets `warm` and `lips` are set by hand as well.
- When nobody has been in view, or looked at the face, for ten seconds, the
  picture draws back and the head goes down on the arms. It comes up as soon as
  somebody is back. Without a responder the page does not know where the eyes look,
  and only an empty view counts.
- `web/responder.js` lets a service compute the drawn face. If the server knows a
  `RESPONDER_URL` and the page is opened with `#responder=<key>`, the readings (52
  numbers and where the eyes look, never a picture) go to that address, and the
  face shows what comes back instead of a copy. The page then asks the person to
  look at the face and tap once; before that, where they look counts as not known.
  Without both the page only mirrors.
  A responder may have a head of its own: then the face on the page moves by itself
  and is not turned with the person's head. Nothing is stored about the person
  unless they tap "Remember me"; the page says what would be. A light says
  whether something is stored and open, as the responder tells it, and "Unlink" has it
  deleted or only makes this browser forget who they are. "Bookmark" puts a link in
  the address bar that brings them back in any browser; who they are stands behind the
  `#`, which no browser sends, and is out of the address again once it is read. "Share" lets another program look at this one visit,
  if the responder offers that; it is never on by itself and ends with the connection.
- `web/chats.js`: somebody's chats elsewhere, with Claude or ChatGPT, may share what the
  responder stored of them, if it offers that. They sign in there and are sent here with
  the question in the fragment of the address; the person allows it or not, while what
  is stored is open, and can end it in the same place. It is off until then.
- `web/voice.js` plays what the responder says, if it sends sound, and moves the
  lips with it. A browser plays sound only after the first tap. Test:
  `node --test deploy/face/web/voice.test.mjs`.
- `web/ears.js` listens once the person taps "Talk". A responder with ears of its
  own gets the sound as it comes, while Talk is on and the page itself is silent; the
  page says so. It says what it understood. For a responder that only takes
  words they are written down here: a small model for English speech
  ([Moonshine tiny](https://huggingface.co/UsefulSensors/moonshine-tiny), MIT,
  run by [transformers.js](https://github.com/huggingface/transformers.js),
  Apache-2.0) does it in the page: the sound never leaves the browser, only the
  text goes to the responder. It hears nothing while the page itself speaks. It is
  about 40 MB and is loaded at the first tap.
  `ears.sh <site>` fetches it, pinned and checked; without it the page has no
  ears. Test: `node --test deploy/face/web/ears.test.mjs`.
- `web/own.js` learns the person's face in a minute: how it reads at rest
  from every angle, and how far each expression goes. From then on the readings
  and the face go by that person's own range. It stays in the browser. Test:
  `node --test deploy/face/web/own.test.mjs`.
- `src/lib.rs` is the readings panel: an [a2ui](https://github.com/AdaWorldAPI/a2ui-rs)
  surface over the class `face` (`0x0A05`), one byte per field, a click as an
  ordinal. The server and the page render it with the same code.
- `src/main.rs` is the server: the page, the themes of a2ui, and the files.
- The landmarker is the one of `crates/myth_face_overlay` (see its
  `face_landmarker_witness` example), which also measures how the head turns.

What is stored may be locked with a word, if the responder offers that ("Secret word"):
somebody writes a question, and whoever comes with this browser later is a stranger until
one word of the answer is right. The page sends the word once, stores it nowhere, and
forgets that it was given when it is loaded again.

A link that is open to everybody, on a page or in a game, is the address with
`#guest=<key>`. The responder knows each such key and where its link is. Who has a key of
their own and follows one keeps theirs; the plain address is as before.

In a browser that knows nobody the page asks first: sign up, sign in or stay anonymous.
Nothing goes to the responder before that. Signing up makes a login that the browser keeps
as it keeps others, so signing in elsewhere is one tap where the passwords are synchronised.
The name stays in the browser. Where `/google` on the same address answers 204, a Google
account is a fourth way; what it has to answer there stands in `web/responder.js`.
`RESPONDER_GUEST` is the key for whoever opens the plain
address; everybody can read it in the page. Without it the plain address only mirrors.

To have the page as an app with a name and an icon of its own, lay a web app manifest at
`/srv/app/manifest.json` and its icons beside it. Then the page offers "Install" at the
top, in browsers that can. Its `start_url` is the plain address: the page keeps its key
in the browser once it is installed. Without that file it is a page as before. On a phone the
button is called "Home screen". On an iPhone or iPad no page can ask for that, so it says
where to tap, and the address that is saved there has the key in it.

On a phone held upright the face is above the camera picture and the readings
are folded away. The page keeps the screen on and needs a browser with wasm SIMD (Safari 16.4 and later).

Build and run: `docker build -f deploy/face/Dockerfile -t face .` in the
repository root, then `docker run -p 8080:8080 face`. A camera needs `https`
or `localhost`.
