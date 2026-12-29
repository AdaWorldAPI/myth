# Face mirror page

The camera picture on one side, a face that does what yours does on the other.
Everything runs in the visitor's browser; the server hands out files.

- `web/picture.js` draws the face from photographs. `web/tiles.jpg` holds 23
  pictures of one face, from calm to a dropped jaw, lined up on the skull.
  `web/tiles.net` says where each point of the face lies in every picture. A
  reading moves the net between the pictures and fades them along with it, so
  at full strength the photograph itself is on the screen. Brows, lids and mouth
  are layers of their own, so they combine. Nothing in it is drawn or painted.
  Test: `node --test deploy/face/web/picture.test.mjs`.
- `web/partner.js` lets somebody else answer. If the server knows a
  `PARTNER_URL` and the page is opened with `#partner=<key>`, the readings (52
  numbers and where the eyes look, never a picture) go to that address, and the
  face shows what comes back instead of a copy. The page then asks the person to
  look at the face and tap once; before that, where they look counts as not known.
  Without both the page only mirrors.
- `web/ears.js` writes down what the person says, if the partner takes words and
  the person taps "Talk". A small model for English speech
  ([Moonshine tiny](https://huggingface.co/UsefulSensors/moonshine-tiny), MIT,
  run by [transformers.js](https://github.com/huggingface/transformers.js),
  Apache-2.0) does it in the page: the sound never leaves the browser, only the
  text goes to the partner. It is about 40 MB and is loaded at the first tap.
  `ears.sh <site>` fetches it, pinned and checked; without it the page has no
  ears. Test: `node --test deploy/face/web/ears.test.mjs`.
- `web/own.js` learns the person's face in 40 seconds: how it reads at rest
  from every angle, and how far each expression goes. From then on the readings
  and the face go by that person's own range. It stays in the browser. Test:
  `node --test deploy/face/web/own.test.mjs`.
- `src/lib.rs` is the readings panel: an [a2ui](https://github.com/AdaWorldAPI/a2ui-rs)
  surface over the class `face` (`0x0A05`), one byte per field, a click as an
  ordinal. The server and the page render it with the same code.
- `src/main.rs` is the server: the page, the themes of a2ui, and the files.
- The landmarker is the one of `crates/myth_face_overlay` (see its
  `face_landmarker_witness` example), which also measures how the head turns.

On a phone held upright the face is above the camera picture and the readings
are folded away. The page keeps the screen on, draws the face only when it
moves, and needs a browser with WebGL2 and wasm SIMD (Safari 16.4 and later).

Build and run: `docker build -f deploy/face/Dockerfile -t face .` in the
repository root, then `docker run -p 8080:8080 face`. A camera needs `https`
or `localhost`.

## `tiles.net`

Little-endian: `TIL2`, the number of points, of triangle corners and of pictures
(`u32`). Per picture six `f32`: where its cell starts in `tiles.jpg`, which point
of the 512 x 512 picture that is, and how many points the cell is wide and high
(1.5 pixels a point). Per point seven `f32`: depth, opening (1 mouth, 2 eye),
weight of the lids, the person's left side, how far it turns with the head, how
far it belongs to the face, and brows (1) or mouth (0). Then per point and
picture its place, x and y as `u16`, 64 to a point from -128; then the corners
(`u16`). The pictures are in the order of `PICTURES` in `web/picture.js`; the
last one, "left", is "side" in a mirror.

The teeth reach 3 points under the lips and the eyes 9 under the lids, so that a
turned head shows no gap. Above the crown the net shows the same hair again,
mirrored, for when the head leans.
