# Face mirror page

The camera picture on one side, a face that does what yours does on the other.
Everything runs in the visitor's browser; the server hands out files.

- `web/picture.js` draws the face from photographs. `web/tiles.jpg` holds six
  pictures of one face (calm, eyes shut, smile, laugh, one-sided smile, mouth
  open), lined up on the skull. `web/tiles.net` says where each point of the
  face lies in every picture. A reading moves the net between the pictures and
  fades them along with it, so at full strength the photograph itself is on
  the screen. Nothing in it is drawn or painted.
- `web/partner.js` lets somebody else answer. If the server knows a
  `PARTNER_URL` and the page is opened with `#partner=<key>`, the readings (52
  numbers and where the eyes look, never a picture) go to that address, and the
  face shows what comes back instead of a copy. Without both the page only
  mirrors.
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

Little-endian: `TIL1`, the number of points, the number of triangle corners
(`u32`), then 19 `f32` per point: its place in the six pictures (x, y in a
512 x 512 tile), depth, opening (1 mouth, 2 eye), weight of the right and the
left eyelid, the person's left side, how far it turns with the head, and how
far it belongs to the face; then the corners (`u16`). The teeth and the eyes
reach 3 points under the lips and the lids, so that a turned head shows no gap.
