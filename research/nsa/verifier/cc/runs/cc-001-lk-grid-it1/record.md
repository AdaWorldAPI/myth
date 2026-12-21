# cc-001 — 10×6 grid LK6, single pass vs + IT1

Kimi's grid composition (EXO-631 `ecf2cb09`): 10×6 cells over the frame,
six integer folds, fail-closed solve, E_res/E_t; truth = mean MediaPipe
landmark displacement in the cell (≥ 3 landmarks). Frames stream from the
original video (`ffmpeg -f rawvideo -pix_fmt gray -` into a 2-slot ring,
~1.8 MB peak, no frame on disk). IT1 = shift by round(u₀), refold, solve.
Kimi's confident-motion rule: E_res/E_t ≤ 0.6 and speed ≥ 2 px.

Result: IT1 raises median |u|/|v| from 0.38–0.61 to 0.58–0.86 and
confident recall 2–4× on moving clips (c1 2.7→18.5 %, c2 10.1→39.6 %,
c7 9.0→21.1 %); precision ≥ 90 % except c4 (89.2 %). Cost 6.1–7.6 ns/px
including decode. Full aggregates: `cN.out`. EXO-631 `85cc3c69`.

Command: `ffmpeg -v error -i CLIP -f rawvideo -pix_fmt gray - | GRID_RAW=1
GRID_W=1280 GRID_H=704 motionprobe - LANDMARKS_MEDIAPIPE.f32`
