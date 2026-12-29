// A face made of photographs. The tiles are pictures of one person with
// different expressions, lined up on the skull; the net says where each point
// of the face lies in every picture. An expression moves the net from picture to
// picture and fades them along with it, so at full strength the photograph
// itself is on the screen. No pixel comes from anywhere else.
//
// Three layers, so that an eye can close under a raised brow over a smile: the
// brows with what is around them, the mouth with what is below the nose, and on
// top of both the lids.

/// The pictures, in the order of the net.
const PICTURES = ['calm', 'shut', 'half', 'squint', 'wide', 'browup', 'browdown', 'lookL', 'lookR', 'lookU', 'lookD', 'smile', 'laugh',
    'open', 'jaw', 'kiss', 'oh', 'press', 'frown', 'shrug', 'stretch', 'side', 'left'];
const BROWS = ['browup', 'browdown', 'squint', 'smile', 'laugh'];
const LIDS = ['shut', 'half', 'wide', 'lookL', 'lookR', 'lookU', 'lookD'];
const MOUTHS = ['smile', 'laugh', 'open', 'jaw', 'kiss', 'oh', 'press', 'frown', 'shrug', 'stretch', 'side', 'left'];
/// How many of a layer are drawn at once: the strongest.
const [NB, NL, NM] = [5, 3, 4];
const ALL = NB + NL + NM;

const VERTEX = `#version 300 es
precision highp float;
precision highp usampler2D;
layout(location=0) in vec4 a;          // depth, opening (1 mouth, 2 eye), lids, the person's left side
layout(location=1) in vec3 b;          // turns with the head, is face, brows rather than mouth
uniform usampler2D net;                // where the point is: a column a picture
uniform int which[${ALL}];             // brows, lids, mouth
uniform vec2 much[${ALL}];             // left, right
uniform float inside[${ALL}];          // how much of an opening's own picture shows
uniform float still[${ALL}];           // 1: what is inside the mouth stays on the skull
uniform vec3 turn;                     // yaw, pitch, roll
out vec2 atCalm;
out vec4 at01, at23, at45, at67, at89, at1011;
out vec4 shareB, shareM;
out vec4 shareL;                       // and the fifth of the brows
vec2 place(int picture) { return vec2(texelFetch(net, ivec2(picture, gl_VertexID), 0).rg) / 64.0 - 128.0; }
void main() {
    vec2 calm = place(0);
    vec2 at[${ALL}];
    float w[${ALL}];
    for (int i = 0; i < ${ALL}; i++) {
        at[i] = place(which[i]);
        w[i] = mix(much[i].y, much[i].x, a.w);
    }
    vec2 p = calm;
    float lids = 0.0;
    vec2 lid = vec2(0.0);
    if (a.y > 1.5) {                   // the eyeball: the lids cover it, a look moves it
        for (int i = 0; i < ${NB + NL}; i++) { p += w[i] * (at[i] - calm); w[i] *= inside[i]; }
        for (int i = ${NB + NL}; i < ${ALL}; i++) w[i] = 0.0;
    } else {
        for (int i = 0; i < ${NB}; i++) { w[i] *= b.z; p += w[i] * (at[i] - calm); }
        for (int i = ${NB + NL}; i < ${ALL}; i++) { w[i] *= 1.0 - b.z; p += w[i] * (at[i] - calm); }
        for (int i = ${NB}; i < ${NB + NL}; i++) { w[i] *= a.z; lids += w[i]; lid += w[i] * at[i]; }
        if (lids > 0.001) p = mix(p, lid / lids, min(lids, 1.0));
        float under = 1.0 - min(lids, 1.0);
        for (int i = 0; i < ${ALL}; i++) w[i] *= i >= ${NB} && i < ${NB + NL} ? 1.0 / max(lids, 1.0) : under;
        if (a.y > 0.5) {               // teeth and tongue
            float all = 0.0;
            for (int i = 0; i < ${ALL}; i++) { w[i] *= inside[i]; all += w[i]; at[i] = mix(at[i], p, still[i]); }
            for (int i = 0; i < ${ALL}; i++) w[i] /= max(all, 0.001);
        }
    }
    for (int i = 0; i < ${ALL}; i++) w[i] *= b.y;
    atCalm = calm;
    at01 = vec4(at[0], at[1]); at23 = vec4(at[2], at[3]); at45 = vec4(at[4], at[5]);
    at67 = vec4(at[6], at[7]); at89 = vec4(at[8], at[9]); at1011 = vec4(at[10], at[11]);
    shareB = vec4(w[0], w[1], w[2], w[3]);
    shareL = vec4(w[4], w[5], w[6], w[7]);
    shareM = vec4(w[8], w[9], w[10], w[11]);
    vec3 q = vec3(p - vec2(270.0, 400.0), a.x + 90.0);
    vec3 t = turn * b.x;
    q.yz = mat2(cos(t.y), sin(t.y), -sin(t.y), cos(t.y)) * q.yz;
    q.xz = mat2(cos(t.x), -sin(t.x), sin(t.x), cos(t.x)) * q.xz;
    q.xy = mat2(cos(t.z), sin(t.z), -sin(t.z), cos(t.z)) * q.xy;
    vec2 c = (q.xy + vec2(270.0, 400.0)) / 256.0 - 1.0;
    gl_Position = vec4(c.x, -c.y, -(q.z - 90.0) / 600.0, 1.0);
}`;

const FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D tiles;
uniform vec2 atlas;
uniform vec4 calmCell, crownCell, cell[${ALL}];   // where in the atlas, and from which point of the picture
uniform vec2 cellSize, crownSize;
in vec2 atCalm;
in vec4 at01, at23, at45, at67, at89, at1011;
in vec4 shareB, shareM, shareL;
out vec4 colour;
const float SCALE = 1.5;               // pixels of the atlas per point
vec3 seen(vec2 at, vec4 c, vec2 size) {
    vec2 q = clamp(at - c.zw, vec2(0.5), size - 0.5);
    return textureLod(tiles, (c.xy + q * SCALE) / atlas, 0.0).rgb;
}
/// The calm picture ends at the crown. The hair above it, for when the head leans,
/// is from a picture of the whole head; the two fade into each other below the edge.
vec3 calm(vec2 at) {
    vec3 c = seen(at, calmCell, vec2(512.0));
    float above = 1.0 - smoothstep(6.0, 42.0, at.y);
    return above > 0.0 ? mix(c, seen(at, crownCell, crownSize), above) : c;
}
void main() {
    vec4 rest = vec4(1.0);
    float left = 1.0 - dot(shareB + shareL + shareM, rest);
    vec3 c = max(left, 0.0) * calm(atCalm);
    float sum = max(left, 0.0);
#define ADD(at, share, i) if (share > 0.003) { c += share * seen(at, cell[i], cellSize); sum += share; }
    ADD(at01.xy, shareB.x, 0) ADD(at01.zw, shareB.y, 1) ADD(at23.xy, shareB.z, 2) ADD(at23.zw, shareB.w, 3)
    ADD(at45.xy, shareL.x, 4) ADD(at45.zw, shareL.y, 5) ADD(at67.xy, shareL.z, 6) ADD(at67.zw, shareL.w, 7)
    ADD(at89.xy, shareM.x, 8) ADD(at89.zw, shareM.y, 9) ADD(at1011.xy, shareM.z, 10) ADD(at1011.zw, shareM.w, 11)
    colour = vec4(c / max(sum, 0.003), 1.0);
}`;

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v || 0));
const ramp = (v, lo, hi) => clamp((v - lo) / (hi - lo), 0, 1);
const smooth = (t) => t * t * (3 - 2 * t);

/// How strongly each picture shows, left and right, from the landmarker's scores.
/// The numbers are what the landmarker reads on the pictures themselves: the same
/// reading from the person shows that picture.
export function mix(scores, mouthGap) {
    const s = (name) => scores[name] ?? 0;
    const sides = (f) => ['Left', 'Right'].map(f);
    const both = (v) => [v, v];
    const w = {};
    // Brows, and the eyes screwed up under them.
    w.squint = sides((d) => ramp(s('eyeSquint' + d), 0.58, 0.84) * ramp(s('browDown' + d), 0.1, 0.42));
    w.browup = sides((d) => ramp(s('browOuterUp' + d) * 0.4 + s('browInnerUp') * 0.6, 0.12, 0.88));
    w.browdown = sides((d, i) => ramp(s('browDown' + d), 0.06, 0.34) * (1 - w.squint[i]) * (1 - w.browup[i]));
    // Lids. Looking down lowers them too, that is no blink.
    const down = clamp((s('eyeLookDownLeft') + s('eyeLookDownRight')) / 1.62, 0, 1);
    const closed = sides((d, i) => ramp(s('eyeBlink' + d), 0.14 + 0.46 * down, 0.72) * (1 - 0.8 * w.squint[i]));
    w.shut = closed.map((c) => ramp(c, 0.2, 1));
    w.half = closed.map((c) => ramp(c, 0, 0.2) - ramp(c, 0.2, 1));
    const awake = closed.map((c) => 1 - c);
    const look = (a, b, lo, hi) => { const v = ramp((s(a) + s(b)) / 2, lo, hi); return awake.map((k) => v * k); };
    w.lookL = look('eyeLookInLeft', 'eyeLookOutRight', 0.22, 0.94);
    w.lookR = look('eyeLookInRight', 'eyeLookOutLeft', 0.24, 0.98);
    w.lookU = look('eyeLookUpLeft', 'eyeLookUpRight', 0.22, 0.52);
    w.lookD = look('eyeLookDownLeft', 'eyeLookDownRight', 0.35, 0.81);
    // A look aside bares the white too.
    w.wide = sides((d, i) => ramp(s('eyeWide' + d), 0.03, 0.11) * awake[i] * (1 - Math.max(w.lookL[i], w.lookR[i])));
    // The mouth. Pursed lips come first: an O is a kiss that opens.
    const gap = Math.max(0, mouthGap || 0);
    const pursed = ramp(s('mouthPucker'), 0.5, 0.98);
    w.oh = both(pursed * ramp(gap, 0.02, 0.2));
    w.kiss = both(pursed * (1 - w.oh[0] / Math.max(pursed, 0.01)));
    const free = 1 - pursed;
    const teeth = sides((d) => Math.min(s('mouthUpperUp' + d) / 0.745, s('mouthSmile' + d) / 0.56));
    const laugh = clamp((teeth[0] + teeth[1]) / 2, 0, 1) * free;
    const jaw = ramp(gap, 0.13, 0.56) * free;
    w.laugh = both(laugh * (1 - jaw));
    w.smile = sides((d) => clamp(s('mouthSmile' + d) / 0.56, 0, 1) * (1 - laugh) * (1 - jaw) * free);
    w.stretch = sides((d) => ramp(s('mouthStretch' + d), 0.2, 0.9) * (1 - laugh) * (1 - jaw) * free);
    const wide = (w.stretch[0] + w.stretch[1]) / 2;
    w.jaw = both(jaw);
    w.open = both(ramp(gap, 0.012, 0.112) * (1 - jaw) * (1 - laugh) * (1 - wide) * free);
    const lips = (1 - w.open[0]) * (1 - jaw) * (1 - laugh) * free; // what closed lips do
    const press = ramp((s('mouthRollLower') + s('mouthRollUpper')) / 2, 0.15, 0.8) * lips;
    w.press = both(press);
    w.frown = sides((d) => ramp(s('mouthFrown' + d), 0.03, 0.17) * lips * (1 - press) * (1 - wide));
    w.shrug = sides((_, i) => ramp(s('mouthShrugLower'), 0.2, 0.8) * lips * (1 - press) * (1 - w.frown[i]));
    w.side = both(ramp(s('mouthRight'), 0.08, 0.42) * lips * (1 - press));
    w.left = both(ramp(s('mouthLeft'), 0.08, 0.42) * lips * (1 - press));
    return w;
}

/// The strongest of a layer, brought to at most 1 together, one side at a time.
function layer(names, count, w) {
    const strength = (n) => w[n][0] + w[n][1];
    const best = [...names].sort((a, b) => strength(b) - strength(a)).slice(0, count);
    const all = [0, 1].map((i) => Math.max(1, best.reduce((sum, n) => sum + w[n][i], 0)));
    return best.map((n) => [n, w[n][0] / all[0], w[n][1] / all[1]]);
}

/// Weights as a flat list and back, to glide from one to the next.
export const flat = (w) => PICTURES.slice(1).flatMap((n) => w[n] ?? [0, 0]);
export const unflat = (v) => Object.fromEntries(PICTURES.slice(1).map((n, i) => [n, [v[2 * i], v[2 * i + 1]]]));
export const LENGTH = 2 * (PICTURES.length - 1);

/// How far the head may lean, in degrees. A photograph from the front has no
/// sides, and the pictures end at the crown: beyond this it would show.
const [TURN, NOD, TILT] = [20, 16, 20];

export async function picture(canvas) {
    const gl = canvas.getContext('webgl2', { antialias: true, alpha: false });
    if (!gl) throw new Error('this browser has no WebGL2');
    const ok = (r) => { if (!r.ok) throw new Error(`${r.url}: HTTP ${r.status}`); return r; };
    const [net, image] = await Promise.all([
        fetch('./tiles.net').then(ok).then((r) => r.arrayBuffer()),
        fetch('./tiles.jpg').then(ok).then((r) => r.blob()).then((b) => createImageBitmap(b)),
    ]);
    const head = new DataView(net);
    if (head.getUint32(0, false) !== 0x54494c33) throw new Error('tiles.net is not a net');
    const [points, corners, pictures] = [4, 8, 12].map((i) => head.getUint32(i, true));
    if (pictures !== PICTURES.length) throw new Error('tiles.net has other pictures');
    const FLOATS = 7;
    let from = 16;
    const next = (Kind, length) => { const v = new Kind(net, from, length); from += v.byteLength; return v; };
    const cells = next(Float32Array, (pictures + 1) * 6); // the last is the crown
    const part = next(Float32Array, points * FLOATS);
    const places = next(Uint16Array, points * pictures * 2);
    const triangles = next(Uint16Array, corners);
    const cell = (i) => cells.subarray(i * 6, i * 6 + 4);

    let at;
    let shown = [];
    const prepare = () => {
        const program = gl.createProgram();
        for (const [type, text] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
            const shader = gl.createShader(type);
            gl.shaderSource(shader, text);
            gl.compileShader(shader);
            if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(shader));
            gl.attachShader(program, shader);
        }
        gl.linkProgram(program);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
        gl.useProgram(program);
        at = (name) => gl.getUniformLocation(program, name);
        gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
        gl.bufferData(gl.ARRAY_BUFFER, part, gl.STATIC_DRAW);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, triangles, gl.STATIC_DRAW);
        [[4, 0], [3, 16]].forEach(([size, offset], i) => {
            gl.enableVertexAttribArray(i);
            gl.vertexAttribPointer(i, size, gl.FLOAT, false, FLOATS * 4, offset);
        });
        const texture = (unit, filter) => {
            gl.activeTexture(gl.TEXTURE0 + unit);
            gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
            for (const name of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, name, filter);
            for (const name of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, name, gl.CLAMP_TO_EDGE);
        };
        texture(1, gl.NEAREST);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG16UI, pictures, points, 0, gl.RG_INTEGER, gl.UNSIGNED_SHORT, places);
        gl.uniform1i(at('net'), 1);
        texture(0, gl.LINEAR);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, image);
        gl.uniform1i(at('tiles'), 0);
        gl.uniform2f(at('atlas'), image.width, image.height);
        gl.uniform4fv(at('calmCell'), cell(0));
        gl.uniform4fv(at('crownCell'), cell(pictures));
        gl.uniform2fv(at('crownSize'), cells.subarray(pictures * 6 + 4, pictures * 6 + 6));
        gl.uniform2fv(at('cellSize'), cells.subarray(6 + 4, 6 + 6));
        gl.enable(gl.DEPTH_TEST);
        gl.depthFunc(gl.LEQUAL);
        const known = {};
        const find = at;
        at = (name) => (known[name] ??= find(name));
        shown = [];
    };
    prepare();
    // A phone takes the graphics memory of a page in the background and gives it back empty.
    canvas.addEventListener('webglcontextlost', (e) => e.preventDefault());
    canvas.addEventListener('webglcontextrestored', prepare);

    /// Draw. `w` is what `mix` gives, `turned` is yaw, pitch and roll in degrees.
    /// Nothing is drawn while nothing moves by as much as could be seen.
    return (w, turned = [0, 0, 0]) => {
        const size = Math.round(canvas.clientWidth * Math.min(devicePixelRatio, 2));
        const lean = [TURN, NOD, TILT].map((most, i) => clamp(turned[i], -most, most));
        const now = [size, ...flat(w).map((v) => Math.round(v * 500)), ...lean.map((v) => Math.round(v * 40))];
        if (now.every((v, i) => v === shown[i])) return;
        shown = now;
        if (canvas.width !== size) canvas.width = canvas.height = size;
        const drawn = [...layer(BROWS, NB, w), ...layer(LIDS, NL, w), ...layer(MOUTHS, NM, w)];
        const inside = ([name, l, r]) => {
            const v = Math.max(l, r);
            if (name.startsWith('look')) return name === 'lookD' ? 0 : smooth(ramp(v, 0.4, 1));
            return ['wide', 'browup', 'laugh', 'open', 'jaw', 'oh', 'stretch'].includes(name) ? 1 : 0;
        };
        gl.viewport(0, 0, size, size);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        const index = drawn.map(([name]) => PICTURES.indexOf(name));
        gl.uniform1iv(at('which'), index);
        gl.uniform2fv(at('much'), drawn.flatMap(([, l, r]) => [l, r]));
        gl.uniform1fv(at('inside'), drawn.map(inside));
        gl.uniform1fv(at('still'), drawn.map(([name]) => (['laugh', 'open', 'stretch'].includes(name) ? 1 : 0)));
        gl.uniform4fv(at('cell'), index.flatMap((i) => [...cell(i)]));
        gl.uniform3fv(at('turn'), lean.map((v) => v * Math.PI / 180));
        gl.drawElements(gl.TRIANGLES, corners, gl.UNSIGNED_SHORT, 0);
    };
}
