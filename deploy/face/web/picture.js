// A face made of photographs. The tiles are pictures of one person with
// different expressions, lined up on the skull; the net says where each point
// of the face lies in every tile. An expression moves the net from tile to
// tile and fades the pictures along with it, so at full strength the
// photograph itself is on the screen. No pixel comes from anywhere else.
const TILES = [3, 2];

const VERTEX = `#version 300 es
layout(location=0) in vec4 calmShut;   // where the point is in each picture
layout(location=1) in vec4 smileLaugh;
layout(location=2) in vec4 smirkOpen;
layout(location=3) in vec4 kind;       // depth, opening (1 mouth, 2 eye), right eye, left eye
layout(location=4) in vec3 part;       // the person's left side, turns with the head, is face
uniform vec2 shut, smile;              // left, right
uniform vec2 parted;                   // laugh, open
uniform vec3 turn;                     // yaw, pitch, roll
out vec2 atCalm, atShut, atSmile, atLaugh, atOpen;
out vec4 share;                        // calm, smile, laugh, open
out float lid;
void main() {
    vec2 calm = calmShut.xy;
    float s = mix(smile.y, smile.x, part.x);
    lid = max(kind.z * shut.y, kind.w * shut.x);
    vec2 p = calm + s * (smileLaugh.xy - calm) + parted.x * (smileLaugh.zw - calm)
        + parted.y * (smirkOpen.zw - calm);
    vec2 open = p;
    p = mix(p, calmShut.zw, lid);
    atCalm = calm; atShut = calmShut.zw; atSmile = smileLaugh.xy;
    atLaugh = smileLaugh.zw; atOpen = smirkOpen.zw;
    vec3 on = vec3(s, parted);
    on *= part.z / max(1.0, on.x + on.y + on.z);
    share = vec4(1.0 - on.x - on.y - on.z, on);
    if (kind.y > 1.5) {                // the eye stays where it is; the lids cover it
        lid = 0.0;
        atCalm += p - open; atSmile += p - open; atLaugh += p - open; atOpen += p - open;
    } else if (kind.y > 0.5) {           // teeth stay on the skull; the lips uncover them
        atLaugh = atOpen = p;
        float l = smoothstep(0.4, 0.6, (parted.x + 1e-4) / (parted.x + parted.y + 1e-4));
        share = vec4(0.0, 0.0, l, 1.0 - l);
    }
    vec3 q = vec3(p - vec2(270.0, 330.0), kind.x + 90.0);
    vec3 a = turn * part.y;
    q.xy = mat2(cos(a.z), sin(a.z), -sin(a.z), cos(a.z)) * q.xy;
    q.yz = mat2(cos(a.y), sin(a.y), -sin(a.y), cos(a.y)) * q.yz;
    q.xz = mat2(cos(a.x), -sin(a.x), sin(a.x), cos(a.x)) * q.xz;
    vec2 c = (q.xy + vec2(270.0, 330.0)) / 256.0 - 1.0;
    gl_Position = vec4(c.x, -c.y, -(q.z - 90.0) / 600.0, 1.0);
}`;

const FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D tiles;
in vec2 atCalm, atShut, atSmile, atLaugh, atOpen;
in vec4 share;
in float lid;
out vec4 colour;
vec3 tile(vec2 at, vec2 which) {
    return texture(tiles, (which + clamp(at, 1.0, 511.0) / 512.0) / vec2(3.0, 2.0)).rgb;
}
void main() {
    vec3 c = share.x * tile(atCalm, vec2(0, 0)) + share.y * tile(atSmile, vec2(2, 0))
        + share.z * tile(atLaugh, vec2(0, 1)) + share.w * tile(atOpen, vec2(2, 1));
    colour = vec4(mix(c, tile(atShut, vec2(1, 0)), lid), 1.0);
}`;

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v || 0));

/// How strongly each picture shows, from the landmarker's scores. The numbers
/// are what the landmarker reads on the pictures themselves: the same reading
/// from the person shows exactly that picture.
export function mix(scores, mouthGap) {
    const s = (name) => scores[name] ?? 0;
    const laugh = clamp((s('mouthUpperUpLeft') + s('mouthUpperUpRight')) / 1.49, 0, 1);
    const smile = (side) => clamp(s('mouthSmile' + side) / 0.56, 0, 1) * (1 - laugh);
    const shut = (side) => clamp((s('eyeBlink' + side) - 0.2) / 0.52, 0, 1);
    return {
        laugh,
        open: clamp((mouthGap - 0.012) / 0.1, 0, 1.15) * (1 - laugh),
        smile: [smile('Left'), smile('Right')],
        shut: [shut('Left'), shut('Right')],
    };
}

export async function picture(canvas) {
    const gl = canvas.getContext('webgl2', { antialias: true, alpha: false });
    if (!gl) throw new Error('this browser has no WebGL2');
    const ok = (r) => { if (!r.ok) throw new Error(`${r.url}: HTTP ${r.status}`); return r; };
    const [net, image] = await Promise.all([
        fetch('./tiles.net').then(ok).then((r) => r.arrayBuffer()),
        fetch('./tiles.jpg').then(ok).then((r) => r.blob()).then((b) => createImageBitmap(b)),
    ]);
    const head = new DataView(net);
    if (head.getUint32(0, false) !== 0x54494c31) throw new Error('tiles.net is not a net');
    const [points, corners] = [head.getUint32(4, true), head.getUint32(8, true)];
    const FLOATS = 19;

    let shut, smile, parted, turn;
    let shown = [];
    const prepare = () => {
        const program = gl.createProgram();
        for (const [type, text] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
            const shader = gl.createShader(type);
            gl.shaderSource(shader, text);
            gl.compileShader(shader);
            gl.attachShader(program, shader);
        }
        gl.linkProgram(program);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
        gl.useProgram(program);
        gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
        gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(net, 12, points * FLOATS * 4), gl.STATIC_DRAW);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint8Array(net, 12 + points * FLOATS * 4, corners * 2), gl.STATIC_DRAW);
        [4, 4, 4, 4, 3].forEach((size, i) => {
            gl.enableVertexAttribArray(i);
            gl.vertexAttribPointer(i, size, gl.FLOAT, false, FLOATS * 4, i * 16);
        });
        gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, image);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.enable(gl.DEPTH_TEST);
        gl.depthFunc(gl.LEQUAL);
        const at = (name) => gl.getUniformLocation(program, name);
        [shut, smile, parted, turn] = ['shut', 'smile', 'parted', 'turn'].map(at);
        shown = [];
    };
    prepare();
    // A phone takes the graphics memory of a page in the background and gives it back empty.
    canvas.addEventListener('webglcontextlost', (e) => e.preventDefault());
    canvas.addEventListener('webglcontextrestored', prepare);

    /// Draw. `turned` is yaw, pitch and roll in degrees; a photograph from the
    /// front carries only a small turn.
    /// Nothing is drawn while nothing moves by as much as could be seen.
    return (m, turned = [0, 0, 0]) => {
        const size = Math.round(canvas.clientWidth * Math.min(devicePixelRatio, 2));
        const parts = [m.laugh, m.open, ...m.smile, ...m.shut].map((v) => Math.round(v * 1000));
        const next = [size, ...parts, ...turned.map((v) => Math.round((v || 0) * 50))];
        if (next.every((v, i) => v === shown[i])) return;
        shown = next;
        if (canvas.width !== size) canvas.width = canvas.height = size;
        gl.viewport(0, 0, size, size);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.uniform2fv(shut, m.shut);
        gl.uniform2fv(smile, m.smile);
        gl.uniform2f(parted, m.laugh, m.open);
        const r = Math.PI / 180;
        gl.uniform3f(turn, clamp(turned[0], -16, 16) * r, clamp(turned[1], -10, 10) * r, clamp(turned[2], -9, 9) * r);
        gl.drawElements(gl.TRIANGLES, corners, gl.UNSIGNED_SHORT, 0);
    };
}
