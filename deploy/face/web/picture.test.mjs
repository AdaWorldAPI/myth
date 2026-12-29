// node --test deploy/face/web/picture.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { flat, LENGTH, mix, unflat } from './picture.js';

/// What the landmarker reads on the pictures themselves.
const READ = {
    calm: {browDownLeft: 0.04, browDownRight: 0.03, browOuterUpLeft: 0.11, browOuterUpRight: 0.08, eyeBlinkLeft: 0.1, eyeBlinkRight: 0.07, eyeLookDownLeft: 0.05, eyeLookDownRight: 0.06, eyeLookInRight: 0.15, eyeLookOutLeft: 0.18, eyeLookOutRight: 0.03, eyeLookUpLeft: 0.14, eyeLookUpRight: 0.12, eyeSquintLeft: 0.42, eyeSquintRight: 0.17, mouthPucker: 0.15, mouthShrugLower: 0.04, mouthShrugUpper: 0.11},
    shut: {browOuterUpLeft: 0.34, browOuterUpRight: 0.19, eyeBlinkLeft: 0.76, eyeBlinkRight: 0.72, eyeLookDownLeft: 0.79, eyeLookDownRight: 0.79, eyeLookInLeft: 0.02, eyeLookInRight: 0.16, eyeLookOutLeft: 0.16, eyeLookOutRight: 0.03, eyeSquintLeft: 0.69, eyeSquintRight: 0.48, mouthPressLeft: 0.02, mouthPucker: 0.15, mouthShrugLower: 0.03, mouthShrugUpper: 0.07},
    half: {browOuterUpLeft: 0.28, browOuterUpRight: 0.22, eyeBlinkLeft: 0.36, eyeBlinkRight: 0.35, eyeLookDownLeft: 0.24, eyeLookDownRight: 0.27, eyeLookInLeft: 0.03, eyeLookInRight: 0.12, eyeLookOutLeft: 0.13, eyeLookOutRight: 0.04, eyeLookUpLeft: 0.04, eyeLookUpRight: 0.03, eyeSquintLeft: 0.41, eyeSquintRight: 0.26, mouthPucker: 0.17, mouthShrugLower: 0.03, mouthShrugUpper: 0.06},
    squint: {browDownLeft: 0.47, browDownRight: 0.59, eyeBlinkLeft: 0.42, eyeBlinkRight: 0.39, eyeLookDownLeft: 0.14, eyeLookDownRight: 0.15, eyeLookInLeft: 0.03, eyeLookInRight: 0.08, eyeLookOutLeft: 0.12, eyeLookOutRight: 0.06, eyeLookUpLeft: 0.08, eyeLookUpRight: 0.07, eyeSquintLeft: 0.85, eyeSquintRight: 0.79, mouthPressLeft: 0.02, mouthPucker: 0.09, mouthShrugLower: 0.03, mouthShrugUpper: 0.06},
    wide: {browOuterUpLeft: 0.26, browOuterUpRight: 0.15, eyeLookDownLeft: 0.1, eyeLookDownRight: 0.11, eyeLookInRight: 0.23, eyeLookOutLeft: 0.23, eyeLookUpLeft: 0.08, eyeLookUpRight: 0.07, eyeSquintLeft: 0.06, eyeSquintRight: 0.02, eyeWideLeft: 0.11, eyeWideRight: 0.1, mouthPucker: 0.28, mouthShrugLower: 0.06, mouthShrugUpper: 0.1},
    browup: {browInnerUp: 0.83, browOuterUpLeft: 0.99, browOuterUpRight: 0.96, eyeBlinkLeft: 0.05, eyeBlinkRight: 0.03, eyeLookDownLeft: 0.43, eyeLookDownRight: 0.41, eyeLookInLeft: 0.03, eyeLookInRight: 0.2, eyeLookOutLeft: 0.18, eyeSquintLeft: 0.12, eyeSquintRight: 0.05, eyeWideRight: 0.03, mouthPucker: 0.33, mouthShrugLower: 0.07, mouthShrugUpper: 0.07},
    browdown: {browDownLeft: 0.32, browDownRight: 0.38, eyeBlinkLeft: 0.12, eyeBlinkRight: 0.08, eyeLookDownLeft: 0.02, eyeLookDownRight: 0.03, eyeLookInRight: 0.14, eyeLookOutLeft: 0.18, eyeLookOutRight: 0.03, eyeLookUpLeft: 0.27, eyeLookUpRight: 0.26, eyeSquintLeft: 0.55, eyeSquintRight: 0.35, mouthPucker: 0.36, mouthShrugLower: 0.04, mouthShrugUpper: 0.04},
    lookL: {browDownLeft: 0.1, browDownRight: 0.07, browOuterUpLeft: 0.09, browOuterUpRight: 0.07, eyeBlinkLeft: 0.03, eyeLookDownLeft: 0.09, eyeLookDownRight: 0.1, eyeLookInLeft: 0.94, eyeLookOutRight: 0.95, eyeLookUpLeft: 0.07, eyeLookUpRight: 0.08, eyeSquintLeft: 0.3, eyeSquintRight: 0.08, eyeWideRight: 0.05, mouthPucker: 0.5, mouthShrugLower: 0.08, mouthShrugUpper: 0.11},
    lookR: {browInnerUp: 0.04, browOuterUpLeft: 0.41, browOuterUpRight: 0.22, eyeLookDownLeft: 0.02, eyeLookDownRight: 0.03, eyeLookInRight: 0.98, eyeLookOutLeft: 0.98, eyeLookUpLeft: 0.22, eyeLookUpRight: 0.19, eyeSquintLeft: 0.18, eyeSquintRight: 0.09, eyeWideLeft: 0.12, eyeWideRight: 0.02, mouthPucker: 0.38, mouthShrugLower: 0.07, mouthShrugUpper: 0.15},
    lookU: {browDownLeft: 0.12, browDownRight: 0.1, browOuterUpLeft: 0.05, browOuterUpRight: 0.03, eyeBlinkLeft: 0.1, eyeBlinkRight: 0.04, eyeLookInRight: 0.12, eyeLookOutLeft: 0.13, eyeLookOutRight: 0.03, eyeLookUpLeft: 0.52, eyeLookUpRight: 0.51, eyeSquintLeft: 0.45, eyeSquintRight: 0.23, mouthPucker: 0.45, mouthShrugLower: 0.05, mouthShrugUpper: 0.06},
    lookD: {browInnerUp: 0.07, browOuterUpLeft: 0.59, browOuterUpRight: 0.38, eyeBlinkLeft: 0.61, eyeBlinkRight: 0.51, eyeLookDownLeft: 0.81, eyeLookDownRight: 0.81, eyeLookInLeft: 0.09, eyeLookInRight: 0.07, eyeLookOutLeft: 0.05, eyeLookOutRight: 0.07, eyeSquintLeft: 0.36, eyeSquintRight: 0.19, mouthPucker: 0.2, mouthShrugLower: 0.04, mouthShrugUpper: 0.12},
    smile: {browOuterUpLeft: 0.22, browOuterUpRight: 0.11, eyeBlinkLeft: 0.11, eyeBlinkRight: 0.12, eyeLookDownLeft: 0.04, eyeLookDownRight: 0.04, eyeLookInRight: 0.18, eyeLookOutLeft: 0.21, eyeLookOutRight: 0.03, eyeLookUpLeft: 0.21, eyeLookUpRight: 0.19, eyeSquintLeft: 0.48, eyeSquintRight: 0.42, mouthPucker: 0.27, mouthShrugUpper: 0.04, mouthSmileLeft: 0.56, mouthSmileRight: 0.56},
    laugh: {browDownLeft: 0.13, browDownRight: 0.14, browOuterUpLeft: 0.05, browOuterUpRight: 0.03, eyeBlinkLeft: 0.19, eyeBlinkRight: 0.22, eyeLookDownLeft: 0.08, eyeLookDownRight: 0.1, eyeLookInLeft: 0.03, eyeLookInRight: 0.11, eyeLookOutLeft: 0.15, eyeLookOutRight: 0.06, eyeLookUpLeft: 0.15, eyeLookUpRight: 0.12, eyeSquintLeft: 0.56, eyeSquintRight: 0.4, jawOpen: 0.05, mouthFunnel: 0.06, mouthLowerDownLeft: 0.03, mouthLowerDownRight: 0.08, mouthPressLeft: 0.09, mouthPressRight: 0.1, mouthPucker: 0.04, mouthSmileLeft: 0.95, mouthSmileRight: 0.95, mouthStretchLeft: 0.03, mouthStretchRight: 0.07, mouthUpperUpLeft: 0.72, mouthUpperUpRight: 0.77, mouthGap: 0.12},
    open: {browOuterUpLeft: 0.18, browOuterUpRight: 0.12, eyeBlinkLeft: 0.07, eyeBlinkRight: 0.04, eyeLookDownLeft: 0.05, eyeLookDownRight: 0.06, eyeLookInRight: 0.17, eyeLookOutLeft: 0.18, eyeLookOutRight: 0.02, eyeLookUpLeft: 0.15, eyeLookUpRight: 0.13, eyeSquintLeft: 0.45, eyeSquintRight: 0.17, jawOpen: 0.07, mouthFunnel: 0.15, mouthPucker: 0.22, mouthShrugUpper: 0.05, mouthGap: 0.11},
    jaw: {browDownLeft: 0.07, browDownRight: 0.06, browOuterUpLeft: 0.05, browOuterUpRight: 0.05, eyeBlinkLeft: 0.04, eyeBlinkRight: 0.04, eyeLookDownLeft: 0.11, eyeLookDownRight: 0.12, eyeLookInLeft: 0.03, eyeLookInRight: 0.12, eyeLookOutLeft: 0.12, eyeLookOutRight: 0.05, eyeLookUpLeft: 0.11, eyeLookUpRight: 0.11, eyeSquintLeft: 0.41, eyeSquintRight: 0.25, eyeWideLeft: 0.02, eyeWideRight: 0.03, jawOpen: 0.87, mouthDimpleLeft: 0.13, mouthDimpleRight: 0.16, mouthFunnel: 0.08, mouthLowerDownLeft: 0.6, mouthLowerDownRight: 0.67, mouthPucker: 0.08, mouthShrugUpper: 0.25, mouthUpperUpLeft: 0.38, mouthUpperUpRight: 0.33, mouthGap: 0.57},
    kiss: {browDownLeft: 0.05, browDownRight: 0.05, browOuterUpLeft: 0.16, browOuterUpRight: 0.08, eyeBlinkLeft: 0.06, eyeBlinkRight: 0.07, eyeLookDownLeft: 0.07, eyeLookDownRight: 0.08, eyeLookInRight: 0.17, eyeLookOutLeft: 0.22, eyeLookOutRight: 0.04, eyeLookUpLeft: 0.14, eyeLookUpRight: 0.12, eyeSquintLeft: 0.37, eyeSquintRight: 0.2, eyeWideLeft: 0.02, mouthDimpleLeft: 0.03, mouthDimpleRight: 0.04, mouthFunnel: 0.26, mouthPucker: 1.0, mouthRight: 0.03, mouthRollUpper: 0.05},
    oh: {browDownLeft: 0.1, browDownRight: 0.13, browOuterUpLeft: 0.08, browOuterUpRight: 0.03, eyeBlinkLeft: 0.09, eyeBlinkRight: 0.09, eyeLookDownLeft: 0.11, eyeLookDownRight: 0.13, eyeLookInLeft: 0.03, eyeLookInRight: 0.11, eyeLookOutLeft: 0.13, eyeLookOutRight: 0.06, eyeLookUpLeft: 0.08, eyeLookUpRight: 0.06, eyeSquintLeft: 0.47, eyeSquintRight: 0.32, jawOpen: 0.38, mouthDimpleLeft: 0.03, mouthDimpleRight: 0.06, mouthFunnel: 0.55, mouthPucker: 0.99, mouthRollUpper: 0.1, mouthGap: 0.2},
    press: {browDownLeft: 0.05, browDownRight: 0.04, browOuterUpLeft: 0.12, browOuterUpRight: 0.06, eyeBlinkLeft: 0.1, eyeBlinkRight: 0.07, eyeLookDownLeft: 0.04, eyeLookDownRight: 0.05, eyeLookInRight: 0.24, eyeLookOutLeft: 0.25, eyeLookOutRight: 0.02, eyeLookUpLeft: 0.17, eyeLookUpRight: 0.16, eyeSquintLeft: 0.49, eyeSquintRight: 0.35, jawOpen: 0.08, mouthPressLeft: 0.03, mouthPressRight: 0.04, mouthPucker: 0.18, mouthRollLower: 0.87, mouthRollUpper: 0.76, mouthShrugLower: 0.49, mouthShrugUpper: 0.03},
    frown: {browDownLeft: 0.08, browDownRight: 0.06, browOuterUpLeft: 0.09, browOuterUpRight: 0.07, eyeBlinkLeft: 0.08, eyeBlinkRight: 0.06, eyeLookDownLeft: 0.05, eyeLookDownRight: 0.06, eyeLookInRight: 0.19, eyeLookOutLeft: 0.2, eyeLookOutRight: 0.03, eyeLookUpLeft: 0.13, eyeLookUpRight: 0.12, eyeSquintLeft: 0.38, eyeSquintRight: 0.18, mouthFrownLeft: 0.17, mouthFrownRight: 0.18, mouthPucker: 0.2, mouthShrugLower: 0.77, mouthShrugUpper: 0.47},
    shrug: {browDownLeft: 0.04, browDownRight: 0.04, browOuterUpLeft: 0.1, browOuterUpRight: 0.07, eyeBlinkLeft: 0.12, eyeBlinkRight: 0.08, eyeLookDownLeft: 0.09, eyeLookDownRight: 0.09, eyeLookInRight: 0.17, eyeLookOutLeft: 0.18, eyeLookOutRight: 0.03, eyeLookUpLeft: 0.09, eyeLookUpRight: 0.08, eyeSquintLeft: 0.36, eyeSquintRight: 0.18, mouthPressLeft: 0.08, mouthPressRight: 0.06, mouthShrugLower: 0.81, mouthShrugUpper: 0.39},
    stretch: {browDownLeft: 0.03, browDownRight: 0.03, browOuterUpLeft: 0.12, browOuterUpRight: 0.08, eyeBlinkLeft: 0.06, eyeBlinkRight: 0.07, eyeLookDownLeft: 0.04, eyeLookDownRight: 0.04, eyeLookInRight: 0.2, eyeLookOutLeft: 0.19, eyeLookOutRight: 0.03, eyeLookUpLeft: 0.25, eyeLookUpRight: 0.21, eyeSquintLeft: 0.45, eyeSquintRight: 0.28, jawOpen: 0.07, mouthFrownLeft: 0.1, mouthFrownRight: 0.09, mouthLowerDownLeft: 0.07, mouthLowerDownRight: 0.08, mouthPressLeft: 0.03, mouthPressRight: 0.04, mouthShrugUpper: 0.05, mouthSmileLeft: 0.03, mouthSmileRight: 0.03, mouthStretchLeft: 0.9, mouthStretchRight: 0.93, mouthUpperUpLeft: 0.2, mouthUpperUpRight: 0.23, mouthGap: 0.12},
    side: {browDownLeft: 0.03, browDownRight: 0.07, browOuterUpLeft: 0.21, browOuterUpRight: 0.04, eyeBlinkLeft: 0.08, eyeBlinkRight: 0.18, eyeLookDownLeft: 0.03, eyeLookDownRight: 0.06, eyeLookInRight: 0.18, eyeLookOutLeft: 0.22, eyeLookOutRight: 0.03, eyeLookUpLeft: 0.26, eyeLookUpRight: 0.16, eyeSquintLeft: 0.56, eyeSquintRight: 0.24, mouthPressRight: 0.03, mouthRight: 0.42, mouthShrugUpper: 0.03, mouthStretchRight: 0.06},
};

test('the reading of a picture shows that picture, and mostly that one', () => {
    for (const [name, read] of Object.entries(READ)) {
        const all = Object.entries(mix(read, read.mouthGap)).map(([n, [l, r]]) => [n, (l + r) / 2]).sort((a, b) => b[1] - a[1]);
        if (name === 'calm') {
            assert.ok(all[0][1] < 0.05, `calm shows ${all[0]}`);
            continue;
        }
        assert.equal(all[0][0], name);
        assert.ok(all[0][1] > (name === 'half' ? 0.5 : 0.75), `${name} only ${all[0][1]}`);
        assert.ok(all[1][1] < 0.5, `${name} also shows ${all[1]}`);
    }
});

test('a wink and half a smile stay on their side', () => {
    const w = mix({ ...READ.calm, eyeBlinkLeft: 0.76, mouthSmileLeft: 0.56 }, 0);
    assert.ok(w.shut[0] > 0.9 && w.shut[1] === 0);
    assert.ok(w.smile[0] > 0.9 && w.smile[1] === 0);
});

test('an opening mouth goes from parted lips to a dropped jaw without a gap', () => {
    let before = 0;
    for (let gap = 0.02; gap <= 0.6; gap += 0.01) {
        const w = mix(READ.calm, gap);
        const open = w.open[0] * 0.2 + w.jaw[0];
        assert.ok(open >= before - 1e-9 && open - before < 0.1, `${gap}: ${before} to ${open}`);
        before = open;
    }
    assert.ok(before > 0.99);
});

test('mirrored: left is right', () => {
    assert.ok(mix({ mouthLeft: 0.42 }, 0).left[0] > 0.9 && mix({ mouthRight: 0.42 }, 0).side[0] > 0.9);
});

test('weights survive being flattened, and nothing is not a number', () => {
    const w = mix(READ.oh, READ.oh.mouthGap);
    assert.equal(flat(w).length, LENGTH);
    assert.deepEqual(unflat(flat(w)).oh, w.oh);
    assert.ok(flat(mix({}, undefined)).every(Number.isFinite));
});
