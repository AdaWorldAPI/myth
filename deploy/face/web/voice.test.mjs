// node --test
import assert from 'node:assert/strict';
import test from 'node:test';
import { isSound, lips, sentence, speaking } from './voice.js';

test('a sentence is taken apart, and a face is no sound', () => {
    const head = new TextEncoder().encode('{"rate":24000,"mouth":[[0,0,0,0],[180,0.5,0,0.1]]}  '.slice(0, 50));
    const data = new ArrayBuffer(8 + head.length + 4);
    const view = new DataView(data);
    view.setUint32(0, 0x56494f58, true);
    view.setUint32(4, head.length, true);
    new Uint8Array(data).set(head, 8);
    view.setInt16(8 + head.length, 16384, true);
    view.setInt16(10 + head.length, -32768, true);
    assert.ok(isSound(data) && !isSound(new Float32Array(70).buffer) && !isSound('1'));
    const s = sentence(data);
    assert.deepEqual([s.rate, [...s.sound]], [24000, [0.5, -1]]);
    assert.deepEqual([lips(s.mouth, 0), lips(s.mouth, 100), lips(s.mouth, 9999)], [[0, 0, 0], [0.5, 0, 0.1], [0.5, 0, 0.1]]);
    assert.deepEqual(lips([], 5), [0, 0, 0]);
});

test('it plays whatever length the text before the samples has', () => {
    for (const more of ['', ' ']) {
        const head = new TextEncoder().encode('{"rate":24000,"mouth":[[0,0.25,0,0]]}' + more);
        const data = new ArrayBuffer(8 + head.length + 4);
        new DataView(data).setUint32(4, head.length, true);
        new Uint8Array(data).set(head, 8);
        new DataView(data).setInt16(8 + head.length, -16384, true);
        assert.deepEqual([...sentence(data).sound], [-0.5, 0]);
    }
});

test('a speaking mouth keeps its smile and what is above it', () => {
    const face = speaking({ browInnerUp: 0.7, mouthSmileLeft: 0.8, mouthSmileRight: 0.4, mouthPucker: 0.3 }, [0.5, 0, 0.1]);
    assert.deepEqual([face.browInnerUp, face.mouthPucker], [0.7, 0]);
    assert.ok(face.mouthSmileLeft > 0.1 && face.mouthSmileLeft < 0.3, 'less of it while the mouth is open');
    assert.equal(speaking({ mouthSmileLeft: 0.8 }, [0, 0, 0]).mouthSmileLeft.toFixed(2), '0.60');
    assert.ok(face.mouthGap > 0.15);
});
