// Listens to the person. If the responder has ears of its own, the sound goes there
// as it comes, and it says what it heard: a phone that reads a face has little left
// for that, and there it is told by more than loudness whether somebody speaks, so
// they may whisper. Otherwise it is turned into text in this browser: the sound goes
// into a model that runs here and is forgotten. English only.
//
// Sound comes as frames of 512 samples, 32 ms. `Cutter` decides where somebody
// starts and stops to speak, `ears-worker.js` writes down what lies between.

/// What the model hears with.
export const RATE = 16000;
export const FRAME = 512;

const LOUD = 0.006; // below this nothing is speech, however quiet the room is
const OVER = 3; // how far speech lies above the room
const BESIDE = 0.2; // and beside the voice that was just heard: less than this is the room between two words
const BEFORE = 10; // frames kept from before the first loud one: a word starts softly
const PAUSE = 22; // so many quiet ones end what was said, 0.7 s
const SHORT = 8; // with fewer loud ones it was a click or a cough
const LONG = 620; // 20 s; the model takes no more at once

const loudness = (frame) => Math.sqrt(frame.reduce((sum, v) => sum + v * v, 0) / frame.length);

/// Finds what was said in a stream of frames.
export class Cutter {
    /// How loud the room is. It is learned at once when it gets quieter and over
    /// some seconds when it gets louder, so a voice is not taken for the room.
    #room = 0.01;
    #frames = [];
    #loud = 0;
    #quiet = 0;
    #voice = 0;

    /// Whether somebody is speaking.
    get speaking() { return this.#loud >= 3; }

    /// Takes the next frame. Returns all that was said once it is over, else null.
    hears(frame) {
        const now = loudness(frame);
        this.#room = now < this.#room ? Math.max(now, 0.002) : this.#room + (now - this.#room) * 0.003;
        const loud = now > Math.max(LOUD, OVER * this.#room, BESIDE * this.#voice);
        this.#frames.push(frame);
        if (loud) [this.#loud, this.#quiet, this.#voice] = [this.#loud + 1, 0, Math.max(now, 0.98 * this.#voice)];
        else this.#quiet++;
        if (!this.#loud) {
            this.#frames = this.#frames.slice(-BEFORE);
            return null;
        }
        if (this.#quiet < PAUSE && this.#frames.length < LONG) return null;
        const said = this.#loud >= SHORT ? this.#frames : null;
        this.forget();
        if (!said) return null;
        const sound = new Float32Array(said.length * FRAME);
        said.forEach((f, i) => sound.set(f, i * FRAME));
        return sound;
    }

    /// Whatever was begun is not finished.
    forget() { [this.#frames, this.#loud, this.#quiet, this.#voice] = [[], 0, 0, 0]; }
}

/// Whether the model is there; a site may come without it.
export const present = () => fetch('./ears/config.json', { method: 'HEAD' }).then((r) => r.ok, () => false);

/// `says` is told how it goes: 'loading', 'listening', 'speaking', 'writing', 'off'
/// or a sentence about what went wrong. `heard` gets every text. While `deaf` says so nothing
/// is heard: that is the page's own voice. `far` gives the ears of the responder if it has some:
/// `sound(samples)` takes the next of it and says whether it went out, `quiet()` that nothing follows
/// for now. What comes of it the responder tells by itself.
export function ears(says, heard, deaf = () => false, far = () => null) {
    let [worker, stream, context] = [];
    let run = 0;
    const stop = () => {
        run++;
        stream?.getTracks().forEach((t) => t.stop());
        context?.close();
        [stream, context] = [];
        says('off');
    };
    /// The model stays loaded once it is, and there is only one, however often this is
    /// started before.
    let loading;
    const ready = () => loading ??= new Promise((done, failed) => {
        const w = new Worker('./ears-worker.js', { type: 'module' });
        const gone = (e) => {
            w.terminate();
            loading = undefined;
            failed(new Error(e.data?.error ?? 'what I hear with did not load'));
        };
        w.onerror = gone;
        w.onmessage = (e) => {
            if (e.data.error) return gone(e);
            worker = w;
            done();
        };
    });
    /// Every frame goes out, two at a time.
    const sends = (tap, there, on) => {
        let [half, quiet, lost] = [null, true, false];
        tap.port.onmessage = ({ data }) => {
            if (!on()) return;
            if (deaf()) {
                if (!quiet) there.quiet();
                [half, quiet] = [null, true];
                return;
            }
            if (!half) return half = data;
            const both = new Float32Array(2 * FRAME);
            both.set(half);
            both.set(data, FRAME);
            [half, quiet] = [null, false];
            const out = there.sound(both);
            if (out === lost) says(out ? 'listening' : 'lost');
            lost = !out;
        };
    };
    const start = async () => {
        const mine = ++run;
        try {
            const there = far();
            says('loading');
            // Asked for first: it needs the tap that started this. What takes away noise takes away a whisper.
            const mic = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: !there, autoGainControl: true } });
            if (mine !== run) return mic.getTracks().forEach((t) => t.stop());
            stream = mic;
            if (!there) await ready();
            if (mine !== run) return;
            context = new AudioContext({ sampleRate: RATE });
            await context.audioWorklet.addModule('./ears-tap.js');
            if (mine !== run) return;
            const tap = new AudioWorkletNode(context, 'tap', { numberOfOutputs: 0 });
            if (there) {
                sends(tap, there, () => mine === run);
                context.createMediaStreamSource(mic).connect(tap);
                await context.resume();
                return says('listening');
            }
            const cutter = new Cutter();
            let writing = 0;
            const state = () => says(cutter.speaking ? 'speaking' : writing ? 'writing' : 'listening');
            worker.onmessage = ({ data }) => {
                if (data.of !== run) return; // said before the last stop
                writing--;
                if (data.text) heard(data.text);
                state();
            };
            tap.port.onmessage = ({ data }) => {
                if (mine !== run) return;
                if (deaf()) {
                    cutter.forget();
                    return state();
                }
                const said = cutter.hears(data);
                if (said) {
                    writing++;
                    worker.postMessage({ sound: said, of: mine }, [said.buffer]);
                }
                state();
            };
            context.createMediaStreamSource(mic).connect(tap);
            await context.resume();
            says('listening');
        } catch (e) {
            if (mine !== run) return;
            stop();
            says(e.name === 'NotAllowedError' ? 'I may not use the microphone.' : e.name === 'NotFoundError' ? 'There is no microphone.' : `I cannot listen: ${e.message}`);
        }
    };
    return { start, stop };
}
