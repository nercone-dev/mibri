// The way of Mibri to WebGPU: what a program for WebAssembly imports as the module
// `mibri`. It belongs to the version of Mibri that the program was built with.
//
//     import * as mibri from "./mibri.js";
//     const { instance } = await WebAssembly.instantiateStreaming(fetch("program.wasm"), { mibri });
//     mibri.attach(instance.exports);
//     await mibri.run(instance.exports.main);

/** What the program knows by a number. */
const objects = new Map();
let last = 0;

/** What was started and not taken yet: a number of each, and how it ended. */
const tasks = new Map();

/** The exports of the program. */
let program = null;

/** What lets the call of `run` that waits in `suspend` go on. */
let sleeper = null;

/** Whether the code that runs now was started by `run`, and may wait. */
let waitable = false;

/** The end of the last call of `run`. */
let turn = Promise.resolve();

const text = new TextDecoder();
const bytes = new TextEncoder();

/** What `Task::state` in `glue.rs` reads. */
const PENDING = 0, DONE = 1;
const INVALID = 2, UNAVAILABLE = 3, COMPILE = 4, MEMORY = 5, LOST = 6;

class Failure extends Error {
    constructor(kind, message) {
        super(message);
        this.kind = kind;
    }
}

/** A number that nothing has. They go on from zero after 2^32. */
function number() {
    do last = (last + 1) >>> 0; while (last === 0 || objects.has(last) || tasks.has(last));
    return last;
}

function keep(object) {
    const own = number();
    objects.set(own, object);
    return own;
}

/** (The program gives numbers from 2^31 on as negative ones.) */
function object(number) {
    return objects.get(number >>> 0);
}

function task(number) {
    return tasks.get(number >>> 0);
}

function memory(pointer, length) {
    return new Uint8Array(program.memory.buffer, pointer >>> 0, length >>> 0);
}

/** (A decoder takes no memory that threads share, so it gets a copy.) */
function string(pointer, length) {
    return text.decode(memory(pointer, length).slice());
}

/** Tells the program that a task has ended. What goes on then may not wait. */
function wake(number) {
    const before = waitable;
    waitable = false;
    try {
        program.mibri_wake(number);
    } finally {
        waitable = before;
    }
}

/** Starts asynchronous work, and gives the number of its task. */
function start(work) {
    const own = number();
    const task = { state: PENDING, value: undefined };
    tasks.set(own, task);
    work.then((value) => {
        task.state = DONE;
        task.value = value;
    }, (error) => {
        task.state = error instanceof Failure ? error.kind : UNAVAILABLE;
        task.value = String(error?.message ?? error);
    }).then(() => {
        // (Nobody waits for a task that was let go of.)
        if (tasks.get(own) === task) wake(own);
        else task.value?.drop?.();
    });
    return own;
}

/** The work of a device in its order. */
class Queue {
    /** A pass with as many invocations is worth giving to the GPU at once. */
    static INVOCATIONS = 1 << 20;
    /** The most runs of a pass. */
    static RUNS = 256;
    /** The bytes of arguments that the runs of a pass can have together. */
    static ARGUMENTS = 1 << 18;
    /** The most buffers for reading that are kept for the next time, and their bytes. */
    static SPARE = 4;
    static SPARE_BYTES = 1 << 26;

    constructor(device) {
        this.device = device;
        const fast = device.features.has("bgra8unorm-storage") && navigator.gpu.getPreferredCanvasFormat();
        /** The format of canvases: the one that costs no copy, where kernels can write it. */
        this.format = fast || "rgba8unorm";
        /** The first failure. What was computed after it can build on what is missing. */
        this.failure = null;
        /** Failures that the device has not told of yet. */
        this.checks = new Set();
        this.encoder = null;
        this.pass = null;
        this.runs = 0;
        this.invocations = 0;
        /** The number of the last pass. Buffers hold that of the last one that uses them. */
        this.number = 0;
        this.align = device.limits.minUniformBufferOffsetAlignment;
        this.uniforms = device.createBuffer({ size: Queue.ARGUMENTS, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this.arguments = new Uint8Array(Queue.ARGUMENTS);
        this.filled = 0;
        /** Buffers that are destroyed when the open pass was given to the GPU. */
        this.garbage = [];
        this.spare = [];
        this.helpers = new Map();
        device.onuncapturederror = ({ error }) => this.fail(new Failure(INVALID, error.message));
        device.lost.then((lost) => this.fail(new Failure(LOST, lost.message || String(lost.reason))));
    }

    fail(failure) {
        this.failure ??= failure;
    }

    /**
     * Runs `work`, and takes note of what the device says about it later. `explain` may
     * know more than the error says.
     */
    checked(kinds, work, explain = () => "") {
        kinds.forEach(([filter]) => this.device.pushErrorScope(filter));
        try {
            return work();
        } finally {
            for (const [, kind] of [...kinds].reverse()) {
                const check = this.device.popErrorScope().then(
                    async (error) => {
                        if (!error) return;
                        // (Before anything else is waited for: what fails next fails because of it.)
                        const failure = new Failure(kind, error.message);
                        this.fail(failure);
                        failure.message = [error.message, await explain()].filter((text) => text).join("\n");
                    },
                    (error) => this.fail(new Failure(LOST, String(error?.message ?? error))),
                ).finally(() => this.checks.delete(check));
                this.checks.add(check);
            }
        }
    }

    /** Waits for what was said to the device, and throws the first failure. */
    async settle() {
        await Promise.all(this.checks);
        if (this.failure) throw this.failure;
    }

    /**
     * Waits for a promise about work of the GPU. Firefox (162) looks only ten times in a
     * second whether the GPU is done, and whenever it is given something: so it gets
     * nothing, now and then. Others are done before the first time.
     */
    async prompt(promise) {
        let waiting = true;
        const over = promise.finally(() => { waiting = false; });
        const remind = (pause) => setTimeout(() => {
            if (!waiting) return;
            this.device.queue.submit([]);
            remind(Math.min(pause * 2, 32));
        }, pause);
        remind(1);
        return over;
    }

    /** Gives the open pass to the GPU. */
    flush() {
        if (this.encoder) {
            const { encoder, pass } = this;
            this.encoder = this.pass = null;
            this.checked([["validation", INVALID]], () => {
                pass.end();
                this.device.queue.writeBuffer(this.uniforms, 0, this.arguments, 0, this.filled);
                this.device.queue.submit([encoder.finish()]);
            });
            this.runs = this.invocations = this.filled = 0;
        }
        this.garbage.forEach((buffer) => buffer.destroy());
        this.garbage.length = 0;
    }

    /** Adds a run to the open pass. */
    run(pipeline, buffers, slots, groups, invocations) {
        const size = Math.ceil(slots.length / this.align) * this.align;
        if (this.runs >= Queue.RUNS || this.filled + size > Queue.ARGUMENTS) this.flush();
        if (!this.encoder) {
            this.encoder = this.device.createCommandEncoder();
            this.pass = this.encoder.beginComputePass();
            this.number += 1;
            // Whatever is asked for until the program gives control back shares a pass.
            queueMicrotask(() => this.flush());
        }
        this.arguments.set(slots, this.filled);
        buffers.forEach((number) => { objects.get(number).used = this.number; });
        this.pass.setPipeline(pipeline.pipeline);
        this.pass.setBindGroup(0, this.group(pipeline, buffers), [this.filled]);
        this.pass.dispatchWorkgroups(...groups);
        this.filled += size;
        this.runs += 1;
        this.invocations += invocations;
        if (this.invocations >= Queue.INVOCATIONS) this.flush();
    }

    /** The buffers of a run as a group, which the next run with the same ones finds again. */
    group(pipeline, buffers) {
        const key = buffers.join();
        let entry = pipeline.groups.get(key);
        if (!entry) {
            const entries = [{ binding: 0, resource: { buffer: this.uniforms, size: pipeline.bytes } }];
            const kept = [...buffers].map((number) => objects.get(number));
            kept.forEach((own, place) => entries.push({ binding: place + 1, resource: { buffer: own.buffer } }));
            entry = { group: this.device.createBindGroup({ layout: pipeline.layout, entries }), home: pipeline.groups, key, buffers: kept };
            pipeline.groups.set(key, entry);
            kept.forEach((own) => own.groups.add(entry));
        }
        return entry.group;
    }

    /** Lets go of a group, which its pipeline and all of its buffers know. */
    static forget(entry) {
        entry.home.delete(entry.key);
        entry.buffers.forEach((own) => own.groups.delete(entry));
    }

    /** A kernel of this file, which is made when it is first needed. */
    helper(name, code) {
        let helper = this.helpers.get(name);
        if (!helper) {
            const module = this.device.createShaderModule({ code });
            helper = this.device.createComputePipeline({ layout: "auto", compute: { module } });
            this.helpers.set(name, helper);
        }
        return helper;
    }

    /** Flushes if the open pass uses a buffer. What others do with it may as well wait. */
    before(own) {
        if (this.encoder && own.used === this.number) this.flush();
    }

    /** Runs a helper once, before the open pass. The numbers are a uniform. */
    help(pipeline, numbers, groups, entries) {
        const uniform = this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this.device.queue.writeBuffer(uniform, 0, new Uint32Array([...numbers, ...new Array(8 - numbers.length).fill(0)]));
        this.checked([["validation", INVALID]], () => {
            const all = [{ binding: 0, resource: { buffer: uniform } }, ...entries];
            const encoder = this.device.createCommandEncoder();
            const pass = encoder.beginComputePass();
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: all }));
            pass.dispatchWorkgroups(...groups);
            pass.end();
            this.device.queue.submit([encoder.finish()]);
        });
        uniform.destroy();
    }

    /** Copies bytes into a buffer. WebGPU writes whole words: the others are changed by a kernel. */
    write(own, offset, data) {
        this.before(own);
        const { buffer } = own;
        const start = Math.min(data.length, -offset & 3);
        const whole = (data.length - start) & ~3;
        if (whole > 0) this.device.queue.writeBuffer(buffer, offset + start, data, start, whole);
        this.patch(buffer, offset, data.subarray(0, start));
        this.patch(buffer, offset + start + whole, data.subarray(start + whole));
    }

    /** Changes up to three bytes of one word. */
    patch(buffer, offset, data) {
        if (data.length === 0) return;
        let mask = 0, value = 0;
        data.forEach((byte, place) => {
            const shift = ((offset + place) & 3) * 8;
            mask |= 255 << shift;
            value |= byte << shift;
        });
        const pipeline = this.helper("patch", `
            @group(0) @binding(0) var<uniform> change: vec4<u32>;
            @group(0) @binding(1) var<storage, read_write> words: array<u32>;
            @compute @workgroup_size(1) fn main() {
                words[change.x] = (words[change.x] & ~change.y) | change.z;
            }`);
        this.help(pipeline, [Math.floor(offset / 4), mask, value], [1], [{ binding: 1, resource: { buffer } }]);
    }

    /** The bytes of a buffer, in one that the host sees. */
    async read(buffer, offset, length) {
        this.flush();
        const first = offset - offset % 4;
        const size = Math.ceil((offset + length - first) / 4) * 4;
        const place = this.spare.findIndex((spare) => spare.size >= size && spare.size <= Math.max(4 * size, 65536));
        // (Powers of two fit the next one that reads about as much.)
        const room = Math.min(2 ** Math.ceil(Math.log2(Math.max(size, 4096))), this.device.limits.maxBufferSize);
        const usage = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;
        const copy = place >= 0 ? this.spare.splice(place, 1)[0]
            : this.checked([["validation", INVALID], ["out-of-memory", MEMORY]], () => this.device.createBuffer({ size: room, usage }));
        this.checked([["validation", INVALID]], () => {
            const encoder = this.device.createCommandEncoder();
            encoder.copyBufferToBuffer(buffer, first, copy, 0, size);
            this.device.queue.submit([encoder.finish()]);
        });
        try {
            await this.prompt(copy.mapAsync(GPUMapMode.READ, 0, size));
            await this.settle();
        } catch (error) {
            copy.destroy();
            await Promise.all(this.checks);
            throw this.failure ?? new Failure(LOST, String(error?.message ?? error));
        }
        const drop = () => {
            const kept = this.spare.reduce((sum, spare) => sum + spare.size, 0);
            copy.unmap();
            if (this.spare.length < Queue.SPARE && kept + copy.size <= Queue.SPARE_BYTES) this.spare.push(copy);
            else copy.destroy();
        };
        return { data: new Uint8Array(copy.getMappedRange(0, size), offset - first, length), drop };
    }

    async finish() {
        this.flush();
        await this.prompt(this.device.queue.onSubmittedWorkDone());
        await this.settle();
    }

    close() {
        this.flush();
        this.device.destroy();
    }
}

async function adapter() {
    const found = await globalThis.navigator?.gpu?.requestAdapter({ powerPreference: "high-performance" });
    if (!found) throw new Failure(UNAVAILABLE, "this browser gives no device of WebGPU");
    return found;
}

// ---------------------------------------------------------------------------
// What a page calls.

/** Connects the program: `exports` are those of its instance. Before anything of it runs. */
export function attach(exports) {
    if (!exports.memory || !exports.mibri_wake) throw new Error("mibri: these are not the exports of a program with Mibri's feature `webgpu`");
    program = exports;
}

/** Whether the program can wait for a GPU in `run` here. */
export const canWait = typeof WebAssembly.Suspending === "function" && typeof WebAssembly.promising === "function";

/**
 * Calls an exported function of the program in a way that lets it wait for the GPU, as
 * `Buffer::read` does, without holding up the page. Gives a promise of its result. Calls
 * happen one after the other.
 *
 * Where a browser lacks this (`canWait`), the function is called as it is, and what
 * would wait is an error.
 *
 * `call` is an export of the instance itself, and no function in JavaScript around one.
 */
export function run(call, ...values) {
    const over = () => { waitable = false; };
    const result = turn.then(() => {
        const begin = canWait ? WebAssembly.promising(call) : call;
        waitable = canWait;
        try {
            // (This returns when the function waits for the first time, or ends.)
            return begin(...values);
        } finally {
            waitable = false;
        }
    });
    // (Before whoever awaits the result goes on.)
    turn = result.then(over, over);
    return result;
}

/** The number of a canvas, for `Window::Canvas`. `release` lets go of it. */
export function canvas(element) {
    return keep(element);
}

// ---------------------------------------------------------------------------
// What the program imports (`glue.rs`).

export function can_wait() {
    return waitable ? 1 : 0;
}

/** Waits until `rouse`. Who waited calls `resumed` before anything else. */
export const suspend = canWait ? new WebAssembly.Suspending(() => {
    waitable = false;
    return new Promise((resume) => { sleeper = resume; });
}) : () => {};

/** (Only the program knows when it goes on: others may run before it.) */
export function resumed() {
    waitable = true;
}

export function rouse() {
    sleeper?.();
    sleeper = null;
}

export function task_state(number) {
    return task(number).state;
}

/** The result of a task: the number of an object, which the program has to release then, or the length of a text or of bytes. */
export function task_value(number) {
    const { value } = task(number);
    if (value?.keep) return value.keep();
    return typeof value === "string" ? bytes.encode(value).length : value?.data?.length ?? 0;
}

/** Copies the text or the bytes that a task gave. */
export function task_take(number, pointer, length) {
    const { value } = task(number);
    const data = typeof value === "string" ? bytes.encode(value) : value.data;
    memory(pointer, length).set(data.subarray(0, length));
}

export function task_drop(number) {
    const ended = task(number);
    tasks.delete(number >>> 0);
    ended?.value?.drop?.();
}

/** Gives the name of the best device. */
export function find() {
    return start(adapter().then(({ info }) => {
        const names = [info.description, `${info.vendor} ${info.architecture}`.trim(), info.device, "WebGPU"];
        return names.find((name) => name);
    }));
}

export function open() {
    return start(adapter().then(async (found) => {
        const names = ["maxBufferSize", "maxStorageBufferBindingSize", "maxStorageBuffersPerShaderStage"];
        const requiredLimits = Object.fromEntries(names.map((name) => [name, found.limits[name]]));
        // (To write to canvases in the order of colours that the screen takes.)
        const requiredFeatures = ["bgra8unorm-storage"].filter((name) => found.features.has(name));
        let queue = new Queue(await found.requestDevice({ requiredLimits, requiredFeatures }));
        return {
            keep: () => {
                const own = keep(queue);
                queue = null;
                return own;
            },
            // (Nobody took it.)
            drop: () => queue?.close(),
        };
    }));
}

/** The most bytes of a buffer, or the most buffers of a kernel. */
export function limit(queue, which) {
    const { limits } = object(queue).device;
    return which === 0 ? Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize, 2 ** 32 - 4) : limits.maxStorageBuffersPerShaderStage;
}

export function buffer(queue, size) {
    const own = object(queue);
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const made = own.checked([["validation", INVALID], ["out-of-memory", MEMORY]], () => own.device.createBuffer({ size: Math.ceil(size / 4) * 4, usage }));
    return keep({ buffer: made, queue: own, groups: new Set(), used: 0 });
}

export function buffer_write(number, offset, pointer, length) {
    const own = object(number);
    own.queue.write(own, offset, memory(pointer, length));
}

export function buffer_read(number, offset, length) {
    const own = object(number);
    return start(own.queue.read(own.buffer, offset, length));
}

/** A pipeline of a module, where `writable` has a byte for each binding of a buffer. */
export function pipeline(queue, code, codeLength, writable, count, size, width, height, depth) {
    const own = object(queue);
    const { device } = own;
    const entries = [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: size } }];
    memory(writable, count).forEach((writes, place) => {
        entries.push({ binding: place + 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: writes ? "storage" : "read-only-storage" } });
    });
    let module;
    const explain = async () => {
        const { messages } = await module.getCompilationInfo();
        return messages.filter(({ type }) => type === "error").map(({ lineNum, message }) => `line ${lineNum}: ${message}`).join("\n");
    };
    return own.checked([["validation", COMPILE], ["internal", COMPILE]], () => {
        const layout = device.createBindGroupLayout({ entries });
        // (Browsers that know `strictMath` keep to the rules for infinite numbers and NaNs.)
        module = device.createShaderModule({ code: string(code, codeLength), strictMath: true });
        const made = device.createComputePipeline({
            layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
            compute: { module, entryPoint: "mibri_kernel", constants: { width, height, depth } },
        });
        return keep({ pipeline: made, layout, bytes: size, groups: new Map() });
    }, explain);
}

export function dispatch(queue, pipeline, buffers, count, slots, slotsLength, x, y, z, invocations) {
    const numbers = new Uint32Array(program.memory.buffer, buffers >>> 0, count);
    object(queue).run(object(pipeline), numbers, memory(slots, slotsLength), [x, y, z], invocations);
}

export function finish(queue) {
    return start(object(queue).finish());
}

/** Sets the size of a canvas, or the nearest one that it can have, which `size` holds then. */
export function canvas_prepare(queue, number, size) {
    const own = object(queue);
    const element = object(number);
    const context = element?.getContext?.("webgpu");
    if (!context) return 0;
    const sizes = new Uint32Array(program.memory.buffer, size >>> 0, 2);
    const most = own.device.limits.maxTextureDimension2D;
    sizes[0] = Math.min(sizes[0], most);
    sizes[1] = Math.min(sizes[1], most);
    if (element.width !== sizes[0]) element.width = sizes[0];
    if (element.height !== sizes[1]) element.height = sizes[1];
    const configuration = context.getConfiguration?.();
    if (configuration?.device !== own.device) {
        context.configure({ device: own.device, format: own.format, usage: GPUTextureUsage.STORAGE_BINDING, alphaMode: "opaque" });
    }
    return 1;
}

/** Shows pixels in a canvas: a word for each, in rows from the top. */
export function canvas_show(queue, number, pixels, offset, width, height) {
    const own = object(queue);
    const pipeline = own.helper("show", `
        @group(0) @binding(0) var<uniform> picture: vec4<u32>;
        @group(0) @binding(1) var<storage, read> pixels: array<u32>;
        @group(0) @binding(2) var target_: texture_storage_2d<${own.format}, write>;
        @compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if id.x < picture.y && id.y < picture.z {
                textureStore(target_, id.xy, unpack4x8unorm(pixels[picture.x + id.y * picture.y + id.x]));
            }
        }`);
    const view = object(number).getContext("webgpu").getCurrentTexture().createView();
    own.before(object(pixels));
    const entries = [{ binding: 1, resource: { buffer: object(pixels).buffer } }, { binding: 2, resource: view }];
    own.help(pipeline, [offset / 4, width, height], [Math.ceil(width / 16), Math.ceil(height / 16)], entries);
}

/** Lets go of a buffer, a pipeline, a device or a canvas. */
export function release(number) {
    const own = object(number);
    objects.delete(number >>> 0);
    if (own instanceof Queue) return own.close();
    // (A pipeline has its groups, and a buffer those that it is in.)
    [...own?.groups?.values() ?? []].forEach(Queue.forget);
    if (own?.buffer) {
        // (The open pass may use it.)
        if (own.queue.encoder) own.queue.garbage.push(own.buffer);
        else own.buffer.destroy();
    }
}
