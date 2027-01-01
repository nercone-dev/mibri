// As much of WASI as the tests need: arguments, the environment, a clock, and text
// that is printed.

export class Exit extends Error {
    constructor(code) {
        super(`the program ended with ${code}`);
        this.code = code;
    }
}

export class WASI {
    constructor(values, environment) {
        this.strings = { args: values, environ: Object.entries(environment).map(([name, value]) => `${name}=${value}`) };
        this.output = "";
        const missing = () => 52;
        const own = {
            fd_write: (file, parts, count, written) => this.write(parts, count, written),
            clock_time_get: (clock, precision, time) => {
                this.view().setBigUint64(time, BigInt(Math.round((clock === 0 ? Date.now() : performance.now()) * 1e6)), true);
                return 0;
            },
            random_get: (pointer, length) => {
                crypto.getRandomValues(new Uint8Array(this.memory.buffer, pointer, length));
                return 0;
            },
            proc_exit: (code) => { throw new Exit(code); },
            fd_prestat_get: () => 8,
            sched_yield: () => 0,
        };
        for (const name of ["args", "environ"]) {
            own[`${name}_sizes_get`] = (count, size) => this.sizes(name, count, size);
            own[`${name}_get`] = (pointers, data) => this.texts(name, pointers, data);
        }
        this.imports = new Proxy(own, { get: (all, name) => all[name] ?? missing });
    }

    view() {
        return new DataView(this.memory.buffer);
    }

    encoded(name) {
        return this.strings[name].map((text) => new TextEncoder().encode(`${text}\0`));
    }

    sizes(name, count, size) {
        const texts = this.encoded(name);
        this.view().setUint32(count, texts.length, true);
        this.view().setUint32(size, texts.reduce((sum, text) => sum + text.length, 0), true);
        return 0;
    }

    texts(name, pointers, data) {
        for (const text of this.encoded(name)) {
            this.view().setUint32(pointers, data, true);
            new Uint8Array(this.memory.buffer, data, text.length).set(text);
            pointers += 4;
            data += text.length;
        }
        return 0;
    }

    write(parts, count, written) {
        let sum = 0;
        for (let part = 0; part < count; part++) {
            const [pointer, length] = [0, 4].map((offset) => this.view().getUint32(parts + part * 8 + offset, true));
            this.output += new TextDecoder().decode(new Uint8Array(this.memory.buffer, pointer, length).slice());
            sum += length;
        }
        this.view().setUint32(written, sum, true);
        return 0;
    }
}
