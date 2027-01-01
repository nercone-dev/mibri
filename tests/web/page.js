// Runs each test in an instance of its own: a test that fails ends the program.
import * as mibri from "./mibri.js";
import { Exit, WASI } from "./wasi.js";

const log = document.getElementById("log");

async function report(result) {
    log.textContent += `${result.program} ${result.test}: ${result.outcome}\n`;
    await fetch("report", { method: "POST", body: JSON.stringify(result) });
}

async function start(module, values, environment) {
    const wasi = new WASI(["test", ...values], environment);
    const instance = await WebAssembly.instantiate(module, { wasi_snapshot_preview1: wasi.imports, mibri });
    wasi.memory = instance.exports.memory;
    mibri.attach(instance.exports);
    let outcome = "ok";
    try {
        await mibri.run(instance.exports._start);
    } catch (error) {
        if (!(error instanceof Exit && error.code === 0)) outcome = String(error);
    }
    return { outcome, output: wasi.output };
}

// (Several pages can share the work: `?devices,math` runs what has that in its name, and
// `?random&MIBRI_SEEDS=0..500` sets a variable.)
const [own, ...variables] = decodeURIComponent(location.search.slice(1)).split("&");
const { programs, environment, filter } = await (await fetch("plan")).json();
Object.assign(environment, Object.fromEntries(variables.map((variable) => variable.split("="))));
for (const program of programs.filter((program) => own.split(",").some((part) => part.startsWith(program) || program.startsWith(part)))) {
    const module = await WebAssembly.compileStreaming(fetch(`program/${program}`));
    const { output } = await start(module, ["--list"], {});
    const names = [...output.matchAll(/^(.*): test$/gm)].map(([, name]) => name);
    for (const test of names.filter((name) => `${program} ${name}`.includes(filter) && own.split(",").some((part) => `${program} ${name}`.includes(part)))) {
        const begin = performance.now();
        const { outcome, output } = await start(module, [test, "--exact", "--nocapture", "--test-threads=1"], environment);
        await report({ program, test, outcome, time: performance.now() - begin, output: outcome === "ok" ? "" : output });
    }
}
await fetch("end", { method: "POST", body: `${own} ${navigator.userAgent}` });
log.textContent += "The end.\n";
