// Builds the tests for WebAssembly, and serves a page that runs them in a browser:
//
//     node tests/web/serve.mjs [--debug] [filter]
//
// Variables whose names begin with MIBRI_ are passed on. `.docs/testing.md` says more.
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "../..");
const values = process.argv.slice(2);
const debug = values.includes("--debug");
const filter = values.find((value) => !value.startsWith("--")) ?? "";
const port = Number(process.env.PORT ?? 8087);

const build = ["test", "--no-run", "--target", "wasm32-wasip1", "--features", "webgpu", "--tests", "--message-format=json", ...(debug ? [] : ["--release"])];
const { stdout, status } = spawnSync("cargo", build, { cwd: root, stdio: ["ignore", "pipe", "inherit"], maxBuffer: 1 << 28 });
if (status !== 0) process.exit(status ?? 1);
const files = new Map();
for (const line of stdout.toString().split("\n").filter((line) => line.startsWith("{"))) {
    const { executable, target } = JSON.parse(line);
    if (executable?.endsWith(".wasm")) files.set(target.name, executable);
}

const environment = { MIBRI_BACKEND: "webgpu", ...Object.fromEntries(Object.entries(process.env).filter(([name]) => name.startsWith("MIBRI_"))) };
const types = { html: "text/html", js: "text/javascript", wasm: "application/wasm" };
let failures = 0, passes = 0;

const server = createServer(async (request, response) => {
    const path = new URL(request.url, "http://localhost").pathname.slice(1) || "page.html";
    const send = (type, data) => response.writeHead(200, { "content-type": type }).end(data);
    if (request.method === "POST") {
        let body = "";
        for await (const part of request) body += part;
        response.end();
        if (path === "end") {
            console.log(`${passes} passed, ${failures} failed, in ${body}`);
            if (!values.includes("--stay")) process.exit(failures > 0 || passes === 0 ? 1 : 0);
            return;
        }
        const { program, test, outcome, time, output } = JSON.parse(body);
        console.log(`${outcome === "ok" ? "ok    " : "FAILED"} ${program} ${test} (${Math.round(time)} ms)`);
        if (outcome === "ok") passes += 1;
        else {
            failures += 1;
            console.log(`${output.trim()}\n${outcome}`);
        }
    } else if (path === "plan") {
        send("application/json", JSON.stringify({ programs: [...files.keys()], environment, filter }));
    } else if (path.startsWith("program/") && files.has(path.slice(8))) {
        send(types.wasm, readFileSync(files.get(path.slice(8))));
    } else if (path === "mibri.js") {
        send(types.js, readFileSync(join(root, "src/backend/webgpu/mibri.js")));
    } else if (["page.html", "page.js", "wasi.js"].includes(path)) {
        send(types[path.split(".").pop()], readFileSync(join(here, path)));
    } else {
        response.writeHead(404).end();
    }
});
server.listen(port, "localhost", () => console.log(`Open http://localhost:${port}/ in a browser.`));
