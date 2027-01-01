//! The functions of `mibri.js`, which hosts of WebAssembly call the imports of the
//! module `mibri`.

#[link(wasm_import_module = "mibri")]
unsafe extern "C" {
    pub safe fn can_wait() -> u32;
    pub safe fn suspend();
    pub safe fn resumed();
    pub safe fn rouse();

    pub safe fn task_state(task: u32) -> u32;
    pub safe fn task_value(task: u32) -> u32;
    pub fn task_take(task: u32, data: *mut u8, length: usize);
    pub safe fn task_drop(task: u32);

    pub safe fn find() -> u32;
    pub safe fn open() -> u32;
    pub safe fn limit(queue: u32, which: u32) -> f64;
    pub safe fn finish(queue: u32) -> u32;
    pub safe fn release(object: u32);

    pub safe fn buffer(queue: u32, bytes: f64) -> u32;
    pub fn buffer_write(buffer: u32, offset: f64, data: *const u8, length: usize);
    pub safe fn buffer_read(buffer: u32, offset: f64, length: usize) -> u32;

    pub fn pipeline(
        queue: u32,
        code: *const u8,
        length: usize,
        writable: *const bool,
        buffers: usize,
        arguments: u32,
        width: u32,
        height: u32,
        depth: u32,
    ) -> u32;
    pub fn dispatch(queue: u32, pipeline: u32, buffers: *const u32, count: usize, slots: *const u8, length: usize, x: u32, y: u32, z: u32, invocations: f64);

    pub fn canvas_prepare(queue: u32, canvas: u32, size: *mut u32) -> u32;
    pub safe fn canvas_show(queue: u32, canvas: u32, pixels: u32, offset: f64, width: u32, height: u32);
}
