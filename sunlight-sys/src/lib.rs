use std::ffi::{CStr, CString, c_char, c_int, c_void};  
use std::ptr;  

pub use anyhow::Result;  

pub const SL_ANY_GPU: u32 = u32::MAX;
pub const SL_NOTE_LAYER_READY: u32 = 0;
pub const SL_NOTE_STALE: u32 = 1;
/// Reply limits of the daemon's shared-memory wire format (trajectory/node/wire.h).
pub const MAX_SPANS: usize = 64;
pub const MAX_STALE: usize = 256;

/// StatusCode values (common/status.h).
pub mod code {
    pub const OK: i32 = 0;
    pub const INVALID_ARGUMENT: i32 = 1;
    pub const NOT_FOUND: i32 = 2;
    pub const ALREADY_EXISTS: i32 = 3;
    pub const BUSY: i32 = 4;
    pub const RESOURCE_EXHAUSTED: i32 = 5;
    pub const TRANSPORT_ERROR: i32 = 6;
    pub const INTERNAL: i32 = 7;
}

#[repr(C)]
pub struct sl_daemon {
    _opaque: [u8; 0],
}
#[repr(C)]
pub struct sl_client {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct sl_daemon_config {
    pub node: *const c_char,
    pub clients: u32,
    pub gpus: u32,
    pub gpu_arena: *const u32,
    pub arena_numa: *const i32,
    pub arenas: u32,
    pub num_layers: u32,
    pub page_tokens: u32,
    pub bytes_per_token_layer: u64,
    pub head_layers: u32,
    pub hbm_budget: u64,
    pub host_budget: u64,
    pub max_inflight: u32,
    pub max_staleness: u32,
    pub disk_path: *const c_char,
    pub disk_bytes: u64,
    pub timeout_ms: u64,
    pub strict: c_int,
    pub decode_cap: u32,
}
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct sl_span {
    pub first_token: u64,
    pub version: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct sl_info {
    pub state: u8, // 0 active, 1 parked, 2 restoring, 3 finished, 4 stale
    pub gpu: u32,
    pub needs_recompute: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct sl_note {
    pub kind: u32,
    pub gpu: u32,
    pub layer: u32,
    pub event: u32,
    pub block: u64,
}

unsafe extern "C" {

    pub fn sl_last_error() -> *const c_char;
    pub fn sl_daemon_start(config: *const sl_daemon_config, out: *mut *mut sl_daemon, warnings: *mut *const c_char) -> c_int;
    pub fn sl_daemon_stop(d: *mut sl_daemon);
    pub fn sl_daemon_stats(d: *mut sl_daemon, buf: *mut c_char, n: u64) -> u64;

    pub fn sl_connect(node: *const c_char, id: u32, timeout_ms: u64, out: *mut *mut sl_client) -> c_int;
    pub fn sl_disconnect(c: *mut sl_client);
    pub fn sl_attach(c: *mut sl_client, gpu: u32, slots: u32, pool: *mut *mut c_void) -> c_int;
    pub fn sl_ready_events(c: *mut sl_client, gpu: u32, count: *mut u32) -> c_int;
    pub fn sl_ready_event(c: *mut sl_client, gpu: u32, i: u32, ev: *mut *mut c_void) -> c_int;
    pub fn sl_fence_create(ev: *mut *mut c_void) -> c_int;

    pub fn sl_open(c: *mut sl_client, id: u64, tokens: u64, prefix: *const u64, prefix_len: u32, gpu: u32) -> c_int;
    pub fn sl_append(c: *mut sl_client, id: u64, tokens: u64) -> c_int;
    pub fn sl_record_tokens(c: *mut sl_client, id: u64, ids: *const i32, n: u32) -> c_int;
    pub fn sl_seal(c: *mut sl_client, id: u64) -> c_int;
    pub fn sl_open_group(c: *mut sl_client, prompt: u64, prompt_tokens: u64, members: *const u64, n: u32, gpu: u32) -> c_int;
    pub fn sl_pause(c: *mut sl_client, id: u64, fence: *mut c_void) -> c_int;
    pub fn sl_resume(c: *mut sl_client, id: u64, gpu: u32, new_tokens: u64, placed: *mut u32) -> c_int;
    pub fn sl_handoff(c: *mut sl_client, id: u64, fence: *mut c_void, gpu: *mut u32) -> c_int;
    pub fn sl_finish(c: *mut sl_client, id: u64, spans: *mut sl_span, n_spans: *mut u32) -> c_int;
    pub fn sl_slots(c: *mut sl_client, id: u64, table: *mut u32, n: *mut u32) -> c_int;
    pub fn sl_query(c: *mut sl_client, id: u64, info: *mut sl_info) -> c_int;
    pub fn sl_place(c: *mut sl_client, id: u64, new_tokens: u64, gpu: *mut u32, cold: *mut i32) -> c_int;

    pub fn sl_set_weight_version(c: *mut sl_client, version: u64, gpu: u32, stale: *mut u64, n_stale: *mut u32) -> c_int;
    pub fn sl_recompute(c: *mut sl_client, id: u64, gpu: u32, from_token: *mut u64) -> c_int;

    pub fn sl_next_note(c: *mut sl_client, note: *mut sl_note) -> c_int;
}

#[derive(Debug)]
pub struct SlError {
    pub code: i32,
    pub msg: String,
}

impl std::fmt::Display for SlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "sunlight error {}: {}", self.code, self.msg)
    }
}

impl std::error::Error for SlError {}

fn check(code: c_int) -> std::result::Result<(), SlError> {
    if code == code::OK {
        return Ok(());
    }
    let msg = unsafe { CStr::from_ptr(sl_last_error()) }.to_string_lossy().into_owned();
    Err(SlError { code, msg })
}

/// Raw CUDA handles (cudaEvent_t / CUevent) passed through untouched.
pub type Event = *mut c_void;

#[derive(Debug, Clone)]
pub struct DaemonConfig {
    pub node: String,
    pub clients: u32,
    pub gpus: u32,
    pub gpu_arena: Vec<u32>,  // empty = all GPUs on arena 0
    pub arena_numa: Vec<i32>, // empty = one arena, unbound
    pub num_layers: u32,      // pool layers: 2 x model layers (K and V apart)
    pub page_tokens: u32,
    pub bytes_per_token_layer: u64,
    pub head_layers: u32,
    pub hbm_budget: u64,
    pub host_budget: u64,
    pub max_inflight: u32,
    pub max_staleness: u32,
    pub disk_path: Option<String>,
    pub disk_bytes: u64,
    pub timeout_ms: u64,
    pub strict: bool,
    /// turn scheduler: decodes per GPU before it counts as full (0 = SunLight's default, 64)
    pub decode_cap: u32,
}

pub struct Daemon {
    raw: *mut sl_daemon,
    /// what the startup checks found ("" = all good)
    pub warnings: String,
}

unsafe impl Send for Daemon {}

impl Daemon {
    pub fn start(cfg: &DaemonConfig) -> Result<Self> {
        let node = CString::new(cfg.node.as_str())?;
        let disk = cfg.disk_path.as_deref().map(CString::new).transpose()?;
        let raw_cfg = sl_daemon_config {
            node: node.as_ptr(),
            clients: cfg.clients,
            gpus: cfg.gpus,
            gpu_arena: if cfg.gpu_arena.is_empty() { ptr::null() } else { cfg.gpu_arena.as_ptr() },
            arena_numa: if cfg.arena_numa.is_empty() { ptr::null() } else { cfg.arena_numa.as_ptr() },
            arenas: cfg.arena_numa.len().max(1) as u32,
            num_layers: cfg.num_layers,
            page_tokens: cfg.page_tokens,
            bytes_per_token_layer: cfg.bytes_per_token_layer,
            head_layers: cfg.head_layers,
            hbm_budget: cfg.hbm_budget,
            host_budget: cfg.host_budget,
            max_inflight: cfg.max_inflight,
            max_staleness: cfg.max_staleness,
            disk_path: disk.as_ref().map_or(ptr::null(), |d| d.as_ptr()),
            disk_bytes: cfg.disk_bytes,
            timeout_ms: cfg.timeout_ms,
            strict: cfg.strict as c_int,
            decode_cap: cfg.decode_cap,
        };

        let mut raw = ptr::null_mut();
        let mut warn: *const c_char = ptr::null();
        check(unsafe { sl_daemon_start(&raw_cfg, &mut raw, &mut warn) })?;
        let warnings = if warn.is_null() { String::new() } else { unsafe { CStr::from_ptr(warn) }.to_string_lossy().into_owned() };
        Ok(Self { raw, warnings })
    }
}

impl Daemon {
    /// The daemon's counters, as a JSON object (see sl_daemon_stats).
    pub fn stats(&self) -> String {
        let mut buf = vec![0u8; 4096];
        loop {
            let need = unsafe { sl_daemon_stats(self.raw, buf.as_mut_ptr() as *mut c_char, buf.len() as u64) } as usize;
            if need < buf.len() {
                return String::from_utf8_lossy(&buf[..need]).into_owned();
            }
            buf.resize(need + 1, 0);
        }
    }
}

impl Drop for Daemon {
    fn drop(&mut self) {
        unsafe { sl_daemon_stop(self.raw) }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resumed {
    /// restore started (or KV was already in HBM) on this GPU
    Placed(u32),
    /// still restoring: wait for its LAYER_READY notes, then ask again
    Busy,
}

/// One engine process's connection. One thread at a time (the scheduler).
pub struct Client {
    raw: *mut sl_client,
}

unsafe impl Send for Client {}

impl Client {
    pub fn connect(node: &str, id: u32, timeout_ms: u64) -> Result<Self> {
        let node = CString::new(node)?;
        let mut raw = ptr::null_mut();
        check(unsafe { sl_connect(node.as_ptr(), id, timeout_ms, &mut raw) })?;
        Ok(Self { raw })
    }

    pub fn attach(&mut self, gpu: u32, slots: u32) -> Result<u64> {
        let mut pool = ptr::null_mut();
        check(unsafe { sl_attach(self.raw, gpu, slots, &mut pool) })?;
        Ok(pool as u64)
    }

    /// The GPU's interprocess layer-ready events (index = sl_note.event).
    pub fn ready_events(&mut self, gpu: u32) -> Result<Vec<Event>> {
        let mut n = 0;
        check(unsafe { sl_ready_events(self.raw, gpu, &mut n) })?;
        (0..n)
            .map(|i| {
                let mut ev = ptr::null_mut();
                check(unsafe { sl_ready_event(self.raw, gpu, i, &mut ev) })?;
                Ok(ev)
            })
            .collect()
    }
pub fn fence_create() -> Result<Event> {
        let mut ev = ptr::null_mut();
        check(unsafe { sl_fence_create(&mut ev) })?;
        Ok(ev)
    }

    pub fn open(&mut self, id: u64, tokens: u64, prefix: &[u64], gpu: u32) -> Result<()> {
        Ok(check(unsafe { sl_open(self.raw, id, tokens, prefix.as_ptr(), prefix.len() as u32, gpu) })?)
    }

    pub fn append(&mut self, id: u64, tokens: u64) -> Result<()> {
        Ok(check(unsafe { sl_append(self.raw, id, tokens) })?)
    }

    pub fn record_tokens(&mut self, id: u64, ids: &[i32]) -> Result<()> {
        Ok(check(unsafe { sl_record_tokens(self.raw, id, ids.as_ptr(), ids.len() as u32) })?)
    }

    pub fn seal(&mut self, id: u64) -> Result<()> {
        Ok(check(unsafe { sl_seal(self.raw, id) })?)
    }

    pub fn open_group(&mut self, prompt: u64, prompt_tokens: u64, members: &[u64], gpu: u32) -> Result<()> {
        Ok(check(unsafe { sl_open_group(self.raw, prompt, prompt_tokens, members.as_ptr(), members.len() as u32, gpu) })?)
    }

    pub fn pause(&mut self, id: u64, fence: Event) -> Result<()> {
        Ok(check(unsafe { sl_pause(self.raw, id, fence) })?)
    }

    pub fn resume(&mut self, id: u64, gpu: u32, new_tokens: u64) -> Result<Resumed> {
        let mut placed = 0;
        match unsafe { sl_resume(self.raw, id, gpu, new_tokens, &mut placed) } {
            code::BUSY => Ok(Resumed::Busy),
            c => {
                check(c)?;
                Ok(Resumed::Placed(placed))
            }
        }
    }

    /// Prefill done here: move the session to a decode GPU; returns which.
    pub fn handoff(&mut self, id: u64, fence: Event) -> Result<u32> {
        let mut gpu = 0;
        check(unsafe { sl_handoff(self.raw, id, fence, &mut gpu) })?;
        Ok(gpu)
    }

     /// At most MAX_SPANS spans (the daemon's reply limit, wire.h kMaxIds).
    pub fn finish(&mut self, id: u64) -> Result<Vec<sl_span>> {
        let mut spans = vec![sl_span::default(); MAX_SPANS];
        let mut n = spans.len() as u32;
        check(unsafe { sl_finish(self.raw, id, spans.as_mut_ptr(), &mut n) })?;
        spans.truncate(n as usize);
        Ok(spans)
    }

    /// The session's page table on its GPU (page i -> slot), prefix first.
    /// Reuses `table`'s allocation; ask again after open / append / resume.
    /// Too small a buffer: the daemon writes nothing, returns RESOURCE_EXHAUSTED
    /// and sets n to the size it needs, so resize once and ask again.
    pub fn slots(&mut self, id: u64, table: &mut Vec<u32>) -> Result<()> {
        table.resize(table.capacity().max(256), 0);
        let mut n = table.len() as u32;
        let mut r = unsafe { sl_slots(self.raw, id, table.as_mut_ptr(), &mut n) };
        if r == code::RESOURCE_EXHAUSTED {
            table.resize(n as usize, 0);
            n = table.len() as u32;
            r = unsafe { sl_slots(self.raw, id, table.as_mut_ptr(), &mut n) };
        }
        check(r)?;
        table.truncate(n as usize);
        Ok(())
    }

    /// Where a turn should run: (GPU, is it a prefill). `id` 0 = a new session.
    pub fn place(&mut self, id: u64, new_tokens: u64) -> Result<(u32, bool)> {
        let (mut gpu, mut cold) = (0u32, 0i32);
        check(unsafe { sl_place(self.raw, id, new_tokens, &mut gpu, &mut cold) })?;
        Ok((gpu, cold != 0))
    }

    pub fn query(&mut self, id: u64) -> Result<sl_info> {
        let mut info = sl_info::default();
        check(unsafe { sl_query(self.raw, id, &mut info) })?;
        Ok(info)
    }

        pub fn set_weight_version(&mut self, version: u64, gpu: u32) -> Result<Vec<u64>> {
        // For logging only: at most MAX_STALE ids come back (wire.h kMaxStale).
        // Stopping stale sessions is driven by SL_NOTE_STALE notes and by
        // needs_recompute from query() after a resume.
        let mut stale = vec![0u64; MAX_STALE];
        let mut n = stale.len() as u32;
        check(unsafe { sl_set_weight_version(self.raw, version, gpu, stale.as_mut_ptr(), &mut n) })?;
        stale.truncate(n as usize);
        Ok(stale)
    }

    /// Stale session: returns the token its KV must be re-prefilled from.
    pub fn recompute(&mut self, id: u64, gpu: u32) -> Result<u64> {
        let mut from = 0;
        check(unsafe { sl_recompute(self.raw, id, gpu, &mut from) })?;
        Ok(from)
    }

    /// Next daemon note, if any. Drain every scheduler step.
    pub fn next_note(&mut self) -> Option<sl_note> {
        let mut note = sl_note::default();
        (unsafe { sl_next_note(self.raw, &mut note) } == 1).then_some(note)
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        unsafe { sl_disconnect(self.raw) }
    }
}

