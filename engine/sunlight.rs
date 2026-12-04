//! SunLight mode: KV pages come from SunLight's node daemon instead of our own
//! allocator, and every request is a trajectory session there.
//!
//! - startup: `connect` maps the daemon's pool on our GPU (`sl_attach`); the
//!   model's KvCache is built on that pointer (KvCache::from_pool).
//! - a request's first batch opens its session; when it grows onto a new page we
//!   `append` and re-read its page table (`sl_slots`). Inside a page nothing is
//!   sent, so a decode step costs no IPC for most requests.
//! - a session turn that ends on a tool call is PAUSED: exact token count,
//!   then a fence recorded after its last KV write, then `sl_pause`. The daemon
//!   writes it through to host memory and frees its HBM only when someone needs it.
//! - the next turn RESUMES it: `sl_resume`, and the turn is admitted once the
//!   session is active again (re-read page table: pages may have moved). If the
//!   daemon had to drop its KV, `sl_recompute` says where to re-prefill from.
//! - every step, daemon notes are drained: LAYER_READY makes our compute stream
//!   wait on that restore's event, so no layer is read before it has landed.
//! - finished / aborted / closed: `finish` frees its pages.
//! - no prefix cache here (the radix tree is off); shared prefixes go through
//!   SunLight's own Seal / OpenGroup later.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use kernels::cudarc::driver::CudaStream;
use kernels::cudarc::driver::sys as cu;
use sunlight_sys::{Client, Event, Resumed, SL_NOTE_LAYER_READY, SL_NOTE_STALE, SlError, code};

use crate::Result;
use crate::cache::{KvLayout, PAGE_SIZE, SlotId};
use crate::engine::request::{BatchReq, CacheHandle, Req};
use crate::engine::scheduler::{KvManager, TableManager};
use crate::models::attention::KvPool;
use crate::models::layers::Gpu;

/// Session id of the page the runner's padding requests write to.
/// The padding session of the engine on GPU g is PAD_ID - g: one daemon
/// serves every GPU, so each engine needs its own.
const PAD_ID: u64 = u64::MAX - 1;
/// share of the KV pool the scheduler may fill (see SunlightKv::connect)
const SCHEDULE_PERCENT: usize = 90;
/// Pause fences, reused round-robin. Reusing one early is safe: a later record
/// only makes the daemon wait for MORE of our work, never less.
const FENCES: usize = 64;
/// sl_query state while the daemon is still restoring a session
const STATE_PARKED: u8 = 1;
const STATE_RESTORING: u8 = 2;

#[derive(Debug, Clone)]
pub struct SunlightConfig {
    /// the daemon's shared-memory name
    pub node: String,
    /// our client id (0..clients-1 in the daemon's config)
    pub client_id: u32,
    /// which of the node's GPUs we are
    pub gpu: u32,
    /// KV bytes on this GPU: must equal the daemon's hbm_budget
    pub hbm_budget: u64,
    pub timeout_ms: u64,
}

impl SunlightConfig {
    pub fn new(node: impl Into<String>, hbm_budget: u64) -> Self {
        Self { node: node.into(), client_id: 0, gpu: 0, hbm_budget, timeout_ms: 3000 }
    }
}

/// One session as we see it: its page table (cached between pages) and whether
/// it is on our GPU right now (active) or parked in the daemon's pool.
struct Session {
    pages: Vec<u32>,
    active: bool,
    /// sl_resume answered Busy: poll sl_query until it is active
    restoring: bool,
}

pub struct SunlightKv {
    client: Client,
    gpu: u32,
    stream: Arc<CudaStream>,
    /// tokens the daemon will give us (whole pages)
    capacity: usize,
    /// tokens in pages held by ACTIVE sessions (parked ones are the daemon's to keep or free)
    used: usize,
    sessions: HashMap<u64, Session>,
    buf: Vec<u32>,
    fences: Vec<Event>,
    next_fence: usize,
    /// the daemon's "layer landed" events on our GPU (index = sl_note.event)
    ready: Vec<Event>,
}

// The raw CUDA events are only touched from the scheduler thread.
unsafe impl Send for SunlightKv {}

/// The daemon is short of room only for a moment (a write-through still copying,
/// so the parked pages it would free aren't clean yet): retry.
fn transient(e: &anyhow::Error) -> bool {
    e.downcast_ref::<SlError>().is_some_and(|e| e.code == code::BUSY || e.code == code::RESOURCE_EXHAUSTED)
}


fn cu_check(r: cu::CUresult, what: &str) -> Result<()> {
    anyhow::ensure!(r == cu::CUresult::CUDA_SUCCESS, "{what} failed: {r:?}");
    Ok(())
}

impl SunlightKv {
    /// Connect to the daemon and map its pool on this GPU. Call before the model
    /// loads; the returned pool becomes the model's KvCache.
    pub fn connect(gpu: &Gpu, cfg: &SunlightConfig, layout: &KvLayout) -> Result<(Self, KvPool)> {
        gpu.stream.context().bind_to_thread()?; // sl_attach maps on the current device
        let page_bytes = (layout.bytes_per_slot() * PAGE_SIZE) as u64; // one page, all layers, K and V
        // the pool must hold the whole budget (the daemon checks at attach);
        // admission only counts the pages the budget really covers
        let pool_pages = cfg.hbm_budget.div_ceil(page_bytes) as usize;
        let budget_pages = (cfg.hbm_budget / page_bytes) as usize;
        anyhow::ensure!(budget_pages > 1, "hbm_budget {} is less than two KV pages", cfg.hbm_budget);
        let mut client = Client::connect(&cfg.node, cfg.client_id, cfg.timeout_ms)?;
        let ptr = client.attach(cfg.gpu, pool_pages as u32)?;
        let ready = client.ready_events(cfg.gpu)?;
        let fences = (0..FENCES).map(|_| Client::fence_create()).collect::<Result<Vec<_>>>()?;
        let kv = Self {
            client,
            gpu: cfg.gpu,
            stream: gpu.stream.clone(),
            // the scheduler admits work up to 90% of the pool: the daemon needs
            // headroom of its own (blocks rounded up to whole pages, slots of
            // reclaimed or finished sessions that return only once their copy
            // down is done). At 100% a full batch of long turns ran the pool dry.
            capacity: budget_pages * PAGE_SIZE * SCHEDULE_PERCENT / 100,
            used: 0,
            sessions: HashMap::new(),
            buf: Vec::with_capacity(1024),
            fences,
            next_fence: 0,
            ready,
        };
        Ok((kv, KvPool { ptr, pages: pool_pages }))
    }

    /// Tokens the scheduler may use.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Open the padding session (one page) and return its first slot.
    pub fn open_pad(&mut self) -> Result<SlotId> {
        // a previous engine on this daemon may have left its padding session
        // open (it crashed, or never shut down cleanly): finish it first
        let pad = PAD_ID - self.gpu as u64;
        let _ = self.client.finish(pad);
        self.client.open(pad, PAGE_SIZE as u64, &[], self.gpu)?;
        self.client.slots(pad, &mut self.buf)?;
        self.capacity -= PAGE_SIZE;
        Ok(self.buf[0] * PAGE_SIZE as SlotId)
    }

    /// `retry`, draining the daemon's notes between tries. The daemon's copy
    /// threads stop when its note ring (1024 entries) is full, and the pages
    /// or room we wait for come back only once those copies finish: waiting
    /// without reading notes deadlocks (a burst of resumes fills the ring).
    fn retry_draining<T>(&mut self, mut f: impl FnMut(&mut Self) -> Result<T>) -> Result<T> {
        for _ in 0..5000 {
            match f(self) {
                Err(e) if transient(&e) => {
                    KvManager::poll(self);
                    std::thread::sleep(Duration::from_millis(1));
                }
                r => return r,
            }
        }
        f(self)
    }

    /// Re-read a session's page table into `self.buf`. The daemon answers
    /// "busy" while its pool is short (pages it reclaimed from parked sessions
    /// are still copying down); wait for them instead of taking a short table.
    fn refresh(&mut self, id: u64) -> Result<()> {
        self.retry_draining(|s| s.client.slots(id, &mut s.buf))
    }

    /// Make the session cover `tokens` positions: open it, or append when it
    /// needs a new page, then refresh its page table.
    fn grow(&mut self, id: u64, tokens: usize) -> Result<()> {
        let need = tokens.div_ceil(PAGE_SIZE);
        let had = match self.sessions.get(&id) {
            Some(s) if s.pages.len() >= need => return Ok(()),
            Some(s) => {
                let had = s.pages.len();
                self.retry_draining(|s| s.client.append(id, tokens as u64))?;
                had
            }
            None => {
                self.retry_draining(|s| s.client.open(id, tokens as u64, &[], s.gpu))?;
                0
            }
        };
        self.refresh(id)?;
        anyhow::ensure!(self.buf.len() >= need, "session {id}: {} pages for {tokens} tokens", self.buf.len());
        self.used += (self.buf.len() - had) * PAGE_SIZE;
        let s = self.sessions.entry(id).or_insert(Session { pages: Vec::new(), active: true, restoring: false });
        s.pages.clone_from(&self.buf);
        Ok(())
    }

    /// Next turn of a parked session. Some(kv positions still valid) once it is
    /// active on our GPU again; None while the daemon is still restoring it.
    fn resume(&mut self, id: u64, kv_len: usize, new_tokens: usize) -> Result<Option<usize>> {
        let s = self.sessions.get_mut(&id).ok_or_else(|| anyhow::anyhow!("session {id} is not open"))?;
        if s.active {
            return Ok(Some(kv_len)); // resumed on an earlier try, admission said "not yet"
        }
        if !s.restoring {
            match self.client.resume(id, self.gpu, new_tokens as u64) {
                Ok(Resumed::Busy) => {
                    s.restoring = true;
                    return Ok(None);
                }
                Ok(Resumed::Placed(_)) => {}
                // the daemon dropped its parked KV for room (no clean copy to
                // keep): fine -- the recompute below re-prefills it
                Err(_) if self.client.query(id).is_ok_and(|i| i.needs_recompute != 0) => {}
                Err(e) => return Err(e),
            }
        }
        let info = self.client.query(id)?;
        // still queued for HBM (sl_resume said Busy): the daemon admits it in
        // order as room frees; it is still parked until then
        if info.state == STATE_PARKED && info.needs_recompute == 0 {
            return Ok(None);
        }
        if info.state == STATE_RESTORING {
            // sl_resume was accepted and its copy is in flight (from host, or
            // from another GPU's HBM): from now on only poll -- a second
            // sl_resume is refused, the session isn't parked any more
            if let Some(s) = self.sessions.get_mut(&id) {
                s.restoring = true;
            }
            return Ok(None);
        }
        // its KV had to be dropped (or was too stale): re-prefill from there
        let valid = if info.needs_recompute != 0 {
            match self.client.recompute(id, self.gpu) {
                Ok(from) => (from as usize).min(kv_len),
                // no room for its KV yet: not admitted, try again next step
                Err(e) if transient(&e) => return Ok(None),
                Err(e) => return Err(e),
            }
        } else {
            kv_len
        };
        self.refresh(id)?;
        let s = self.sessions.get_mut(&id).expect("checked above");
        s.pages.clone_from(&self.buf);
        s.active = true;
        s.restoring = false;
        self.used += s.pages.len() * PAGE_SIZE;
        Ok(Some(valid))
    }

    /// Free a session's pages (finished, aborted or closed).
    fn finish(&mut self, id: u64) {
        if let Some(s) = self.sessions.remove(&id) {
            if s.active {
                self.used -= s.pages.len() * PAGE_SIZE;
            }
            if let Err(e) = self.client.finish(id) {
                eprintln!("SunLight: finish {id}: {e:?}");
            }
        }
    }
}

impl KvManager for SunlightKv {
    fn available_size(&self) -> usize {
        // saturating: a wrapped value would admit everything
        self.capacity.saturating_sub(self.used)
    }

    // no prefix cache in SunLight mode; a resumed session's KV is the "prefix"
    fn match_req(&mut self, kv_id: u64, input_ids: &[u32], resume_kv: Option<usize>) -> Option<CacheHandle> {
        let Some(kv) = resume_kv else {
            return Some(CacheHandle { id: kv_id, cached_len: 0 });
        };
        // a parked session brings its whole KV back into our pool: only resume
        // it when that, plus its new tokens, fits next to what is admitted.
        // Otherwise it waits (admission retries next step) -- resuming anyway
        // overcommits the pool: the daemon has no page left for a growing
        // decode, and `used` passing `capacity` made admission admit everything.
        let parked = self.sessions.get(&kv_id).is_some_and(|s| !s.active);
        if parked && input_ids.len() + PAGE_SIZE > self.available_size() {
            return None;
        }
        match self.resume(kv_id, kv, input_ids.len() - kv) {
            // at least the last token is run again: a turn whose KV already
            // covers its whole input would be a 0-token forward (an invalid
            // kernel launch), and it needs that token's logits to sample
            Ok(Some(valid)) => Some(CacheHandle { id: kv_id, cached_len: valid.min(input_ids.len().saturating_sub(1)) }),
            Ok(None) => None,
            Err(e) => panic!("SunLight: resume session {kv_id}: {e:?}"),
        }
    }
    fn lock(&mut self, _handle: CacheHandle) {}
    fn unlock(&mut self, _handle: CacheHandle) {}

    /// Slots of a resumed session's first `cached_len` positions.
    fn slots(&self, handle: CacheHandle) -> Vec<SlotId> {
        if handle.cached_len == 0 {
            return Vec::new();
        }
        let pages = &self.sessions[&handle.id].pages;
        (0..handle.cached_len).map(|pos| pages[pos / PAGE_SIZE] * PAGE_SIZE as SlotId + (pos % PAGE_SIZE) as SlotId).collect()
    }

    fn allocate_paged(&mut self, reqs: &[BatchReq], table: &mut TableManager) {
        for r in reqs {
            if r.device_len == r.cached_len {
                continue;
            }
            if let Err(e) = self.grow(r.kv_id, r.device_len) {
                let active = self.sessions.values().filter(|s| s.active).count();
                panic!(
                    "SunLight: request {} (session {}, needs {} tokens): {e:?}\n  rusglang's view: used {} of {} tokens; \
                     {active} active and {} parked sessions",
                    r.uid,
                    r.kv_id,
                    r.device_len,
                    self.used,
                    self.capacity,
                    self.sessions.len() - active
                );
            }
            let pages = &self.sessions[&r.kv_id].pages;
            let slots: Vec<SlotId> = (r.cached_len..r.device_len)
                .map(|pos| pages[pos / PAGE_SIZE] * PAGE_SIZE as SlotId + (pos % PAGE_SIZE) as SlotId)
                .collect();
            table.set_slots(r.table_idx, r.cached_len, &slots);
        }
    }

    fn cache_req(&mut self, req: &mut Req, _table: &mut TableManager, finished: bool) {
        if finished {
            // never opened if it was aborted before its first batch
            self.finish(req.kv_id());
        }
    }

    fn pause(&mut self, req: &mut Req, _table: &mut TableManager) {
        let id = req.kv_id();
        let Some(s) = self.sessions.get_mut(&id) else { return };
        let pages = s.pages.len();
        s.active = false;
        self.used -= pages * PAGE_SIZE;
        let res = (|| -> Result<()> {
            // between page boundaries we don't tell the daemon about new tokens:
            // give it the exact count before it writes the session through
            let n = req.cached_len as u64;
            self.retry_draining(|s| s.client.append(id, n))?;
            // fence after the last kernel that wrote this session's KV (everything
            // launched so far on our stream, including an overlapped next step)
            let fence = self.fences[self.next_fence];
            self.next_fence = (self.next_fence + 1) % FENCES;
            cu_check(unsafe { cu::cuEventRecord(fence as cu::CUevent, self.stream.cu_stream()) }, "cuEventRecord(fence)")?;
            self.client.pause(id, fence)
        })();
        if let Err(e) = res {
            panic!("SunLight: pause session {id}: {e:?}");
        }
    }

    fn close(&mut self, kv_id: u64) {
        self.finish(kv_id);
    }

    fn set_weight_version(&mut self, version: u64) -> Result<usize> {
        // sessions whose KV is now more than max_staleness versions old: a
        // parked one is recomputed when it resumes (needs_recompute)
        Ok(self.client.set_weight_version(version, self.gpu)?.len())
    }

    fn forget(&mut self, kv_id: u64) {
        // parked: its pages were already taken out of `used` at pause
        self.sessions.remove(&kv_id);
    }

    /// sl_open_group: the prompt's whole pages become one sealed block every
    /// member's page table starts with; each member's own block holds the
    /// prompt's partial last page. Members are open and active on our GPU.
    fn open_group(&mut self, prompt: u64, prompt_tokens: usize, members: &[u64]) -> Result<usize> {
        self.retry_draining(|s| s.client.open_group(prompt, prompt_tokens as u64, members, s.gpu))?;
        for &m in members {
            self.refresh(m)?;
            // shared pages are counted in every member: admission stays
            // conservative, and pause / finish subtract exactly what was added
            self.used += self.buf.len() * PAGE_SIZE;
            self.sessions.insert(m, Session { pages: self.buf.clone(), active: true, restoring: false });
        }
        Ok(prompt_tokens / PAGE_SIZE * PAGE_SIZE)
    }

    fn adopt(&mut self, kv_id: u64) {
        // parked in the daemon; resume() asks for it on our GPU
        self.sessions.insert(kv_id, Session { pages: Vec::new(), active: false, restoring: false });
    }

    fn poll(&mut self) {
        while let Some(note) = self.client.next_note() {
            match note.kind {
                // a restored layer landed: our stream waits for that copy before
                // any later kernel (cheap; usually already complete)
                SL_NOTE_LAYER_READY => {
                    let ev = self.ready[note.event as usize];
                    let r = unsafe { cu::cuStreamWaitEvent(self.stream.cu_stream(), ev as cu::CUevent, 0) };
                    if let Err(e) = cu_check(r, "cuStreamWaitEvent(layer ready)") {
                        panic!("SunLight: {e:?}");
                    }
                }
                // only after an in-place weight update (not wired up yet)
                // a session whose KV fell more than max_staleness versions
                // behind: its turn finishes, its KV is dropped when it pauses
                // and recomputed when it resumes. The padding sessions (one
                // page, never read) are not worth a word.
                SL_NOTE_STALE if note.block >= PAD_ID - 255 => {}
                SL_NOTE_STALE => eprintln!("SunLight: session {}'s KV went stale: recomputed on its next resume", note.block),
                k => eprintln!("SunLight: unknown note kind {k}"),
            }
        }
    }

    fn check_integrity(&self) -> std::result::Result<(), String> {
        let active = self.sessions.values().filter(|s| s.active).count();
        if active == 0 { Ok(()) } else { Err(format!("{active} sessions still active while idle")) }
    }
}

