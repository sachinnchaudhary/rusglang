use std::collections::{BTreeSet, HashMap};
use std::mem;
use std::sync::mpsc::{Receiver, Sender, TryRecvError};

use crate::cache::{PAGE_SIZE, SlotAllocator, SlotId};
use crate::engine::request::{BackendMsg, Batch, BatchReq,
    CacheHandle, ContinueMsg, EngineStats, Finish, ForwardInput, ParkedSession, WeightUpdate, PageWrite, Phase, Reply, Req, ReqId, SamplingParams, SessionId, TokenWrite, UserMsg};


//config
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub max_running_req: usize,
    pub max_extend_tokens: usize,
    pub max_seq_len: usize,
    pub num_slots: usize,
    pub eos_token_ids: Vec<u32>,
    pub overlap: bool,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_running_req: 256,
            max_extend_tokens: 8192,
            max_seq_len: 4096,
            num_slots: 65536,
            eos_token_ids: Vec::new(),
            overlap: true,
        }
    }
}

impl SchedulerConfig {
    pub fn table_rows(&self) -> usize {
        self.max_running_req + 1
    }
}

pub trait PrefixCache {
    fn match_prefix(&mut self, tokens: &[u32]) -> CacheHandle;
    fn lock(&mut self, handle: CacheHandle);
    fn unlock(&mut self, handle: CacheHandle);

    fn insert_prefix(&mut self, tokens: &[u32], slots: &[SlotId]) -> InsertResult;
    fn slots(&self, handle:CacheHandle) -> Vec<SlotId>;
    fn evict(&mut self, n_tokens: usize) -> Vec<SlotId>;

    fn evictable_size(&self) -> usize;
    fn total_size(&self) -> usize;

    /// Internal consistency check, run while idle in debug builds.
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct InsertResult {
    pub already_cached:usize,
    pub handle: CacheHandle,
}

pub trait Runner {
    type Handle;

    fn padded_size(&self, batch: &Batch) ->usize;
    fn launch(&mut self, input: &ForwardInput) -> Self::Handle;
    /// the batch's sampled tokens and their log-probabilities
    fn wait(&mut self, handle: Self::Handle) -> (Vec<u32>, Vec<f32>);
    /// Copy new weights in place from another process's GPU buffer (CUDA IPC).
    /// Returns (tensors, bytes) copied.
    fn update_weights(&mut self, _handle: &[u8], _offset: u64, _manifest: &[(String, u64, u64)]) -> anyhow::Result<(usize, u64)> {
        anyhow::bail!("this runner can't update weights")
    }
}

pub trait SchedulerIo {
    fn receive_msg(&mut self, blocking: bool) -> Vec<BackendMsg>;
    fn send_result(&mut self, replies: Vec<Reply>);

}
pub struct ChannelIo {
    rx: Receiver<BackendMsg>,
    tx: Sender<Vec<Reply>>,
}

impl ChannelIo {
    pub fn new(rx: Receiver<BackendMsg>, tx: Sender<Vec<Reply>>) -> Self {
        Self {rx, tx}
    }
}

impl SchedulerIo for ChannelIo {
    fn receive_msg(&mut self, blocking: bool) -> Vec<BackendMsg> {
        let mut msgs = Vec::new();
        if blocking {
            match self.rx.recv() {
                Ok(msg) => msgs.push(msg),
                Err(_) => return vec![BackendMsg::Exit]
            }
        }
    loop {
        match self.rx.try_recv() {
            Ok(msg) => msgs.push(msg),
            Err(TryRecvError::Empty) => break,
            Err(TryRecvError::Disconnected) => {
                msgs.push(BackendMsg::Exit);
                break;
            }
        }
    }
    msgs
    }
    fn send_result(&mut self, replies: Vec<Reply>) {
        if !replies.is_empty() {
        let _ = self.tx.send(replies);
        }
    }
}

pub struct TableManager {
    free: Vec<usize>,
    rows: Vec<Vec<SlotId>>,
    token_writes: Vec<TokenWrite>,
    page_writes: Vec<PageWrite>,
}

impl TableManager {
   pub fn new(max_running_req: usize) -> Self {
    Self {
        free: (0..max_running_req).rev().collect(),
        rows: vec![Vec::new(); max_running_req],
        token_writes: Vec::new(),
        page_writes: Vec::new(),
    }
   }
   pub fn available_size(&self) -> usize {
    self.free.len()
   }
   pub fn allocate(&mut self) ->usize {
    let row = self.free.pop().expect("no free table row: check available_size() first");
    self.rows[row].clear();
    row
   }
   pub fn free(&mut self, row:usize) {
    self.free.push(row);
   }
   pub fn row(&self, row:usize) -> &[SlotId] {
    &self.rows[row]
   }
   pub fn set_slots(&mut self, row:usize, start:usize, slots: &[SlotId]) {
     let cur = &mut self.rows[row];
     let overlap = (cur.len() - start).min(slots.len());
     cur[start..start + overlap].copy_from_slice(&slots[..overlap]);
     cur.extend_from_slice(&slots[overlap..]);
     self.page_writes.push(PageWrite {
      table_idx: row,
      start,
      slots: slots.to_vec(),
    });
   }
   pub fn set_tokens(&mut self, row:usize, start:usize, tokens: &[u32]) {
    self.token_writes.push(TokenWrite {
        table_idx: row,
        start,
        tokens: tokens.to_vec(),
    });
   }
   pub fn take_writes(&mut self) -> (Vec<TokenWrite>, Vec<PageWrite>) {
    (
        mem::take(&mut self.token_writes),
        mem::take(&mut self.page_writes),
    )
   }
}

/// Where the scheduler gets KV memory from. Two implementations:
/// - `CacheManager<RadixCache>`: our own page allocator + radix prefix cache;
/// - `engine::sunlight::SunlightKv`: SunLight's node daemon owns the pages and
///   every request is a trajectory session (feature "sunlight").
/// All sizes are in tokens; slot ids are `page * PAGE_SIZE + offset`.
pub trait KvManager {
    /// Tokens that could still be handed out (free + evictable).
    fn available_size(&self) -> usize;
    /// What of this request's KV already exists: the longest cached prefix of
    /// `input_ids` (native), or a parked session's KV (`resume_kv` = its length).
    /// None = not ready yet (SunLight still restoring it): try again next step.
    fn match_req(&mut self, kv_id: u64, input_ids: &[u32], resume_kv: Option<usize>) -> Option<CacheHandle>;
    fn lock(&mut self, handle: CacheHandle);
    fn unlock(&mut self, handle: CacheHandle);
    /// Slots behind a cache handle (its first `cached_len` positions).
    fn slots(&self, handle: CacheHandle) -> Vec<SlotId>;
    /// Slots for every request's new positions [cached_len, device_len), written
    /// into its table row.
    fn allocate_paged(&mut self, reqs: &[BatchReq], table: &mut TableManager);
    /// After prefill (finished = false) or when the request is done (true).
    fn cache_req(&mut self, req: &mut Req, table: &mut TableManager, finished: bool);
    /// A session's turn ended on a tool call: keep its KV for the next turn.
    /// Native: its whole pages go into the radix tree (the next turn matches them).
    fn pause(&mut self, req: &mut Req, table: &mut TableManager) {
        self.cache_req(req, table, true)
    }
    /// A parked session is done.
    fn close(&mut self, _kv_id: u64) {}
    /// A parked session moves to another engine: drop what we know of it,
    /// without freeing its KV (SunLight: the daemon keeps it).
    fn forget(&mut self, _kv_id: u64) {}
    /// A parked session arrives from another engine.
    fn adopt(&mut self, _kv_id: u64) {}
    /// New weights are live on this GPU: their version, for staleness.
    /// Returns how many sessions went stale.
    fn set_weight_version(&mut self, _version: u64) -> anyhow::Result<usize> {
        Ok(0)
    }
    /// GRPO: open sessions sharing one prompt; returns how many prompt tokens
    /// their KV shares. Native: 0 -- nothing to set up, the radix cache shares
    /// a prompt between sessions by itself once one has prefilled it.
    fn open_group(&mut self, _prompt: u64, _prompt_tokens: usize, _members: &[u64]) -> anyhow::Result<usize> {
        Ok(0)
    }
    /// Once per scheduler step, before scheduling (SunLight: drain daemon notes).
    fn poll(&mut self) {}
    /// Tokens of cached KV evicted for room so far (native; see EngineStats).
    fn pressure_evicted(&self) -> u64 {
        0
    }
    /// Debug check while idle.
    fn check_integrity(&self) -> Result<(), String> {
        Ok(())
    }
}

impl<P: PrefixCache + Default> KvManager for CacheManager<P> {
    fn available_size(&self) -> usize {
        CacheManager::available_size(self)
    }
    fn match_req(&mut self, _kv_id: u64, input_ids: &[u32], _resume_kv: Option<usize>) -> Option<CacheHandle> {
        Some(CacheManager::match_req(self, input_ids))
    }
    fn lock(&mut self, handle: CacheHandle) {
        CacheManager::lock(self, handle)
    }
    fn unlock(&mut self, handle: CacheHandle) {
        CacheManager::unlock(self, handle)
    }
    fn slots(&self, handle: CacheHandle) -> Vec<SlotId> {
        CacheManager::slots(self, handle)
    }
    fn allocate_paged(&mut self, reqs: &[BatchReq], table: &mut TableManager) {
        CacheManager::allocate_paged(self, reqs, table)
    }
    fn cache_req(&mut self, req: &mut Req, table: &mut TableManager, finished: bool) {
        CacheManager::cache_req(self, req, table, finished)
    }
    fn check_integrity(&self) -> Result<(), String> {
        CacheManager::check_integrity(self)
    }
    fn pressure_evicted(&self) -> u64 {
        self.pressure_evicted
    }
    /// RUSGLANG_STALE_KV=drop: KV computed under the old weights is never
    /// matched again. The prefix tree of the old weights is retired (no new
    /// matches or sessions use it) and a fresh one serves from now on, so every
    /// session's next turn recomputes its context under the new weights.
    /// Requests running right now finish their current turn on the KV they
    /// have (in their retired tree), which is freed as they finish.
    /// Returns the tokens of old KV freed at once (the rest: as requests end).
    /// Default (keep): one tree, nothing dropped.
    fn set_weight_version(&mut self, _version: u64) -> anyhow::Result<usize> {
        if std::env::var("RUSGLANG_STALE_KV").as_deref() != Ok("drop") {
            return Ok(0);
        }
        self.epoch += 1;
        self.trees.push((self.epoch, P::default(), 0));
        Ok(self.collect_retired())
    }
}

/// Handles carry the generation of the tree they point into in their top bits.
const GEN_SHIFT: u32 = 48;

pub struct CacheManager<P: PrefixCache> {
    slots: SlotAllocator,
    /// (epoch, prefix tree, handles locked into it); the last one is
    /// current, earlier ones are retired (RUSGLANG_STALE_KV=drop) and live
    /// only while running requests still hold handles into them
    trees: Vec<(u64, P, usize)>,
    epoch: u64,
    /// tokens of current-weights KV evicted for room (memory pressure)
    pressure_evicted: u64,
}

impl<P: PrefixCache + Default> CacheManager<P> {
    pub fn new(num_slots: usize, prefix: P) -> Self {
        Self {
            slots: SlotAllocator::new(num_slots),
            trees: vec![(0, prefix, 0)],
            epoch: 0,
            pressure_evicted: 0,
        }
    }
    fn current(&mut self) -> &mut P {
        &mut self.trees.last_mut().expect("there is always a current tree").1
    }
    fn tag(&self, h: CacheHandle) -> CacheHandle {
        CacheHandle { id: h.id | (self.epoch << GEN_SHIFT), cached_len: h.cached_len }
    }
    /// The tree a handle points into, and the handle as that tree knows it.
    fn route(&self, h: CacheHandle) -> (usize, CacheHandle) {
        let epoch = h.id >> GEN_SHIFT;
        let i = self.trees.iter().position(|(g, _, _)| *g == epoch).expect("handle into a tree that is gone");
        (i, CacheHandle { id: h.id & ((1 << GEN_SHIFT) - 1), cached_len: h.cached_len })
    }
    /// Free every retired tree's unused KV; drop retired trees left empty.
    fn collect_retired(&mut self) -> usize {
        let last = self.trees.len() - 1;
        let mut freed = Vec::new();
        for (_, t, _) in &mut self.trees[..last] {
            let n = t.evictable_size();
            freed.extend(t.evict(n));
        }
        self.slots.free(&freed);
        let cur = self.epoch;
        self.trees.retain(|(g, t, refs)| *g == cur || *refs > 0 || t.total_size() > 0);
        freed.len()
    }
    pub fn available_size(&self) -> usize {
        self.trees.iter().map(|(_, t, _)| t.evictable_size()).sum::<usize>() + self.slots.free_len()
    }
    pub fn match_req(&mut self, input_ids: &[u32]) -> CacheHandle {
        let h = self.current().match_prefix(&input_ids[..input_ids.len() - 1]);
        self.tag(h)
    }
    pub fn lock(&mut self, handle: CacheHandle) {
        let (i, h) = self.route(handle);
        self.trees[i].1.lock(h);
        self.trees[i].2 += 1;
    }
    pub fn unlock(&mut self, handle: CacheHandle) {
        let (i, h) = self.route(handle);
        self.trees[i].1.unlock(h);
        self.trees[i].2 -= 1;
    }
    pub fn slots(&self, handle: CacheHandle) -> Vec<SlotId> {
        let (i, h) = self.route(handle);
        self.trees[i].1.slots(h)
    }
    /// Slots for every request's new positions [cached_len, device_len).
    /// First the rest of its current last page (if it is part-full), then whole
    /// new pages, so each request's slot list stays whole pages in order.
    pub fn allocate_paged(&mut self, reqs: &[BatchReq], table: &mut TableManager) {
        let new_pages = |r: &BatchReq| r.device_len.div_ceil(PAGE_SIZE) - r.cached_len.div_ceil(PAGE_SIZE);
        let needed: usize = reqs.iter().map(new_pages).sum();
        let mut pages = self.allocate(needed).into_iter();
        for r in reqs {
            let (start, end) = (r.cached_len, r.device_len);
            if start == end {
                continue;
            }
            let mut slots = Vec::with_capacity(end - start);
            let mut pos = start;
            if pos % PAGE_SIZE != 0 {
                // continue in the page that already holds position pos-1
                let next = table.row(r.table_idx)[pos - 1] + 1;
                let take = (PAGE_SIZE - pos % PAGE_SIZE).min(end - pos);
                slots.extend(next..next + take as SlotId);
                pos += take;
            }
            while pos < end {
                let base = pages.next().expect("page count mismatch") * PAGE_SIZE as SlotId;
                let take = PAGE_SIZE.min(end - pos);
                slots.extend(base..base + take as SlotId);
                pos += take;
            }
            table.set_slots(r.table_idx, start, &slots);
        }
        debug_assert!(pages.next().is_none());
    }
    /// Put the request's whole pages into the prefix tree its KV came from
    /// (a retired one if the weights changed since). The part-full last page
    /// (positions [aligned, cached_len)) stays owned by the request; it is
    /// freed here once the request is finished.
    pub fn cache_req(&mut self, req: &mut Req, table: &mut TableManager, finished: bool) {
        let n = req.cached_len;
        let aligned = n / PAGE_SIZE * PAGE_SIZE;
        let row = table.row(req.table_idx);
        let slots: Vec<SlotId> = row[..aligned].to_vec();
        let tail: Vec<SlotId> = row[aligned..n].to_vec();

        let tagged_old = req.cache_handle;
        let (i, old) = self.route(tagged_old);
        let epoch = self.trees[i].0;
        let tree = &mut self.trees[i].1;
        let InsertResult {
            already_cached,
            handle: new,
        } = tree.insert_prefix(&req.input_ids[..aligned], &slots);
        let dup = &slots[old.cached_len..already_cached];

        if finished {
          tree.unlock(old);
          self.trees[i].2 -= 1;
          self.slots.free(&tail);
        } else {
           if !dup.is_empty() {
            let canonical = tree.slots(new);
            table.set_slots(
                req.table_idx,
                old.cached_len,
                &canonical[old.cached_len..already_cached],
            );
           }
           tree.lock(new);
           tree.unlock(old);
           req.cache_handle = CacheHandle { id: new.id | (epoch << GEN_SHIFT), cached_len: new.cached_len };
        }
        self.slots.free(dup);
        if finished && epoch != self.epoch {
            self.collect_retired(); // its retired tree's KV: nobody can match it
        }
    }
    pub fn check_integrity(&self) -> Result<(), String> {
        let mut in_trees = 0;
        for (_, t, _) in &self.trees {
            t.check()?;
            if t.evictable_size() != t.total_size() {
                return Err("something in the tree is still locked while idle".into());
            }
            in_trees += t.total_size();
        }
        let total = self.slots.free_len() + in_trees;
        if total != self.slots.capacity() {
            return Err(format!(
                "free ({}) + tree ({}) != num_slots ({})",
                self.slots.free_len(),
                in_trees,
                self.slots.capacity()
            ));
        }
        Ok(())
    }
    /// `n` whole pages (page ids), evicting from the prefix tree if needed.
    fn allocate(&mut self, n: usize) -> Vec<u32> {
        if n > self.slots.free_pages() {
            self.collect_retired();
        }
        if n > self.slots.free_pages() {
            let need = (n - self.slots.free_pages()) * PAGE_SIZE;
            let evicted = self.current().evict(need);
            self.pressure_evicted += evicted.len() as u64;
            self.slots.free(&evicted);
        }
        self.slots
            .alloc_pages(n)
            .expect("out of KV pages: admission control should have prevented this")
    }
}

//request generating decode token once done with prefill.
#[derive(Default)]
pub struct DecodeManager {
    running: BTreeSet<ReqId>,
}

impl DecodeManager {
    pub fn runnable(&self) -> bool {
        !self.running.is_empty()
    }

    pub fn filter_reqs(&mut self, launched: &[BatchReq], reqs: &HashMap<ReqId, Req>) {
        for b in launched {
            if reqs.get(&b.uid).is_some_and(Req::can_decode) {
                self.running.insert(b.uid);
            } else {
                self.running.remove(&b.uid);
            }
        }
    }

    pub fn remove(&mut self, uid: ReqId) {
       self.running.remove(&uid);
    }

    pub fn inflight_tokens(&self, reqs: &HashMap<ReqId, Req>) -> usize {
       self.running.iter().map(|uid| reqs[uid].remain_len() + PAGE_SIZE).sum()
    }
    pub fn schedule_next_batch(&self, reqs: &HashMap<ReqId, Req>) -> Option<Batch> {
      if self.running.is_empty() {
        return None;
      }
      let batch_reqs: Vec<BatchReq> = self.running.iter().map(|uid| BatchReq::snapshot(&reqs[uid])).collect();
      let padded_size = batch_reqs.len();
      Some(Batch {
        reqs: batch_reqs,
        phase: Phase::Decode,
        padded_size,
      })
    }
}

#[derive(Debug)]
pub struct PendingReq {
    pub uid: ReqId,
    pub input_ids: Vec<u32>,
    pub sampling_params: SamplingParams,
    pub chunked: bool,
    pub session: Option<SessionId>,
    pub keep: bool,
    /// next turn of a parked session: how many of input_ids already have KV
    pub resume_kv: Option<usize>,
    /// resume_kv is a group's shared prompt, not a parked turn (stats)
    pub prefix_shared: bool,
}

impl PendingReq {
    fn kv_id(&self) -> u64 {
        self.session.unwrap_or(self.uid)
    }
    fn input_len(&self) -> usize {
        self.input_ids.len()
    }
    fn output_len(&self) -> usize {
        self.sampling_params.max_tokens
    }
}

struct PrefillAdder<'a, K: KvManager> {
    token_budget: usize,
    reserved_size: usize,
    cache: &'a mut K,
    table: &'a mut TableManager,
    reqs: &'a HashMap<ReqId, Req>,
}

impl<K: KvManager> PrefillAdder<'_, K> {
    fn try_allocate_one(&mut self, p: &PendingReq) -> Option<(CacheHandle, usize)> {
        if self.table.available_size() == 0 {
            return None;
        }
        let handle = self.cache.match_req(p.kv_id(), &p.input_ids, p.resume_kv)?;
        let cached_len = handle.cached_len;
        // + PAGE_SIZE: its last page may be only part used
        let estimated = (p.input_len() - cached_len) + p.output_len() + PAGE_SIZE;
        if estimated + self.reserved_size > self.cache.available_size() {
            return None;
        }
        self.cache.lock(handle);
        if estimated + self.reserved_size > self.cache.available_size() {
            self.cache.unlock(handle);
            return None;
        }
        let row = self.table.allocate();
        if cached_len > 0 {
            self.table.set_tokens(row, 0, &p.input_ids[..cached_len]);
            self.table.set_slots(row, 0, &self.cache.slots(handle));
        }
        Some((handle, row))
    }
    fn add_one_req(&mut self, p: &PendingReq, handle: CacheHandle, row:usize, cached_len: usize) -> Req {
        let remain = p.input_len() - cached_len;
        let chunk = self.token_budget.min(remain);
        let is_chunked = chunk < remain;
        self.token_budget -= chunk;
        self.reserved_size += remain + p.output_len() + PAGE_SIZE;
        let end = cached_len + chunk;
        self.table.set_tokens(row, cached_len, &p.input_ids[cached_len..end]);
        let mut req = Req::new(
            p.uid,
            p.input_ids[..end].to_vec(),
            row,
            cached_len,
            p.output_len(),
            p.sampling_params.clone(),
            handle,
        );
        req.session = p.session;
        req.keep = p.keep;
        if is_chunked {req.as_chunk() } else {req}
    }
    fn try_add_one(&mut self, p: &PendingReq) -> Option<Req> {
        if self.token_budget == 0 {
            return None;
        }
        if p.chunked {
            let prev = &self.reqs[&p.uid];
            let (handle, row, cached_len) = (prev.cache_handle, prev.table_idx, prev.cached_len);
            return Some(self.add_one_req(p, handle, row, cached_len));
        }
        let (handle, row) = self.try_allocate_one(p)?;
        Some(self.add_one_req(p, handle, row, handle.cached_len))
    }
}

#[derive(Default)]
pub struct PrefillManager {
    pending: Vec<PendingReq>,
    /// resumed sessions admitted, their KV, and how much of it was gone
    /// (see EngineStats)
    pub resumes: u64,
    pub resume_kv_tokens: u64,
    pub recompute_tokens: u64,
    pub group_prefix_tokens: u64,
}

impl PrefillManager {
 pub fn runnable(&self) -> bool {
    !self.pending.is_empty()
 }
 pub fn add_one_req(&mut self, msg: UserMsg) {
    self.pending.push(PendingReq {
        uid: msg.uid,
        input_ids: msg.input_ids,
        sampling_params: msg.sampling_params,
        chunked: false,
        session: msg.session.map(|t| t.id),
        keep: msg.session.is_some_and(|t| t.keep),
        resume_kv: msg.prefix_kv,
        prefix_shared: msg.prefix_kv.is_some(),
    });
 }
 pub fn add_pending(&mut self, p: PendingReq) {
    self.pending.push(p);
 }
 pub fn abort_req(&mut self, uid: ReqId) -> bool {
    match self.pending.iter().position(|p| p.uid == uid) {
        Some(i) => self.pending.remove(i).chunked,
        None => false,
    }
 }
 pub fn schedule_next_batch<K: KvManager> (
    &mut self,
    budget: usize,
    reserved: usize,
    cache: &mut K,
    table: &mut TableManager,
    reqs: &mut HashMap<ReqId, Req>,
 ) -> Option<Batch> {
    if self.pending.is_empty() {
        return None;
    }
    let mut adder = PrefillAdder {
        token_budget: budget,
        reserved_size: reserved,
        cache,
        table,
        reqs,
    };
    let mut batch_reqs = Vec::new();
    let mut new_reqs = Vec::new();
    // FIFO, except that a resumed session whose KV isn't back yet is skipped
    // (it may be restoring for a while) instead of holding up everyone behind it.
    // Still-chunked requests go first next time, then everything not admitted.
    let mut next = Vec::new();
    let mut rest = Vec::new();
    let mut stop = false;
    for mut p in std::mem::take(&mut self.pending) {
        if stop {
            rest.push(p);
            continue;
        }
        let continuing_chunk = p.chunked;
        match adder.try_add_one(&p) {
            Some(req) => {
                if let (Some(kv), false) = (p.resume_kv, continuing_chunk) {
                    if p.prefix_shared {
                        self.group_prefix_tokens += req.cached_len as u64;
                    } else {
                        self.resumes += 1;
                        self.resume_kv_tokens += kv as u64;
                        self.recompute_tokens += kv.saturating_sub(req.cached_len) as u64;
                    }
                }
                p.chunked = req.chunked;
                batch_reqs.push(BatchReq::snapshot(&req));
                new_reqs.push(req);
                if p.chunked {
                    next.push(p);
                }
            }
            None if p.resume_kv.is_some() && adder.token_budget > 0 => rest.push(p),
            None => {
                stop = true;
                rest.push(p);
            }
        }
    }
    next.extend(rest);
    self.pending = next;
    if batch_reqs.is_empty() {
        return None;
    }
    for req in new_reqs {
        reqs.insert(req.uid, req);
    }

    let padded_size = batch_reqs.len();
    Some (Batch {
        reqs: batch_reqs,
        phase: Phase::Prefill,
        padded_size,
    })
 }
}


/// A session between turns: everything it has said and heard so far, and how
/// much of that has KV (the rest is prefilled with the next turn).
struct Parked {
    tokens: Vec<u32>,
    kv_len: usize,
}

pub struct Flight<H> {
    input: ForwardInput,
    handle: H,
}

pub struct Scheduler<K: KvManager, R: Runner, I: SchedulerIo> {
    cfg: SchedulerConfig,
    runner: R,
    io: I,
    table: TableManager,
    cache: K,
    decode: DecodeManager,
    prefill: PrefillManager,
    reqs: HashMap<ReqId, Req>,
    parked: HashMap<SessionId, Parked>,
    exit: bool,
    stats: EngineStats,
    /// the weights' version: every sampled token is tagged with it
    weight_version: u64,
}

impl<K: KvManager, R: Runner, I: SchedulerIo> Scheduler<K, R, I> {
    pub fn new(cfg: SchedulerConfig, cache: K, runner: R, io: I) -> Self {
    Self {
        table: TableManager::new(cfg.max_running_req),
        cache,
        decode: DecodeManager::default(),
        prefill: PrefillManager::default(),
        reqs: HashMap::new(),
        parked: HashMap::new(),
        exit: false,
        stats: EngineStats::default(),
        weight_version: 0,
        cfg,
        runner,
        io,
    }
 }
 pub fn cache(&self) -> &K {
    &self.cache
 }
 pub fn runner(&self) -> &R {
    &self.runner
 }
 pub fn is_idle(&self)-> bool {
    !self.prefill.runnable() && !self.decode.runnable()
 }
 pub fn run_forever(&mut self) {
    let mut flight = None;
    while !self.exit {
        flight = self.step(flight);
    }
    self.process_last_data(flight);
 }
 pub fn run_until_idle(&mut self) {
    self.recv_and_process(false);
    let mut flight = None;
    while flight.is_some() || !self.is_idle() {
        flight = self.step(flight);
    }
  }
 pub fn step(&mut self, last: Option<Flight<R::Handle>>) -> Option<Flight<R::Handle>> {
    if self.cfg.overlap {
        self.overlap_loop(last)
    } else {
        self.normal_loop();
         None
        }
    }
    pub fn overlap_loop(&mut self, last: Option<Flight<R::Handle>>) -> Option<Flight<R::Handle>> {
        let blocking = last.is_none() && self.is_idle();
        self.recv_and_process(blocking);
        let ongoing = if self.exit {
            None
        } else {
            self.schedule_next_batch().map(|i| self.forward(i))
        };
        self.process_last_data(last);
        ongoing
    }
    pub fn normal_loop(&mut self) {
        let blocking = self.is_idle();
        self.recv_and_process(blocking);
        if self.exit {
            return;
        }
        if let Some(input) = self.schedule_next_batch() {
            let flight = self.forward(input);
            self.process_last_data(Some(flight));
        }
    }
    fn recv_and_process(&mut self, blocking: bool) {
      if blocking {
        self.run_when_idle();
      }
      for msg in self.io.receive_msg(blocking) {
        self.process_msg(msg);
    }
    }
    fn process_msg(&mut self, msg: BackendMsg) {
     match msg {
        BackendMsg::Batch(msgs) => msgs.into_iter().for_each(|m| self.process_msg(m)),
        BackendMsg::Exit => {
            // clean shutdown: give back every parked session's KV, so a
            // SunLight daemon that outlives us has nothing of ours left open
            for session in std::mem::take(&mut self.parked).into_keys() {
                self.cache.close(session);
            }
            self.exit = true;
        }
        BackendMsg::User(mut msg) => {
            let input_len = msg.input_ids.len();
            if input_len == 0 || input_len >= self.cfg.max_seq_len {
                eprintln!(
                    "dropping request {}: input length {} not in 1..{}",
                    msg.uid, input_len, self.cfg.max_seq_len
                );
                return;
            }
            // Clamp generation so input + output never exceeds max_seq_len.
            let max_tokens = &mut msg.sampling_params.max_tokens;
            *max_tokens = (*max_tokens).clamp(1, self.cfg.max_seq_len - input_len);
            self.prefill.add_one_req(msg);
        }
        BackendMsg::Continue(c) => self.continue_session(c),
        BackendMsg::Close(session) => {
            if self.parked.remove(&session).is_some() {
                self.cache.close(session);
            }
        }
        BackendMsg::UpdateWeights { handle, offset, manifest, version, reply } => {
            // stream-ordered: batches already launched finish on the old
            // weights; everything launched after this sees the new ones
            let t = std::time::Instant::now();
            let r = self
                .runner
                .update_weights(&handle, offset, &manifest)
                .and_then(|(tensors, bytes)| {
                    let stale_sessions = self.cache.set_weight_version(version)?;
                    self.weight_version = version;
                    Ok(WeightUpdate { version, tensors, bytes, secs: t.elapsed().as_secs_f64(), stale_sessions })
                })
                .map_err(|e| format!("{e:#}"));
            let _ = reply.send(r);
        }
        BackendMsg::OpenGroup { prompt, prompt_tokens, members, reply } => {
            let r = self.cache.open_group(prompt, prompt_tokens, &members).map_err(|e| format!("{e:#}"));
            if r.is_ok() {
                self.stats.groups += 1;
            }
            let _ = reply.send(r);
        }
        BackendMsg::Export(session, tx) => {
            let p = self.parked.remove(&session).map(|p| {
                self.cache.forget(session);
                ParkedSession { tokens: p.tokens, kv_len: p.kv_len }
            });
            let _ = tx.send(p);
        }
        BackendMsg::Import(session, p) => {
            self.cache.adopt(session);
            self.parked.insert(session, Parked { tokens: p.tokens, kv_len: p.kv_len });
        }
        BackendMsg::Stats(tx) => {
            let mut st = self.stats.clone();
            st.resumes = self.prefill.resumes;
            st.resume_kv_tokens = self.prefill.resume_kv_tokens;
            st.recompute_tokens = self.prefill.recompute_tokens;
            st.group_prefix_tokens = self.prefill.group_prefix_tokens;
            st.pressure_evicted_tokens = self.cache.pressure_evicted();
            st.parked = self.parked.len() as u64;
            let _ = tx.send(st);
        }
        BackendMsg::Abort(uid) => {
            self.prefill.abort_req(uid);
            self.decode.remove(uid);
            if let Some(req) = self.reqs.remove(&uid) {
                self.free_req_resources(req);
            }
        }
     }
    }
    /// Hook that runs before blocking on an empty queue. With nothing running,
    /// every slot must be either free or evictable in the prefix tree.
    fn run_when_idle(&mut self) {
        if cfg!(debug_assertions) {
            if let Err(e) = self.cache.check_integrity() {
                eprintln!("cache integrity check failed while idle: {e}");
            }
        }
    }
    fn schedule_next_batch(&mut self) -> Option<ForwardInput> {
        self.cache.poll();
        let reserved = self.decode.inflight_tokens(&self.reqs);
        let batch = self.prefill.schedule_next_batch(
            self.cfg.max_extend_tokens,
            reserved,
            &mut self.cache,
            &mut self.table,
            &mut self.reqs,
        ).or_else(|| self.decode.schedule_next_batch(&self.reqs));
        batch.map(|b| self.prepare_batch(b))
    }
    fn prepare_batch(&mut self, mut batch: Batch) -> ForwardInput {
        batch.padded_size = self.runner.padded_size(&batch);
        self.cache.allocate_paged(&batch.reqs, &mut self.table);
        let (token_writes, page_writes) = self.table.take_writes();
        ForwardInput {
            batch,
            token_writes,
            page_writes,
        }
    }
    fn forward(&mut self, input: ForwardInput) -> Flight<R::Handle> {
      if input.batch.is_prefill() {
        self.stats.prefill_tokens += input.batch.num_tokens() as u64;
        self.stats.prefill_batches += 1;
      } else {
        self.stats.decode_tokens += input.batch.size() as u64;
        self.stats.decode_batches += 1;
      }
      let handle = self.runner.launch(&input);
      for b in &input.batch.reqs {
        self.reqs.get_mut(&b.uid).expect("scheduled request vanished").complete_one();
      }
      self.decode.filter_reqs(&input.batch.reqs, &self.reqs);
      Flight {input, handle}
    }
    fn process_last_data(&mut self, last: Option<Flight<R::Handle>>) {
    let Some(Flight {input, handle}) = last else {return; };
    let (tokens, logprobs) = self.runner.wait(handle);
    let mut replies = Vec::new();
    for ((b, &token), &logprob) in input.batch.reqs.iter().zip(&tokens).zip(&logprobs) {
        if b.chunked {continue; }
        let Some(req) = self.reqs.get_mut(&b.uid) else { continue; };
        req.append_host(token);
        let finish = if !req.sampling_params.ignore_eos && self.cfg.eos_token_ids.contains(&token) {
            Some(Finish::Eos)
        } else if req.sampling_params.stop_token_ids.contains(&token) {
            Some(Finish::Stop)
        } else if req.out_of_budget() {
            Some(Finish::Length)
        } else {
            None
        };
        let finished = finish.is_some();
        replies.push(Reply::Token {
            uid: b.uid,
            token,
            logprob,
            version: self.weight_version,
            finish,
        });
        if finished {
            self.decode.remove(b.uid);
            let req = self.reqs.remove(&b.uid).expect("just looked it up");
            if req.keep {
                self.pause_req(req);
            } else {
                self.free_req_resources(req);
            }
        }
        else if input.batch.is_prefill() {
            self.cache.cache_req(req, &mut self.table, false);
        }
    }
    self.io.send_result(replies);
}
 /// The turn ended but the session goes on (tool call): park it. Its table row
 /// is freed; its KV stays with the cache (radix tree / SunLight).
 fn pause_req(&mut self, mut req: Req) {
    let session = req.session.expect("keep is only set on session turns");
    self.cache.pause(&mut req, &mut self.table);
    self.table.free(req.table_idx);
    // cached_len: positions with KV. With overlap scheduling the step after the
    // last token may already have run and written the last token's KV too.
    self.parked.insert(session, Parked { kv_len: req.cached_len, tokens: req.input_ids });
 }
 /// Next turn of a parked session: everything so far + `new_ids`.
 fn continue_session(&mut self, c: ContinueMsg) {
    let Some(parked) = self.parked.remove(&c.session) else {
        return self.io.send_result(vec![Reply::Dropped { uid: c.uid, reason: format!("session {} is not parked", c.session) }]);
    };
    let mut input_ids = parked.tokens;
    input_ids.extend_from_slice(&c.new_ids);
    if input_ids.len() >= self.cfg.max_seq_len {
        let reason = format!("session {}: {} tokens >= max_seq_len {}", c.session, input_ids.len(), self.cfg.max_seq_len);
        input_ids.truncate(input_ids.len() - c.new_ids.len());
        self.parked.insert(c.session, Parked { tokens: input_ids, kv_len: parked.kv_len });
        return self.io.send_result(vec![Reply::Dropped { uid: c.uid, reason }]);
    }
    let input_len = input_ids.len();
    if input_len == 0 {
        return self.io.send_result(vec![Reply::Dropped { uid: c.uid, reason: format!("session {} has no tokens", c.session) }]);
    }
    let mut sampling_params = c.sampling_params;
    sampling_params.max_tokens = sampling_params.max_tokens.clamp(1, self.cfg.max_seq_len - input_ids.len());
    self.prefill.add_pending(PendingReq {
        uid: c.uid,
        input_ids,
        sampling_params,
        chunked: false,
        session: Some(c.session),
        keep: c.keep,
        // at least the last token is prefilled (its logits start the turn):
        // with no new tokens (a turn handed from a prefill GPU), all of the
        // history may already have KV
        resume_kv: Some(parked.kv_len.min(input_len - 1)),
        prefix_shared: false,
    });
 }
 fn free_req_resources(&mut self, mut req: Req) {
   self.cache.cache_req(&mut req, &mut self.table, true);
   self.table.free(req.table_idx);
}
}
