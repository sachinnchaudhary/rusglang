//! LlmEngine: the offline API (used by examples and benchmarks), and
//! EngineClient, the thread-safe front end a server uses.
//! Tokenization happens on the caller's thread. The scheduler, runner and GPU live
//! on one worker thread, which creates all CUDA state itself, so nothing CUDA
//! crosses a thread boundary.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::cache::{PAGE_SIZE, RadixCache, SlotId};
use crate::engine::request::{BackendMsg, ContinueMsg, EngineStats, Finish, ParkedSession, Reply, WeightUpdate, ReqId, SamplingParams, SessionId, SessionTurn, UserMsg};
use crate::engine::runner::ModelRunner;
use crate::engine::scheduler::{CacheManager, ChannelIo, Scheduler, SchedulerConfig};
use crate::engine::sunlight::{SunlightConfig, SunlightKv};
use crate::models::layers::Gpu;
use crate::models::qwen3::{LoadOptions, Qwen3};
use crate::models::{Arch, Model, ModelConfig};
use crate::utils::tokenizer::{ChatMessage, Tokenizer};

use anyhow::Context;

use crate::Result;

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model_dir: PathBuf,
    pub device: usize,
    /// num_slots is ignored: the KV pool size comes from the model.
    /// eos_token_ids is filled from the tokenizer if left empty.
    pub sched: SchedulerConfig,
    pub kv_slots: Option<usize>,
    pub mem_fraction: f32,
    /// largest decode batch captured as a CUDA graph (0 = off). Same default as mini-sglang.
    pub cuda_graph_max_bs: usize,
    /// Some = KV pages come from SunLight's node daemon (kv_slots / mem_fraction
    /// ignored, no radix cache); None = our own pool + radix prefix cache
    pub sunlight: Option<SunlightConfig>,
}

impl EngineConfig {
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
            device: 0,
            sched: SchedulerConfig::default(),
            kv_slots: None,
            mem_fraction: 0.85,
            cuda_graph_max_bs: 256,
            sunlight: None,
        }
    }

    /// Settings the examples / benches take from the environment:
    /// CUDA_GRAPH_MAX_BS (0 = CUDA graphs off), and SUNLIGHT_NODE + SUNLIGHT_HBM_GB
    /// (set by `modal_run.py --sunlight`) for SunLight mode.
    pub fn with_env(mut self) -> Self {
        let var = |k: &str| std::env::var(k).ok();
        if let Some(bs) = var("CUDA_GRAPH_MAX_BS").and_then(|v| v.parse().ok()) {
            self.cuda_graph_max_bs = bs;
        }
        if let Some(node) = var("SUNLIGHT_NODE") {
            let gb: f64 = var("SUNLIGHT_HBM_GB").and_then(|v| v.parse().ok()).unwrap_or(16.0);
            println!("SunLight mode: node {node}, {gb} GiB of KV");
            self.sunlight = Some(SunlightConfig::new(node, (gb * (1u64 << 30) as f64) as u64));
        }
        self
    }
}

/// One turn of a multi-turn session (see `LlmEngine::run_turns`).
#[derive(Debug, Clone)]
pub struct Turn {
    /// None = start a new session with `input_ids` as its prompt;
    /// Some(s) = continue parked session s, appending `input_ids` (tool result,
    /// next assistant header) to everything it has so far.
    pub session: Option<SessionId>,
    pub input_ids: Vec<u32>,
    pub params: SamplingParams,
    /// park the session after this turn (another turn follows) or finish it
    pub keep: bool,
}

#[derive(Debug, Clone)]
pub struct TurnOutput {
    pub session: SessionId,
    pub token_ids: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct Output {
    pub prompt_len: usize,
    pub token_ids: Vec<u32>,
    pub text: String,
}

pub struct LlmEngine {
    tokenizer: Tokenizer,
    tx: Sender<BackendMsg>,
    /// None once `client()` has handed it to the router thread
    rx: Option<Receiver<Vec<Reply>>>,
    worker: Option<JoinHandle<()>>,
    next_uid: ReqId,
    max_seq_len: usize,
    kv_slots: usize,
}

impl LlmEngine {
    pub fn new(cfg: EngineConfig) -> Result<Self> {
        let tokenizer = Tokenizer::from_dir(&cfg.model_dir)?;
        let model_cfg = ModelConfig::from_dir(&cfg.model_dir)?;
        let device = cfg.device;

        let mut sched = cfg.sched.clone();
        if sched.eos_token_ids.is_empty() {
            sched.eos_token_ids = tokenizer.eos_token_ids().to_vec();
        }
        sched.max_seq_len = sched.max_seq_len.min(model_cfg.max_position);
        let max_seq_len = sched.max_seq_len;

        let (msg_tx, msg_rx) = mpsc::channel::<BackendMsg>();
        let (rep_tx, rep_rx) = mpsc::channel::<Vec<Reply>>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<usize>>();

        let worker = std::thread::Builder::new()
            .name("rusglang-scheduler".into())
            .spawn(move || {
                let io = ChannelIo::new(msg_rx, rep_tx);
                if let Err(e) = worker(cfg, model_cfg, sched, io, &ready_tx) {
                    let _ = ready_tx.send(Err(e)); // only startup can fail
                }
            })?;

        let kv_slots = ready_rx.recv().context("worker died during startup")??;
        // ids start from the clock, so a restarted engine's sessions can't
        // collide with ones a crashed engine left in a SunLight daemon; the
        // top byte is the device, so the engines of one server (one per GPU,
        // all on one daemon) never hand out the same id either
        let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let next_uid = ((device as u64 & 0xff) << 56) | ((secs & 0xffff_ffff) << 24);
        Ok(Self { tokenizer, tx: msg_tx, rx: Some(rep_rx), worker: Some(worker), next_uid, max_seq_len, kv_slots })
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn kv_slots(&self) -> usize {
        self.kv_slots
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Switch to server mode: a router thread takes the reply channel and the
    /// returned EngineClient (cheap to clone, usable from any thread) submits
    /// requests. After this, the blocking methods here return an error. Keep
    /// the LlmEngine alive: dropping it shuts the scheduler down.
    pub fn client(&mut self) -> Result<EngineClient> {
        let rx = self.rx.take().context("client() was already called")?;
        let routes: Arc<Mutex<HashMap<ReqId, Sender<Reply>>>> = Arc::default();
        let r = routes.clone();
        std::thread::Builder::new().name("rusglang-router".into()).spawn(move || {
            while let Ok(replies) = rx.recv() {
                let mut routes = r.lock().unwrap();
                for reply in replies {
                    let (uid, last) = match &reply {
                        Reply::Token { uid, finish, .. } => (*uid, finish.is_some()),
                        Reply::Dropped { uid, .. } => (*uid, true),
                    };
                    if let Some(tx) = routes.get(&uid) {
                        let _ = tx.send(reply);
                    }
                    if last {
                        routes.remove(&uid);
                    }
                }
            }
            // scheduler gone: dropping the senders wakes every waiting request
            r.lock().unwrap().clear();
        })?;
        Ok(EngineClient {
            tx: self.tx.clone(),
            next_uid: Arc::new(AtomicU64::new(self.next_uid)),
            routes,
            max_seq_len: self.max_seq_len,
        })
    }

    /// Generate for a batch of raw prompts. Outputs are returned in input order.
    pub fn generate(&mut self, prompts: &[&str], params: &SamplingParams) -> Result<Vec<Output>> {
        let ids = self.tokenizer.encode_batch(prompts)?;
        let lens: Vec<usize> = ids.iter().map(Vec::len).collect();
        let outs = self.generate_ids(ids, params)?;
        outs.into_iter()
            .zip(lens)
            .map(|(token_ids, prompt_len)| {
                let body: Vec<u32> = token_ids.iter().copied().filter(|&t| !self.tokenizer.is_eos(t)).collect();
                Ok(Output { prompt_len, text: self.tokenizer.decode(&body)?, token_ids })
            })
            .collect()
    }

    /// One user turn with the ChatML template (Qwen3 uses ChatML).
    pub fn chat(&mut self, user: &str, params: &SamplingParams, thinking: bool) -> Result<Output> {
        let prompt = self.tokenizer.apply_chat_template(&[ChatMessage::new("user", user)], true, thinking)?;
        Ok(self.generate(&[prompt.as_str()], params)?.remove(0))
    }

    /// The core loop: submit everything in one message, then collect replies until
    /// every request has finished.
    pub fn generate_ids(&mut self, prompts: Vec<Vec<u32>>, params: &SamplingParams) -> Result<Vec<Vec<u32>>> {
        let n = prompts.len();
        self.generate_ids_each(prompts, vec![params.clone(); n])
    }

    /// Like `generate_ids`, but every request has its own SamplingParams
    /// (the offline benchmark gives each request a random max_tokens).
    pub fn generate_ids_each(&mut self, prompts: Vec<Vec<u32>>, params: Vec<SamplingParams>) -> Result<Vec<Vec<u32>>> {
        assert_eq!(prompts.len(), params.len(), "one SamplingParams per prompt");
        // The scheduler silently drops prompts it can't run, which would hang this
        // loop, so reject them here first.
        for (i, p) in prompts.iter().enumerate() {
            if p.is_empty() || p.len() >= self.max_seq_len {
                anyhow::bail!("prompt {i}: length {} not in 1..{}", p.len(), self.max_seq_len);
            }
        }

        let n = prompts.len();
        let mut index: HashMap<ReqId, usize> = HashMap::with_capacity(n);
        let msgs: Vec<BackendMsg> = prompts
            .into_iter()
            .zip(params)
            .enumerate()
            .map(|(i, (input_ids, sampling_params))| {
                let uid = self.next_uid;
                self.next_uid += 1;
                index.insert(uid, i);
                BackendMsg::User(UserMsg { uid, input_ids, sampling_params, session: None, prefix_kv: None })
            })
            .collect();
        self.submit(msgs, &index)
    }

    /// Run one turn of each session, all batched together. A turn ends on EOS or
    /// max_tokens (stop strings / tool-call parsing come with the server API).
    /// With `keep`, the session is then parked: its KV stays (radix tree, or the
    /// SunLight trajectory engine, which may move it to host memory while the
    /// tool runs) and the next `Turn { session: Some(id), .. }` resumes it.
    pub fn run_turns(&mut self, turns: Vec<Turn>) -> Result<Vec<TurnOutput>> {
        let n = turns.len();
        let mut index: HashMap<ReqId, usize> = HashMap::with_capacity(n);
        let mut sessions = Vec::with_capacity(n);
        let mut msgs = Vec::with_capacity(n);
        for (i, t) in turns.into_iter().enumerate() {
            anyhow::ensure!(!t.input_ids.is_empty(), "turn {i}: no input tokens");
            let uid = self.next_uid;
            self.next_uid += 1;
            index.insert(uid, i);
            msgs.push(match t.session {
                None => {
                    anyhow::ensure!(t.input_ids.len() < self.max_seq_len, "turn {i}: prompt of {} tokens >= max_seq_len", t.input_ids.len());
                    sessions.push(uid); // a session's id is its first turn's uid
                    let session = Some(SessionTurn { id: uid, keep: t.keep });
                    BackendMsg::User(UserMsg { uid, input_ids: t.input_ids, sampling_params: t.params, session, prefix_kv: None })
                }
                Some(s) => {
                    sessions.push(s);
                    BackendMsg::Continue(ContinueMsg { uid, session: s, new_ids: t.input_ids, sampling_params: t.params, keep: t.keep })
                }
            });
        }
        let outs = self.submit(msgs, &index)?;
        Ok(sessions.into_iter().zip(outs).map(|(session, token_ids)| TurnOutput { session, token_ids }).collect())
    }

    /// Done with these parked sessions: free their KV.
    pub fn close_sessions(&mut self, sessions: &[SessionId]) -> Result<()> {
        let msgs = sessions.iter().map(|&s| BackendMsg::Close(s)).collect();
        self.tx.send(BackendMsg::Batch(msgs)).ok().context("scheduler thread is gone")
    }

    /// Send everything in one message, then collect replies until every request
    /// in `index` (uid -> output position) has finished.
    fn submit(&mut self, msgs: Vec<BackendMsg>, index: &HashMap<ReqId, usize>) -> Result<Vec<Vec<u32>>> {
        let n = index.len();
        let rx = self.rx.as_ref().context("this engine is in server mode (client() was called)")?;
        self.tx.send(BackendMsg::Batch(msgs)).ok().context("scheduler thread is gone")?;
        let mut outs = vec![Vec::new(); n];
        let mut pending = n;
        while pending > 0 {
            let replies = rx.recv().context("scheduler thread exited (check its panic message)")?;
            for reply in replies {
                match reply {
                    Reply::Token { uid, token, finish, .. } => {
                        if let Some(&i) = index.get(&uid) {
                            outs[i].push(token);
                            if finish.is_some() {
                                pending -= 1;
                            }
                        }
                    }
                    Reply::Dropped { uid, reason } => {
                        if index.contains_key(&uid) {
                            anyhow::bail!("request {uid} dropped: {reason}");
                        }
                    }
                }
            }
        }
        Ok(outs)
    }
}

/// One finished turn, from EngineClient.
#[derive(Debug, Clone)]
pub struct TurnResult {
    pub session: SessionId,
    pub token_ids: Vec<u32>,
    pub finish: Finish,
    /// each token's log-probability under the policy that sampled it
    pub logprobs: Vec<f32>,
    /// each token's weight version (what produced it: off-policy correction)
    pub versions: Vec<u64>,
    /// from the request reaching the engine to its first token: queueing,
    /// KV restore (resume) and prefill. For a resumed turn this is the
    /// resume latency.
    pub ttft_secs: f64,
}

/// Thread-safe front end for a server. Each call blocks its own thread until
/// its turn finishes, while the scheduler batches every in-flight request
/// together (continuous batching across all connections).
#[derive(Clone)]
pub struct EngineClient {
    tx: Sender<BackendMsg>,
    next_uid: Arc<AtomicU64>,
    routes: Arc<Mutex<HashMap<ReqId, Sender<Reply>>>>,
    max_seq_len: usize,
}

impl EngineClient {
    /// Start a session with `prompt_ids`. With `keep`, it is parked after this
    /// turn and `cont` continues it; otherwise its KV is freed.
    pub fn start(&self, prompt_ids: Vec<u32>, params: SamplingParams, keep: bool) -> Result<TurnResult> {
        anyhow::ensure!(
            !prompt_ids.is_empty() && prompt_ids.len() < self.max_seq_len,
            "prompt of {} tokens not in 1..{}",
            prompt_ids.len(),
            self.max_seq_len
        );
        let uid = self.next_uid.fetch_add(1, Ordering::Relaxed);
        let session = Some(SessionTurn { id: uid, keep });
        let msg = BackendMsg::User(UserMsg { uid, input_ids: prompt_ids, sampling_params: params, session, prefix_kv: None });
        let (token_ids, logprobs, versions, finish, ttft_secs) = self.run(uid, msg)?;
        Ok(TurnResult { session: uid, token_ids, logprobs, versions, finish, ttft_secs })
    }

    /// GRPO: open `n` sessions that share one prompt of `prompt_tokens`.
    /// Returns their ids and how many prompt tokens their KV shares (0 in
    /// native mode). Then: member 0 starts first (start_member, no prefix:
    /// its prefill fills the shared pages), the others after its first token
    /// (prefix = the shared count: only the rest of the prompt is prefilled).
    pub fn open_group(&self, prompt_tokens: usize, n: usize) -> Result<(Vec<SessionId>, usize)> {
        anyhow::ensure!(n > 0 && prompt_tokens > 0 && prompt_tokens < self.max_seq_len, "bad group: {n} members, {prompt_tokens} prompt tokens");
        let prompt = self.next_uid.fetch_add(1, Ordering::Relaxed);
        let members: Vec<SessionId> = (0..n).map(|_| self.next_uid.fetch_add(1, Ordering::Relaxed)).collect();
        let (tx, rx) = mpsc::channel();
        self.tx
            .send(BackendMsg::OpenGroup { prompt, prompt_tokens, members: members.clone(), reply: tx })
            .ok()
            .context("scheduler thread is gone")?;
        let shared = rx.recv_timeout(std::time::Duration::from_secs(30)).context("scheduler did not answer open_group")?;
        Ok((members, shared.map_err(|e| anyhow::anyhow!(e))?))
    }

    /// The first turn of a group member (see open_group): `prefix` prompt
    /// tokens are already in KV (None for member 0).
    pub fn start_member(&self, session: SessionId, prompt_ids: Vec<u32>, prefix: Option<usize>, params: SamplingParams, keep: bool) -> Result<TurnResult> {
        let uid = self.next_uid.fetch_add(1, Ordering::Relaxed);
        let msg = BackendMsg::User(UserMsg {
            uid,
            input_ids: prompt_ids,
            sampling_params: params,
            session: Some(SessionTurn { id: session, keep }),
            prefix_kv: prefix.filter(|&p| p > 0),
        });
        let (token_ids, logprobs, versions, finish, ttft_secs) = self.run(uid, msg)?;
        Ok(TurnResult { session, token_ids, logprobs, versions, finish, ttft_secs })
    }

    /// Next turn of a parked session: `new_ids` (tool result, next assistant
    /// header) are appended to everything it has so far. Empty `new_ids`: just
    /// go on generating (a turn whose prefill ran on another GPU).
    pub fn cont(&self, session: SessionId, new_ids: Vec<u32>, params: SamplingParams, keep: bool) -> Result<TurnResult> {
        let uid = self.next_uid.fetch_add(1, Ordering::Relaxed);
        let msg = BackendMsg::Continue(ContinueMsg { uid, session, new_ids, sampling_params: params, keep });
        let (token_ids, logprobs, versions, finish, ttft_secs) = self.run(uid, msg)?;
        Ok(TurnResult { session, token_ids, logprobs, versions, finish, ttft_secs })
    }

    /// Done with a parked session: free its KV.
    pub fn close(&self, session: SessionId) -> Result<()> {
        self.tx.send(BackendMsg::Close(session)).ok().context("scheduler thread is gone")
    }

    /// Take a parked session out of this engine (to import it into another).
    /// None if it isn't parked here.
    pub fn export(&self, session: SessionId) -> Result<Option<ParkedSession>> {
        let (tx, rx) = mpsc::channel();
        self.tx.send(BackendMsg::Export(session, tx)).ok().context("scheduler thread is gone")?;
        rx.recv_timeout(std::time::Duration::from_secs(10)).context("scheduler did not answer the export")
    }

    /// Give this engine a parked session exported from another. Requests sent
    /// after this one (from the same thread) see it.
    pub fn import(&self, session: SessionId, p: ParkedSession) -> Result<()> {
        self.tx.send(BackendMsg::Import(session, p)).ok().context("scheduler thread is gone")
    }

    /// In-place weight update from another process's GPU buffer (CUDA IPC):
    /// see BackendMsg::UpdateWeights. Blocks until the copy has landed.
    pub fn update_weights(&self, handle: Vec<u8>, offset: u64, manifest: Vec<(String, u64, u64)>, version: u64) -> Result<WeightUpdate> {
        let (tx, rx) = mpsc::channel();
        self.tx
            .send(BackendMsg::UpdateWeights { handle, offset, manifest, version, reply: tx })
            .ok()
            .context("scheduler thread is gone")?;
        rx.recv_timeout(std::time::Duration::from_secs(120))
            .context("scheduler did not answer the weight update")?
            .map_err(|e| anyhow::anyhow!(e))
    }

    /// The engine's counters since startup.
    pub fn stats(&self) -> Result<EngineStats> {
        let (tx, rx) = mpsc::channel();
        self.tx.send(BackendMsg::Stats(tx)).ok().context("scheduler thread is gone")?;
        rx.recv_timeout(std::time::Duration::from_secs(10)).context("scheduler did not answer the stats request")
    }

    fn run(&self, uid: ReqId, msg: BackendMsg) -> Result<(Vec<u32>, Vec<f32>, Vec<u64>, Finish, f64)> {
        let (tx, rx) = mpsc::channel();
        let sent = std::time::Instant::now();
        let mut ttft = None;
        // registered before sending, so no reply can arrive unrouted
        self.routes.lock().unwrap().insert(uid, tx);
        if self.tx.send(msg).is_err() {
            self.routes.lock().unwrap().remove(&uid);
            anyhow::bail!("scheduler thread is gone");
        }
        let (mut tokens, mut logprobs, mut versions) = (Vec::new(), Vec::new(), Vec::new());
        loop {
            match rx.recv().context("scheduler thread exited")? {
                Reply::Token { token, logprob, version, finish, .. } => {
                    tokens.push(token);
                    logprobs.push(logprob);
                    versions.push(version);
                    let ttft = *ttft.get_or_insert_with(|| sent.elapsed().as_secs_f64());
                    if let Some(f) = finish {
                        return Ok((tokens, logprobs, versions, f, ttft));
                    }
                }
                Reply::Dropped { reason, .. } => anyhow::bail!("request dropped: {reason}"),
            }
        }
    }
}

impl Drop for LlmEngine {
    fn drop(&mut self) {
        let _ = self.tx.send(BackendMsg::Exit);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

/// Worker thread: GPU, KV source, model, runner, then the scheduler loop.
fn worker(cfg: EngineConfig, model_cfg: ModelConfig, sched: SchedulerConfig, io: ChannelIo, ready: &Sender<Result<usize>>) -> Result<()> {
    let gpu = Gpu::new(cfg.device)?;
    // SunLight: map the daemon's pool BEFORE the model loads (it becomes the KvCache)
    let sunlight = cfg.sunlight.as_ref().map(|c| SunlightKv::connect(&gpu, c, &model_cfg.kv_layout())).transpose()?;
    let opts = LoadOptions {
        max_tokens: sched.max_extend_tokens,
        max_batch: sched.max_running_req,
        kv_slots: cfg.kv_slots,
        mem_fraction: cfg.mem_fraction,
        kv_pool: sunlight.as_ref().map(|(_, pool)| *pool),
    };
    let sunlight = sunlight.map(|(kv, _)| kv);
    match model_cfg.arch {
        Arch::Qwen3 => {
            let model = Qwen3::from_dir(&gpu, &cfg.model_dir, opts)?;
            serve(gpu, model, sunlight, sched, cfg.cuda_graph_max_bs, io, ready)
        }
        other => anyhow::bail!("{other:?} not implemented yet"),
    }
}

/// Generic over the model, so OLMoE / Qwen3.5 only need a match arm above.
fn serve<M: Model>(
    gpu: Gpu,
    model: M,
    sunlight: Option<SunlightKv>,
    mut sched: SchedulerConfig,
    cuda_graph_max_bs: usize,
    io: ChannelIo,
    ready: &Sender<Result<usize>>,
) -> Result<()> {
    // padding requests need a page nobody else gets
    let (pad, sunlight) = match sunlight {
        Some(mut kv) => {
            let pad = kv.open_pad()?;
            sched.num_slots = kv.capacity();
            (pad, Some(kv))
        }
        None => {
            sched.num_slots = model.kv_slots() - PAGE_SIZE; // the last page
            (sched.num_slots as SlotId, None)
        }
    };
    let (rows, len, batch, tokens) = (sched.table_rows(), sched.max_seq_len, sched.max_running_req, sched.max_extend_tokens);
    let runner = ModelRunner::new(gpu, model, rows, len, batch, tokens, cuda_graph_max_bs, pad)?;
    let _ = ready.send(Ok(sched.num_slots));
    match sunlight {
        Some(kv) => Scheduler::new(sched, kv, runner, io).run_forever(),
        None => {
            let cache = CacheManager::new(sched.num_slots, RadixCache::new());
            Scheduler::new(sched, cache, runner, io).run_forever()
        }
    }
    Ok(())
}
