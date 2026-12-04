//! rusglang-server: the rollout engine behind Lotus.
//!
//!   rusglang-server <model_dir> [--listen 127.0.0.1:7000] [--max-seq-len 49152] [--gpus 1]
//!   (SunLight etc. through the environment, as for every rusglang program)
//!
//! --gpus N: one engine per GPU (0..N), each with its own scheduler, CUDA
//! context and SunLight client (id = GPU; the daemon needs --gpus=N
//! --clients=N). A new session goes to the engine with the fewest open
//! sessions and stays there: its KV is on that GPU. The engine is in the
//! session id's top byte, so routing needs no table.
//!
//! --placement daemon [--pd]: SunLight's turn scheduler places every turn and
//! sessions move between GPUs; --pd splits prefill from decode (see Router).
//!
//! Wire format, the same as Lotus's sandboxd: each message is
//!     u32 header length | JSON header | u64 body length | body   (little endian)
//! Token ids travel in bodies as little-endian u32s, text as UTF-8. Clients
//! send token ids, not text: RL trains on exactly the tokens that were
//! sampled, so nothing gets re-tokenized on the way.
//!
//! One connection per trajectory. Every request goes straight into the
//! scheduler, so requests from all connections are batched together. Sessions
//! a connection left open are closed when it disconnects.

use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use rusglang::engine::llm_engine::{EngineClient, EngineConfig, LlmEngine, TurnResult};
use rusglang::engine::request::{Finish, SamplingParams};
use rusglang::utils::tokenizer::Tokenizer;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Request {
    /// model, max_seq_len, kv_slots, eos token ids
    Info,
    /// body: UTF-8 text -> body: token ids
    Encode,
    /// body: token ids -> body: UTF-8 text
    Decode,
    /// body: prompt token ids -> body: generated token ids
    Start {
        #[serde(default)]
        params: Params,
        /// park the session after this turn (another turn follows)
        #[serde(default)]
        keep: bool,
    },
    /// body: token ids appended to the session (tool result, next assistant
    /// header) -> body: generated token ids
    Continue {
        session: u64,
        #[serde(default)]
        params: Params,
        #[serde(default)]
        keep: bool,
    },
    Close { session: u64 },
    /// GRPO: `n` sessions on one prompt (body: its token ids), prefilled once.
    /// Response: their sessions, finishes and TTFTs; body: for each member,
    /// u32 count + its first turn's token ids. The members are NOT kept by
    /// this connection: each trajectory's own connection adopts its session.
    StartGroup {
        n: usize,
        #[serde(default)]
        params: Params,
        #[serde(default)]
        keep: bool,
    },
    /// take over a parked session started on another connection (a group member)
    Adopt { session: u64 },
    /// In-place weight update on every engine: the trainer's weights, bf16, in
    /// one GPU buffer shared over CUDA IPC (`handle`: 64 bytes, hex; `offset`:
    /// where the weights start in that allocation). `manifest`: each tensor's
    /// checkpoint name, byte offset and size. `version`: the new weights'.
    UpdateWeights {
        version: u64,
        handle: String,
        #[serde(default)]
        offset: u64,
        manifest: Vec<ManifestEntry>,
    },
    /// the engine's counters since startup (EngineStats)
    Stats,
}

#[derive(Deserialize)]
struct ManifestEntry {
    name: String,
    offset: u64,
    bytes: u64,
}

/// Sampling parameters; anything left out takes rusglang's default.
#[derive(Deserialize)]
#[serde(default)]
struct Params {
    temperature: f32,
    top_k: Option<usize>,
    top_p: f32,
    max_tokens: usize,
    stop_token_ids: Vec<u32>,
    ignore_eos: bool,
}

impl Default for Params {
    fn default() -> Self {
        let d = SamplingParams::default();
        Params {
            temperature: d.temperature,
            top_k: d.top_k,
            top_p: d.top_p,
            max_tokens: d.max_tokens,
            stop_token_ids: d.stop_token_ids,
            ignore_eos: d.ignore_eos,
        }
    }
}

impl From<Params> for SamplingParams {
    fn from(p: Params) -> Self {
        SamplingParams {
            temperature: p.temperature,
            top_k: p.top_k,
            top_p: p.top_p,
            max_tokens: p.max_tokens,
            stop_token_ids: p.stop_token_ids,
            ignore_eos: p.ignore_eos,
        }
    }
}

#[derive(Serialize, Default)]
struct Response {
    error: Option<String>,
    /// Start / Continue: the session
    session: Option<u64>,
    /// Start / Continue: each generated token's log-probability
    logprobs: Option<Vec<f32>>,
    /// Start / Continue: each generated token's weight version
    versions: Option<Vec<u64>>,
    /// StartGroup: per member
    group_versions: Option<Vec<Vec<u64>>>,
    /// UpdateWeights: what each engine did
    updated: Option<Value>,
    /// StartGroup: per member
    group_logprobs: Option<Vec<Vec<f32>>>,
    sessions: Option<Vec<u64>>,
    finishes: Option<Vec<&'static str>>,
    ttfts: Option<Vec<f64>>,
    /// Start / Continue: "eos", "stop" or "length"
    finish: Option<&'static str>,
    /// time the request took in the server
    secs: f64,
    /// Start / Continue: request in -> first token (for a resumed turn: the
    /// resume latency, KV restore included)
    ttft_secs: Option<f64>,
    info: Option<Value>,
    stats: Option<Value>,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args
        .get(1)
        .filter(|a| !a.starts_with("--"))
        .context("usage: rusglang-server <model_dir> [--listen addr] [--max-seq-len n]")?
        .clone();
    let flag = |name: &str, default: &str| {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| default.to_string())
    };
    let listen = flag("--listen", "127.0.0.1:7000");

    let gpus: usize = flag("--gpus", "1").parse()?;
    anyhow::ensure!((1..=255).contains(&gpus), "--gpus must be 1..=255");

    // one engine per GPU; kept alive here (dropping one shuts its scheduler down)
    let mut engines = Vec::with_capacity(gpus);
    let mut clients = Vec::with_capacity(gpus);
    for gpu in 0..gpus {
        let mut cfg = EngineConfig::new(&model_dir).with_env();
        cfg.sched.max_seq_len = flag("--max-seq-len", "49152").parse()?;
        cfg.device = gpu;
        if let Some(sl) = cfg.sunlight.as_mut() {
            sl.client_id = gpu as u32;
            sl.gpu = gpu as u32;
        }
        let mut engine = LlmEngine::new(cfg).with_context(|| format!("engine on GPU {gpu}"))?;
        clients.push(engine.client()?);
        engines.push(engine);
    }
    // --placement daemon: the turn scheduler's own SunLight client (id = gpus;
    // the daemon needs --clients=gpus+1)
    let placement = flag("--placement", "local");
    let pd = args.iter().any(|a| a == "--pd");
    let placer = match placement.as_str() {
        "local" => None,
        "daemon" => {
            let node = std::env::var("SUNLIGHT_NODE").context("--placement daemon needs SunLight (SUNLIGHT_NODE)")?;
            Some(Mutex::new(sunlight_sys::Client::connect(&node, gpus as u32, 3000).context("placement client")?))
        }
        other => anyhow::bail!("--placement must be local or daemon, not {other:?}"),
    };
    anyhow::ensure!(!pd || placer.is_some(), "--pd needs --placement daemon");
    let router = Arc::new(Router {
        open: (0..gpus).map(|_| AtomicUsize::new(0)).collect(),
        engines: clients,
        placer,
        pd,
        owner: Mutex::new(HashMap::new()),
        moves: AtomicU64::new(0),
        pd_splits: AtomicU64::new(0),
        groups: AtomicU64::new(0),
    });
    let tokenizer = Arc::new(Tokenizer::from_dir(&model_dir)?);
    let info = json!({
        "model": model_dir,
        "gpus": gpus,
        "max_seq_len": engines[0].max_seq_len(),
        "kv_slots": engines.iter().map(|e| e.kv_slots()).sum::<usize>(),
        "kv_slots_per_gpu": engines.iter().map(|e| e.kv_slots()).collect::<Vec<_>>(),
        "eos_token_ids": tokenizer.eos_token_ids(),
    });

    let listener = TcpListener::bind(&listen).with_context(|| format!("bind {listen}"))?;
    println!("rusglang-server ready on {listen}: {info}");
    std::io::stdout().flush()?;
    for conn in listener.incoming() {
        let Ok(conn) = conn else { continue };
        let mut c = Connection { router: router.clone(), tokenizer: tokenizer.clone(), info: info.clone(), kept: HashSet::new() };
        std::thread::spawn(move || {
            if let Err(e) = c.serve(conn) {
                eprintln!("rusglang-server: connection ended: {e:#}");
            }
        });
    }
    drop(engines); // shuts the schedulers down, closing every parked session
    Ok(())
}

/// The engines, one per GPU, and where each session is.
///
/// Placement, two ways:
///  - local (default): a new session goes to the engine with the fewest open
///    sessions and stays there (data parallel);
///  - daemon (--placement daemon, SunLight only): SunLight's turn scheduler
///    picks the GPU for every turn (sl_place). Every GPU can prefill or
///    decode, roles follow the load. When it picks another GPU than the one
///    holding the session, the session moves (export -> import); the daemon
///    restores its KV there.
///
/// --pd (with daemon placement): a COLD turn (a new session, a long tool
/// output) is split: its prefill and first token run on the prefill GPU the
/// daemon picked, then the session parks and the rest of the turn decodes
/// where the daemon places it next (a decode GPU; its KV follows over NVLink
/// or from host memory). Dynamic prefill/decode disaggregation.
struct Router {
    engines: Vec<EngineClient>,
    /// sessions on each engine (running or parked)
    open: Vec<AtomicUsize>,
    /// the daemon's turn scheduler (its own SunLight client); None = local placement
    placer: Option<Mutex<sunlight_sys::Client>>,
    pd: bool,
    /// the engine holding each session now (sessions move under daemon placement)
    owner: Mutex<HashMap<u64, usize>>,
    /// sessions moved between engines, and COLD turns split prefill -> decode
    moves: AtomicU64,
    pd_splits: AtomicU64,
    /// GRPO groups started with a shared prompt
    groups: AtomicU64,
}

impl Router {
    /// The engine a session is on: where it moved last, else where it started
    /// (its id's top byte, LlmEngine::new).
    fn engine_of(&self, session: u64) -> Result<usize> {
        if let Some(&e) = self.owner.lock().unwrap().get(&session) {
            return Ok(e);
        }
        let e = (session >> 56) as usize;
        anyhow::ensure!(e < self.engines.len(), "session {session} belongs to no engine here");
        Ok(e)
    }

    /// The daemon's choice for a turn: (engine, COLD?). None = local placement.
    fn place(&self, session: u64, new_tokens: usize) -> Result<Option<(usize, bool)>> {
        let Some(placer) = &self.placer else { return Ok(None) };
        let (gpu, cold) = placer.lock().unwrap().place(session, new_tokens as u64)?;
        Ok(Some(((gpu as usize).min(self.engines.len() - 1), cold)))
    }

    fn least_loaded(&self) -> usize {
        (0..self.engines.len()).min_by_key(|&i| self.open[i].load(Ordering::Relaxed)).unwrap_or(0)
    }

    /// Record where a session is now (None: it's gone).
    fn set_owner(&self, session: u64, from: Option<usize>, to: Option<usize>) {
        if let Some(f) = from {
            self.open[f].fetch_sub(1, Ordering::Relaxed);
        }
        let mut owner = self.owner.lock().unwrap();
        match to {
            Some(t) => {
                self.open[t].fetch_add(1, Ordering::Relaxed);
                owner.insert(session, t);
            }
            None => {
                owner.remove(&session);
            }
        }
    }

    /// Move a parked session from one engine to another.
    fn migrate(&self, session: u64, from: usize, to: usize) -> Result<()> {
        let p = self.engines[from].export(session)?.with_context(|| format!("session {session} is not parked on GPU {from}"))?;
        self.engines[to].import(session, p)?;
        self.set_owner(session, Some(from), Some(to));
        self.moves.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn start(&self, prompt: Vec<u32>, params: SamplingParams, keep: bool) -> Result<TurnResult> {
        let (e, cold) = self.place(0, prompt.len())?.unwrap_or((self.least_loaded(), true));
        self.turn(None, e, cold, prompt, params, keep)
    }

    fn cont(&self, session: u64, new_ids: Vec<u32>, params: SamplingParams, keep: bool) -> Result<TurnResult> {
        let at = self.engine_of(session)?;
        let (e, cold) = self.place(session, new_ids.len())?.unwrap_or((at, false));
        if e != at {
            self.migrate(session, at, e)?;
        }
        self.turn(Some(session), e, cold, new_ids, params, keep)
    }

    /// One turn on engine `e`; a COLD one is split prefill -> decode under --pd.
    fn turn(&self, session: Option<u64>, e: usize, cold: bool, ids: Vec<u32>, params: SamplingParams, keep: bool) -> Result<TurnResult> {
        if !(self.pd && cold && params.max_tokens > 1) {
            return self.run(session, e, ids, params, keep);
        }
        // prefill + the first token on the prefill GPU, then park
        let first = SamplingParams { max_tokens: 1, ..params.clone() };
        let r1 = self.run(session, e, ids, first, true)?;
        if r1.finish != Finish::Length {
            // the turn ended on its first token (EOS / stop): nothing to decode
            if !keep {
                self.close(r1.session)?;
            }
            return Ok(r1);
        }
        // the rest decodes where the daemon puts it now
        let sid = r1.session;
        let (d, _) = self.place(sid, 0)?.unwrap_or((e, false));
        if d != e {
            self.migrate(sid, e, d)?;
        }
        let rest = SamplingParams { max_tokens: params.max_tokens - 1, ..params };
        let r2 = self.run(Some(sid), d, Vec::new(), rest, keep)?;
        self.pd_splits.fetch_add(1, Ordering::Relaxed);
        let mut token_ids = r1.token_ids;
        token_ids.extend(r2.token_ids);
        let mut logprobs = r1.logprobs;
        logprobs.extend(r2.logprobs);
        let mut versions = r1.versions;
        versions.extend(r2.versions);
        Ok(TurnResult { session: sid, token_ids, logprobs, versions, finish: r2.finish, ttft_secs: r1.ttft_secs })
    }

    /// Start or continue on engine `e`, keeping `owner` / `open` right.
    fn run(&self, session: Option<u64>, e: usize, ids: Vec<u32>, params: SamplingParams, keep: bool) -> Result<TurnResult> {
        match session {
            None => {
                // count it on `e` before it runs: sessions starting at the same
                // moment must see each other, or they all pick the same GPU
                self.open[e].fetch_add(1, Ordering::Relaxed);
                let r = self.engines[e].start(ids, params, keep);
                match &r {
                    Ok(t) if keep => {
                        self.owner.lock().unwrap().insert(t.session, e);
                    }
                    _ => {
                        self.open[e].fetch_sub(1, Ordering::Relaxed);
                    }
                }
                r
            }
            Some(s) => {
                let r = self.engines[e].cont(s, ids, params, keep)?;
                if !keep {
                    self.set_owner(s, Some(e), None);
                }
                Ok(r)
            }
        }
    }

    /// GRPO: `n` samples of one prompt, the prompt prefilled once. Member 0
    /// prefills it (filling the group's shared pages) and samples one token;
    /// then the others start on top of the shared pages (only the prompt's
    /// partial last page is theirs to prefill) and sample one token too; then
    /// every member's first turn goes on as a continue -- placed by the
    /// daemon under --placement daemon / --pd, like any split turn.
    fn start_group(&self, prompt: Vec<u32>, n: usize, params: SamplingParams, keep: bool) -> Result<Vec<TurnResult>> {
        anyhow::ensure!((1..=64).contains(&n), "a group has 1..=64 members");
        let (e, _) = self.place(0, prompt.len())?.unwrap_or((self.least_loaded(), true));
        let (members, shared) = self.engines[e].open_group(prompt.len(), n)?;
        let one = SamplingParams { max_tokens: 1, ..params.clone() };
        let first_of = |i: usize, prefix: Option<usize>| -> Result<TurnResult> {
            self.open[e].fetch_add(1, Ordering::Relaxed);
            let r = self.engines[e].start_member(members[i], prompt.clone(), prefix, one.clone(), true);
            match &r {
                Ok(t) => {
                    self.owner.lock().unwrap().insert(t.session, e);
                }
                Err(_) => {
                    self.open[e].fetch_sub(1, Ordering::Relaxed);
                }
            }
            r
        };
        // member 0 first: its prefill writes the shared pages the others read
        let mut firsts = vec![first_of(0, None)?];
        let rest: Vec<Result<TurnResult>> =
            std::thread::scope(|s| (1..n).map(|i| s.spawn(move || first_of(i, Some(shared)))).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect());
        for r in rest {
            firsts.push(r?);
        }
        self.groups.fetch_add(1, Ordering::Relaxed);
        // the rest of every member's first turn, in parallel
        let rest_params = SamplingParams { max_tokens: params.max_tokens.saturating_sub(1), ..params };
        std::thread::scope(|s| {
            let hs: Vec<_> = firsts
                .into_iter()
                .map(|r1| {
                    let rest_params = rest_params.clone();
                    s.spawn(move || -> Result<TurnResult> {
                        if r1.finish != Finish::Length || rest_params.max_tokens == 0 {
                            if !keep {
                                self.close(r1.session)?;
                            }
                            return Ok(r1);
                        }
                        let r2 = self.cont(r1.session, Vec::new(), rest_params, keep)?;
                        let mut token_ids = r1.token_ids;
                        token_ids.extend(r2.token_ids);
                        let mut logprobs = r1.logprobs;
                        logprobs.extend(r2.logprobs);
                        let mut versions = r1.versions;
                        versions.extend(r2.versions);
                        Ok(TurnResult { session: r1.session, token_ids, logprobs, versions, finish: r2.finish, ttft_secs: r1.ttft_secs })
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    /// New weights on every engine at once (each copies them to its own GPU,
    /// in parallel). Requests keep flowing: each engine switches between two
    /// batches, and every token says which version sampled it.
    fn update_weights(&self, handle: Vec<u8>, offset: u64, manifest: Vec<(String, u64, u64)>, version: u64) -> Result<Value> {
        let t = Instant::now();
        let per: Vec<Result<Value>> = std::thread::scope(|s| {
            let hs: Vec<_> = self
                .engines
                .iter()
                .map(|e| {
                    let (handle, manifest) = (handle.clone(), manifest.clone());
                    s.spawn(move || Ok(serde_json::to_value(e.update_weights(handle, offset, manifest, version)?)?))
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let per: Vec<Value> = per.into_iter().collect::<Result<_>>()?;
        Ok(json!({"version": version, "secs": t.elapsed().as_secs_f64(), "per_gpu": per}))
    }

    fn close(&self, session: u64) -> Result<()> {
        let e = self.engine_of(session)?;
        self.engines[e].close(session)?;
        self.set_owner(session, Some(e), None);
        Ok(())
    }

    /// Every engine's counters, their sums, and the router's.
    fn stats(&self) -> Result<Value> {
        let per: Vec<Value> = self.engines.iter().map(|c| Ok(serde_json::to_value(c.stats()?)?)).collect::<Result<_>>()?;
        let mut total = serde_json::Map::new();
        for v in &per {
            for (k, x) in v.as_object().into_iter().flatten() {
                let sum = total.get(k).and_then(Value::as_u64).unwrap_or(0) + x.as_u64().unwrap_or(0);
                total.insert(k.clone(), json!(sum));
            }
        }
        total.insert("per_gpu".into(), json!(per));
        total.insert("placement".into(), json!(if self.placer.is_some() { "daemon" } else { "local" }));
        total.insert("pd".into(), json!(self.pd));
        total.insert("session_moves".into(), json!(self.moves.load(Ordering::Relaxed)));
        total.insert("pd_splits".into(), json!(self.pd_splits.load(Ordering::Relaxed)));
        total.insert("router_groups".into(), json!(self.groups.load(Ordering::Relaxed)));
        Ok(Value::Object(total))
    }
}

struct Connection {
    router: Arc<Router>,
    tokenizer: Arc<Tokenizer>,
    info: Value,
    /// sessions this connection has parked
    kept: HashSet<u64>,
}

impl Connection {
    fn serve(&mut self, mut conn: TcpStream) -> Result<()> {
        conn.set_nodelay(true)?;
        loop {
            let Ok((header, body)) = recv(&mut conn) else { return Ok(()) }; // client went away
            let t = Instant::now();
            let result = serde_json::from_slice::<Request>(&header)
                .context("bad request header")
                .and_then(|req| self.handle(req, body));
            let (mut resp, out) = result.unwrap_or_else(|e| (Response { error: Some(format!("{e:#}")), ..Default::default() }, Vec::new()));
            resp.secs = t.elapsed().as_secs_f64();
            send(&mut conn, &resp, &out)?;
        }
    }

    fn handle(&mut self, req: Request, body: Vec<u8>) -> Result<(Response, Vec<u8>)> {
        let ok = Response::default();
        Ok(match req {
            Request::Info => (Response { info: Some(self.info.clone()), ..ok }, Vec::new()),
            Request::Stats => (Response { stats: Some(self.router.stats()?), ..ok }, Vec::new()),
            Request::Encode => (ok, to_bytes(&self.tokenizer.encode(std::str::from_utf8(&body)?)?)),
            Request::Decode => (ok, self.tokenizer.decode(&from_bytes(&body)?)?.into_bytes()),
            Request::Start { params, keep } => {
                let r = self.router.start(from_bytes(&body)?, params.into(), keep)?;
                self.turn(r, keep)
            }
            Request::Continue { session, params, keep } => {
                anyhow::ensure!(self.kept.contains(&session), "session {session} is not parked on this connection");
                let r = self.router.cont(session, from_bytes(&body)?, params.into(), keep)?;
                self.turn(r, keep)
            }
            Request::Close { session } => {
                if self.kept.remove(&session) {
                    self.router.close(session)?;
                }
                (ok, Vec::new())
            }
            Request::StartGroup { n, params, keep } => {
                let rs = self.router.start_group(from_bytes(&body)?, n, params.into(), keep)?;
                let mut out = Vec::new();
                for r in &rs {
                    out.extend((r.token_ids.len() as u32).to_le_bytes());
                    out.extend(to_bytes(&r.token_ids));
                }
                let resp = Response {
                    sessions: Some(rs.iter().map(|r| r.session).collect()),
                    finishes: Some(rs.iter().map(|r| finish_name(r.finish)).collect()),
                    ttfts: Some(rs.iter().map(|r| r.ttft_secs).collect()),
                    group_logprobs: Some(rs.iter().map(|r| r.logprobs.clone()).collect()),
                    group_versions: Some(rs.iter().map(|r| r.versions.clone()).collect()),
                    ..ok
                };
                (resp, out)
            }
            Request::UpdateWeights { version, handle, offset, manifest } => {
                let handle = hex(&handle)?;
                let manifest: Vec<(String, u64, u64)> = manifest.into_iter().map(|e| (e.name, e.offset, e.bytes)).collect();
                let updated = self.router.update_weights(handle, offset, manifest, version)?;
                (Response { updated: Some(updated), ..ok }, Vec::new())
            }
            Request::Adopt { session } => {
                self.router.engine_of(session)?; // a session this server has
                self.kept.insert(session);
                (ok, Vec::new())
            }
        })
    }

    fn turn(&mut self, r: TurnResult, keep: bool) -> (Response, Vec<u8>) {
        if keep {
            self.kept.insert(r.session);
        } else {
            self.kept.remove(&r.session);
        }
        let finish = finish_name(r.finish);
        let resp = Response {
            session: Some(r.session),
            finish: Some(finish),
            ttft_secs: Some(r.ttft_secs),
            logprobs: Some(r.logprobs.clone()),
            versions: Some(r.versions.clone()),
            ..Default::default()
        };
        (resp, to_bytes(&r.token_ids))
    }
}

impl Drop for Connection {
    /// the client is gone: free whatever it left parked
    fn drop(&mut self) {
        for session in self.kept.drain() {
            let _ = self.router.close(session);
        }
    }
}

/// "0a1b..." -> bytes
fn hex(s: &str) -> Result<Vec<u8>> {
    anyhow::ensure!(s.len() % 2 == 0, "odd-length hex");
    (0..s.len()).step_by(2).map(|i| Ok(u8::from_str_radix(&s[i..i + 2], 16)?)).collect()
}

fn finish_name(f: Finish) -> &'static str {
    match f {
        Finish::Eos => "eos",
        Finish::Stop => "stop",
        Finish::Length => "length",
    }
}

fn to_bytes(ids: &[u32]) -> Vec<u8> {
    ids.iter().flat_map(|t| t.to_le_bytes()).collect()
}

fn from_bytes(b: &[u8]) -> Result<Vec<u32>> {
    if b.len() % 4 != 0 {
        bail!("token body of {} bytes is not a whole number of u32s", b.len());
    }
    Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

const MAX_HEADER: usize = 1 << 20;
const MAX_BODY: u64 = 1 << 30;

fn send(w: &mut impl Write, header: &Response, body: &[u8]) -> Result<()> {
    let h = serde_json::to_vec(header)?;
    w.write_all(&(h.len() as u32).to_le_bytes())?;
    w.write_all(&h)?;
    w.write_all(&(body.len() as u64).to_le_bytes())?;
    w.write_all(body)?;
    w.flush()?;
    Ok(())
}

fn recv(r: &mut impl Read) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut n4 = [0u8; 4];
    r.read_exact(&mut n4)?;
    let n = u32::from_le_bytes(n4) as usize;
    if n > MAX_HEADER {
        bail!("message header too large ({n} bytes)");
    }
    let mut header = vec![0; n];
    r.read_exact(&mut header)?;
    let mut n8 = [0u8; 8];
    r.read_exact(&mut n8)?;
    let m = u64::from_le_bytes(n8);
    if m > MAX_BODY {
        bail!("message body too large ({m} bytes)");
    }
    let mut body = vec![0; m as usize];
    r.read_exact(&mut body)?;
    Ok((header, body))
}