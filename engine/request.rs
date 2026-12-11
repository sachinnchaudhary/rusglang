use crate::cache::SlotId;

pub type ReqId = u64;

/// A multi-turn session (an agent trajectory). Every turn is its own request
/// with a fresh ReqId; the session id is the ReqId of its FIRST turn, so session
/// ids and request ids never collide. Between turns (a tool call) the session is
/// parked: native mode keeps its pages in the radix cache, SunLight mode hands
/// them to the trajectory engine (sl_pause / sl_resume).
pub type SessionId = u64;


#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32 ,
    pub top_k : Option<usize>,
    pub top_p : f32,
    pub ignore_eos : bool,
    pub max_tokens: usize,
    /// the turn also ends when one of these is sampled (kept in the output),
    /// e.g. a tool-call end token
    pub stop_token_ids: Vec<u32>,
}

/// Why a request stopped generating.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// an EOS token (for Qwen3 chat: <|im_end|>)
    Eos,
    /// one of `stop_token_ids`
    Stop,
    /// max_tokens or max_seq_len reached
    Length,
}

impl Default for SamplingParams {
    fn default() -> Self {
     Self {
        temperature : 0.0,
        top_k : None,
        top_p : 1.0,
        ignore_eos : false,
        max_tokens : 1024,
        stop_token_ids : Vec::new(),
     }
    }
}

impl SamplingParams {
  pub fn is_greedy(&self) -> bool  {
    self.temperature <= 0.0 || self.top_k == Some(1)
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheHandle {
    pub id: u64,
    pub cached_len: usize,
}

#[derive(Debug)]
pub struct Req {
  pub uid: ReqId,
  pub input_ids: Vec<u32>,
  pub table_idx : usize,
  pub cached_len: usize,
  pub output_len : usize,
  pub sampling_params : SamplingParams,
  pub cache_handle : CacheHandle,
  pub device_len : usize,
  pub max_device_len : usize,
  pub chunked : bool,
  /// the session this turn belongs to (None = a one-shot request)
  pub session: Option<SessionId>,
  /// park the session when this turn ends instead of freeing its KV
  pub keep: bool,
}

impl Req {
    pub fn new(
        uid: ReqId,
        input_ids: Vec<u32>,
        table_idx: usize,
        cached_len: usize,
        output_len: usize,
        sampling_params: SamplingParams,
        cache_handle: CacheHandle,
    ) ->Self  {
        let device_len = input_ids.len();
        Self {
            uid,
            input_ids,
            table_idx,
            cached_len,
            output_len,
            sampling_params,
            cache_handle,
            device_len,
            max_device_len: device_len + output_len,
            chunked: false,
            session: None,
            keep: false,
        }
    }

    /// Key of this request's KV: its session, or itself if it has none.
    pub fn kv_id(&self) -> u64 {
        self.session.unwrap_or(self.uid)
    }

    pub fn as_chunk(mut self) ->Self {
     self.chunked = true;
     self
    }

    pub fn remain_len(&self) ->usize {
     self.max_device_len.saturating_sub(self.device_len)
    }

    pub fn extend_len(&self) ->usize {
       self.device_len - self.cached_len
    }

    pub fn complete_one(&mut self) {
        self.cached_len = self.device_len;
        self.device_len += 1;
    }

    pub fn append_host(&mut self, token: u32) {
        self.input_ids.push(token);
    }

    pub fn can_decode(&self) -> bool {
        !self.chunked && self.remain_len() > 0
    }

    pub fn out_of_budget(&self) -> bool {
        self.input_ids.len() >= self.max_device_len
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Prefill,
    Decode,
}

#[derive(Debug, Clone)]
pub struct BatchReq {
    pub uid : ReqId,
    /// Req::kv_id (the session for multi-turn requests)
    pub kv_id: u64,
    pub table_idx: usize,
    pub cached_len: usize,
    pub device_len: usize,
    pub chunked: bool,
    pub write_pos: Option<usize>,
    pub sampling_params: SamplingParams,
}

impl BatchReq {
    pub fn snapshot(req: &Req) -> Self {
      Self {
          uid: req.uid,
          kv_id: req.kv_id(),
          table_idx: req.table_idx,
          cached_len: req.cached_len,
          device_len: req.device_len,
          chunked: req.chunked,
          write_pos: req.can_decode().then_some(req.device_len),
          sampling_params: req.sampling_params.clone(),
      }
    }

    pub fn extend_len(&self) -> usize {
        self.device_len - self.cached_len
    }
}

#[derive(Debug, Clone)]
pub struct Batch {
    pub reqs: Vec<BatchReq>,
    pub phase: Phase,
    pub padded_size: usize,
}

impl Batch {
    pub fn size(&self) -> usize {
        self.reqs.len()
    }

    pub fn is_prefill(&self) -> bool {
        self.phase == Phase::Prefill
    }

    pub fn is_decode(&self) -> bool {
        self.phase == Phase::Decode
    }

    pub fn num_tokens(&self) ->usize {
        self.reqs.iter().map(BatchReq::extend_len).sum()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenWrite{
    pub table_idx: usize,
    pub start: usize,
    pub tokens: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageWrite {
    pub table_idx: usize,
    pub start: usize,
    pub slots: Vec<SlotId>,
}

#[derive(Debug, Clone)]
pub struct ForwardInput{
    pub batch: Batch,
    pub token_writes: Vec<TokenWrite>,
    pub page_writes: Vec<PageWrite>,
}

// ---- messages between the tokenizer side and the scheduler -------------------

#[derive(Debug, Clone)]
pub struct UserMsg {
    pub uid: ReqId,
    pub input_ids: Vec<u32>,
    pub sampling_params: SamplingParams,
    /// Some = first turn of a session (session id = uid)
    pub session: Option<SessionTurn>,
    /// a group member (OpenGroup): this many prompt tokens already have KV in
    /// the group's shared pages, so only the rest is prefilled
    pub prefix_kv: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionTurn {
    pub id: SessionId,
    /// park the session after this turn (true) or finish it (false)
    pub keep: bool,
}

/// Next turn of a parked session: `new_ids` (e.g. a tool result + the next
/// assistant header) are appended to everything the session has so far.
#[derive(Debug, Clone)]
pub struct ContinueMsg {
    pub uid: ReqId,
    pub session: SessionId,
    pub new_ids: Vec<u32>,
    pub sampling_params: SamplingParams,
    pub keep: bool,
}

/// What one engine's weight update did.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct WeightUpdate {
    pub version: u64,
    pub tensors: usize,
    pub bytes: u64,
    /// map + copy + sync, seconds
    pub secs: f64,
    /// SunLight: sessions whose KV crossed max_staleness. Native with
    /// RUSGLANG_STALE_KV=drop: tokens of KV dropped.
    pub stale_sessions: usize,
}

/// Engine counters since startup (benchmarks: what the GPU spent its time on).
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct EngineStats {
    /// tokens prefilled (new prompts, tool results, and recomputed KV)
    pub prefill_tokens: u64,
    pub prefill_batches: u64,
    /// tokens decoded (one per request per decode step)
    pub decode_tokens: u64,
    pub decode_batches: u64,
    /// turns that continued a parked session
    pub resumes: u64,
    /// KV those sessions had when they parked
    pub resume_kv_tokens: u64,
    /// of that, KV that was gone on resume and had to be prefilled again
    /// (evicted in native mode; dropped or stale in SunLight mode)
    pub recompute_tokens: u64,
    /// sessions parked right now
    pub parked: u64,
    /// GRPO groups opened, and prompt tokens members got from a group's
    /// shared pages instead of prefilling them again (prefill saved)
    pub groups: u64,
    pub group_prefix_tokens: u64,
    /// native: cached KV of the current weights evicted for room (memory
    /// pressure). 0 = every recompute came from weight updates (stale KV)
    pub pressure_evicted_tokens: u64,
}

/// A parked session as one engine holds it: everything it has said and heard,
/// and how much of that has KV. Moving it to another GPU's engine (SunLight
/// only: the KV itself is the daemon's) is export here, import there.
#[derive(Debug, Clone)]
pub struct ParkedSession {
    pub tokens: Vec<u32>,
    pub kv_len: usize,
}

#[derive(Debug, Clone)]
pub enum BackendMsg {
    Batch(Vec<BackendMsg>),
    /// GRPO: open `members` sessions sharing one prompt of `prompt_tokens`
    /// (SunLight: its whole pages are stored once). Replies how many prompt
    /// tokens are shared (0 = none: native mode, where the radix cache shares
    /// the prompt by itself).
    OpenGroup {
        prompt: SessionId,
        prompt_tokens: usize,
        members: Vec<SessionId>,
        reply: std::sync::mpsc::Sender<Result<usize, String>>,
    },
    /// In-place weight update: map another process's GPU buffer (CUDA IPC,
    /// `handle` + `offset` to the start of the weights), copy every tensor
    /// named in `manifest` (name, byte offset, bytes; bf16) over this model's
    /// copy, then tell SunLight the new version.
    UpdateWeights {
        handle: Vec<u8>,
        offset: u64,
        manifest: Vec<(String, u64, u64)>,
        version: u64,
        reply: std::sync::mpsc::Sender<Result<WeightUpdate, String>>,
    },
    /// hand a parked session over (None if it isn't parked here)
    Export(SessionId, std::sync::mpsc::Sender<Option<ParkedSession>>),
    /// take a parked session over from another engine
    Import(SessionId, ParkedSession),
    /// send the engine's counters back
    Stats(std::sync::mpsc::Sender<EngineStats>),
    User(UserMsg),
    Continue(ContinueMsg),
    /// a parked session is done: free its KV
    Close(SessionId),
    Abort(ReqId),
    Exit,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Reply {
    Token {
        uid: ReqId,
        token: u32,
        /// log softmax(logits / temperature)[token]
        logprob: f32,
        /// the weight version that sampled it
        version: u64,
        /// Some = this was the request's last token
        finish: Option<Finish>,
    },
    /// the request was not run (e.g. continuing a session that isn't parked)
    Dropped {
        uid: ReqId,
        reason: String,
    },
}

