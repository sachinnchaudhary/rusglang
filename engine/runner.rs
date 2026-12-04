use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use kernels::bf16;  
use kernels::cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
use kernels::cudarc::driver::{CudaEvent, CudaGraph, CudaSlice, CudaStream, PinnedHostSlice};

use crate::cache::{PAGE_SIZE, SlotId};
use crate::engine::request::{Batch, BatchReq, ForwardInput, PageWrite, Phase, SamplingParams, TokenWrite};
use crate::engine::scheduler::Runner;  
use crate::models::attention::ForwardMeta;
use crate::models::layers::Gpu;  
use crate::Result;
use crate::models::Model;  

const IN_FLIGHT: usize = 2;  

struct OutSlot {
    dev: CudaSlice<i32>,
    host: PinnedHostSlice<i32>,
    /// the sampled tokens' log-probabilities (RL's behavior policy)
    lp_dev: CudaSlice<f32>,
    lp_host: PinnedHostSlice<f32>,
}

pub struct StepHandle {
    slot: usize,  
    n: usize,  
    done: CudaEvent,  
 }

pub struct ModelRunner<M: Model> {  
    gpu: Gpu,  
    model: M,  
    page_table: Vec<Vec<SlotId>>,  
    token_table: CudaSlice<i32>,  
    stride: usize,  
    max_batch: usize,  
    // ---- fixed per-step buffers (allocated once; same addresses every step) ----
    meta: ForwardMeta,             // input ids + paged-KV indices
    gather_idx: CudaSlice<i32>,    // [max_tokens] token-table index of each new token
    scatter_idx: CudaSlice<i32>,   // [max_batch]  where each output token goes (-1 = skip)
    gather_h: Vec<i32>,            // host staging for the two above
    scatter_h: Vec<i32>,
    sampler: Sampler,
    /// per-request temperature and the sampled tokens' log-probabilities
    lp_temp: CudaSlice<f32>,
    lp_out: CudaSlice<f32>,
    lp_temp_h: Vec<f32>,
    graphs: DecodeGraphs,
    /// table row + KV slot that padding requests point at (never handed out)
    dummy_row: usize,
    d2h: Arc<CudaStream>,  
    outs: Vec<OutSlot>,  
    next_slot: usize,   
}

impl <M: Model> ModelRunner<M> {  
 /// `max_tokens` = most new tokens in one batch (>= max_extend_tokens).
 /// The LAST table row is reserved for padding requests, and `pad_slot` (the first
 /// slot of a page nobody else uses) is where their KV goes. Native mode: the
 /// pool's last page; SunLight mode: the page of a small pad session.
 /// `cuda_graph_max_bs` = largest decode batch to capture (0 = no CUDA graphs).
 pub fn new(gpu: Gpu, model: M, table_rows: usize, max_seq_len: usize, max_batch: usize, max_tokens: usize, cuda_graph_max_bs: usize, pad_slot: SlotId) -> Result<Self> { 
    let s = gpu.stream.clone();  
    let ctx = s.context().clone();  
    let vocab = model.config().vocab_size;  
    let max_tokens = max_tokens.max(max_batch);
    // a batch references at most max_batch requests x max_seq_len/PAGE_SIZE pages each
    let meta = ForwardMeta::new(&s, max_tokens, max_batch, max_batch * max_seq_len.div_ceil(PAGE_SIZE))?;

    let token_table = s.alloc_zeros::<i32>(table_rows * max_seq_len)?;  
    let sampler = Sampler::new(&s, max_batch, vocab)?;  
    let d2h = ctx.new_stream()?;  
    let mut outs = Vec::with_capacity(IN_FLIGHT);  
    for _ in 0..IN_FLIGHT {  
        outs.push(OutSlot { 
            dev: s.alloc_zeros::<i32>(max_batch)?,  
            host: unsafe {ctx.alloc_pinned::<i32>(max_batch)? },
            lp_dev: s.alloc_zeros::<f32>(max_batch)?,
            lp_host: unsafe { ctx.alloc_pinned::<f32>(max_batch)? },
        });  
    }
    let dummy_row = table_rows - 1;
    let mut page_table = vec![Vec::new(); table_rows];
    assert!(pad_slot as usize % PAGE_SIZE == 0, "pad_slot must start a page");
    page_table[dummy_row] = vec![pad_slot];
    let mut runner = Self {  
        gpu, 
        model, 
        page_table,  
        token_table, 
        stride: max_seq_len,  
        max_batch, 
        meta,
        gather_idx: s.alloc_zeros(max_tokens)?,
        scatter_idx: s.alloc_zeros(max_batch)?,
        gather_h: Vec::with_capacity(max_tokens),
        scatter_h: Vec::with_capacity(max_batch),
        sampler,
        lp_temp: s.alloc_zeros(max_batch)?,
        lp_out: s.alloc_zeros(max_batch)?,
        lp_temp_h: Vec::with_capacity(max_batch),
        graphs: DecodeGraphs::default(),
        dummy_row,
        d2h,
        outs,
        next_slot: 0,
    };
    if cuda_graph_max_bs > 0 {
        runner.capture_graphs(cuda_graph_max_bs.min(max_batch))?;
    }
    Ok(runner)
 }

  /// A request that does nothing useful: 1 token at position 0 of the dummy
  /// row, KV written to the dummy page, output discarded (write_pos = None).
  fn dummy_req(&self) -> BatchReq {
    BatchReq {
        uid: u64::MAX,
        kv_id: u64::MAX,
        table_idx: self.dummy_row,
        cached_len: 0,
        device_len: 1,
        chunked: false,
        write_pos: None,
        sampling_params: SamplingParams::default(),
    }
  }

  /// `batch` plus dummy requests up to `size` (decode only).
  fn padded(&self, batch: &Batch, size: usize) -> Batch {
    let mut reqs = batch.reqs.clone();
    reqs.resize(size, self.dummy_req());
    Batch { reqs, phase: Phase::Decode, padded_size: size }
  }

  /// Capture one decode graph per (batch size, attention workspace).
  /// Batch sizes follow mini-sglang: 1, 2, 4, then every multiple of 8.
  fn capture_graphs(&mut self, max_bs: usize) -> Result<()> {
    let t0 = Instant::now();
    let s = self.gpu.stream.clone();
    let sizes: Vec<usize> = [1, 2, 4].into_iter().chain((8..=max_bs).step_by(8)).filter(|&b| b <= max_bs).collect();
    for &bs in &sizes {
        let batch = Batch { reqs: vec![self.dummy_req(); bs], phase: Phase::Decode, padded_size: bs };
        self.meta.cuda_graph = true;
        self.meta.fill(&s, &batch, &self.page_table)?;
        // plan() alternates workspaces, so two rounds capture both
        for _ in 0..2 {
            let slot = self.model.plan(&mut self.meta)?;
            // warm-up: lazy kernel loading / cuBLAS heuristics must not happen during capture
            self.model.run(&self.gpu, &self.meta)?;
            s.synchronize()?;
            s.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let res = self.model.run(&self.gpu, &self.meta);
            let graph = s.end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?;
            res?;
            let graph = graph.ok_or_else(|| anyhow::anyhow!("empty CUDA graph for batch size {bs}"))?;
            self.graphs.graphs.insert((bs, slot), graph);
        }
    }
    s.synchronize()?;
    self.meta.cuda_graph = false;
    println!("captured {} CUDA graphs (decode batch sizes {:?}) in {:.1}s", self.graphs.graphs.len(), sizes, t0.elapsed().as_secs_f32());
    self.graphs.sizes = sizes;
    Ok(())
  }
  pub fn model(&self) -> &M {  
    &self.model
  }
  
  fn apply_page_writes(&mut self, writes: &[PageWrite]) {  
    for w in writes { 
        let row = &mut self.page_table[w.table_idx];  
        let end = w.start + w.slots.len();  
        if row.len() < end { 
            row.resize(end, 0);  
        }
        row[w.start..end].copy_from_slice(&w.slots);  
     }
  }
  fn apply_token_writes(&mut self, writes: &[TokenWrite]) -> Result<()> {  
    let s = &self.gpu.stream;  
    for w in writes {  
        assert!(w.start + w.tokens.len() <= self.stride, "token write past max_seq_len");
        let off = w.table_idx * self.stride + w.start;  
        let v: Vec<i32> = w.tokens.iter().map(|&t| t as i32).collect();  
        let mut dst = self.token_table.slice_mut(off..off + v.len());  
        s.memcpy_htod(&v, &mut dst)?;  
    }
    Ok(())
  }
  fn try_launch(&mut self, input: &ForwardInput) -> Result<StepHandle> {  
    let batch = &input.batch;  
    let (t, b) = (batch.num_tokens(), batch.size());  
    assert!(b <= self.max_batch, "batch larger than max_batch");
    let stride = self.stride;  
    let s = self.gpu.stream.clone();  

    self.apply_page_writes(&input.page_writes);  
    self.apply_token_writes(&input.token_writes)?;
    
    // ---- decode batches with a captured size run as a CUDA graph, padded up to that size ----
    let graph_bs = if batch.is_decode() { self.graphs.bucket(b) } else { None };
    let padded;
    let fwd = match graph_bs {
        Some(p) if p > b => {
            padded = self.padded(batch, p);
            &padded
        }
        _ => batch,
    };
    let t = if graph_bs.is_some() { fwd.num_tokens() } else { t };

    // ---- paged-KV indices + positions into the fixed meta buffers ----
    self.meta.cuda_graph = graph_bs.is_some();
    self.meta.fill(&s, fwd, &self.page_table)?;

    // ---- input ids: gather [cached_len, device_len) of every row from the token table ----
    self.gather_h.clear();
    self.gather_h.extend(fwd.reqs.iter().flat_map(|r| (r.cached_len..r.device_len).map(move |p| (r.table_idx * stride + p) as i32)));
    s.memcpy_htod(&self.gather_h, &mut self.gather_idx.slice_mut(..t))?;
    self.gpu.ops.gather_i32(&mut self.meta.input_ids, &self.token_table, &self.gather_idx, t)?;

    // ---- forward: plan on the CPU, then all GPU work (replayed from a graph when we have one) ----
    let slot = self.model.plan(&mut self.meta)?;
    match graph_bs {
        Some(p) => self.graphs.graphs[&(p, slot)].launch()?,
        None => self.model.run(&self.gpu, &self.meta)?,
    }

    let all_greedy = batch.reqs.iter().all(|r| r.sampling_params.is_greedy());  
    let vocab = self.model.config().vocab_size;  
    let tokens: &CudaSlice<i32> = if all_greedy { 
        self.model.next_tokens() 
    } else {  
        self.sampler.sample(&self.gpu, batch, self.model.logits(), vocab)?  
    };  
    self.scatter_h.clear();
    self.scatter_h.extend(batch.reqs.iter().map(|r| match r.write_pos {
        Some(p) => {
            assert!(p < stride, "write_pos past max_seq_len");
            (r.table_idx * stride + p) as i32
        }
        None => -1,
    }));
    s.memcpy_htod(&self.scatter_h, &mut self.scatter_idx.slice_mut(..b))?;
    self.gpu.ops.scatter_i32(&mut self.token_table, &self.scatter_idx, tokens, b)?;

    // each sampled token's log-probability, under the temperature it was
    // sampled at (greedy: 1). One pass over the logits, outside the graphs.
    self.lp_temp_h.clear();
    self.lp_temp_h.extend(batch.reqs.iter().map(|r| if r.sampling_params.is_greedy() { 1.0 } else { r.sampling_params.temperature }));
    s.memcpy_htod(&self.lp_temp_h, &mut self.lp_temp.slice_mut(..b))?;
    self.gpu.ops.token_logprob(&mut self.lp_out, self.model.logits(), tokens, &self.lp_temp, b, vocab)?;

    let slot = self.next_slot;  
    self.next_slot = (slot + 1) % IN_FLIGHT;  
    let out = &mut self.outs[slot];  
    s.memcpy_dtod(&tokens.slice(..b), &mut out.dev.slice_mut(..b))?;
    s.memcpy_dtod(&self.lp_out.slice(..b), &mut out.lp_dev.slice_mut(..b))?;
    let ready = s.record_event(None)?;
    self.d2h.wait(&ready)?;
    self.d2h.memcpy_dtoh(&out.dev, &mut out.host)?;
    self.d2h.memcpy_dtoh(&out.lp_dev, &mut out.lp_host)?;  
    let done = self.d2h.record_event(None)?;  
    
    Ok(StepHandle {slot, n: b, done})  
  }
}

impl<M: Model> Runner for ModelRunner<M> {
    type Handle = StepHandle;

    fn padded_size(&self, batch: &Batch) -> usize {
        let graph = if batch.is_decode() { self.graphs.bucket(batch.size()) } else { None };
        graph.unwrap_or(batch.size())
    }

    fn launch(&mut self, input: &ForwardInput) -> StepHandle {
        self.try_launch(input).unwrap_or_else(|e| panic!("forward failed: {e:?}"))
    }

    fn update_weights(&mut self, handle: &[u8], offset: u64, manifest: &[(String, u64, u64)]) -> anyhow::Result<(usize, u64)> {
        use kernels::cudarc::driver::sys as cu;
        anyhow::ensure!(handle.len() == 64, "a CUDA IPC handle is 64 bytes, got {}", handle.len());
        let mut h = cu::CUipcMemHandle_st { reserved: [0; 64] };
        for (d, &b) in h.reserved.iter_mut().zip(handle) {
            *d = b as _;
        }
        let src: std::collections::HashMap<&str, (u64, u64)> = manifest.iter().map(|(n, o, b)| (n.as_str(), (*o, *b))).collect();
        let dests = self.model.weight_dests();
        // check everything before touching a byte: a partial update would
        // leave a model that is neither the old one nor the new one
        let missing: Vec<&str> = dests.iter().filter(|d| !src.contains_key(d.name.as_str())).map(|d| d.name.as_str()).take(5).collect();
        anyhow::ensure!(missing.is_empty(), "the update has no {} (and maybe more)", missing.join(", "));
        for d in dests {
            let (_, bytes) = src[d.name.as_str()];
            anyhow::ensure!(bytes as usize == d.bytes, "{}: {} bytes in the update, {} here", d.name, bytes, d.bytes);
        }
        self.gpu.stream.context().bind_to_thread()?;
        let mut base: cu::CUdeviceptr = 0;
        // lazy peer access: the trainer's buffer may live on another GPU (NVLink)
        let r = unsafe { cu::cuIpcOpenMemHandle_v2(&mut base, h, 1) };
        anyhow::ensure!(r == cu::CUresult::CUDA_SUCCESS, "cuIpcOpenMemHandle failed: {r:?}");
        let stream = self.gpu.stream.cu_stream();
        let mut copied = 0u64;
        let mut result = Ok(());
        for d in dests {
            let (off, bytes) = src[d.name.as_str()];
            let r = unsafe { cu::cuMemcpyDtoDAsync_v2(d.ptr, base + offset + off, bytes as usize, stream) };
            if r != cu::CUresult::CUDA_SUCCESS {
                result = Err(anyhow::anyhow!("copy of {} failed: {r:?}", d.name));
                break;
            }
            copied += bytes;
        }
        // the copies must land before the buffer is unmapped (and before the
        // trainer may change it again)
        let r = unsafe { cu::cuStreamSynchronize(stream) };
        let close = unsafe { cu::cuIpcCloseMemHandle(base) };
        result?;
        anyhow::ensure!(r == cu::CUresult::CUDA_SUCCESS, "sync after the weight copy failed: {r:?}");
        anyhow::ensure!(close == cu::CUresult::CUDA_SUCCESS, "cuIpcCloseMemHandle failed: {close:?}");
        Ok((dests.len(), copied))
    }

    fn wait(&mut self, h: StepHandle) -> (Vec<u32>, Vec<f32>) {
        h.done.synchronize().expect("d2h sync failed");
        let out = &self.outs[h.slot];
        let host = out.host.as_slice().expect("pinned read failed");
        let lps = out.lp_host.as_slice().expect("pinned read failed");
        (host[..h.n].iter().map(|&x| x as u32).collect(), lps[..h.n].to_vec())
    }
}


/// Captured decode graphs. Key = (batch size, attention workspace slot).
#[derive(Default)]
struct DecodeGraphs {
    sizes: Vec<usize>, // ascending
    graphs: HashMap<(usize, usize), CudaGraph>,
}

impl DecodeGraphs {
    /// Smallest captured batch size that fits `b` requests.
    fn bucket(&self, b: usize) -> Option<usize> {
        self.sizes.iter().copied().find(|&s| s >= b)
    }
}

struct Sampler {  
    logits_f: CudaSlice<f32>,  
    probs: CudaSlice<f32>,  
    out: CudaSlice<i32>,  
    valid: CudaSlice<u8>,  // FlashInfer writes a per-row "sample ok" flag here (must not be null)
    temp: CudaSlice<f32>,  // [max_batch] per-request params, refilled each step
    top_k: CudaSlice<i32>,
    top_p: CudaSlice<f32>,
    seed: u64, 
    step: u64,  
}

impl Sampler { 
    fn new(s: &Arc<CudaStream>, max_batch: usize, vocab: usize) -> Result<Self> {  
        Ok(Self { 
            logits_f: s.alloc_zeros(max_batch * vocab)?,  
            probs: s.alloc_zeros(max_batch * vocab)?,  
            out: s.alloc_zeros(max_batch)?,  
            valid: s.alloc_zeros(max_batch)?,
            temp: s.alloc_zeros(max_batch)?,
            top_k: s.alloc_zeros(max_batch)?,
            top_p: s.alloc_zeros(max_batch)?,
            seed: 0x5eed_1234_abcd_0001,  
            step: 0,  
        })
    }

    fn sample(&mut self, gpu: &Gpu, batch: &Batch, logits: &CudaSlice<bf16>, vocab:usize) -> Result<&CudaSlice<i32>> {  
        let b = batch.size();  
        let (mut temp, mut top_k, mut top_p) = (Vec::with_capacity(b), Vec::with_capacity(b), Vec::with_capacity(b));  
        for r in &batch.reqs {  
            let p = &r.sampling_params;  
            if p.is_greedy() {  
                temp.push(1.0f32);
                top_k.push(1i32);
                top_p.push(1.0f32);
            }
            else {  
                temp.push(p.temperature);  
                top_k.push(p.top_k.map_or(vocab, |k| k.clamp(1, vocab)) as i32);  
                top_p.push(if p.top_p > 0.0 && p.top_p <= 1.0 { p.top_p} else {1.0});  
            }
        }
        let s = &gpu.stream;  
        s.memcpy_htod(&temp, &mut self.temp.slice_mut(..b))?;
        s.memcpy_htod(&top_k, &mut self.top_k.slice_mut(..b))?;
        s.memcpy_htod(&top_p, &mut self.top_p.slice_mut(..b))?;

        self.step += 1;  
        let mut z = self.seed.wrapping_add(self.step.wrapping_mul(0x9E37_79B9_7F4A_7C15));  
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);  
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB); 
        let seed = z ^ (z >> 31);  

        gpu.ops.sample(
            &mut self.out, &mut self.valid, logits, &mut self.logits_f, &mut self.probs, 
            &self.temp, &self.top_k, &self.top_p, b, vocab, seed, 0,
        )?; 
        Ok(&self.out)
    }
}

