//! Paged attention for full-attention layers:
//! - KvCache:       the GPU KV pool, one K and one V buffer per full-attn layer
//! - ForwardMeta:   per-batch inputs + indices in fixed buffers (shared by every layer)
//! - AttnBackend:   two FlashInfer workspaces used alternately (overlap-safe)
//! - AttentionLayer: qkv → q/k norm → RoPE → append KV → attention → o_proj

use std::iter::repeat_n;
use std::sync::Arc;

use kernels::cudarc::driver::{CudaSlice, CudaStream};
use kernels::{Attention, KvMeta, QkvLayout, bf16};

use crate::cache::{KvLayout, PAGE_SIZE, SlotId};
use crate::engine::request::Batch;
use crate::Result;
use crate::models::layers::{Gpu, Linear, Loader};

// ---- KV pool on the GPU ------------------------------------------------------

/// Layout per layer: [num_slots / PAGE_SIZE pages][PAGE_SIZE][num_kv_heads][head_dim]
/// (paged NHD). The same bytes read as [num_slots][kv_heads][head_dim], so a token
/// slot id s is page s / PAGE_SIZE, offset s % PAGE_SIZE.
/// Slot ids come from cache::SlotAllocator / the radix tree.
pub struct KvCache {
    layers: Vec<(CudaSlice<bf16>, CudaSlice<bf16>)>,
    pub num_slots: usize,
    pub layout: KvLayout,
    /// the memory belongs to someone else (SunLight's daemon): never free it
    borrowed: bool,
}

/// A KV pool allocated elsewhere (SunLight: `sl_attach`), laid out as
/// [pool_layer][page][PAGE_SIZE tokens], with pool layer 2l = layer l's K and
/// 2l+1 = its V. Each pool layer is exactly one of our per-layer buffers.
#[derive(Debug, Clone, Copy)]
pub struct KvPool {
    pub ptr: u64,
    pub pages: usize,
}

impl KvCache {
    /// `num_slots` is rounded down to whole pages.
    pub fn new(stream: &Arc<CudaStream>, layout: KvLayout, num_slots: usize) -> Result<Self> {
        let num_slots = num_slots / PAGE_SIZE * PAGE_SIZE;
        anyhow::ensure!(num_slots > 0, "KV pool smaller than one page");
        let n = num_slots * layout.num_kv_heads * layout.head_dim;
        let layers = (0..layout.num_layers)
            .map(|_| Ok((stream.alloc_zeros::<bf16>(n)?, stream.alloc_zeros::<bf16>(n)?)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { layers, num_slots, layout, borrowed: false })
    }

    /// Views into a pool someone else owns (see KvPool). Never freed by us.
    pub fn from_pool(stream: &Arc<CudaStream>, layout: KvLayout, pool: KvPool) -> Result<Self> {
        anyhow::ensure!(pool.ptr != 0 && pool.pages > 0, "empty KV pool");
        let num_slots = pool.pages * PAGE_SIZE;
        let n = num_slots * layout.num_kv_heads * layout.head_dim; // elements per pool layer
        let layer_bytes = (n * std::mem::size_of::<bf16>()) as u64;
        let view = |i: usize| unsafe { stream.upgrade_device_ptr::<bf16>(pool.ptr + i as u64 * layer_bytes, n) };
        let layers = (0..layout.num_layers).map(|l| (view(2 * l), view(2 * l + 1))).collect();
        Ok(Self { layers, num_slots, layout, borrowed: true })
    }

    /// `i` = index among FULL-attention layers (not the model layer index).
    pub fn layer_mut(&mut self, i: usize) -> (&mut CudaSlice<bf16>, &mut CudaSlice<bf16>) {
        let (k, v) = &mut self.layers[i];
        (k, v)
    }
}

impl Drop for KvCache {
    fn drop(&mut self) {
        if self.borrowed {
            for (k, v) in self.layers.drain(..) {
                k.leak();
                v.leak();
            }
        }
    }
}

// ---- per-batch metadata ------------------------------------------------------

/// Everything a forward pass reads besides weights and KV: the input token ids
/// and the paged-KV indices, shared by every layer.
///
/// The device buffers are allocated ONCE, sized for the largest batch, and
/// refilled every step (`fill`). Fixed addresses are what CUDA graphs need:
/// a captured graph replays kernels with the same pointers, so the inputs must
/// always live in the same place. Only the first `batch()` / `tokens()` entries
/// are meaningful for the current step.
pub struct ForwardMeta {
    pub is_prefill: bool,
    /// plan for CUDA-graph replay (FlashInfer then keeps the workspace layout
    /// fixed for a given batch size). Set by the runner.
    pub cuda_graph: bool,
    /// device-side paged-KV indices; kv.batch / kv.tokens = current sizes
    pub kv: KvMeta,
    /// [max_tokens] the batch's new token ids (the runner gathers them here)
    pub input_ids: CudaSlice<i32>,
    /// [max_batch] row of each request's last new token in the flat layout;
    /// gather these before the lm_head
    pub last_rows: CudaSlice<i32>,
    /// host copies the FlashInfer planner needs
    pub qo_indptr_h: Vec<i32>,
    pub kv_indptr_h: Vec<i32>,
    // host staging, reused every step
    indices_h: Vec<i32>,
    batch_idx_h: Vec<i32>,
    positions_h: Vec<i32>,
    last_rows_h: Vec<i32>,
    last_page_h: Vec<i32>,
}

impl ForwardMeta {
    /// `max_kv` = max total KV PAGES one batch can reference (sum of pages per request).
    pub fn new(stream: &Arc<CudaStream>, max_tokens: usize, max_batch: usize, max_kv: usize) -> Result<Self> {
        let kv = KvMeta {
            batch: 0,
            tokens: 0,
            qo_indptr: stream.alloc_zeros(max_batch + 1)?,
            kv_indptr: stream.alloc_zeros(max_batch + 1)?,
            kv_indices: stream.alloc_zeros(max_kv)?,
            last_page_len: stream.alloc_zeros(max_batch)?,
            batch_indices: stream.alloc_zeros(max_tokens)?,
            positions: stream.alloc_zeros(max_tokens)?,
        };
        Ok(Self {
            is_prefill: false,
            cuda_graph: false,
            kv,
            input_ids: stream.alloc_zeros(max_tokens)?,
            last_rows: stream.alloc_zeros(max_batch)?,
            qo_indptr_h: Vec::with_capacity(max_batch + 1),
            kv_indptr_h: Vec::with_capacity(max_batch + 1),
            indices_h: Vec::new(),
            batch_idx_h: Vec::with_capacity(max_tokens),
            positions_h: Vec::with_capacity(max_tokens),
            last_rows_h: Vec::with_capacity(max_batch),
            last_page_h: Vec::with_capacity(max_batch),
        })
    }

    pub fn tokens(&self) -> usize {
        self.kv.tokens
    }

    pub fn batch(&self) -> usize {
        self.kv.batch
    }

    /// Fill the indices for `batch` (input_ids are filled by the runner).
    /// `page_table[row]` is the host mirror of a request's slot list; it already
    /// includes the slots for this batch's new tokens. Slots come in whole pages
    /// (positions [k*P, k*P+P) share page k), so FlashInfer gets one page id per
    /// PAGE_SIZE positions plus how full the last page is.
    ///
    /// Prefill and decode use the same layout; decode just has extend_len == 1.
    pub fn fill(&mut self, stream: &Arc<CudaStream>, batch: &Batch, page_table: &[Vec<SlotId>]) -> Result<()> {
        let n = batch.reqs.len();
        let (qo, kvp) = (&mut self.qo_indptr_h, &mut self.kv_indptr_h);
        qo.clear();
        kvp.clear();
        qo.push(0);
        kvp.push(0);
        self.indices_h.clear();
        self.batch_idx_h.clear();
        self.positions_h.clear();
        self.last_rows_h.clear();
        self.last_page_h.clear();

        for (i, r) in batch.reqs.iter().enumerate() {
            let row = &page_table[r.table_idx];
            assert!(row.len() >= r.device_len, "page table row {} has {} slots, need {}", r.table_idx, row.len(), r.device_len);
            self.indices_h.extend(row[..r.device_len].iter().step_by(PAGE_SIZE).map(|&s| (s as usize / PAGE_SIZE) as i32));
            let pages = r.device_len.div_ceil(PAGE_SIZE);
            self.last_page_h.push((r.device_len - (pages - 1) * PAGE_SIZE) as i32);
            let ext = r.extend_len();
            let q_end = qo[i] + ext as i32;
            qo.push(q_end);
            kvp.push(kvp[i] + pages as i32);
            self.batch_idx_h.extend(repeat_n(i as i32, ext));
            self.positions_h.extend(r.cached_len as i32..r.device_len as i32);
            self.last_rows_h.push(q_end - 1);
        }
        let tokens = self.positions_h.len();
        assert!(tokens <= self.input_ids.len() && n <= self.last_rows.len(), "batch exceeds ForwardMeta capacity");
        assert!(self.indices_h.len() <= self.kv.kv_indices.len(), "kv_indices capacity exceeded");

        // copy each host array into the front of its fixed device buffer
        fn put(s: &Arc<CudaStream>, src: &[i32], dst: &mut CudaSlice<i32>) -> Result<()> {
            if !src.is_empty() {
                s.memcpy_htod(src, &mut dst.slice_mut(..src.len()))?;
            }
            Ok(())
        }
        put(stream, &self.qo_indptr_h, &mut self.kv.qo_indptr)?;
        put(stream, &self.kv_indptr_h, &mut self.kv.kv_indptr)?;
        put(stream, &self.indices_h, &mut self.kv.kv_indices)?;
        put(stream, &self.batch_idx_h, &mut self.kv.batch_indices)?;
        put(stream, &self.positions_h, &mut self.kv.positions)?;
        put(stream, &self.last_rows_h, &mut self.last_rows)?;
        put(stream, &self.last_page_h, &mut self.kv.last_page_len)?;

        self.is_prefill = batch.is_prefill();
        self.kv.batch = n;
        self.kv.tokens = tokens;
        Ok(())
    }
}

// ---- FlashInfer backend ------------------------------------------------------

/// Two workspaces used alternately: while batch N runs on the GPU, the CPU
/// plans batch N+1 into the other one (FlashInfer's plan writes a pinned host
/// buffer + async copy, so one buffer can't serve two in-flight batches).
pub struct AttnBackend {
    slots: [Attention; 2],
    cur: usize,
}

impl AttnBackend {
    pub fn new(stream: Arc<CudaStream>, layout: QkvLayout) -> Result<Self> {
        Ok(Self {
            slots: [Attention::new(stream.clone(), layout)?, Attention::new(stream, layout)?],
            cur: 0,
        })
    }

    /// Plan once per batch, before running any layer. Returns which of the two
    /// workspaces this batch uses (a CUDA graph is captured per workspace).
    pub fn plan(&mut self, meta: &mut ForwardMeta) -> Result<usize> {
        self.cur ^= 1;
        let a = &mut self.slots[self.cur];
        if meta.is_prefill {
            a.plan_prefill(&mut meta.qo_indptr_h, &mut meta.kv_indptr_h, meta.cuda_graph)?;
        } else {
            a.plan_decode(&mut meta.kv_indptr_h, meta.cuda_graph)?;
        }
        Ok(self.cur)
    }

    pub fn current(&self) -> &Attention {
        &self.slots[self.cur]
    }
}

// ---- the layer ---------------------------------------------------------------

pub enum QkNorm {
    None,
    /// Qwen3 / Qwen3.5: RMSNorm over each head (weight [head_dim])
    PerHead { q: CudaSlice<bf16>, k: CudaSlice<bf16> },
    /// OLMoE: RMSNorm over the whole projection (weight [n_heads*head_dim])
    Full { q: CudaSlice<bf16>, k: CudaSlice<bf16> },
}

#[derive(Debug, Clone, Copy)]
pub struct RopeConfig {
    pub rotary_dim: usize,
    pub theta: f32,
}

/// Scratch buffers sized for the max tokens per batch; owned by the model and
/// reused by every layer.
pub struct AttnBuffers {
    pub qkv: CudaSlice<bf16>, // [max_tokens, (nq + 2nk) * hd]
    pub o: CudaSlice<bf16>,   // [max_tokens, nq * hd]
}

impl AttnBuffers {
    pub fn new(stream: &Arc<CudaStream>, l: QkvLayout, max_tokens: usize) -> Result<Self> {
        Ok(Self {
            qkv: stream.alloc_zeros(max_tokens * l.row_stride())?,
            o: stream.alloc_zeros(max_tokens * l.num_q_heads * l.head_dim)?,
        })
    }
}

pub struct AttentionLayer {
    pub qkv: Linear,
    pub o_proj: Linear,
    pub qk_norm: QkNorm,
    pub layout: QkvLayout,
    pub rope: RopeConfig,
    pub norm_eps: f32,
    /// which KvCache layer this is (index among full-attn layers)
    pub kv_layer: usize,
}

impl AttentionLayer {
    /// Standard HF names under `prefix` (e.g. "model.layers.3.self_attn"):
    /// q_proj, k_proj, v_proj, o_proj, optional q_norm / k_norm.
    pub fn load(
        l: &Loader,
        prefix: &str,
        hidden: usize,
        layout: QkvLayout,
        rope: RopeConfig,
        norm_eps: f32,
        kv_layer: usize,
    ) -> Result<Self> {
        let (nq, nk, hd) = (layout.num_q_heads, layout.num_kv_heads, layout.head_dim);
        let qkv = Linear::load_fused(
            l,
            &[&format!("{prefix}.q_proj"), &format!("{prefix}.k_proj"), &format!("{prefix}.v_proj")],
            &[nq * hd, nk * hd, nk * hd],
            hidden,
        )?;
        let o_proj = Linear::load(l, &format!("{prefix}.o_proj"), hidden, nq * hd)?;

        let qn = format!("{prefix}.q_norm.weight");
        let kn = format!("{prefix}.k_norm.weight");
        let qk_norm = if !l.contains(&qn) {
            QkNorm::None
        } else if l.weights.get(&qn)?.shape == [hd] {
            QkNorm::PerHead { q: l.load(&qn, &[hd])?, k: l.load(&kn, &[hd])? }
        } else {
            QkNorm::Full { q: l.load(&qn, &[nq * hd])?, k: l.load(&kn, &[nk * hd])? }
        };
        Ok(Self { qkv, o_proj, qk_norm, layout, rope, norm_eps, kv_layer })
    }

    /// x: normed hidden [tokens, H] → out: [tokens, H] (before the residual add).
    pub fn forward(
        &self,
        gpu: &Gpu,
        backend: &AttnBackend,
        kv: &mut KvCache,
        meta: &ForwardMeta,
        x: &CudaSlice<bf16>,
        bufs: &mut AttnBuffers,
        out: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        let t = meta.tokens();
        let l = self.layout;

        // 1. fused q|k|v projection
        self.qkv.forward(gpu, x, &mut bufs.qkv, t)?;

        // 2. q/k norm (in place inside qkv)
        match &self.qk_norm {
            QkNorm::None => {}
            QkNorm::PerHead { q, k } => {
                gpu.ops.qk_rmsnorm(&mut bufs.qkv, q, t, l, false, self.norm_eps)?;
                gpu.ops.qk_rmsnorm(&mut bufs.qkv, k, t, l, true, self.norm_eps)?;
            }
            QkNorm::Full { q, k } => {
                gpu.ops.qk_rmsnorm_full(&mut bufs.qkv, q, t, l, false, self.norm_eps)?;
                gpu.ops.qk_rmsnorm_full(&mut bufs.qkv, k, t, l, true, self.norm_eps)?;
            }
        }

        // 3. RoPE on q and k (in place)
        gpu.ops.rope(&mut bufs.qkv, &meta.kv.positions, t, l, self.rope.rotary_dim, self.rope.theta)?;

        // 4. write this step's K/V into the pool, 5. attend
        let (k_cache, v_cache) = kv.layer_mut(self.kv_layer);
        gpu.ops.append_kv(k_cache, v_cache, &bufs.qkv, &meta.kv, l)?;
        let attn = backend.current();
        if meta.is_prefill {
            attn.run_prefill(&bufs.qkv, k_cache, v_cache, &meta.kv, &mut bufs.o)?;
        } else {
            attn.run_decode(&bufs.qkv, k_cache, v_cache, &meta.kv, &mut bufs.o)?;
        }

        // 6. output projection
        self.o_proj.forward(gpu, &bufs.o, out, t)
    }
}
