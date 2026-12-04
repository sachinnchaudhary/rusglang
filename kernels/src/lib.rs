//! GPU ops for rusglang: FlashInfer (attention, norm, rope, kv append,
//! activation, sampling) + small kernels of our own (embedding, argmax,
//! i32 gather/scatter for the token table).
//! All launches go on the caller's cudarc stream.

use std::ffi::{CStr, c_char, c_void};
use std::sync::Arc;

pub use cudarc;
pub use half::bf16;

/// Tokens per KV page. The pool is [pages][PAGE_SIZE][kv_heads][head_dim], so
/// token slot s lives in page s / PAGE_SIZE at offset s % PAGE_SIZE.
pub const PAGE_SIZE: usize = 16;

use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DevicePtrMut};

// ---- raw FFI -----------------------------------------------------------------

#[repr(C)]
struct AttnStateRaw {
    _opaque: [u8; 0],
}

type Stream = *mut c_void;
type P = *mut c_void; // device pointer as seen by C (we only pass them through)

unsafe extern "C" {
    fn rg_last_error() -> *const c_char;
    fn rg_attn_create(nq: u32, nk: u32, hd: u32, page_size: u32, float_ws: usize, int_ws: usize) -> *mut AttnStateRaw;
    fn rg_attn_destroy(s: *mut AttnStateRaw);

    fn rg_prefill_plan(s: *mut AttnStateRaw, qo_h: *mut i32, kv_h: *mut i32, batch: u32, total_q: u32, graph: bool, st: Stream) -> i32;
    fn rg_prefill_run(s: *mut AttnStateRaw, q: P, q_stride_n: u32, k: P, v: P, qo_indptr: P, kv_indptr: P, kv_indices: P, last: P, o: P, batch: u32, causal: bool, st: Stream) -> i32;
    fn rg_decode_plan(s: *mut AttnStateRaw, kv_h: *mut i32, batch: u32, graph: bool, st: Stream) -> i32;
    fn rg_decode_run(s: *mut AttnStateRaw, q: P, q_stride_n: u32, k: P, v: P, kv_indptr: P, kv_indices: P, last: P, o: P, batch: u32, st: Stream) -> i32;

    fn rg_rmsnorm(x: P, w: P, out: P, rows: u32, d: u32, x_stride: u32, out_stride: u32, eps: f32, st: Stream) -> i32;
    fn rg_qk_rmsnorm(x: P, w: P, tokens: u32, heads: u32, d: u32, stride_n: u32, stride_h: u32, eps: f32, st: Stream) -> i32;
    fn rg_fused_add_rmsnorm(x: P, residual: P, w: P, rows: u32, d: u32, eps: f32, st: Stream) -> i32;
    fn rg_rope(q: P, k: P, pos: P, tokens: u32, nq: u32, nk: u32, rotary_dim: u32, head_dim: u32, q_stride_n: u32, k_stride_n: u32, theta: f32, st: Stream) -> i32;
    fn rg_append_kv(k_cache: P, v_cache: P, nk: u32, hd: u32, page_size: u32, kv_indptr: P, kv_indices: P, last: P, batch: u32, k: P, v: P, kv_stride_n: u32, batch_indices: P, positions: P, tokens: u32, st: Stream) -> i32;
    fn rg_silu_and_mul(out: P, gate_up: P, tokens: u32, d: u32, st: Stream) -> i32;
    fn rg_embedding(out: P, table: P, ids: P, tokens: u32, hidden: u32, st: Stream) -> i32;
    fn rg_argmax(out: P, logits: P, batch: u32, vocab: u32, st: Stream) -> i32;
    fn rg_token_logprob(out: P, logits: P, ids: P, temperature: P, batch: u32, vocab: u32, st: Stream) -> i32;
    fn rg_gather_i32(out: P, table: P, idx: P, n: u32, st: Stream) -> i32;
    fn rg_scatter_i32(table: P, idx: P, src: P, n: u32, st: Stream) -> i32;
    fn rg_sample(out: P, valid: P, logits: P, logits_f: P, probs: P, temperature: P, top_k: P, top_p: P, batch: u32, vocab: u32, seed: u64, offset: u64, st: Stream) -> i32;
}

// ---- errors ------------------------------------------------------------------

pub use anyhow::Result;

/// Every C entry point returns 0 or an error code (see RG_TRY in common.cuh).
fn check(code: i32) -> Result<()> {
    if code != 0 {
        let msg = unsafe { CStr::from_ptr(rg_last_error()) }.to_string_lossy();
        anyhow::bail!("kernel error {code}: {msg}");
    }
    Ok(())
}

/// Device pointer of a slice plus `offset` elements (for views into qkv etc.).
macro_rules! dptr {
    ($slice:expr, $stream:expr) => {
        dptr!($slice, $stream, 0)
    };
    ($slice:expr, $stream:expr, $off:expr) => {{
        let (p, guard) = $slice.device_ptr($stream);
        ((p as usize + $off * std::mem::size_of_val(&0u16)) as P, guard)
    }};
}
macro_rules! dptr_mut {
    ($slice:expr, $stream:expr) => {
        dptr_mut!($slice, $stream, 0)
    };
    ($slice:expr, $stream:expr, $off:expr) => {{
        let (p, guard) = $slice.device_ptr_mut($stream);
        ((p as usize + $off * std::mem::size_of_val(&0u16)) as P, guard)
    }};
}

// ---- layouts -----------------------------------------------------------------

/// Where q, k, v sit inside one token row of the fused qkv GEMM output.
#[derive(Debug, Clone, Copy)]
pub struct QkvLayout {
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
}

impl QkvLayout {
    pub fn row_stride(&self) -> usize {
        (self.num_q_heads + 2 * self.num_kv_heads) * self.head_dim
    }
    pub fn k_offset(&self) -> usize {
        self.num_q_heads * self.head_dim
    }
    pub fn v_offset(&self) -> usize {
        (self.num_q_heads + self.num_kv_heads) * self.head_dim
    }
}

/// Paged-KV metadata for one batch, on device. Built once per batch by the
/// runner and shared by every layer. kv_indices are page ids (PAGE_SIZE tokens each).
pub struct KvMeta {
    pub batch: usize,
    pub tokens: usize,
    pub qo_indptr: CudaSlice<i32>,     // [batch+1]
    pub kv_indptr: CudaSlice<i32>,     // [batch+1]
    pub kv_indices: CudaSlice<i32>,    // [kv_indptr[batch]] page ids
    pub last_page_len: CudaSlice<i32>, // [batch] tokens in each request's last page (1..=PAGE_SIZE)
    pub batch_indices: CudaSlice<i32>, // [tokens]
    pub positions: CudaSlice<i32>,     // [tokens]
}

// ---- attention ---------------------------------------------------------------

/// FlashInfer workspace + last plan. Keep two per model and alternate
/// between consecutive batches (overlap scheduling).
pub struct Attention {
    raw: *mut AttnStateRaw,
    stream: Arc<CudaStream>,
    layout: QkvLayout,
}

unsafe impl Send for Attention {}

impl Drop for Attention {
    fn drop(&mut self) {
        unsafe { rg_attn_destroy(self.raw) }
    }
}

const FLOAT_WS: usize = 128 << 20; // same defaults as SGLang
const INT_WS: usize = 8 << 20;

impl Attention {
    pub fn new(stream: Arc<CudaStream>, layout: QkvLayout) -> Result<Self> {
        assert!(
            matches!(layout.head_dim, 128 | 256),
            "head_dim {} not supported (attention.cu instantiates 128 and 256)",
            layout.head_dim
        );
        let raw = unsafe {
            rg_attn_create(
                layout.num_q_heads as u32,
                layout.num_kv_heads as u32,
                layout.head_dim as u32,
                PAGE_SIZE as u32,
                FLOAT_WS,
                INT_WS,
            )
        };
        anyhow::ensure!(!raw.is_null(), "rg_attn_create failed (out of memory?)");
        Ok(Self { raw, stream, layout })
    }

    fn st(&self) -> Stream {
        self.stream.cu_stream() as Stream
    }

    /// Plan a prefill batch from HOST indptrs (len batch+1 each).
    pub fn plan_prefill(&mut self, qo_indptr: &mut [i32], kv_indptr: &mut [i32], cuda_graph: bool) -> Result<()> {
        let batch = (qo_indptr.len() - 1) as u32;
        let total_q = *qo_indptr.last().unwrap() as u32;
        check(unsafe { rg_prefill_plan(self.raw, qo_indptr.as_mut_ptr(), kv_indptr.as_mut_ptr(), batch, total_q, cuda_graph, self.st()) })
    }

    /// Plan a decode batch from the HOST kv_indptr (len batch+1).
    pub fn plan_decode(&mut self, kv_indptr: &mut [i32], cuda_graph: bool) -> Result<()> {
        let batch = (kv_indptr.len() - 1) as u32;
        check(unsafe { rg_decode_plan(self.raw, kv_indptr.as_mut_ptr(), batch, cuda_graph, self.st()) })
    }

    /// o[t] = attention(q from qkv[t], this layer's pool). q is read in place
    /// from the fused qkv buffer; o is [tokens, num_q_heads * head_dim].
    pub fn run_prefill(
        &self,
        qkv: &CudaSlice<bf16>,
        k_cache: &mut CudaSlice<bf16>,
        v_cache: &mut CudaSlice<bf16>,
        meta: &KvMeta,
        o: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        let s = &self.stream;
        let (q, _g0) = dptr!(qkv, s);
        let (k, _g1) = dptr_mut!(k_cache, s);
        let (v, _g2) = dptr_mut!(v_cache, s);
        let (qi, _g3) = dptr!(meta.qo_indptr, s);
        let (ki, _g4) = dptr!(meta.kv_indptr, s);
        let (kx, _g5) = dptr!(meta.kv_indices, s);
        let (lp, _g6) = dptr!(meta.last_page_len, s);
        let (op, _g7) = dptr_mut!(o, s);
        check(unsafe {
            rg_prefill_run(self.raw, q, self.layout.row_stride() as u32, k, v, qi, ki, kx, lp, op, meta.batch as u32, true, self.st())
        })
    }

    pub fn run_decode(
        &self,
        qkv: &CudaSlice<bf16>,
        k_cache: &mut CudaSlice<bf16>,
        v_cache: &mut CudaSlice<bf16>,
        meta: &KvMeta,
        o: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        let s = &self.stream;
        let (q, _g0) = dptr!(qkv, s);
        let (k, _g1) = dptr_mut!(k_cache, s);
        let (v, _g2) = dptr_mut!(v_cache, s);
        let (ki, _g3) = dptr!(meta.kv_indptr, s);
        let (kx, _g4) = dptr!(meta.kv_indices, s);
        let (lp, _g5) = dptr!(meta.last_page_len, s);
        let (op, _g6) = dptr_mut!(o, s);
        check(unsafe {
            rg_decode_run(self.raw, q, self.layout.row_stride() as u32, k, v, ki, kx, lp, op, meta.batch as u32, self.st())
        })
    }
}

// ---- elementwise ops ---------------------------------------------------------

pub struct Ops {
    stream: Arc<CudaStream>,
}

impl Ops {
    pub fn new(stream: Arc<CudaStream>) -> Self {
        Self { stream }
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    fn st(&self) -> Stream {
        self.stream.cu_stream() as Stream
    }

    pub fn rmsnorm(&self, out: &mut CudaSlice<bf16>, x: &CudaSlice<bf16>, w: &CudaSlice<bf16>, rows: usize, d: usize, eps: f32) -> Result<()> {
        assert!(x.len() >= rows * d && out.len() >= rows * d && w.len() >= d);
        let s = &self.stream;
        let (xp, _a) = dptr!(x, s);
        let (wp, _b) = dptr!(w, s);
        let (op, _c) = dptr_mut!(out, s);
        check(unsafe { rg_rmsnorm(xp, wp, op, rows as u32, d as u32, d as u32, d as u32, eps, self.st()) })
    }

    /// In-place per-head RMSNorm on q (`k = false`) or k (`k = true`) inside qkv.
    pub fn qk_rmsnorm(&self, qkv: &mut CudaSlice<bf16>, w: &CudaSlice<bf16>, tokens: usize, l: QkvLayout, k: bool, eps: f32) -> Result<()> {
        let (off, heads) = if k { (l.k_offset(), l.num_kv_heads) } else { (0, l.num_q_heads) };
        let s = &self.stream;
        let (xp, _a) = dptr_mut!(qkv, s, off);
        let (wp, _b) = dptr!(w, s);
        check(unsafe {
            rg_qk_rmsnorm(xp, wp, tokens as u32, heads as u32, l.head_dim as u32, l.row_stride() as u32, l.head_dim as u32, eps, self.st())
        })
    }

    /// OLMoE: one RMSNorm over the whole q (or k) projection of each token.
    pub fn qk_rmsnorm_full(&self, qkv: &mut CudaSlice<bf16>, w: &CudaSlice<bf16>, tokens: usize, l: QkvLayout, k: bool, eps: f32) -> Result<()> {
        let (off, heads) = if k { (l.k_offset(), l.num_kv_heads) } else { (0, l.num_q_heads) };
        let d = heads * l.head_dim;
        let s = &self.stream;
        let (xp, _a) = dptr_mut!(qkv, s, off);
        let (wp, _b) = dptr!(w, s);
        check(unsafe { rg_qk_rmsnorm(xp, wp, tokens as u32, 1, d as u32, l.row_stride() as u32, d as u32, eps, self.st()) })
    }

    pub fn fused_add_rmsnorm(&self, x: &mut CudaSlice<bf16>, residual: &mut CudaSlice<bf16>, w: &CudaSlice<bf16>, rows: usize, d: usize, eps: f32) -> Result<()> {
        let s = &self.stream;
        let (xp, _a) = dptr_mut!(x, s);
        let (rp, _b) = dptr_mut!(residual, s);
        let (wp, _c) = dptr!(w, s);
        check(unsafe { rg_fused_add_rmsnorm(xp, rp, wp, rows as u32, d as u32, eps, self.st()) })
    }

    /// NeoX RoPE in place on q and k inside qkv. `positions` = each new token's position in its request.
    /// Buffers may be larger than the batch (fixed-size, CUDA-graph friendly), so the
    /// token count is passed explicitly.
    pub fn rope(&self, qkv: &mut CudaSlice<bf16>, positions: &CudaSlice<i32>, tokens: usize, l: QkvLayout, rotary_dim: usize, theta: f32) -> Result<()> {
        assert!(positions.len() >= tokens);
        let s = &self.stream;
        let (base, _a) = dptr_mut!(qkv, s);
        let kp = (base as usize + l.k_offset() * 2) as P;
        let (pp, _b) = dptr!(positions, s);
        check(unsafe {
            rg_rope(
                base, kp, pp, tokens as u32, l.num_q_heads as u32, l.num_kv_heads as u32,
                rotary_dim as u32, l.head_dim as u32, l.row_stride() as u32, l.row_stride() as u32,
                theta, self.st(),
            )
        })
    }

    /// Write this step's K/V (inside qkv) into one layer's pool.
    pub fn append_kv(&self, k_cache: &mut CudaSlice<bf16>, v_cache: &mut CudaSlice<bf16>, qkv: &CudaSlice<bf16>, meta: &KvMeta, l: QkvLayout) -> Result<()> {
        let s = &self.stream;
        let (kc, _a) = dptr_mut!(k_cache, s);
        let (vc, _b) = dptr_mut!(v_cache, s);
        let (base, _c) = dptr!(qkv, s);
        let k = (base as usize + l.k_offset() * 2) as P;
        let v = (base as usize + l.v_offset() * 2) as P;
        let (ki, _d) = dptr!(meta.kv_indptr, s);
        let (kx, _e) = dptr!(meta.kv_indices, s);
        let (lp, _f) = dptr!(meta.last_page_len, s);
        let (bi, _g) = dptr!(meta.batch_indices, s);
        let (ps, _h) = dptr!(meta.positions, s);
        check(unsafe {
            rg_append_kv(
                kc, vc, l.num_kv_heads as u32, l.head_dim as u32, PAGE_SIZE as u32, ki, kx, lp, meta.batch as u32,
                k, v, l.row_stride() as u32, bi, ps, meta.tokens as u32, self.st(),
            )
        })
    }

    pub fn silu_and_mul(&self, out: &mut CudaSlice<bf16>, gate_up: &CudaSlice<bf16>, tokens: usize, d: usize) -> Result<()> {
        assert!(gate_up.len() >= tokens * 2 * d && out.len() >= tokens * d);
        let s = &self.stream;
        let (op, _a) = dptr_mut!(out, s);
        let (gp, _b) = dptr!(gate_up, s);
        check(unsafe { rg_silu_and_mul(op, gp, tokens as u32, d as u32, self.st()) })
    }

    /// out[t] = table[ids[t]] for t < tokens.
    pub fn embedding(&self, out: &mut CudaSlice<bf16>, table: &CudaSlice<bf16>, ids: &CudaSlice<i32>, tokens: usize, hidden: usize) -> Result<()> {
        assert!(ids.len() >= tokens);
        assert!(out.len() >= tokens * hidden);
        let s = &self.stream;
        let (op, _a) = dptr_mut!(out, s);
        let (tp, _b) = dptr!(table, s);
        let (ip, _c) = dptr!(ids, s);
        check(unsafe { rg_embedding(op, tp, ip, tokens as u32, hidden as u32, self.st()) })
    }

    pub fn argmax(&self, out: &mut CudaSlice<i32>, logits: &CudaSlice<bf16>, batch: usize, vocab: usize) -> Result<()> {
        assert!(logits.len() >= batch * vocab && out.len() >= batch);
        let s = &self.stream;
        let (op, _a) = dptr_mut!(out, s);
        let (lp, _b) = dptr!(logits, s);
        check(unsafe { rg_argmax(op, lp, batch as u32, vocab as u32, self.st()) })
    }

    /// out[r] = log softmax(logits[r] / temperature[r])[ids[r]]: each row's
    /// sampled token's log-probability.
    pub fn token_logprob(
        &self,
        out: &mut CudaSlice<f32>,
        logits: &CudaSlice<bf16>,
        ids: &CudaSlice<i32>,
        temperature: &CudaSlice<f32>,
        batch: usize,
        vocab: usize,
    ) -> Result<()> {
        assert!(logits.len() >= batch * vocab && ids.len() >= batch && temperature.len() >= batch && out.len() >= batch);
        let s = &self.stream;
        let (op, _a) = dptr_mut!(out, s);
        let (lp, _b) = dptr!(logits, s);
        let (ip, _c) = dptr!(ids, s);
        let (tp, _d) = dptr!(temperature, s);
        check(unsafe { rg_token_logprob(op, lp, ip, tp, batch as u32, vocab as u32, self.st()) })
    }

    /// out[i] = table[idx[i]] for every i in idx.
    pub fn gather_i32(&self, out: &mut CudaSlice<i32>, table: &CudaSlice<i32>, idx: &CudaSlice<i32>, n: usize) -> Result<()> {
        assert!(idx.len() >= n);
        assert!(out.len() >= n);
        let s = &self.stream;
        let (op, _a) = dptr_mut!(out, s);
        let (tp, _b) = dptr!(table, s);
        let (ip, _c) = dptr!(idx, s);
        check(unsafe { rg_gather_i32(op, tp, ip, n as u32, self.st()) })
    }

    /// table[idx[i]] = src[i] for i < n, skipping idx[i] < 0.
    pub fn scatter_i32(&self, table: &mut CudaSlice<i32>, idx: &CudaSlice<i32>, src: &CudaSlice<i32>, n: usize) -> Result<()> {
        assert!(idx.len() >= n && src.len() >= n);
        let s = &self.stream;
        let (tp, _a) = dptr_mut!(table, s);
        let (ip, _b) = dptr!(idx, s);
        let (sp, _c) = dptr!(src, s);
        check(unsafe { rg_scatter_i32(tp, ip, sp, n as u32, self.st()) })
    }

    /// Temperature + top-k + top-p sampling (FlashInfer), one row per request.
    #[allow(clippy::too_many_arguments)]
    pub fn sample(
        &self,
        out: &mut CudaSlice<i32>,
        valid: &mut CudaSlice<u8>,
        logits: &CudaSlice<bf16>,
        logits_f: &mut CudaSlice<f32>,
        probs: &mut CudaSlice<f32>,
        temperature: &CudaSlice<f32>,
        top_k: &CudaSlice<i32>,
        top_p: &CudaSlice<f32>,
        batch: usize,
        vocab: usize,
        seed: u64,
        offset: u64,
    ) -> Result<()> {
        let n = batch * vocab;
        assert!(logits.len() >= n && logits_f.len() >= n && probs.len() >= n && out.len() >= batch && valid.len() >= batch);
        assert!(temperature.len() >= batch && top_k.len() >= batch && top_p.len() >= batch);
        let s = &self.stream;
        let (op, _a) = dptr_mut!(out, s);
        let (vp, _v) = dptr_mut!(valid, s);
        let (lp, _b) = dptr!(logits, s);
        let (fp, _c) = dptr_mut!(logits_f, s);
        let (pp, _d) = dptr_mut!(probs, s);
        let (tp, _e) = dptr!(temperature, s);
        let (kp, _f) = dptr!(top_k, s);
        let (qp, _g) = dptr!(top_p, s);
        check(unsafe {
            rg_sample(op, vp, lp, fp, pp, tp, kp, qp, batch as u32, vocab as u32, seed, offset, self.st())
        })
    }
}

#[cfg(test)]
mod tests {
    //! Needs a GPU: `cargo test -p kernels` on Modal.
    use super::*;
    use cudarc::driver::CudaContext;

    fn stream() -> Arc<CudaStream> {
        CudaContext::new(0).unwrap().default_stream()
    }

    fn bf(v: &[f32]) -> Vec<bf16> {
        v.iter().map(|&x| bf16::from_f32(x)).collect()
    }

    #[test]
    fn rmsnorm_matches_cpu() {
        let s = stream();
        let ops = Ops::new(s.clone());
        let (rows, d) = (3, 1024);
        let x: Vec<f32> = (0..rows * d).map(|i| ((i % 97) as f32 - 48.0) / 17.0).collect();
        let w: Vec<f32> = (0..d).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        let dx = s.memcpy_stod(&bf(&x)).unwrap();
        let dw = s.memcpy_stod(&bf(&w)).unwrap();
        let mut out = s.alloc_zeros::<bf16>(rows * d).unwrap();
        ops.rmsnorm(&mut out, &dx, &dw, rows, d, 1e-6).unwrap();
        let got = s.memcpy_dtov(&out).unwrap();
        for r in 0..rows {
            let row = &x[r * d..(r + 1) * d];
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / d as f32 + 1e-6).sqrt();
            for i in 0..d {
                let want = row[i] * inv * w[i];
                let g = got[r * d + i].to_f32();
                assert!((g - want).abs() < 0.03 * want.abs().max(1.0), "r{r} i{i}: {g} vs {want}");
            }
        }
    }

    #[test]
    fn argmax_picks_max() {
        let s = stream();
        let ops = Ops::new(s.clone());
        let vocab = 151_936;
        let mut logits = vec![0.0f32; 2 * vocab];
        logits[12_345] = 5.0;
        logits[vocab + 150_000] = 3.0;
        let dl = s.memcpy_stod(&bf(&logits)).unwrap();
        let mut out = s.alloc_zeros::<i32>(2).unwrap();
        ops.argmax(&mut out, &dl, 2, vocab).unwrap();
        assert_eq!(s.memcpy_dtov(&out).unwrap(), vec![12_345, 150_000]);
    }

    #[test]
    fn token_logprob_matches_cpu() {
        let s = stream();
        let ops = Ops::new(s.clone());
        let vocab = 151_936;
        // two rows of varied logits, at temperatures 1.0 and 0.5
        let logits: Vec<f32> = (0..2 * vocab).map(|i| ((i * 7919 % 1000) as f32 / 100.0) - 5.0).collect();
        let rounded: Vec<f32> = bf(&logits).iter().map(|x| x.to_f32()).collect(); // what the GPU sees
        let (ids, temps) = (vec![123i32, 150_001], vec![1.0f32, 0.5]);
        let mut expect = Vec::new();
        for r in 0..2 {
            let row: Vec<f64> = rounded[r * vocab..(r + 1) * vocab].iter().map(|&x| x as f64 / temps[r] as f64).collect();
            let m = row.iter().cloned().fold(f64::MIN, f64::max);
            let lse = m + row.iter().map(|x| (x - m).exp()).sum::<f64>().ln();
            expect.push(row[ids[r] as usize] - lse);
        }
        let dl = s.memcpy_stod(&bf(&logits)).unwrap();
        let di = s.memcpy_stod(&ids).unwrap();
        let dt = s.memcpy_stod(&temps).unwrap();
        let mut out = s.alloc_zeros::<f32>(2).unwrap();
        ops.token_logprob(&mut out, &dl, &di, &dt, 2, vocab).unwrap();
        let got = s.memcpy_dtov(&out).unwrap();
        for r in 0..2 {
            assert!((got[r] as f64 - expect[r]).abs() < 1e-3, "row {r}: got {} expected {}", got[r], expect[r]);
        }
    }

    /// One request, 4 tokens, no prefix: causal attention over itself.
    #[test]
    fn prefill_runs() {
        let s = stream();
        let ops = Ops::new(s.clone());
        let l = QkvLayout { num_q_heads: 16, num_kv_heads: 8, head_dim: 128 };
        let t = 4;
        let qkv_h: Vec<f32> = (0..t * l.row_stride()).map(|i| ((i % 13) as f32 - 6.0) / 10.0).collect();
        let qkv = s.memcpy_stod(&bf(&qkv_h)).unwrap();
        let slots = 64;
        let kv_dim = l.num_kv_heads * l.head_dim;
        let mut kc = s.alloc_zeros::<bf16>(slots * kv_dim).unwrap();
        let mut vc = s.alloc_zeros::<bf16>(slots * kv_dim).unwrap();
        let meta = KvMeta {
            batch: 1,
            tokens: t,
            qo_indptr: s.memcpy_stod(&[0, t as i32]).unwrap(),
            kv_indptr: s.memcpy_stod(&[0, 1]).unwrap(),      // one page
            kv_indices: s.memcpy_stod(&[3]).unwrap(),        // page 3 of the 4 in the pool
            last_page_len: s.memcpy_stod(&[t as i32]).unwrap(),
            batch_indices: s.memcpy_stod(&[0, 0, 0, 0]).unwrap(),
            positions: s.memcpy_stod(&[0, 1, 2, 3]).unwrap(),
        };
        ops.append_kv(&mut kc, &mut vc, &qkv, &meta, l).unwrap();
        let mut attn = Attention::new(s.clone(), l).unwrap();
        attn.plan_prefill(&mut [0, t as i32], &mut [0, 1], false).unwrap();
        let mut o = s.alloc_zeros::<bf16>(t * l.num_q_heads * l.head_dim).unwrap();
        attn.run_prefill(&qkv, &mut kc, &mut vc, &meta, &mut o).unwrap();
        // token 0 attends only to itself → output == its own v for each head group
        let out = s.memcpy_dtov(&o).unwrap();
        let v0 = &qkv_h[l.v_offset()..l.v_offset() + l.head_dim];
        for i in 0..l.head_dim {
            assert!((out[i].to_f32() - v0[i]).abs() < 0.02, "dim {i}");
        }
    }
}
