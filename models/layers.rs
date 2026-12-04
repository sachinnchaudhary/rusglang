//! The small building blocks every model uses:
//! Gpu (stream + ops + cuBLAS), Loader (checkpoint -> GPU), Linear,
//! Embedding, RmsNorm, Mlp.

use std::sync::Arc;

use kernels::cudarc::cublas::sys::{self as cublas_sys, cublasOperation_t};
use kernels::cudarc::cublas::{CudaBlas, Gemm, GemmConfig};
use kernels::cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr, DevicePtrMut};
use kernels::{Ops, bf16};

use crate::Result;
use crate::utils::weights::{DType, Tensor, Weights};

// ---- Gpu ---------------------------------------------------------------------

/// Everything a layer needs to launch work: one stream, the elementwise ops,
/// and a cuBLAS handle bound to that same stream.
pub struct Gpu {
    pub stream: Arc<CudaStream>,
    pub ops: Ops,
    pub blas: CudaBlas,
    /// cuBLAS's scratch space. Given up front so cuBLAS never allocates
    /// during a GEMM, which is not allowed while a CUDA graph is being captured.
    _blas_ws: CudaSlice<u8>,
}

impl Gpu {
    pub fn new(device: usize) -> Result<Self> {
        let ctx = CudaContext::new(device)?;
        // cudarc normally records a CUDA event on every use of every buffer and
        // makes the next use wait on it. Inside CUDA-graph capture those waits point
        // at events recorded before capture began, which CUDA rejects
        // (CUDA_ERROR_STREAM_CAPTURE_ISOLATION). We order our two streams ourselves
        // (all GPU work is on `stream`; the runner's d2h copy waits on an explicit
        // event), so turn tracking off. Must happen before any buffer is allocated.
        // SAFETY: see above - no buffer is used concurrently from two streams without
        // an explicit event, and buffers are only freed on the stream that used them.
        unsafe { ctx.disable_event_tracking() };
        // A dedicated (non-legacy) stream so CPU scheduling overlaps GPU work.
        let stream = ctx.new_stream()?;
        let blas = CudaBlas::new(stream.clone())?;
        const BLAS_WS: usize = 32 << 20;
        let mut ws = stream.alloc_zeros::<u8>(BLAS_WS)?;
        {
            let (ptr, _guard) = ws.device_ptr_mut(&stream);
            let status = unsafe { cublas_sys::cublasSetWorkspace_v2(*blas.handle(), ptr as *mut _, BLAS_WS) };
            anyhow::ensure!(status == cublas_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS, "cublasSetWorkspace failed: {status:?}");
        }
        Ok(Self { ops: Ops::new(stream.clone()), stream, blas, _blas_ws: ws })
    }
}

// ---- Loader ------------------------------------------------------------------

/// Where one checkpoint tensor lives on the GPU after loading: its own buffer,
/// or a slice of a fused one (qkv, gate_up). An in-place weight update copies
/// the new tensor of that name straight here: same addresses, so captured
/// CUDA graphs stay valid.
#[derive(Debug, Clone)]
pub struct WeightDest {
    pub name: String,
    pub ptr: u64,
    /// bf16 bytes
    pub bytes: usize,
}

/// Uploads checkpoint tensors to the GPU as bf16, checking shapes, and
/// records where each one went (`dests`).
pub struct Loader<'a> {
    pub weights: &'a Weights,
    pub stream: Arc<CudaStream>,
    pub dests: std::cell::RefCell<Vec<WeightDest>>,
}

impl<'a> Loader<'a> {
    pub fn new(weights: &'a Weights, stream: Arc<CudaStream>) -> Self {
        Self { weights, stream, dests: Default::default() }
    }

    fn record(&self, name: &str, buf: &CudaSlice<bf16>, byte_offset: usize, bytes: usize) {
        let (ptr, _sync) = buf.device_ptr(&self.stream);
        self.dests.borrow_mut().push(WeightDest { name: name.to_string(), ptr: ptr as u64 + byte_offset as u64, bytes });
    }

    pub fn contains(&self, name: &str) -> bool {
        self.weights.contains(name)
    }

    /// Load `name` and require exactly `shape`.
    pub fn load(&self, name: &str, shape: &[usize]) -> Result<CudaSlice<bf16>> {
        let t = self.weights.get(name)?;
        anyhow::ensure!(t.shape == shape, "{name}: expected {shape:?}, checkpoint has {:?}", t.shape);
        let d = self.stream.memcpy_stod(&to_bf16(&t))?;
        self.record(name, &d, 0, d.len() * 2);
        Ok(d)
    }

    /// Concatenate 2-D tensors along rows (fused qkv / gate_up weights).
    pub fn load_cat(&self, names: &[&str], rows: &[usize], cols: usize) -> Result<CudaSlice<bf16>> {
        let mut host = Vec::with_capacity(rows.iter().sum::<usize>() * cols);
        for (name, &r) in names.iter().zip(rows) {
            let t = self.weights.get(name)?;
            anyhow::ensure!(t.shape == [r, cols], "{name}: expected [{r}, {cols}], checkpoint has {:?}", t.shape);
            host.extend(to_bf16(&t));
        }
        let d = self.stream.memcpy_stod(&host)?;
        let mut offset = 0;
        for (name, &r) in names.iter().zip(rows) {
            self.record(name, &d, offset, r * cols * 2);
            offset += r * cols * 2;
        }
        Ok(d)
    }
}

fn to_bf16(t: &Tensor<'_>) -> Vec<bf16> {
    match t.dtype {
        // byte-wise: mmap offsets aren't guaranteed 2-byte aligned
        DType::BF16 => t.data.chunks_exact(2).map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]]))).collect(),
        _ => t.to_f32_vec().into_iter().map(bf16::from_f32).collect(),
    }
}

// ---- Linear ------------------------------------------------------------------

/// y = x @ W^T, W is [out, in] row-major (HF layout), via cuBLAS.
pub struct Linear {
    pub w: Arc<CudaSlice<bf16>>,
    pub in_dim: usize,
    pub out_dim: usize,
}

impl Linear {
    pub fn load(l: &Loader, name: &str, out_dim: usize, in_dim: usize) -> Result<Self> {
        let w = l.load(&format!("{name}.weight"), &[out_dim, in_dim])?;
        Ok(Self { w: Arc::new(w), in_dim, out_dim })
    }

    /// Several projections stacked into one GEMM (q|k|v, gate|up).
    pub fn load_fused(l: &Loader, names: &[&str], outs: &[usize], in_dim: usize) -> Result<Self> {
        let full: Vec<String> = names.iter().map(|n| format!("{n}.weight")).collect();
        let refs: Vec<&str> = full.iter().map(String::as_str).collect();
        let w = l.load_cat(&refs, outs, in_dim)?;
        Ok(Self { w: Arc::new(w), in_dim, out_dim: outs.iter().sum() })
    }

    /// Share an existing weight (tied lm_head = embedding table).
    pub fn from_shared(w: Arc<CudaSlice<bf16>>, out_dim: usize, in_dim: usize) -> Self {
        Self { w, in_dim, out_dim }
    }

    pub fn forward(&self, gpu: &Gpu, x: &CudaSlice<bf16>, y: &mut CudaSlice<bf16>, tokens: usize) -> Result<()> {
        if tokens == 0 {
            return Ok(());
        }
        // column-major view: y^T[out, tokens] = W[out, in] (as W^T col-major) * x^T[in, tokens]
        let cfg = GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_T,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: self.out_dim as i32,
            n: tokens as i32,
            k: self.in_dim as i32,
            alpha: bf16::ONE,
            lda: self.in_dim as i32,
            ldb: self.in_dim as i32,
            beta: bf16::ZERO,
            ldc: self.out_dim as i32,
        };
        unsafe { gpu.blas.gemm(cfg, &*self.w, x, y) }?;
        Ok(())
    }
}

// ---- Embedding ---------------------------------------------------------------

pub struct Embedding {
    pub table: Arc<CudaSlice<bf16>>,
    pub vocab: usize,
    pub hidden: usize,
}

impl Embedding {
    pub fn load(l: &Loader, name: &str, vocab: usize, hidden: usize) -> Result<Self> {
        let t = l.load(&format!("{name}.weight"), &[vocab, hidden])?;
        Ok(Self { table: Arc::new(t), vocab, hidden })
    }

    /// out[t] = table[ids[t]] for t < tokens
    pub fn forward(&self, gpu: &Gpu, ids: &CudaSlice<i32>, tokens: usize, out: &mut CudaSlice<bf16>) -> Result<()> {
        gpu.ops.embedding(out, &self.table, ids, tokens, self.hidden)
    }

    /// lm_head for `tie_word_embeddings = true`: shares this table.
    pub fn tied_lm_head(&self) -> Linear {
        Linear::from_shared(self.table.clone(), self.vocab, self.hidden)
    }
}

/// out[i] = src[rows[i]] for i < n: take only each request's LAST token before the
/// lm_head (no point computing 150k-wide logits for every prompt token).
/// Reuses the embedding gather kernel with `src` as the table.
pub fn gather_rows(gpu: &Gpu, src: &CudaSlice<bf16>, rows: &CudaSlice<i32>, n: usize, dim: usize, out: &mut CudaSlice<bf16>) -> Result<()> {
    gpu.ops.embedding(out, src, rows, n, dim)
}

// ---- RmsNorm -----------------------------------------------------------------

pub struct RmsNorm {
    pub w: CudaSlice<bf16>,
    pub dim: usize,
    pub eps: f32,
}

impl RmsNorm {
    pub fn load(l: &Loader, name: &str, dim: usize, eps: f32) -> Result<Self> {
        Ok(Self { w: l.load(&format!("{name}.weight"), &[dim])?, dim, eps })
    }

    /// out = rmsnorm(x) * w
    pub fn forward(&self, gpu: &Gpu, x: &CudaSlice<bf16>, out: &mut CudaSlice<bf16>, rows: usize) -> Result<()> {
        gpu.ops.rmsnorm(out, x, &self.w, rows, self.dim, self.eps)
    }

    /// residual += x; x = rmsnorm(residual) * w   (pre-norm residual stream)
    pub fn add_forward(&self, gpu: &Gpu, x: &mut CudaSlice<bf16>, residual: &mut CudaSlice<bf16>, rows: usize) -> Result<()> {
        gpu.ops.fused_add_rmsnorm(x, residual, &self.w, rows, self.dim, self.eps)
    }
}

// ---- Mlp ---------------------------------------------------------------------

/// SwiGLU: down(silu(gate(x)) * up(x)), with gate|up fused into one GEMM.
pub struct Mlp {
    pub gate_up: Linear, // [2I, H]
    pub down: Linear,    // [H, I]
    pub inter: usize,
}

impl Mlp {
    /// `prefix` like "model.layers.3.mlp"
    pub fn load(l: &Loader, prefix: &str, hidden: usize, inter: usize) -> Result<Self> {
        let gate_up = Linear::load_fused(
            l,
            &[&format!("{prefix}.gate_proj"), &format!("{prefix}.up_proj")],
            &[inter, inter],
            hidden,
        )?;
        let down = Linear::load(l, &format!("{prefix}.down_proj"), hidden, inter)?;
        Ok(Self { gate_up, down, inter })
    }

    /// `gate_up_buf` >= tokens*2I, `act_buf` >= tokens*I, `out` >= tokens*H.
    pub fn forward(
        &self,
        gpu: &Gpu,
        x: &CudaSlice<bf16>,
        gate_up_buf: &mut CudaSlice<bf16>,
        act_buf: &mut CudaSlice<bf16>,
        out: &mut CudaSlice<bf16>,
        tokens: usize,
    ) -> Result<()> {
        self.gate_up.forward(gpu, x, gate_up_buf, tokens)?;
        gpu.ops.silu_and_mul(act_buf, gate_up_buf, tokens, self.inter)?;
        self.down.forward(gpu, act_buf, out, tokens)
    }
}
