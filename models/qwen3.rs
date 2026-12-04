use std::mem;  
use std::sync::Arc;  

use kernels::QkvLayout;  
use kernels::bf16;  
use kernels::cudarc::driver::{CudaSlice, CudaStream};  

use crate::models::attention::{  
    AttentionLayer, AttnBackend, AttnBuffers, ForwardMeta, KvCache, KvPool, RopeConfig,  
};  

use crate::Result;
use crate::models::layers::{Embedding, Gpu, Linear, Loader, Mlp, RmsNorm, gather_rows};
use crate::models::{Arch, Model, ModelConfig};
use crate::utils::weights::Weights;  

#[derive(Debug, Clone, Copy)] 
pub struct LoadOptions {  
    pub max_tokens: usize,  
    pub max_batch: usize,  
    pub kv_slots: Option<usize>,  
    pub mem_fraction: f32,  
    /// SunLight mode: use this pool instead of allocating one (kv_slots ignored)
    pub kv_pool: Option<KvPool>,
}

impl Default for LoadOptions { 
    fn default() -> Self { 
        Self {max_tokens: 8192, max_batch: 256, kv_slots: None, mem_fraction: 0.85, kv_pool: None}

    }
}

struct DecoderLayer {  
    input_norm: RmsNorm,  
    attn: AttentionLayer,  
    post_norm: RmsNorm,  
    mlp: Mlp,  
}

struct Buffers {  
residual: CudaSlice<bf16>,  
h: CudaSlice<bf16>,  
o: CudaSlice<bf16>,  
attn: AttnBuffers,  
gate_up: CudaSlice<bf16>,  
act: CudaSlice<bf16>,  
last_hidden: CudaSlice<bf16>,  
logits: CudaSlice<bf16>,  
next: CudaSlice<i32>,  
}

pub struct Qwen3 {  
    cfg: ModelConfig, 
    embed: Embedding,  
    layers: Vec<DecoderLayer>,  
    final_norm: RmsNorm,  
    lm_head: Linear,
    /// where every checkpoint tensor lives (in-place weight updates)
    weight_dests: Vec<crate::models::layers::WeightDest>, 
    kv: KvCache,  
    backend: AttnBackend,  
    bufs: Buffers,  
    max_tokens: usize, 
    max_batch: usize  
}

impl Qwen3 {  
    pub fn load(gpu: &Gpu, cfg: ModelConfig, weights: &Weights, opts: LoadOptions) -> Result<Self> {  
        anyhow::ensure!(cfg.arch == Arch::Qwen3, "Qwen3::load got a {:?} config", cfg.arch);
        let l = Loader::new(weights, gpu.stream.clone()); 
        let (h, inter, vocab) = (cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size);  
        let layout = QkvLayout {  
            num_q_heads: cfg.num_heads,  
            num_kv_heads: cfg.num_kv_heads, 
            head_dim: cfg.head_dim, 
        };  
        let rope = RopeConfig{rotary_dim: cfg.rotary_dim, theta: cfg.rope_theta};  
        let embed = Embedding::load(&l, "model.embed_tokens", vocab, h)?; 
        let mut layers = Vec::with_capacity(cfg.num_layers);  
        for i in 0..cfg.num_layers {  
            let p = format!("model.layers.{i}");  
            layers.push(DecoderLayer { 
                input_norm: RmsNorm::load(&l, &format!("{p}.input_layernorm"), h, cfg.rms_norm_eps)?,
                // dense model: every layer is full attention → kv_layer == i
                attn: AttentionLayer::load(&l, &format!("{p}.self_attn"), h, layout, rope, cfg.rms_norm_eps, i)?,
                post_norm: RmsNorm::load(&l, &format!("{p}.post_attention_layernorm"), h, cfg.rms_norm_eps)?,
                mlp: Mlp::load(&l, &format!("{p}.mlp"), h, inter)?, 
            });  
        }
        let final_norm = RmsNorm::load(&l, "model.norm", h, cfg.rms_norm_eps)?;  
        let lm_head = if cfg.tie_word_embeddings || !l.contains("lm_head.weight") {  
            embed.tied_lm_head()
        } else {  
            Linear::load(&l, "lm_head", vocab, h)? 
        };  

        let s = &gpu.stream;  
        let (mt, mb) = (opts.max_tokens.max(opts.max_batch), opts.max_batch);  
        let bufs = Buffers {  
            residual: s.alloc_zeros(mt * h)?,  
            h: s.alloc_zeros(mt * h)?, 
            o: s.alloc_zeros(mt * h)?,
            attn: AttnBuffers::new(s, layout, mt)?,
            gate_up: s.alloc_zeros(mt * 2 * inter)?,
            act: s.alloc_zeros(mt * inter)?,
            last_hidden: s.alloc_zeros(mb * h)?,
            logits: s.alloc_zeros(mb * vocab)?,
            next: s.alloc_zeros(mb)?,
        };
        let backend = AttnBackend::new(s.clone(), layout)?;  
        let kv_layout = cfg.kv_layout();
        
        let kv = match (opts.kv_pool, opts.kv_slots) {
            (Some(pool), _) => KvCache::from_pool(s, kv_layout, pool)?,
            (None, Some(n)) => KvCache::new(s, kv_layout, n)?,
            // RUSGLANG_KV_GB: a fixed KV budget (benchmarks: the same HBM
            // for KV as SunLight's --hbm-gb gets); else a share of free memory
            (None, None) => {
                let slots = match std::env::var("RUSGLANG_KV_GB").ok().and_then(|v| v.parse::<f64>().ok()) {
                    Some(gb) => kv_layout.slots_for_budget((gb * (1u64 << 30) as f64) as usize),
                    None => auto_kv_slots(s, &kv_layout, opts.mem_fraction)?,
                };
                KvCache::new(s, kv_layout, slots)?
            }
        };
        let weight_dests = l.dests.into_inner();
        Ok(Self {cfg, embed, layers, final_norm, lm_head, kv, backend, bufs, max_tokens: mt, max_batch: mb, weight_dests})
    }
    pub fn from_dir(gpu: &Gpu, dir: impl AsRef<std::path::Path>, opts: LoadOptions) -> Result<Self> {
        let dir = dir.as_ref();  
        let cfg = ModelConfig::from_dir(dir)?;
        let weights = Weights::open(dir)? ;  
        Self::load(gpu, cfg, &weights, opts)
    }
}

impl Model for Qwen3 {  
    fn config(&self) -> &ModelConfig{
        &self.cfg
    }

    fn weight_dests(&self) -> &[crate::models::layers::WeightDest] {
        &self.weight_dests
    }

    fn kv_slots(&self) -> usize { 
        self.kv.num_slots  
    }

    fn plan(&mut self, meta: &mut ForwardMeta) -> Result<usize> {
        // one plan per batch, shared by all layers
        self.backend.plan(meta)
    }

    fn run(&mut self, gpu: &Gpu, meta: &ForwardMeta) -> Result<()> {
        let (t, b) = (meta.tokens(), meta.batch());
        assert!(t <= self.max_tokens && b <= self.max_batch, "batch exceeds preallocated buffers");
        let (h, vocab) = (self.cfg.hidden_size, self.cfg.vocab_size);

        let Self { embed, layers, final_norm, lm_head, kv, backend, bufs, .. } = self;
        // embeddings go straight into the residual stream
        embed.forward(gpu, &meta.input_ids, t, &mut bufs.residual)?;

        for (i, layer) in layers.iter().enumerate() {  
            if i == 0 {
                layer.input_norm.forward(gpu, &bufs.residual, &mut bufs.h, t)?;
            } else {
                // o = previous MLP output: residual += o; o = norm(residual)
                layer.input_norm.add_forward(gpu, &mut bufs.o, &mut bufs.residual, t)?;
                mem::swap(&mut bufs.h, &mut bufs.o);
            }
            layer.attn.forward(gpu, backend, kv, meta, &bufs.h, &mut bufs.attn, &mut bufs.o)?;

            // ---- MLP block ----
            layer.post_norm.add_forward(gpu, &mut bufs.o, &mut bufs.residual, t)?;
            mem::swap(&mut bufs.h, &mut bufs.o);
            layer.mlp.forward(gpu, &bufs.h, &mut bufs.gate_up, &mut bufs.act, &mut bufs.o, t)?;
        }

        final_norm.add_forward(gpu, &mut bufs.o, &mut bufs.residual, t)?; 

        gather_rows(gpu, &bufs.o, &meta.last_rows, b, h, &mut bufs.last_hidden)?;  
        lm_head.forward(gpu, &bufs.last_hidden, &mut bufs.logits, b)?;  

        gpu.ops.argmax(&mut bufs.next, &bufs.logits, b, vocab)?;  
        Ok(())
    }
    fn next_tokens(&self) -> &CudaSlice<i32> {  
        &self.bufs.next
    }

    fn logits(&self) -> &CudaSlice<bf16> {
        &self.bufs.logits
    }                              
}

fn auto_kv_slots( 
    stream: &Arc<CudaStream>,  
    layout: &crate::cache::KvLayout,  
    fraction: f32,  
) -> Result<usize> {  
    stream.synchronize()?; 
    let (free, _total) = kernels::cudarc::driver::result::mem_get_info()?;  
    let budget = (free as f64 * fraction as f64) as usize; 
    let slots = layout.slots_for_budget(budget);  
    anyhow::ensure!(slots > 0, "no memory left for the KV cache ({free} bytes free)");
    Ok(slots)
}

