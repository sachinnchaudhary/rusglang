use std::path::Path;

use anyhow::{Context, bail};

use serde_json::Value;

use crate::cache::KvLayout;
use crate::Result;
use crate::utils::weights::DType;

// ---- config types ------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    /// Qwen3 dense (qwen3-0.6b): GQA + q/k RMSNorm per head.
    Qwen3,
    /// OLMoE-1B-7B: MoE MLP, q/k RMSNorm over the full projection.
    Olmoe,
    /// Qwen3.5 hybrid: Gated DeltaNet (linear) layers + full attention layers.
    Qwen3_5,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    FullAttention,
    LinearAttention,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MoeConfig {
    pub num_experts: usize,
    pub top_k: usize,
    /// per-expert FFN width
    pub expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LinearAttnConfig {
    pub num_key_heads: usize,
    pub num_value_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub conv_kernel: usize,
}

impl LinearAttnConfig {
    /// Channels going through the short causal conv (q, k, v concatenated).
    pub fn conv_dim(&self) -> usize {
        2 * self.num_key_heads * self.key_head_dim + self.num_value_heads * self.value_head_dim
    }

    /// Bytes of recurrent state one request needs in ONE linear layer:
    /// the f32 delta-rule state [Hv, Dk, Dv] plus the conv tail [conv_dim, K-1].
    pub fn state_bytes_per_layer(&self, conv_dtype_bytes: usize) -> usize {
        let ssm = self.num_value_heads * self.key_head_dim * self.value_head_dim * 4;
        let conv = self.conv_dim() * (self.conv_kernel - 1) * conv_dtype_bytes;
        ssm + conv
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub arch: Arch,
    pub dtype: DType,
    pub vocab_size: usize,
    pub hidden_size: usize,
    /// dense MLP width (unused by pure-MoE layers)
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    /// dims of each head that get RoPE (head_dim * partial_rotary_factor)
    pub rotary_dim: usize,
    pub max_position: usize,
    pub tie_word_embeddings: bool,
    /// one entry per layer
    pub layer_types: Vec<LayerKind>,
    pub moe: Option<MoeConfig>,
    pub linear: Option<LinearAttnConfig>,
}

impl ModelConfig {
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let path = dir.as_ref().join("config.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let json: Value = serde_json::from_str(&text)?;
        Self::from_json(&json)
    }

    pub fn from_json(root: &Value) -> Result<Self> {
        // Multimodal checkpoints (Qwen3.5) nest the LM under `text_config`.
        let c = root.get("text_config").unwrap_or(root);
        let model_type = str_field(c, "model_type")
            .or_else(|| str_field(root, "model_type"))
            .context("config.json: missing model_type")?;
        let arch = parse_arch(model_type)?;

        let hidden_size = req_usize(c, "hidden_size")?;
        let num_layers = req_usize(c, "num_hidden_layers")?;
        let num_heads = req_usize(c, "num_attention_heads")?;
        let num_kv_heads = opt_usize(c, "num_key_value_heads").unwrap_or(num_heads);
        let head_dim = opt_usize(c, "head_dim").unwrap_or(hidden_size / num_heads);

        // Newer transformers put rope settings under `rope_parameters`.
        let rope = c.get("rope_parameters").or_else(|| c.get("rope_scaling"));
        let rope_theta = opt_f32(c, "rope_theta")
            .or_else(|| rope.and_then(|r| opt_f32(r, "rope_theta")))
            .unwrap_or(10_000.0);
        let partial = opt_f32(c, "partial_rotary_factor")
            .or_else(|| rope.and_then(|r| opt_f32(r, "partial_rotary_factor")))
            .unwrap_or(1.0);
        let rotary_dim = (head_dim as f32 * partial).round() as usize;

        let dtype = match str_field(c, "torch_dtype").or_else(|| str_field(c, "dtype")) {
            Some("float32") => DType::F32,
            Some("float16") => DType::F16,
            Some("bfloat16") | None => DType::BF16,
            Some(other) => bail!("unsupported dtype {other}"),
        };

        let layer_types = parse_layer_types(c, num_layers)?;

        let moe = match opt_usize(c, "num_experts") {
            Some(n) if n > 1 => Some(MoeConfig {
                num_experts: n,
                top_k: req_usize(c, "num_experts_per_tok")?,
                expert_intermediate_size: opt_usize(c, "moe_intermediate_size")
                    .unwrap_or(req_usize(c, "intermediate_size")?),
                norm_topk_prob: c.get("norm_topk_prob").and_then(Value::as_bool).unwrap_or(false),
            }),
            _ => None,
        };

        let linear = if layer_types.contains(&LayerKind::LinearAttention) {
            Some(LinearAttnConfig {
                num_key_heads: req_usize(c, "linear_num_key_heads")?,
                num_value_heads: req_usize(c, "linear_num_value_heads")?,
                key_head_dim: req_usize(c, "linear_key_head_dim")?,
                value_head_dim: req_usize(c, "linear_value_head_dim")?,
                conv_kernel: opt_usize(c, "linear_conv_kernel_dim").unwrap_or(4),
            })
        } else {
            None
        };

        Ok(Self {
            arch,
            dtype,
            vocab_size: req_usize(c, "vocab_size")?,
            hidden_size,
            intermediate_size: opt_usize(c, "intermediate_size").unwrap_or(0),
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_norm_eps: opt_f32(c, "rms_norm_eps").unwrap_or(1e-6),
            rope_theta,
            rotary_dim,
            max_position: opt_usize(c, "max_position_embeddings").unwrap_or(4096),
            tie_word_embeddings: root
                .get("tie_word_embeddings")
                .or_else(|| c.get("tie_word_embeddings"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
            layer_types,
            moe,
            linear,
        })
    }

    /// Query heads per KV head (GQA group size).
    pub fn gqa_group(&self) -> usize {
        self.num_heads / self.num_kv_heads
    }

    /// Indices of layers that own a KV cache.
    pub fn full_attn_layers(&self) -> Vec<usize> {
        self.layers_of(LayerKind::FullAttention)
    }

    /// Indices of layers that own recurrent state instead.
    pub fn linear_attn_layers(&self) -> Vec<usize> {
        self.layers_of(LayerKind::LinearAttention)
    }

    fn layers_of(&self, kind: LayerKind) -> Vec<usize> {
        (0..self.num_layers).filter(|&i| self.layer_types[i] == kind).collect()
    }

    /// KV pool shape. Only full-attention layers hold KV, so for the hybrid
    /// model the paged pool is ~1/4 the size of a dense model of equal depth.
    pub fn kv_layout(&self) -> KvLayout {
        KvLayout {
            num_layers: self.full_attn_layers().len(),
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            dtype_bytes: self.dtype.size_bytes(),
        }
    }

    /// Recurrent-state bytes per request across all linear layers (0 if none).
    pub fn state_bytes_per_req(&self) -> usize {
        match &self.linear {
            Some(l) => {
                self.linear_attn_layers().len() * l.state_bytes_per_layer(self.dtype.size_bytes())
            }
            None => 0,
        }
    }
}

// ---- parsing helpers ---------------------------------------------------------

fn parse_arch(model_type: &str) -> Result<Arch> {
    // order matters: "qwen3_5…" / "qwen3_next" also start with "qwen3"
    if model_type.starts_with("qwen3_5") || model_type.starts_with("qwen3_next") {
        Ok(Arch::Qwen3_5)
    } else if model_type.starts_with("qwen3") {
        Ok(Arch::Qwen3)
    } else if model_type == "olmoe" {
        Ok(Arch::Olmoe)
    } else {
        bail!("unsupported model_type {model_type}")
    }
}

fn parse_layer_types(c: &Value, num_layers: usize) -> Result<Vec<LayerKind>> {
    if let Some(arr) = c.get("layer_types").and_then(Value::as_array) {
        let types = arr
            .iter()
            .map(|v| match v.as_str() {
                Some("full_attention") | Some("attention") => Ok(LayerKind::FullAttention),
                Some("linear_attention") => Ok(LayerKind::LinearAttention),
                other => bail!("unknown layer type {other:?}"),
            })
            .collect::<Result<Vec<_>>>()?;
        anyhow::ensure!(types.len() == num_layers, "layer_types has {} entries, expected {num_layers}", types.len());
        return Ok(types);
    }
    // Qwen3-Next style: every `interval`-th layer is full attention.
    if let Some(interval) = opt_usize(c, "full_attention_interval") {
        return Ok((0..num_layers)
            .map(|i| {
                if (i + 1) % interval == 0 {
                    LayerKind::FullAttention
                } else {
                    LayerKind::LinearAttention
                }
            })
            .collect());
    }
    Ok(vec![LayerKind::FullAttention; num_layers])
}

fn str_field<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

fn opt_usize(v: &Value, key: &str) -> Option<usize> {
    v.get(key).and_then(Value::as_u64).map(|x| x as usize)
}

fn req_usize(v: &Value, key: &'static str) -> Result<usize> {
    opt_usize(v, key).with_context(|| format!("config.json: missing {key}"))
}

fn opt_f32(v: &Value, key: &str) -> Option<f32> {
    v.get(key).and_then(Value::as_f64).map(|x| x as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn qwen3_0_6b() {
        let c = ModelConfig::from_json(&json!({
            "model_type": "qwen3", "hidden_size": 1024, "intermediate_size": 3072,
            "num_hidden_layers": 28, "num_attention_heads": 16, "num_key_value_heads": 8,
            "head_dim": 128, "rms_norm_eps": 1e-6, "rope_theta": 1000000,
            "max_position_embeddings": 40960, "vocab_size": 151936,
            "tie_word_embeddings": true, "torch_dtype": "bfloat16"
        }))
        .unwrap();
        assert_eq!(c.arch, Arch::Qwen3);
        assert_eq!(c.gqa_group(), 2);
        assert_eq!(c.rotary_dim, 128);
        assert_eq!(c.kv_layout().num_layers, 28);
        assert!(c.moe.is_none() && c.linear.is_none());
    }

    #[test]
    fn olmoe() {
        let c = ModelConfig::from_json(&json!({
            "model_type": "olmoe", "hidden_size": 2048, "intermediate_size": 1024,
            "num_hidden_layers": 16, "num_attention_heads": 16, "num_key_value_heads": 16,
            "num_experts": 64, "num_experts_per_tok": 8, "norm_topk_prob": false,
            "rms_norm_eps": 1e-5, "rope_theta": 10000, "vocab_size": 50304
        }))
        .unwrap();
        assert_eq!(c.arch, Arch::Olmoe);
        assert_eq!(c.head_dim, 128); // derived: 2048 / 16
        let moe = c.moe.unwrap();
        assert_eq!((moe.num_experts, moe.top_k, moe.expert_intermediate_size), (64, 8, 1024));
    }

    #[test]
    fn hybrid_interval() {
        let c = ModelConfig::from_json(&json!({
            "text_config": {
                "model_type": "qwen3_5_text", "hidden_size": 1024, "intermediate_size": 3584,
                "num_hidden_layers": 8, "num_attention_heads": 8, "num_key_value_heads": 2,
                "head_dim": 256, "partial_rotary_factor": 0.25, "vocab_size": 248320,
                "full_attention_interval": 4,
                "linear_num_key_heads": 16, "linear_num_value_heads": 16,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128
            }
        }))
        .unwrap();
        assert_eq!(c.arch, Arch::Qwen3_5);
        assert_eq!(c.full_attn_layers(), vec![3, 7]);
        assert_eq!(c.kv_layout().num_layers, 2);
        assert_eq!(c.rotary_dim, 64);
        assert!(c.state_bytes_per_req() > 0);
    }
}
