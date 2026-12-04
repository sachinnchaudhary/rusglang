//! rusglang: a small SGLang-style serving engine, for understanding how SGLang works.
//!
//! The whole module tree lives here, so the folders don't need mod.rs files.

/// One error type for the whole crate.
pub use anyhow::Result;

pub mod cache {
    pub mod pool;
    pub mod radix;

    /// One token's slot in the paged KV pool: page * PAGE_SIZE + offset.
    pub type SlotId = u32;
    /// Tokens per KV page; slot s is token s % PAGE_SIZE of page s / PAGE_SIZE.
    pub use kernels::PAGE_SIZE;

    pub use pool::{KvLayout, SlotAllocator};
    pub use radix::RadixCache;
}

pub mod engine {
    pub mod llm_engine;
    pub mod request;
    pub mod runner;
    pub mod scheduler;
    /// KV pages from SunLight's node daemon; every request is a session.
    pub mod sunlight;
}

pub mod utils {
    pub mod tokenizer;
    pub mod weights;
}

pub mod models {
    pub mod attention;
    pub mod config;
    pub mod layers;
    pub mod qwen3;

    pub use config::{Arch, LayerKind, ModelConfig};

    use crate::Result;
    use attention::ForwardMeta;
    use kernels::bf16;
    use kernels::cudarc::driver::CudaSlice;
    use layers::Gpu;

    /// What the runner needs from any of our three models.
    pub trait Model {
        fn config(&self) -> &ModelConfig;

        /// Number of KV slots the pool was sized with (-> SchedulerConfig::num_slots).
        fn kv_slots(&self) -> usize;

        /// Host-side part of a step: FlashInfer's scheduling for this batch.
        /// Runs on the CPU, so it can never be inside a CUDA graph.
        /// Returns the attention workspace slot (0/1) the batch will use.
        fn plan(&mut self, meta: &mut ForwardMeta) -> Result<usize>;

        /// GPU-side part of a step: every layer, reading only fixed buffers
        /// (`meta.input_ids`, `meta.kv`, ...), so it can be captured into a CUDA
        /// graph. Asynchronous: returns once the work is enqueued on `gpu.stream`.
        /// Leaves one greedy token per request in `next_tokens()`.
        fn run(&mut self, gpu: &Gpu, meta: &ForwardMeta) -> Result<()>;

        /// [max_batch]; first meta.batch() entries valid after forward.
        fn next_tokens(&self) -> &CudaSlice<i32>;

        /// [max_batch, vocab]; first meta.batch() rows valid after forward.
        fn logits(&self) -> &CudaSlice<bf16>;

        /// Where each checkpoint tensor was loaded (in-place weight updates).
        fn weight_dests(&self) -> &[crate::models::layers::WeightDest] {
            &[]
        }
    }
}
