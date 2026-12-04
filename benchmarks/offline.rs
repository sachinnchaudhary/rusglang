//! Offline throughput benchmark, same workload as mini-sglang / nano-vllm `bench.py`:
//! 256 requests, input length ~ U[100, 1024] of random token ids in [0, 10000],
//! output length ~ U[100, 1024], temperature 0.6, ignore_eos.
//! Throughput = sum(max_tokens) / wall time, exactly as they compute it.
//!
//!   cargo bench --bench offline -- /models/Qwen3-0.6B [num_seqs] [max_input_len] [max_output_len]

use std::time::Instant;

use rusglang::engine::llm_engine::{EngineConfig, LlmEngine};
use rusglang::engine::request::SamplingParams;

/// splitmix64: small deterministic RNG standing in for Python's `seed(0); randint`.
/// (The exact sequence differs from CPython's Mersenne Twister; the distribution matches.)
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Like Python's randint: inclusive on both ends.
    fn randint(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() % (hi - lo + 1) as u64) as usize
    }
}

fn main() -> rusglang::Result<()> {
    // `cargo bench` passes "--bench" to the binary; drop it.
    let args: Vec<String> = std::env::args().skip(1).filter(|a| a != "--bench").collect();
    let model_dir = args.first().cloned().unwrap_or_else(|| "/models/Qwen3-0.6B".into());
    let num_seqs: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(256);
    let max_input_len: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let max_output_len: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1024);

    // align the hyperparameters with mini-sglang's bench
    let mut cfg = EngineConfig::new(&model_dir).with_env();
    cfg.sched.max_seq_len = 4096;
    cfg.sched.max_extend_tokens = 16384;
    cfg.sched.max_running_req = 256;
    let mut llm = LlmEngine::new(cfg)?;
    println!("model {model_dir}, KV pool {} tokens", llm.kv_slots());

    let mut rng = Rng(0);
    let prompt_token_ids: Vec<Vec<u32>> = (0..num_seqs)
        .map(|_| {
            let len = rng.randint(100, max_input_len);
            (0..len).map(|_| rng.randint(0, 10_000) as u32).collect()
        })
        .collect();
    let sampling_params: Vec<SamplingParams> = (0..num_seqs)
        .map(|_| SamplingParams {
            temperature: 0.6,
            ignore_eos: true,
            max_tokens: rng.randint(100, max_output_len),
            ..Default::default()
        })
        .collect();

    // warm up (cuBLAS heuristics, FlashInfer plan paths, memory pools)
    llm.generate(&["Benchmark: "], &SamplingParams { temperature: 0.1, ..Default::default() })?;

    let total_tokens: usize = sampling_params.iter().map(|p| p.max_tokens).sum();
    let t = Instant::now();
    let outs = llm.generate_ids_each(prompt_token_ids, sampling_params)?;
    let t = t.elapsed().as_secs_f64();

    // with ignore_eos every request must produce exactly its budget
    let generated: usize = outs.iter().map(Vec::len).sum();
    assert_eq!(generated, total_tokens, "generated {generated} tokens, expected {total_tokens}");

    let throughput = total_tokens as f64 / t;
    println!("Total: {total_tokens}tok, Time: {t:.2}s, Throughput: {throughput:.2}tok/s");
    Ok(())
}
