use std::time::Instant;

use rusglang::engine::llm_engine::{EngineConfig, LlmEngine};
use rusglang::engine::request::SamplingParams;

fn main() -> rusglang::Result<()> {
    let model_dir = std::env::args().nth(1).unwrap_or_else(|| "/models/Qwen3-0.6B".to_string());

    let t0 = Instant::now();
    let mut cfg = EngineConfig::new(&model_dir).with_env();
    cfg.sched.max_seq_len = 4096;
    let mut llm = LlmEngine::new(cfg)?;
    println!("loaded {model_dir} in {:.1}s, KV pool = {} tokens", t0.elapsed().as_secs_f32(), llm.kv_slots());

    // 1. greedy: deterministic, so it doubles as a correctness check
    let greedy = SamplingParams { temperature: 0.0, max_tokens: 64, ..Default::default() };
    let prompts = [
        "explain deep learning",
        "what is golden ratio?",
        "The capital of France is",
        "The capital of France is", // same prompt again -> radix cache hit
    ];
    let t0 = Instant::now();
    let outs = llm.generate(&prompts, &greedy)?;
    println!("\n=== greedy ({:.2}s) ===", t0.elapsed().as_secs_f32());
    for (p, o) in prompts.iter().zip(&outs) {
        println!("--- {p:?} ({} prompt tok, {} generated)\n{}", o.prompt_len, o.token_ids.len(), o.text);
    }
    assert_eq!(outs[2].token_ids, outs[3].token_ids, "same prompt + greedy must give the same tokens");

    // 2. sampled: the three outputs should differ
    let sampled = SamplingParams { temperature: 0.6, top_k: Some(20), top_p: 0.95, max_tokens: 64, ..Default::default() };
    let outs = llm.generate(&["Once upon a time"; 3], &sampled)?;
    println!("\n=== sampled (T=0.6, k=20, p=0.95) ===");
    for o in &outs {
        println!("--- {}", o.text);
    }

    // 3. chat (ChatML template, thinking off)
    if llm.tokenizer().is_chatml() {
        let p = SamplingParams { temperature: 0.0, max_tokens: 256, ..Default::default() };
        let o = llm.chat("Explain what a KV cache is in two sentences.", &p, false)?;
        println!("\n=== chat ===\n{}", o.text);
    }
    Ok(())
}
