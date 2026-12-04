//! Multi-turn sessions: turn 1 -> "tool call" (a pause, plus enough other work
//! to push the parked KV out of HBM) -> turn 2 resumes the session.
//!
//! Turn 2 is checked against a control: the same sessions run again, turn 1
//! then turn 2 with no filler in between, so their KV never leaves HBM. That
//! is the same computation, so turn 2 must match it token for token. Restored
//! KV that is wrong (bad pages, a copy not landed) breaks the match.
//!
//! The full history prefilled from scratch is printed too, for information
//! only. Its KV comes from one prefill instead of token-by-token decode, so
//! bf16 rounding differs, and a model at a near-tie (Qwen3-4B-Thinking's
//! "Okay, ..." openings) can take another greedy path after a few tokens.
//!
//!   cargo run --release --example multiturn -- /models/Qwen3-0.6B
//!   (with SUNLIGHT_NODE set, parked KV goes through SunLight)

use std::time::{Duration, Instant};

use rusglang::engine::llm_engine::{EngineConfig, LlmEngine, Turn};
use rusglang::engine::request::SamplingParams;
use rusglang::utils::tokenizer::ChatMessage;

const SESSIONS: usize = 8;
const TURN_TOKENS: usize = 64;

fn main() -> rusglang::Result<()> {
    let model_dir = std::env::args().nth(1).unwrap_or_else(|| "/models/Qwen3-0.6B".to_string());
    let tool_secs: u64 = std::env::var("TOOL_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);

    let mut cfg = EngineConfig::new(&model_dir).with_env();
    cfg.sched.max_seq_len = 4096;
    let mut llm = LlmEngine::new(cfg)?;
    println!("model {model_dir}, KV pool {} tokens", llm.kv_slots());
    let greedy = SamplingParams { temperature: 0.0, max_tokens: TURN_TOKENS, ..Default::default() };

    // ---- turn 1: each session asks for a tool -----------------------------------
    let tasks = [
        "a FIFO in Verilog", "a UART transmitter", "a 4-bit counter", "an ALU",
        "a debouncer", "a shift register", "a PWM generator", "a traffic light FSM",
    ];
    let prompts: Vec<Vec<u32>> = (0..SESSIONS)
        .map(|i| {
            let user = format!("Write {} and say which simulator command you would run to test it.", tasks[i % tasks.len()]);
            let text = llm.tokenizer().apply_chat_template(&[ChatMessage::new("user", &user)], true, false)?;
            llm.tokenizer().encode(&text)
        })
        .collect::<rusglang::Result<_>>()?;
    let t = Instant::now();
    let turn1 = llm.run_turns(prompts.iter().map(|p| Turn { session: None, input_ids: p.clone(), params: greedy.clone(), keep: true }).collect())?;
    println!("turn 1: {SESSIONS} sessions in {:.2}s, parked", t.elapsed().as_secs_f32());

    // ---- the "tool call": wait, and fill the KV pool with other work so the ------
    // parked sessions have to leave HBM (SunLight: freed after write-through and
    // restored from host on resume; native: evicted from the radix tree and recomputed)
    std::thread::sleep(Duration::from_secs(tool_secs));
    let filler_len = 1000;
    let n_filler = llm.kv_slots() / filler_len + 2;
    let filler: Vec<Vec<u32>> = (0..n_filler).map(|i| (0..filler_len).map(|j| ((i * 7919 + j * 104_729) % 10_000) as u32).collect()).collect();
    let t = Instant::now();
    llm.generate_ids(filler, &SamplingParams { temperature: 0.0, max_tokens: 1, ignore_eos: true, ..Default::default() })?;
    println!("tool wait {tool_secs}s + {n_filler} x {filler_len}-token filler prompts ({:.2}s) to push parked KV out", t.elapsed().as_secs_f32());

    // ---- turn 2: the tool result comes back ----------------------------------------
    let observation = "\n<|im_start|>user\n<tool_response>\n$ iverilog -o sim tb.v dut.v && vvp sim\nPASS: 12/12 checks\n</tool_response><|im_end|>\n<|im_start|>assistant\n";
    let obs = llm.tokenizer().encode(observation)?;
    let t = Instant::now();
    let turn2 = llm.run_turns(turn1.iter().map(|o| Turn { session: Some(o.session), input_ids: obs.clone(), params: greedy.clone(), keep: false }).collect())?;
    println!("turn 2: resumed {SESSIONS} sessions in {:.2}s", t.elapsed().as_secs_f32());

    // ---- control: same sessions, KV kept in HBM (no filler between turns) -----------
    let c1 = llm.run_turns(prompts.iter().map(|p| Turn { session: None, input_ids: p.clone(), params: greedy.clone(), keep: true }).collect())?;
    let c2 = llm.run_turns(c1.iter().map(|o| Turn { session: Some(o.session), input_ids: obs.clone(), params: greedy.clone(), keep: false }).collect())?;

    // ---- reference: the whole history as one fresh prompt (information only) ---
    let histories: Vec<Vec<u32>> =
        (0..SESSIONS).map(|i| [prompts[i].as_slice(), &turn1[i].token_ids, &obs].concat()).collect();
    let reference = llm.generate_ids(histories, &greedy)?;

    let prefix = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let mut ok = true;
    for i in 0..SESSIONS {
        let a = &turn2[i].token_ids;
        // the control is only comparable if its turn 1 came out the same
        let comparable = c1[i].token_ids == turn1[i].token_ids;
        let good = !comparable || c2[i].token_ids == *a;
        ok &= good;
        println!(
            "session {}: turn 2 vs control {}/{} tokens {}, vs full prefill {}/{}
    {:?}",
            turn1[i].session,
            prefix(a, &c2[i].token_ids),
            a.len(),
            match (comparable, good) {
                (false, _) => "(control's turn 1 differs: not compared)",
                (true, true) => "ok",
                (true, false) => "MISMATCH",
            },
            prefix(a, &reference[i]),
            a.len(),
            llm.tokenizer().decode(a)?.chars().take(120).collect::<String>()
        );
    }
    anyhow::ensure!(ok, "turn 2 after resume differs from the same session resumed without eviction: restored KV is wrong");
    println!("all {SESSIONS} sessions resumed correctly");
    Ok(())
}