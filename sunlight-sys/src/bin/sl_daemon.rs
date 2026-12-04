//! SunLight's node daemon as its own process. It has to be: the daemon
//! cudaMallocs each GPU's KV pool and engines map it with cudaIpcOpenMemHandle,
//! which CUDA refuses inside the process that made the allocation.
//!
//!   sl_daemon --node=sl0 --gpus=1 --clients=1 --model-layers=28 \
//!             --kv-heads=8 --head-dim=128 --hbm-gb=10 --host-gb=16
//!
//! Prints "sl_daemon ready" once engines can connect, then serves until killed
//! (or until stdin closes, so a parent that dies takes it down too).

use std::collections::HashMap;
use std::io::Read;

use sunlight_sys::{Daemon, DaemonConfig, Result};

const PAGE_TOKENS: u32 = 16; // = rusglang's PAGE_SIZE

fn main() -> Result<()> {
    let args: HashMap<String, String> = std::env::args()
        .skip(1)
        .filter_map(|a| a.strip_prefix("--").and_then(|a| a.split_once('=')).map(|(k, v)| (k.into(), v.into())))
        .collect();
    let get = |k: &str, d: &str| args.get(k).cloned().unwrap_or_else(|| d.into());
    let num = |k: &str, d: &str| -> Result<u64> { Ok(get(k, d).parse()?) };
    let gb = |k: &str, d: &str| -> Result<u64> { Ok((get(k, d).parse::<f64>()? * (1u64 << 30) as f64) as u64) };

    let model_layers = num("model-layers", "28")? as u32;
    // K and V live in separate buffers: pool layer 2l = K of layer l, 2l+1 = V
    let num_layers = 2 * model_layers;
    let bytes_per_token_layer = num("kv-heads", "8")? * num("head-dim", "128")? * 2; // bf16
    let cfg = DaemonConfig {
        node: get("node", "sl0"),
        clients: num("clients", "1")? as u32,
        gpus: num("gpus", "1")? as u32,
        gpu_arena: Vec::new(),
        arena_numa: Vec::new(),
        num_layers,
        page_tokens: PAGE_TOKENS,
        bytes_per_token_layer,
        // the first quarter of the layers is restored first and kept warm longest
        head_layers: num_layers / 4,
        hbm_budget: gb("hbm-gb", "10")?,
        host_budget: gb("host-gb", "16")?,
        max_inflight: 0,
        max_staleness: num("max-staleness", "0")? as u32,
        disk_path: args.get("disk").cloned(),
        disk_bytes: gb("disk-gb", "0")?,
        timeout_ms: num("timeout-ms", "3000")?,
        strict: false,
        decode_cap: num("decode-cap", "0")? as u32,
    };
    let daemon = Daemon::start(&cfg)?;
    if !daemon.warnings.is_empty() {
        eprintln!("sl_daemon warnings: {}", daemon.warnings);
    }
    println!(
        "sl_daemon ready: node={} gpus={} pool layers={} page={}x{}B hbm={}B host={}B",
        cfg.node, cfg.gpus, num_layers, PAGE_TOKENS, bytes_per_token_layer, cfg.hbm_budget, cfg.host_budget
    );
    // serve until stdin closes (or we're killed)
    let mut sink = Vec::new();
    let _ = std::io::stdin().read_to_end(&mut sink);
    // what the trajectory engine did, for the benchmarks (one line, then exit)
    println!("sl_daemon stats: {}", daemon.stats());
    drop(daemon);
    Ok(())
}