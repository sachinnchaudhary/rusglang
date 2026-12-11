# rusglang

rusglang happened because I wanted to understand SGLang and its key ideas, so I wrote those main ideas, plus some optimizations around them, in Rust.

The rusglang inference engine is also used in [SunLight](https://github.com/sachinnchaudhary/SunLight) and [Lotus](https://github.com/sachinnchaudhary/Lotus), two other pieces of infra I created.

rusglang's throughput (3,350 tok/s) is **8% faster than SGLang**.

## Benchmark

**Setup**

- **GPU:** A10G
- **Model:** Qwen3-0.6B
- **Requests:** 256, each with a random input length between 100 and 1024 tokens and a random output length between 100 and 1024 tokens
- **Sampling:** temperature 0.6, `ignore_eos` (every request generates its full output length)
- **KV cache:** the same pool for both engines, 157,472 tokens
- **SGLang version:** 1.0.0

**Results**

| Engine   | Time    | Throughput  |
|----------|---------|-------------|
| rusglang | 38.79 s | 3,350 tok/s |
| SGLang   | 41.89 s | 3,101 tok/s |
