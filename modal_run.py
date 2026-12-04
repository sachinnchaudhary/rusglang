"""Build and run rusglang on a Modal A10G.

    modal run modal_run.py                       # example + offline bench
    modal run modal_run.py --only example
    modal run modal_run.py --only offline
    modal run modal_run.py --only offline --num-seqs 64
    modal run modal_run.py --only kernels        # cargo test -p kernels (GPU unit tests)
    modal run modal_run.py --model Qwen/Qwen3-0.6B
    modal run modal_run.py --only offline --cuda-graph-max-bs 0   # CUDA graphs off
    modal run modal_run.py --only sglang          # SGLang on offline.rs's exact workload
    modal run modal_run.py --only multiturn       # sessions: pause / resume
    modal run modal_run.py --sunlight             # KV pages from SunLight's node daemon
    modal run modal_run.py --sunlight --hbm-gb 12 --only multiturn
    modal run modal_run.py --only server          # rusglang-server + a concurrent test client
    modal run modal_run.py --only lotus --sunlight --hbm-gb 60 --host-gb 96 --model Qwen/Qwen3-4B-Thinking-2507
                                                  # Lotus rollouts: rusglang-server + sandboxd + real
                                                  # repo episodes (../Lotus); results in ../Lotus/runs/

GPU: set RUSGLANG_GPU to pick the Modal GPU; the kernels are built for its
CUDA arch (default A10G = sm_86). "H100!" stops Modal upgrading to an H200.
Modal fixes a function's GPU when the script is loaded, so it is an
environment variable, not a flag. PowerShell:
    $env:RUSGLANG_GPU = "H100!"; modal run modal_run.py --model Qwen/Qwen3-4B-Thinking-2507

rusglang links SunLight (../SunLight, next to this repo): every run builds
libsunlight_node.so (incrementally, cached). --sunlight also starts sl_daemon as
its own process (CUDA IPC can't map a pool inside the process that allocated
it) and points the engine at it; without it the engine uses its own KV pool.

Two volumes keep reruns fast:
  rusglang-models  /models   HF snapshots (downloaded once)
  rusglang-cargo   /cache    cargo registry + target dir (incremental builds,
                             so FlashInfer's .cu files are compiled only once)
"""

import json
import os
import subprocess

import modal

APP = "rusglang"
ROOT = "/root/rusglang"
CHOICES = ("all", "example", "multiturn", "offline", "server", "lotus", "weights", "train", "rl", "kernels", "sglang")
# Modal GPU type -> CUDA arch for kernels/build.rs (SunLight has no kernels:
# it only calls the CUDA runtime, so it builds the same for every GPU)
ARCHS = {"A10G": "86", "L4": "89", "L40S": "89", "A100": "80", "A100-80GB": "80", "H100": "90", "H200": "90"}
GPU = os.environ.get("RUSGLANG_GPU", "A10G")
CUDA_ARCH = ARCHS.get(GPU.split(":")[0].rstrip("!"))
# "H100!:4" -> 4 GPUs: one engine per GPU in rusglang-server, one daemon for all
GPUS = int(GPU.split(":")[1]) if ":" in GPU else 1


def engine_gpus() -> int:
    """GPUs rusglang serves on: all of them, except under --only train, where
    the last one is the trainer's."""
    return int(os.environ.get("RUSGLANG_ENGINE_GPUS", GPUS))
if CUDA_ARCH is None:
    raise SystemExit(f"RUSGLANG_GPU must be one of {sorted(ARCHS)} (optionally with ! or :N), got {GPU!r}")
CCCL_DIR = "/opt/cccl"
CCCL_COMMIT = "16bd510c9b712e82b0ab6cbb630d8e29ba1f7116"  # flashinfer v0.7.5 -> 3rdparty/cccl
SUNLIGHT_DIR = "sunlight-src"  # SunLight's sources inside ROOT, so they get stable mtimes too
SUNLIGHT_BUILD = "/cache/sunlight-build"

models_vol = modal.Volume.from_name("rusglang-models", create_if_missing=True)
cache_vol = modal.Volume.from_name("rusglang-cargo", create_if_missing=True)

image = (
    # devel image: nvcc + headers (cub, cccl, curand) for the FlashInfer build
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    # apt with retries: Ubuntu mirrors sometimes serve half-synced indexes
    # ("File has unexpected size ... Mirror sync in progress?")
    .run_commands(
        "for i in 1 2 3 4 5; do "
        "rm -rf /var/lib/apt/lists/* && "
        "apt-get update -o Acquire::Retries=5 -o Acquire::http::No-Cache=true && break; "
        "echo 'apt-get update failed, retrying in 15s'; sleep 15; done",
        "DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "
        "git curl ca-certificates build-essential pkg-config clang ninja-build",
    )
    .run_commands(
        "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable"
    )
    # CCCL at the exact commit FlashInfer v0.7.5 pins (3rdparty/cccl); the
    # toolkit's CCCL is too old for its headers (<cuda/cmath> etc.)
    .run_commands(
        f"git init {CCCL_DIR} && cd {CCCL_DIR} && "
        f"git remote add origin https://github.com/NVIDIA/cccl.git && "
        f"git fetch --depth 1 origin {CCCL_COMMIT} && git checkout FETCH_HEAD"
    )
    # SunLight needs CMake >= 3.25 (Ubuntu 22.04's apt has 3.22)
    .pip_install("huggingface_hub[hf_transfer]", "cmake>=3.25")
    # Lotus: bubblewrap for sandboxes, and what the task repos' tests import
    .run_commands("DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends bubblewrap procps")
    .pip_install("pytest", "freezegun", "hypothesis", "typeguard", "more_itertools", "wcwidth", "six")
    # the trainer side (weights over CUDA IPC): PyTorch + safetensors
    .pip_install("torch", "safetensors", "numpy", "transformers", "accelerate", "peft")
    .env(
        {
            "PATH": "/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "CUDA_ARCH": CUDA_ARCH,
            # the container re-imports this file: same GPU choice on both sides
            "RUSGLANG_GPU": GPU,
            "CCCL_DIR": CCCL_DIR,
            "CARGO_HOME": "/cache/cargo",
            "CARGO_TARGET_DIR": "/cache/target",
            "HF_HOME": "/models/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "RUST_BACKTRACE": "1",
            "SUNLIGHT_LIB_DIR": SUNLIGHT_BUILD,
            # sunlight-sys's rpath only reaches its own binaries (sl_daemon), not
            # rusglang's examples/benches, so they find the .so through this
            "LD_LIBRARY_PATH": SUNLIGHT_BUILD,
        }
    )
    # our sources (no target/, no .git, no full FlashInfer clone) ...
    .add_local_dir(
        ".",
        ROOT,
        ignore=["target", "target/**", ".git", ".git/**", "third_party", "third_party/**", "**/__pycache__"],
    )
    # ... plus only FlashInfer's headers, at the path build.rs expects
    .add_local_dir("third_party/flashinfer/include", f"{ROOT}/third_party/flashinfer/include")
)
image = image.add_local_dir(
    "../SunLight",
    f"{ROOT}/{SUNLIGHT_DIR}",
    ignore=["build", "build/**", "out", ".git", ".git/**", ".cache", "notes.txt", "**/__pycache__", "modal"],
)

# Lotus (../Lotus, next to this repo): only for --only lotus, but always
# mounted (mounts cost nothing until used)
LOTUS_SRC = "/root/lotus-src"
LOTUS = "/root/lotus"
if os.path.isdir("../Lotus"):
    image = image.add_local_dir(
        "../Lotus",
        LOTUS_SRC,
        ignore=["target", "target/**", ".git", ".git/**", "runs", "runs/**", ".venv", ".venv/**", "modal", "modal/**",
                "**/__pycache__"],
    )

app = modal.App(APP, image=image)


def model_path(repo_id: str) -> str:
    return f"/models/{repo_id.split('/')[-1]}"


@app.function(volumes={"/models": models_vol}, timeout=1800)
def download_model(repo_id: str) -> str:
    from huggingface_hub import snapshot_download

    path = model_path(repo_id)
    if not os.path.exists(os.path.join(path, "config.json")):
        print(f"downloading {repo_id} -> {path}")
        snapshot_download(
            repo_id,
            local_dir=path,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*"],
        )
        models_vol.commit()
    else:
        print(f"{repo_id} already in {path}")
    return path


# ---------------------------------------------------------------- SGLang baseline
# SGLang on the same offline workload as benchmarks/offline.rs (mini-sglang /
# nano-vllm bench.py): identical prompts and output lengths (the same splitmix64
# generator, seed and draw order), the same engine knobs, the same throughput
# formula. Its own image: SGLang pins its own torch / FlashInfer.
SGLANG = "sglang[all]==0.4.6.post5"  # Qwen3 support landed in 0.4.6
sglang_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("libnuma1")
    .pip_install(SGLANG)
)


class _SplitMix64:
    """offline.rs's Rng: the same prompts and output lengths."""

    MASK = (1 << 64) - 1

    def __init__(self, seed: int):
        self.s = seed

    def next_u64(self) -> int:
        self.s = (self.s + 0x9E3779B97F4A7C15) & self.MASK
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self.MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self.MASK
        return z ^ (z >> 31)

    def randint(self, lo: int, hi: int) -> int:  # inclusive, like Python's randint
        return lo + self.next_u64() % (hi - lo + 1)


@app.function(image=sglang_image, gpu=GPU, volumes={"/models": models_vol}, timeout=1800)
def sglang_bench(model_dir: str, num_seqs: int, max_input_len: int = 1024, max_output_len: int = 1024) -> dict:
    import time

    import sglang as sgl

    rng = _SplitMix64(0)
    prompts = []
    for _ in range(num_seqs):  # all prompts first, then all lengths: offline.rs's order
        n = rng.randint(100, max_input_len)
        prompts.append([rng.randint(0, 10_000) for _ in range(n)])
    params = [{"temperature": 0.6, "ignore_eos": True, "max_new_tokens": rng.randint(100, max_output_len)}
              for _ in range(num_seqs)]

    # the knobs offline.rs sets on rusglang
    llm = sgl.Engine(
        model_path=model_dir,
        context_length=4096,          # max_seq_len = 4096
        chunked_prefill_size=16384,   # max_extend_tokens = 16384
        max_prefill_tokens=16384,
        max_running_requests=256,     # max_running_req = 256
        cuda_graph_max_bs=256,        # rusglang's default
        # SGLang: a share of TOTAL memory, weights included; rusglang: 0.85 of
        # what is free after the weights. ~the same KV for 0.6B on 24 GB.
        mem_fraction_static=0.85,
        log_level="warning",
    )
    llm.generate(prompt="Benchmark: ", sampling_params={"temperature": 0.1, "max_new_tokens": 16})  # warm up

    total = sum(p["max_new_tokens"] for p in params)
    t = time.perf_counter()
    outs = llm.generate(input_ids=prompts, sampling_params=params)
    t = time.perf_counter() - t
    generated = sum(o["meta_info"]["completion_tokens"] for o in outs)
    assert generated == total, f"generated {generated} tokens, expected {total}"  # ignore_eos: full budgets
    llm.shutdown()
    print(f"Total: {total}tok, Time: {t:.2f}s, Throughput: {total / t:.2f}tok/s")
    return {"engine": "sglang", "version": SGLANG, "gpu": GPU, "requests": num_seqs, "total_tokens": total,
            "secs": round(t, 2), "tok_per_s": round(total / t, 2)}


WORK = "/root/work"  # fixed path, so cargo fingerprints in /cache/target stay valid
MTIMES = "/cache/mtimes.json"


def prepare_sources() -> None:
    """Copy the mounted sources to WORK and give every file an mtime that only
    changes when its CONTENT changes.

    Mounted files don't carry real mtimes, so with target/ cached in a volume
    cargo would never notice edits (it compares mtimes). We keep a content-hash
    -> mtime manifest in the cache volume: unchanged files get their old mtime
    back (no rebuild), changed files get "now" (rebuild).
    """
    import hashlib
    import json
    import shutil
    import time

    shutil.rmtree(WORK, ignore_errors=True)
    shutil.copytree(ROOT, WORK, symlinks=True)

    try:
        with open(MTIMES) as f:
            manifest = json.load(f)
    except (OSError, ValueError):
        manifest = {}

    now = time.time()
    changed = 0
    for dirpath, _, files in os.walk(WORK):
        for name in files:
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, WORK)
            with open(path, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
            old = manifest.get(rel)
            if old and old[0] == digest:
                mtime = old[1]
            else:
                mtime, changed = now, changed + 1
                manifest[rel] = [digest, mtime]
            os.utime(path, (mtime, mtime))

    with open(MTIMES, "w") as f:
        json.dump(manifest, f)
    print(f"sources ready in {WORK} ({changed} new/changed files)", flush=True)


def sh(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=WORK, check=True)


def build_sunlight() -> None:
    """libsunlight_node.so, which rusglang links (incremental: build dir is cached)."""
    sh(["cmake", "-S", f"{WORK}/{SUNLIGHT_DIR}", "-B", SUNLIGHT_BUILD, "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release", "-DSUNLIGHT_WITH_CUDA=ON"])
    sh(["cmake", "--build", SUNLIGHT_BUILD, "--target", "sunlight_node"])


def host_tier_gb(want_gb: float) -> float:
    """The host tier is pinned memory, capped by RLIMIT_MEMLOCK (40 GB in
    Modal's containers). We run as root: try to lift the cap (children such as
    sl_daemon inherit it). If that's refused, shrink the tier to what can be
    pinned, rather than start a daemon whose pinning fails."""
    import resource

    try:
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except (ValueError, OSError) as e:
        print(f"could not lift the memlock limit: {e}", flush=True)
    soft, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if soft == resource.RLIM_INFINITY:
        print(f"memlock: unlimited -> host tier {want_gb} GB", flush=True)
        return want_gb
    cap = soft / 2**30 * 0.95  # a little under the limit: pinned buffers other than the arenas
    got = min(want_gb, round(cap, 1))
    print(f"memlock limit {soft / 2**30:.0f} GiB -> host tier {got} GB (asked for {want_gb})", flush=True)
    return got


def start_sunlight(model_dir: str, hbm_gb: float, host_gb: float = 16.0) -> subprocess.Popen:
    """Start sl_daemon for this model's KV layout and wait until it is ready."""
    sh(["cargo", "build", "--release", "-p", "sunlight-sys", "--bin", "sl_daemon"])
    host_gb = host_tier_gb(host_gb)
    with open(os.path.join(model_dir, "config.json")) as f:
        c = json.load(f)
    head_dim = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    cmd = [
        os.path.join(os.environ["CARGO_TARGET_DIR"], "release", "sl_daemon"),
        "--node=sl0", f"--gpus={engine_gpus()}",
        f"--clients={engine_gpus() + (1 if os.environ.get('RUSGLANG_PLACEMENT') == 'daemon' else 0)}",
        f"--max-staleness={os.environ.get('RUSGLANG_MAX_STALENESS', '2')}",
        # decodes per GPU before the turn scheduler counts it as full: about the
        # concurrent trajectories per rollout GPU, so decodes spread instead of
        # packing onto one GPU (SunLight's default, 64, does that below 64)
        f"--decode-cap={os.environ.get('RUSGLANG_DECODE_CAP', '0')}",
        f"--model-layers={c['num_hidden_layers']}",
        f"--kv-heads={c['num_key_value_heads']}",
        f"--head-dim={head_dim}",
        f"--hbm-gb={hbm_gb}",
        # parked KV must fit here: the daemon frees a parked session's HBM only
        # once its pages are copied down (Lotus: tens of GB of parked turns)
        f"--host-gb={host_gb}",
    ]
    # SSD tier below host (--disk-gb > 0): parked KV demoted there when the
    # pinned host tier (Modal: <= 40 GiB) is full, instead of being dropped
    disk_gb = float(os.environ.get("SUNLIGHT_DISK_GB", "0"))
    if disk_gb > 0:
        os.makedirs("/tmp/sunlight-ssd", exist_ok=True)
        cmd += ["--disk=/tmp/sunlight-ssd", f"--disk-gb={disk_gb}"]
    print("\n$ " + " ".join(cmd), flush=True)
    # stdin stays open: closing it is how we stop the daemon
    d = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    for line in d.stdout:
        print(line, end="", flush=True)
        if line.startswith("sl_daemon ready"):
            break
    else:
        raise RuntimeError(f"sl_daemon exited before it was ready (code {d.wait()})")
    gpu_memory("after sl_daemon started")
    os.environ["SUNLIGHT_NODE"] = "sl0"
    os.environ["SUNLIGHT_HBM_GB"] = str(hbm_gb)
    return d


SERVER_ADDR = ("127.0.0.1", 7000)
SERVER_CHECK = r"""
import json, socket, struct, sys, threading, time

ADDR = ("127.0.0.1", 7000)


def call(sock, header, body=b""):
    h = json.dumps(header).encode()
    sock.sendall(struct.pack("<I", len(h)) + h + struct.pack("<Q", len(body)) + body)

    def read(n):
        buf = b""
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("server closed the connection")
            buf += chunk
        return buf

    (n,) = struct.unpack("<I", read(4))
    resp = json.loads(read(n))
    (m,) = struct.unpack("<Q", read(8))
    out = read(m)
    if resp.get("error"):
        raise RuntimeError(resp["error"])
    return resp, out


ids = lambda b: list(struct.unpack(f"<{len(b) // 4}I", b))
pack = lambda xs: struct.pack(f"<{len(xs)}I", *xs)
conn = lambda: socket.create_connection(ADDR, timeout=120)

s = conn()
info, _ = call(s, {"op": "info"})
print("info:", info["info"])
enc = lambda text: ids(call(s, {"op": "encode"}, text.encode())[1])
# (the main thread's socket `s` is used by the main thread only: threads share
# no socket, or their requests and replies would interleave)

tasks = ["a FIFO", "a UART transmitter", "a 4-bit counter", "an ALU", "a debouncer", "a shift register",
         "a PWM generator", "a traffic light FSM"] * 4
prompts = [enc(f"<|im_start|>user\nWrite {t} in Verilog and say which command tests it.<|im_end|>\n<|im_start|>assistant\n") for t in tasks]
obs = enc("\n<|im_start|>user\n<tool_response>\nPASS: 12/12 checks\n</tool_response><|im_end|>\n<|im_start|>assistant\n")
params = {"temperature": 0.6, "top_p": 0.95, "max_tokens": 256}
results, errors = [None] * len(prompts), []


def trajectory(i):
    try:
        c = conn()
        t0 = time.time()
        r1, out1 = call(c, {"op": "start", "params": params, "keep": True}, pack(prompts[i]))
        print(f"  [{time.time() - T0:6.1f}s] session {i}: turn 1 done ({r1['finish']}, {len(out1) // 4} tokens)", flush=True)
        t1 = time.time()
        r2, out2 = call(c, {"op": "continue", "session": r1["session"], "params": params, "keep": True}, pack(obs))
        print(f"  [{time.time() - T0:6.1f}s] session {i}: turn 2 done ({r2['finish']}, {len(out2) // 4} tokens)", flush=True)
        t2 = time.time()
        call(c, {"op": "close", "session": r1["session"]})
        results[i] = {"turn1": (len(ids(out1)), r1["finish"], t1 - t0), "turn2": (len(ids(out2)), r2["finish"], t2 - t1),
                      "text2": call(c, {"op": "decode"}, out2)[1].decode()[:80]}
    except Exception as e:
        errors.append(f"{i}: {e!r}")


T0 = time.time()
print("smoke test: one session, two turns", flush=True)
trajectory(0)
print("smoke test:", "ok" if results[0] else f"FAILED {errors}", flush=True)
if errors:
    sys.exit(1)
print(f"{len(prompts)} sessions at once", flush=True)
t = time.time()
threads = [threading.Thread(target=trajectory, args=(i,)) for i in range(len(prompts))]
[th.start() for th in threads]
[th.join() for th in threads]
wall = time.time() - t
toks = sum(r["turn1"][0] + r["turn2"][0] for r in results if r)
print(f"{len(prompts)} concurrent 2-turn sessions in {wall:.2f}s, {toks} tokens, {toks / wall:.0f} tok/s, errors: {errors}")
for r in results[:4]:
    print(" ", r)

# stop tokens: end at the first newline token instead of EOS / max_tokens
nl = enc("\n")
r, out = call(s, {"op": "start", "params": {"temperature": 0.0, "max_tokens": 200, "stop_token_ids": nl}, "keep": False},
              pack(prompts[0]))
got = ids(out)
print("stop token:", r["finish"], "last token", got[-1], "expected one of", nl)
# greedy fingerprints: deterministic, so they must match between placement modes
# (local vs daemon vs pd) -- KV that moved between GPUs was moved right
import hashlib
fps = []
for i in range(4):
    c = conn()
    g1, o1 = call(c, {"op": "start", "params": {"temperature": 0.0, "max_tokens": 48}, "keep": True}, pack(prompts[i]))
    g2, o2 = call(c, {"op": "continue", "session": g1["session"], "params": {"temperature": 0.0, "max_tokens": 48}, "keep": False}, pack(obs))
    fps.append(hashlib.sha1(o1 + o2).hexdigest()[:10])
print("greedy fingerprints:", fps)

# logprobs: one per generated token, each a log-probability (<= 0, finite).
# Greedy picks the most likely token, so its logprobs are the highest the
# model gives (close to 0); sampling at T=1 picks less likely ones too.
import math
c = conn()
lp_ok = True
for name, prm in [("greedy", {"temperature": 0.0, "max_tokens": 32}), ("T=1", {"temperature": 1.0, "max_tokens": 32})]:
    rr, oo = call(c, {"op": "start", "params": prm, "keep": False}, pack(prompts[6]))
    lps = rr.get("logprobs") or []
    good = len(lps) == len(ids(oo)) and all(math.isfinite(x) and x <= 1e-4 for x in lps)
    lp_ok &= good
    print(f"logprobs {name}: {len(lps)} for {len(ids(oo))} tokens, mean {sum(lps) / max(len(lps), 1):.3f}, min {min(lps or [0]):.3f}", "ok" if good else "BAD")

# GRPO group: one prompt prefilled once, 4 members. Greedy, each member should
# say what a normal start says. Not necessarily bit for bit: a member's first
# turn is split (one token, then a continue), so a near-tie can tip -- the
# common prefix shows it. The engine counters show whether sharing happened.
gp = {"temperature": 0.0, "max_tokens": 48}
c = conn()
single = ids(call(c, {"op": "start", "params": gp, "keep": False}, pack(prompts[5]))[1])
gr, gb = call(c, {"op": "start_group", "n": 4, "params": gp, "keep": False}, pack(prompts[5]))
members, rest = [], gb
while rest:
    (k,) = struct.unpack("<I", rest[:4])
    members.append(ids(rest[4:4 + 4 * k]))
    rest = rest[4 + 4 * k:]
common = [next((j for j, (a, b) in enumerate(zip(m, single)) if a != b), min(len(m), len(single))) for m in members]
print("group of 4: tokens in common with a single start (of 48):", common, "| sessions:", gr.get("sessions"))
group_ok = len(members) == 4 and all(x >= 16 for x in common)
# every GPU's engine took a share of the sessions
stats, _ = call(s, {"op": "stats"})
st = stats["stats"]
per = st.get("per_gpu", [])
print("prefill tokens per GPU:", [g["prefill_tokens"] for g in per], "resumes per GPU:", [g["resumes"] for g in per])
print("placement:", st.get("placement"), "pd:", st.get("pd"), "session moves:", st.get("session_moves"), "pd splits:", st.get("pd_splits"))
# local placement: every GPU runs whole sessions (prefill and resumes). Daemon
# placement: the turn scheduler gives GPUs roles (one may only prefill, another
# only decode), so every GPU just has to have done some work.
if st.get("placement") == "daemon":
    spread = all(g["prefill_tokens"] > 0 or g["resumes"] > 0 for g in per)
else:
    spread = all(g["prefill_tokens"] > 0 and g["resumes"] > 0 for g in per)
pd_ok = not st.get("pd") or st.get("pd_splits", 0) > 0
print("groups:", st.get("groups"), "prompt tokens shared (prefill saved):", st.get("group_prefix_tokens"))
ok = not errors and all(r is not None for r in results) and r["finish"] == "stop" and got[-1] in nl and spread and pd_ok and group_ok and lp_ok
print("SERVER CHECK", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
"""


def gpu_memory(when: str) -> None:
    """GPU memory and the processes holding it, for out-of-memory debugging."""
    print(f"\n--- GPU memory {when} ---", flush=True)
    subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv"])
    subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"])


def start_server(model_dir: str) -> subprocess.Popen:
    """Build and start rusglang-server; returns once it is ready."""
    sh(["cargo", "build", "--release", "--bin", "rusglang-server"])
    exe = os.path.join(os.environ["CARGO_TARGET_DIR"], "release", "rusglang-server")
    cmd = [exe, model_dir, "--listen", f"{SERVER_ADDR[0]}:{SERVER_ADDR[1]}", "--gpus", str(engine_gpus()),
           "--placement", os.environ.get("RUSGLANG_PLACEMENT", "local"),
           # a turn's whole context: room for the episodes' context cap
           "--max-seq-len", os.environ.get("RUSGLANG_MAX_SEQ_LEN", "49152")]
    if os.environ.get("RUSGLANG_PD") == "1":
        cmd.append("--pd")
    print("\n$ " + " ".join(cmd), flush=True)
    srv = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    for line in srv.stdout:
        print(line, end="", flush=True)
        if line.startswith("rusglang-server ready"):
            return srv
    code = srv.wait()
    gpu_memory("after rusglang-server failed")
    raise RuntimeError(f"rusglang-server exited before it was ready (code {code})")


def stop(p: subprocess.Popen) -> None:
    p.terminate()
    try:
        p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill()


WEIGHTS_CHECK = r"""
# The trainer's side of an in-place weight update, against a running
# rusglang-server: the checkpoint in one bf16 GPU buffer, shared over CUDA IPC.
import ctypes, glob, hashlib, json, socket, struct, sys, time

import numpy  # noqa: F401  (torch warns without it)
import torch
from safetensors.torch import load_file

MODEL = sys.argv[1]
ADDR = ("127.0.0.1", 7000)


def call(sock, header, body=b""):
    h = json.dumps(header).encode()
    sock.sendall(struct.pack("<I", len(h)) + h + struct.pack("<Q", len(body)) + body)

    def read(n):
        buf = b""
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("server closed the connection")
            buf += chunk
        return buf

    (n,) = struct.unpack("<I", read(4))
    resp = json.loads(read(n))
    (m,) = struct.unpack("<Q", read(8))
    out = read(m)
    if resp.get("error"):
        raise RuntimeError(resp["error"])
    return resp, out


ids = lambda b: list(struct.unpack(f"<{len(b) // 4}I", b))
pack = lambda xs: struct.pack(f"<{len(xs)}I", *xs)
s = socket.create_connection(ADDR, timeout=300)
enc = lambda text: ids(call(s, {"op": "encode"}, text.encode())[1])
prompts = [enc(f"<|im_start|>user\nWrite {t} in Verilog.<|im_end|>\n<|im_start|>assistant\n")
           for t in ("a FIFO", "a UART transmitter", "an ALU")]


def fingerprints():
    # greedy, one at a time: deterministic. (hash of the tokens, their version)
    out = []
    for p in prompts:
        r, o = call(s, {"op": "start", "params": {"temperature": 0.0, "max_tokens": 32}, "keep": False}, pack(p))
        out.append((hashlib.sha1(o).hexdigest()[:10], sorted(set(r.get("versions") or [])) ))
    return out


# ---- the trainer: every checkpoint tensor in one bf16 buffer, on its GPU
dev = torch.device("cuda", torch.cuda.device_count() - 1)
torch.cuda.set_device(dev)
tensors = {}
for f in sorted(glob.glob(f"{MODEL}/*.safetensors")):
    tensors.update(load_file(f))
names = sorted(tensors)
total = sum(tensors[n].numel() for n in names)
flat = torch.empty(total, dtype=torch.bfloat16, device=dev)
manifest, off = [], 0
for n in names:
    k = tensors[n].numel()
    flat[off:off + k].copy_(tensors[n].to(torch.bfloat16).flatten())
    manifest.append({"name": n, "offset": off * 2, "bytes": k * 2})
    off += k
torch.cuda.synchronize(dev)
original = flat.cpu()  # the backup in host memory: the engine fills most of a shared GPU with KV
print(f"trainer: {len(names)} tensors, {total * 2 / 2**30:.2f} GiB on {dev}")

# ---- its CUDA IPC handle: of the allocation that holds `flat`, plus where flat starts in it
cudart = ctypes.CDLL("/usr/local/cuda/lib64/libcudart.so")
libcuda = ctypes.CDLL("libcuda.so.1")
assert cudart.cudaSetDevice(dev.index) == 0
base, size = ctypes.c_uint64(), ctypes.c_size_t()
assert libcuda.cuMemGetAddressRange_v2(ctypes.byref(base), ctypes.byref(size), ctypes.c_uint64(flat.data_ptr())) == 0
handle = (ctypes.c_ubyte * 64)()
assert cudart.cudaIpcGetMemHandle(ctypes.byref(handle), ctypes.c_void_p(base.value)) == 0
ipc = {"handle": bytes(handle).hex(), "offset": flat.data_ptr() - base.value, "manifest": manifest}


def update(version):
    r, _ = call(s, {"op": "update_weights", "version": version, **ipc})
    u = r["updated"]
    gb = sum(g["bytes"] for g in u["per_gpu"]) / 2**30
    print(f"  update -> v{version}: {u['secs'] * 1000:.0f} ms for {gb:.2f} GiB over {len(u['per_gpu'])} GPU(s) "
          f"({gb / u['secs']:.1f} GiB/s), stale sessions {[g['stale_sessions'] for g in u['per_gpu']]}")


a = fingerprints()
print("v0 (as loaded):         ", a)
update(1)
b = fingerprints()
print("v1 (same weights):      ", b)
# a change that alters which token wins (scaling the final norm would not:
# it scales every logit alike). up_proj lives INSIDE the engine's fused
# gate_up buffer, so this also checks copies into fused weights land at the
# right offset.
layers = sorted({int(m["name"].split(".")[2]) for m in manifest if m["name"].startswith("model.layers.")})
target = f"model.layers.{layers[len(layers) // 2]}.mlp.up_proj.weight"
w = next(m for m in manifest if m["name"] == target)
lo, hi = w["offset"] // 2, (w["offset"] + w["bytes"]) // 2
flat[lo:hi] = 0
torch.cuda.synchronize(dev)
update(2)
c = fingerprints()
print(f"v2 ({target} zeroed):", c)
flat.copy_(original)
torch.cuda.synchronize(dev)
update(3)
d = fingerprints()
print("v3 (restored):          ", d)

h = lambda fp: [x[0] for x in fp]
checks = {
    "same weights -> same output": h(b) == h(a),
    "changed weights -> changed output": h(c) != h(a),
    "restored weights -> original output": h(d) == h(a),
    "tokens carry the version that sampled them": [x[1] for x in b] == [[1]] * 3 and [x[1] for x in d] == [[3]] * 3,
}
for k, v in checks.items():
    print(f"  {'ok ' if v else 'BAD'} {k}")
ok = all(checks.values())
print("WEIGHTS CHECK", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
"""


def weights_check(model_dir: str) -> None:
    """rusglang-server + the trainer's side of an in-place weight update."""
    srv = start_server(model_dir)
    try:
        with open("/tmp/weights_check.py", "w") as f:
            f.write(WEIGHTS_CHECK)
        subprocess.run(["python", "/tmp/weights_check.py", model_dir], check=True)
    finally:
        stop(srv)


def server_check(model_dir: str) -> None:
    """Start rusglang-server, run the test client against it, stop it."""
    srv = start_server(model_dir)
    try:
        with open("/tmp/server_check.py", "w") as f:
            f.write(SERVER_CHECK)
        subprocess.run(["python", "/tmp/server_check.py"], check=True)
    finally:
        stop(srv)


SANDBOXD_ADDR = "127.0.0.1:7070"
LOTUS_TOKEN = "lotus-rollout"


def lotus_rollout(model_dir: str, lotus: dict) -> dict:
    """Real Lotus episodes: rusglang-server (policy) + sandboxd (sandboxes on
    this container's CPUs) + the rollout program. Returns its summary and
    every trajectory."""
    env, bins, sandboxd = lotus_stack()
    srv = start_server(model_dir)
    try:
        return rollout_once(env, bins, lotus, "/tmp/rollouts.jsonl")
    finally:
        stop(srv)
        stop(sandboxd)


def train_check(model_dir: str, lotus: dict) -> dict:
    """The learning loop, once around: a Lotus rollout -> the trainer (the
    last GPU) trains on it and publishes new weights into the live
    rusglang-server (CUDA IPC) -> a second rollout, sampled by the new
    weights (its tokens carry the new version)."""
    env, bins, sandboxd = lotus_stack()
    srv = start_server(model_dir)
    try:
        first = rollout_once(env, bins, lotus, "/tmp/rollouts.jsonl")
        cmd = ["python", f"{LOTUS}/trainer/train.py", "--model", model_dir, "--rollouts", "/tmp/rollouts.jsonl",
               "--server", f"{SERVER_ADDR[0]}:{SERVER_ADDR[1]}", "--device", f"cuda:{GPUS - 1}",
               "--steps", "2", "--temperature", "0.6", "--max-staleness", os.environ.get("RUSGLANG_MAX_STALENESS", "2"),
               "--lora-rank", "64"]
        print("\n$ " + " ".join(cmd), flush=True)
        t = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
        print(t.stdout, flush=True)
        if t.returncode != 0:
            raise RuntimeError(f"the trainer failed (exit {t.returncode})")
        second = rollout_once(env, bins, lotus, "/tmp/rollouts2.jsonl")
        versions = sorted({v for line in second["rollouts"].splitlines() for v in json.loads(line).get("versions", [])})
        print(f"versions in the second rollout's tokens: {versions}", flush=True)
        return {"summary": second["summary"], "rollouts": first["rollouts"] + second["rollouts"],
                "code": second["code"], "trainer": t.stdout}
    finally:
        stop(srv)
        stop(sandboxd)


def rl_loop(model_dir: str, lotus: dict, rl: dict) -> dict:
    """The async RL loop: the rollout runs continuously (rl["concurrent_groups"]
    groups in flight) while the trainer, on the last GPU, follows its output,
    trains as soon as rl["groups_per_step"] whole groups are in and publishes
    into the live server. Neither waits for the other. Reports experience ->
    weights latency per trajectory."""
    import time

    env, bins, sandboxd = lotus_stack()
    srv = start_server(model_dir)
    out, done = "/tmp/rl_rollouts.jsonl", "/tmp/rl_rollouts.done"
    open(out, "w").close()
    if os.path.exists(done):
        os.remove(done)
    try:
        rollout_cmd = [f"{bins}/rollout", "--server", f"{SERVER_ADDR[0]}:{SERVER_ADDR[1]}", "--sandboxd", SANDBOXD_ADDR,
                       "--tasks", "data/repo_train.jsonl", "--out", out,
                       *[a for k, v in lotus.items() for a in (f"--{k.replace('_', '-')}", str(v))]]
        train_cmd = ["python", f"{LOTUS}/trainer/train.py", "--model", model_dir, "--rollouts", out, "--follow",
                     "--done-file", done, "--server", f"{SERVER_ADDR[0]}:{SERVER_ADDR[1]}", "--device", f"cuda:{GPUS - 1}",
                     "--steps", str(rl["train_steps"]), "--groups-per-step", str(rl["groups_per_step"]),
                     "--group-size", str(lotus.get("g", 8)), "--temperature", "0.6",
                     "--max-staleness", os.environ.get("RUSGLANG_MAX_STALENESS", "2"),
                     "--lora-rank", str(rl.get("lora_rank", 64))]
        print("\n$ " + " ".join(rollout_cmd) + "\n$ " + " ".join(train_cmd), flush=True)
        t0 = time.time()
        rollout = subprocess.Popen(rollout_cmd, cwd=LOTUS, env=env, stdout=subprocess.PIPE, text=True)
        # NOT expandable_segments: those allocations (CUDA virtual memory) can't
        # be shared with cudaIpcGetMemHandle, so the publish buffer would break
        trainer = subprocess.Popen(train_cmd, stdout=subprocess.PIPE, text=True)
        summary, _ = rollout.communicate()
        open(done, "w").close()  # the trainer finishes what's left, then stops
        trained, _ = trainer.communicate()
        wall = time.time() - t0
        print(summary, flush=True)
        print(trained, flush=True)
        steps = [json.loads(l) for l in trained.splitlines() if l.startswith("{") and '"latency"' in l]
        lat = [x for st in steps for x in st["latency"]]

        def pct(v):
            v = sorted(v)
            return {"n": len(v), "p50": v[len(v) // 2], "p90": v[int(len(v) * 0.9)], "max": v[-1]} if v else None

        report = {
            "wall_secs": wall,
            "train_steps": len(steps),
            "versions_published": [st["version"] for st in steps],
            "experience_to_weights_secs": pct([x["experience_to_weights"] for x in lat]),
            "rollout_secs": pct([x["rollout"] for x in lat]),
            "queue_secs": pct([x["queue"] for x in lat]),
            "train_secs": pct([st["train_secs"] for st in steps]),
            "publish_secs": pct([st["pack_secs"] + st["server_secs"] for st in steps]),
            "trained_tokens": sum(st["tokens"] for st in steps),
            "ratio_mean": [round(st["ratio"], 5) for st in steps],
            "clipped": [round(st["clipped"], 4) for st in steps],
        }
        with open(out, encoding="utf-8") as f:
            rollouts = f.read()
        sampled = sorted({v for line in rollouts.splitlines() for s_, v in zip(json.loads(line)["sampled"], json.loads(line)["versions"]) if s_})
        report["versions_that_sampled_tokens"] = sampled
        print("RL LOOP:", json.dumps(report, indent=2), flush=True)
        return {"summary": summary, "rollouts": rollouts, "code": rollout.returncode, "trainer": trained,
                "rl": json.dumps(report, indent=2)}
    finally:
        stop(srv)
        stop(sandboxd)


def lotus_stack():
    """Lotus built, sandboxd running: (env, bin dir, sandboxd process)."""
    import shutil

    shutil.rmtree(LOTUS, ignore_errors=True)
    shutil.copytree(LOTUS_SRC, LOTUS)
    env = {**os.environ, "CARGO_TARGET_DIR": "/cache/lotus-target", "LOTUS_TOKEN": LOTUS_TOKEN}
    print("\n$ cargo build --release -p sandbox -p orchestrator   (in Lotus)", flush=True)
    subprocess.run(["cargo", "build", "--release", "-p", "sandbox", "-p", "orchestrator"], cwd=LOTUS, env=env, check=True)
    bins = "/cache/lotus-target/release"

    sandboxd = subprocess.Popen(
        [f"{bins}/sandboxd", "--listen", SANDBOXD_ADDR, "--root", "/tmp/lotus-sandboxes", "--max", "1200", "--warm", "8"],
        env=env, stderr=subprocess.PIPE, text=True)
    line = sandboxd.stderr.readline()
    print(line, end="", flush=True)
    if not line.startswith("sandboxd listening"):
        raise RuntimeError(f"sandboxd failed to start: {line}")
    return env, bins, sandboxd


def rollout_once(env: dict, bins: str, lotus: dict, out: str) -> dict:
    """One run of Lotus's rollout program against the running stack."""
    if True:
        cmd = [f"{bins}/rollout", "--server", f"{SERVER_ADDR[0]}:{SERVER_ADDR[1]}", "--sandboxd", SANDBOXD_ADDR,
               "--tasks", "data/repo_train.jsonl", "--out", out,
               *[a for k, v in lotus.items() for a in (f"--{k.replace('_', '-')}", str(v))]]
        print("\n$ " + " ".join(cmd), flush=True)
        r = subprocess.run(cmd, cwd=LOTUS, env=env, stdout=subprocess.PIPE, text=True)  # progress on stderr
        print(r.stdout, flush=True)
        with open(out, encoding="utf-8") as f:
            rollouts = f.read()
        # a copy in the cache volume too, so a failure on the way home loses nothing
        # (modal volume get rusglang-cargo lotus-runs/<file>)
        import time
        os.makedirs("/cache/lotus-runs", exist_ok=True)
        with open(time.strftime("/cache/lotus-runs/rollout-%Y%m%d-%H%M%S.jsonl"), "w", encoding="utf-8") as f:
            f.write(rollouts)
        return {"summary": r.stdout, "rollouts": rollouts, "code": r.returncode}


def stop_sunlight(d: subprocess.Popen) -> str | None:
    """Stop sl_daemon; returns the counters it prints on the way out (JSON)."""
    d.stdin.close()  # sl_daemon exits when stdin closes, printing its stats first
    d.stdin = None  # closed: communicate() must not flush it, only read stdout
    stats = None
    try:
        rest, _ = d.communicate(timeout=30)
        for line in rest.splitlines():
            if line.startswith("sl_daemon stats: "):
                stats = line[len("sl_daemon stats: "):]
                print(line, flush=True)
    except subprocess.TimeoutExpired:
        d.kill()
    return stats


@app.function(
    gpu=GPU,
    volumes={"/models": models_vol, "/cache": cache_vol},
    timeout=3600,
    # Lotus runs its sandboxes on this container's CPUs (tier 1)
    cpu=32,
    memory=131072,
)
def run(only: str, model_dir: str, num_seqs: int, cuda_graph_max_bs: int, sunlight: bool, hbm_gb: float,
        cuda_arch: str = "86", lotus: dict | None = None, host_gb: float = 16.0,
        placement: str = "local", pd: bool = False, rl: dict | None = None, kv_gb: float = 0.0,
        disk_gb: float = 0.0) -> dict | None:
    os.environ["RUSGLANG_PLACEMENT"] = "daemon" if pd else placement  # pd implies daemon placement
    os.environ["RUSGLANG_PD"] = "1" if pd else "0"
    os.environ["SUNLIGHT_DISK_GB"] = str(disk_gb)
    if not sunlight and kv_gb > 0:
        os.environ["RUSGLANG_KV_GB"] = str(kv_gb)  # A: the same KV budget B's --hbm-gb gives
    if lotus:
        # the server takes a turn up to the episode's context cap (+ that turn's output)
        os.environ["RUSGLANG_MAX_SEQ_LEN"] = str(max(49152, lotus["max_context"] + lotus["max_tokens"]))
    if lotus and lotus.get("concurrent_groups") is not None:
        engines = GPUS - 1 if only in ("train", "rl") else GPUS
        in_flight = (lotus["concurrent_groups"] or lotus["groups"]) * lotus["g"]
        os.environ["RUSGLANG_DECODE_CAP"] = str(max(4, -(-in_flight // max(engines, 1))))
    if only in ("train", "rl"):
        if GPUS < 2:
            raise SystemExit("--only train needs 2+ GPUs: rusglang on all but the last, the trainer on the last")
        os.environ["RUSGLANG_ENGINE_GPUS"] = str(GPUS - 1)
    # build.rs reruns when CUDA_ARCH changes, so switching GPUs rebuilds the kernels
    os.environ["CUDA_ARCH"] = cuda_arch
    if cuda_graph_max_bs >= 0:  # -1 = engine default (256)
        os.environ["CUDA_GRAPH_MAX_BS"] = str(cuda_graph_max_bs)
    prepare_sources()
    sh(["nvidia-smi"])
    sh(["nvcc", "--version"])
    sh(["ls", os.environ["CCCL_DIR"]])  # sanity: pinned CCCL is in the image
    try:
        if only == "kernels":
            sh(["cargo", "test", "--release", "-p", "kernels", "--", "--nocapture", "--test-threads=1"])
            return
        build_sunlight()
        steps = [
            ("example", ["cargo", "run", "--release", "--example", "example", "--", model_dir]),
            ("multiturn", ["cargo", "run", "--release", "--example", "multiturn", "--", model_dir]),
            ("offline", ["cargo", "bench", "--bench", "offline", "--", model_dir, str(num_seqs)]),
            ("server", None),  # rusglang-server + the test client below
            ("lotus", None),  # rusglang-server + sandboxd + Lotus rollouts
            ("weights", None),  # in-place weight updates over CUDA IPC
            ("train", None),  # rollout -> trainer (last GPU) -> new weights -> rollout
            ("rl", None),  # the async loop: rollout and trainer at once
        ]
        result = None
        for name, cmd in steps:
            if only not in ("all", name) or (name in ("lotus", "weights", "train", "rl") and only != name):
                continue
            # a fresh sl_daemon per program: a program's sessions (and its
            # padding session) stay open in the daemon after it exits, so the
            # next program would collide with them ("trajectory exists")
            daemon = start_sunlight(model_dir, hbm_gb, host_gb) if sunlight else None
            try:
                if name == "lotus":
                    result = lotus_rollout(model_dir, lotus or {})
                elif name == "weights":
                    weights_check(model_dir)
                elif name == "train":
                    result = train_check(model_dir, lotus or {})
                elif name == "rl":
                    result = rl_loop(model_dir, lotus or {}, rl or {})
                elif cmd is None:
                    server_check(model_dir)
                else:
                    sh(cmd)
            finally:
                if daemon is not None:
                    stats = stop_sunlight(daemon)
                    if result is not None and stats:
                        result["sunlight_stats"] = stats
        return result
    finally:
        cache_vol.commit()  # keep build artifacts even if a run fails


@app.local_entrypoint()
def main(only: str = "all", model: str = "Qwen/Qwen3-0.6B", num_seqs: int = 256, cuda_graph_max_bs: int = -1,
         sunlight: bool = False, hbm_gb: float = 16.0, host_gb: float = 16.0,
         placement: str = "local", pd: bool = False, group_prefill: bool = False,
         concurrent_groups: int = 0, train_steps: int = 3, groups_per_step: int = 1, lora_rank: int = 64,
         groups: int = 8, g: int = 8, max_tokens: int = 0, max_turns: int = 30, max_secs: int = 1500,
         tool_latency: str = "0", max_context: int = 49152, kv_gb: float = 0.0,
         tool_output_chars: int = 8000, disk_gb: float = 0.0):
    if only not in CHOICES:
        raise SystemExit(f"--only must be one of {CHOICES}, got {only!r}")
    path = model_path(model)
    if only != "kernels":
        path = download_model.remote(model)
    if only == "sglang":
        print(sglang_bench.remote(path, num_seqs))
        return
    print(f"GPU {GPU}: building kernels for sm_{CUDA_ARCH}")
    # tokens per turn: thinking models reason at length; an instruct model's turn
    # is a few hundred tokens, and a higher cap only lets a looping turn run on
    if max_tokens == 0:
        max_tokens = 8192 if "Thinking" in model else 2048
    lotus = {"groups": groups, "g": g, "max_tokens": max_tokens, "max_turns": max_turns, "max_secs": max_secs,
             # the chat format Lotus writes: thinking models open turns inside <think>
             "thinking": str("Thinking" in model).lower(),
             # GRPO groups start with their shared prompt prefilled once
             "group_prefill": str(group_prefill).lower(),
             # groups in flight at once (0 = all): the async loop's steady stream
             "concurrent_groups": concurrent_groups,
             # "15-30": every turn's tool results take 15-30 s (sessions park)
             "tool_latency": tool_latency,
             # tokens before an episode ends ContextFull
             "max_context": max_context,
             # tool output kept per call (bigger: more prefill per turn)
             "tool_output_chars": tool_output_chars}
    rl = {"train_steps": train_steps, "groups_per_step": groups_per_step, "lora_rank": lora_rank}
    if (placement == "daemon" or pd) and not sunlight:
        raise SystemExit("--placement daemon / --pd need --sunlight")
    result = run.remote(only, path, num_seqs, cuda_graph_max_bs, sunlight, hbm_gb, CUDA_ARCH, lotus, host_gb,
                        placement, pd, rl, kv_gb, disk_gb)
    if result:
        import time

        out = os.path.join("..", "Lotus", "runs", time.strftime("rollout-%Y%m%d-%H%M%S"))
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
            f.write(result["summary"])
        with open(os.path.join(out, "rollouts.jsonl"), "w", encoding="utf-8") as f:
            f.write(result["rollouts"])
        if result.get("rl"):
            with open(os.path.join(out, "rl.json"), "w", encoding="utf-8") as f:
                f.write(result["rl"])
        if result.get("trainer"):
            with open(os.path.join(out, "trainer.jsonl"), "w", encoding="utf-8") as f:
                f.write(result["trainer"])
        if result.get("sunlight_stats"):
            with open(os.path.join(out, "sunlight.json"), "w", encoding="utf-8") as f:
                f.write(result["sunlight_stats"])
        print(f"rollout exit code {result['code']}; saved to {out}")
