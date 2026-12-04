use std::env;
use std::path::PathBuf;

fn main() {
    let fi_include = env::var("FLASHINFER_INCLUDE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("../third_party/flashinfer/include"));
    assert!(
        fi_include.join("flashinfer").is_dir(),
        "FlashInfer headers not found at {} (run `git submodule update --init`)",
        fi_include.display()
    );

    let arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "86".into());

    // FlashInfer is Linux-only (GCC attributes in its headers), so on Windows -
    // or with RUSGLANG_NO_CUDA=1 - skip the CUDA build. `cargo check` still
    // type-checks all the Rust; only linking/running needs the real library.
    println!("cargo:rerun-if-env-changed=RUSGLANG_NO_CUDA");
    let windows = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    if windows || env::var_os("RUSGLANG_NO_CUDA").is_some() {
        println!("cargo:warning=skipping CUDA/FlashInfer build (check-only); build on Linux to link");
        return;
    }

    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=FLASHINFER_INCLUDE");
    println!("cargo:rerun-if-env-changed=CCCL_DIR");
    println!("cargo:rerun-if-changed=csrc");

    let mut b = cc::Build::new();
    b.cuda(true)
        .cudart("static")
        .flag(format!("-gencode=arch=compute_{arch},code=sm_{arch}"))
        .flag("-std=c++17")
        .flag("-O3")
        .flag("-use_fast_math")
        .flag("-DFLASHINFER_ENABLE_BF16")
        .flag("-DFLASHINFER_ENABLE_F16")
        // same as FlashInfer's own JIT flags: std::max etc. in device code, device lambdas
        .flag("--expt-relaxed-constexpr")
        .flag("--expt-extended-lambda")
        // FlashInfer / CUDA headers are noisy under -Wall -Wextra; keep the log readable
        .warnings(false)
        .flag("-diag-suppress=177,550");
    b.flag("-Xcompiler=-fPIC");

    // FlashInfer needs a newer CCCL (cub / thrust / libcu++) than the one that
    // ships with the CUDA toolkit (e.g. <cuda/cmath>). Point CCCL_DIR at a CCCL
    // checkout (FlashInfer pins one in 3rdparty/cccl); -I dirs are searched
    // before the toolkit's own include dir, so these win.
    // Falls back to ../third_party/cccl when that checkout exists.
    let cccl = env::var("CCCL_DIR")
        .map(PathBuf::from)
        .ok()
        .or_else(|| Some(PathBuf::from("../third_party/cccl")).filter(|p| p.is_dir()));
    if let Some(cccl) = cccl {
        for sub in ["libcudacxx/include", "cub", "thrust"] {
            let p = cccl.join(sub);
            assert!(p.is_dir(), "CCCL_DIR: {} not found", p.display());
            b.include(p);
        }
    }

    b.include(&fi_include)
        .include("csrc")
        .files(["csrc/ops.cu", "csrc/attention.cu"])
        .compile("rusglang_kernels");

    // static cudart needs these on Linux
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        for lib in ["rt", "dl", "pthread"] {
            println!("cargo:rustc-link-lib={lib}");
        }
    }
}
