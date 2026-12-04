use std::env;
use std::path::PathBuf;

// Links libsunlight_node.so (SunLight's C API) from SUNLIGHT_LIB_DIR, the CMake
// build dir of SunLight with -DSUNLIGHT_WITH_CUDA=ON. Like kernels/, skipped on
// Windows or with RUSGLANG_NO_CUDA=1, so `cargo check` still works there.
fn main() {
    println!("cargo:rerun-if-env-changed=SUNLIGHT_LIB_DIR");
    println!("cargo:rerun-if-env-changed=RUSGLANG_NO_CUDA");
    let windows = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    if windows || env::var_os("RUSGLANG_NO_CUDA").is_some() {
        println!("cargo:warning=skipping libsunlight_node link (check-only)");
        return;
    }
    let dir = PathBuf::from(env::var("SUNLIGHT_LIB_DIR").unwrap_or_else(|_| "../../SunLight/build".into()));
    assert!(
        dir.join("libsunlight_node.so").is_file(),
        "libsunlight_node.so not found in {} (set SUNLIGHT_LIB_DIR)",
        dir.display()
    );
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=dylib=sunlight_node");
    // rpath for this crate's own binaries (sl_daemon). Cargo doesn't pass link
    // args on to dependents, so rusglang's binaries need LD_LIBRARY_PATH.
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
}
