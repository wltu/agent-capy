fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let microvm_enabled = std::env::var_os("CARGO_FEATURE_MICROVM").is_some();

    println!("cargo:rerun-if-changed=src/vz_shim.m");

    if target_os == "macos" && microvm_enabled {
        #[cfg(target_os = "macos")]
        {
            cc::Build::new()
                .file("src/vz_shim.m")
                .flag("-fobjc-arc")
                .flag("-ObjC")
                .compile("capy_vz_shim");
            println!("cargo:rustc-link-lib=framework=Virtualization");
            println!("cargo:rustc-link-lib=framework=Foundation");
        }
    }
}
