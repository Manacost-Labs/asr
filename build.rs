use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=metal/frontend.m");
    println!("cargo:rerun-if-changed=metal/frontend.metal");
    if env::var("TARGET").unwrap() != "aarch64-apple-darwin" { return; }
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let object = dir.join("frontend.o");
    assert!(Command::new("xcrun").args(["clang","-arch","arm64","-O3","-fobjc-arc",
        "-mmacosx-version-min=11.0","-c","metal/frontend.m","-o"]).arg(&object).status().unwrap().success());
    assert!(Command::new("ar").arg("rcs").arg(dir.join("libfrontend.a")).arg(object).status().unwrap().success());
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static=frontend");
    for lib in ["Metal","Foundation"] { println!("cargo:rustc-link-lib=framework={lib}"); }
    println!("cargo:rustc-link-lib=objc");
}
