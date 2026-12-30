use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(validate_cuda)");
    println!("cargo:rerun-if-env-changed=MANACOST_VALIDATE");
    if env::var_os("MANACOST_VALIDATE").is_some() && env::var("TARGET").unwrap()=="x86_64-unknown-linux-gnu" {
        println!("cargo:rerun-if-changed=cuda/reference.cpp");
        println!("cargo:rerun-if-changed=cuda/frontend.cu");
        println!("cargo:rustc-cfg=validate_cuda");
        let dir=PathBuf::from(env::var_os("OUT_DIR").unwrap());
        let obj=dir.join("reference.o");
        assert!(Command::new("g++").args(["-std=c++17","-O3","-ffast-math","-march=native","-c","cuda/reference.cpp","-o"]).arg(&obj).status().unwrap().success());
        assert!(Command::new("ar").arg("rcs").arg(dir.join("libreference.a")).arg(&obj).status().unwrap().success());
        println!("cargo:rustc-link-search=native={}",dir.display());
        println!("cargo:rustc-link-lib=static=reference");
    }

    println!("cargo:rerun-if-changed=metal/frontend.m");
    println!("cargo:rerun-if-changed=metal/frontend.metal");
    if env::var("TARGET").unwrap().starts_with("x86_64-pc-windows") {
        println!("cargo:rerun-if-changed=cuda/frontend.cu");
        println!("cargo:rerun-if-changed=tools/ptx.py");
        let ptx=PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("frontend.ptx");
        assert!(Command::new("python").arg("tools/ptx.py").arg(ptx).status().unwrap().success(),
                "Cannot compile CUDA kernels. Install requirements.txt with this Python interpreter.");
    }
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
