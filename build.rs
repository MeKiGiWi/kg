use std::{env, fs, path::Path};

fn main() {
    let shader_dir = Path::new("shaders");
    println!("cargo:rerun-if-changed=shaders");
    if !shader_dir.exists() {
        return;
    }
    let Ok(entries) = fs::read_dir(shader_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
            continue;
        };
        if !matches!(ext, "vert" | "frag" | "comp") {
            continue;
        }
        println!("cargo:rerun-if-changed={}", path.display());
        let out = Path::new(&env::var_os("OUT_DIR").unwrap())
            .join(path.file_name().unwrap())
            .with_extension(format!("{ext}.spv"));
        let status = std::process::Command::new("glslc")
            .arg(&path)
            .arg("-o")
            .arg(out)
            .status();
        match status {
            Ok(s) if s.success() => {}
            _ => panic!("glslc failed to compile {}", path.display()),
        }
    }
}
