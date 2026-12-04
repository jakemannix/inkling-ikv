"""Build the Linux x86-64 binaries of the engine (`inkling`) and of `inkling-ikv` on Modal (CPU only), from the
two local checkouts, and bring them back as one archive: target/release/{inkling,inkling-ikv} + ref/ + tools/.

    modal run tools/modal_build_linux.py --out inkling-ikv-linux.tar.gz          # from this directory

The engine checkout is ../jake_erisinky (the path in Cargo.toml). Nothing has to be pushed: the build uses the
files as they are on disk. Ubuntu 22.04 (glibc 2.35), so the binaries run in the nvidia/cuda:*-ubuntu22.04 images.
The archive is what tools/runpod_gpu_test.py of the engine repository sends to a pod.
"""
import os
import subprocess

import modal

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# INK_ENGINE_DIR: another checkout of the engine (a git worktree with a change under review, for example)
ENGINE = os.environ.get("INK_ENGINE_DIR") or os.path.join(os.path.dirname(HERE), "jake_erisinky")
SKIP = ["target", ".git", "kernels-out", "third_party", "models", "benchmarks", "**/*.gguf", "**/*.ikv"]

image = (
    modal.Image.from_registry("ubuntu:22.04", add_python="3.11")
    .apt_install("curl", "git", "build-essential", "ca-certificates")
    .run_commands("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    .env({"PATH": "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
          "CARGO_HOME": "/cache/cargo", "CARGO_TARGET_DIR": "/cache/target-ikv", "RUSTUP_HOME": "/root/.rustup",
          # quick builds: the GPU does the work, link-time optimization of the host code changes little
          "CARGO_PROFILE_RELEASE_LTO": "off", "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "16", "CARGO_PROFILE_RELEASE_DEBUG": "0"})
    .add_local_dir(ENGINE, "/src/jake_erisinky", ignore=SKIP)
    .add_local_dir(HERE, "/src/inkling-ikv-cuda", ignore=SKIP)
)
app = modal.App("inkling-ikv-build")
cache = modal.Volume.from_name("inkling-build-cache", create_if_missing=True)


@app.function(image=image, cpu=16, memory=16384, timeout=2400, volumes={"/cache": cache})
def build(note: str) -> tuple[bool, str, bytes]:
    def sh(cmd, cwd=None):
        r = subprocess.run(cmd, shell=True, cwd=cwd, text=True, capture_output=True)
        return r.returncode, (r.stdout + r.stderr)

    sh("rm -rf /work && mkdir -p /work && cp -r /src/jake_erisinky /src/inkling-ikv-cuda /work/")
    log = ""
    for name, d in (("engine", "/work/jake_erisinky"), ("inkling-ikv", "/work/inkling-ikv-cuda")):
        rc, out = sh("cargo build --release 2>&1", cwd=d)
        keep = [l for l in out.split("\n") if not l.lstrip().startswith(("Compiling", "Downloading", "Downloaded", "Updating", "Locking"))]
        log += f"===== {name}: cargo build --release (exit {rc})\n" + "\n".join(keep[-120:]) + "\n"
        if rc != 0:
            cache.commit()
            return False, log, b""
    rc, out = sh("mkdir -p /out/target/release && cp /cache/target-ikv/release/inkling /cache/target-ikv/release/inkling-ikv /out/target/release/"
                 " && strip /out/target/release/inkling /out/target/release/inkling-ikv"
                 " && cp -r /work/jake_erisinky/ref /work/jake_erisinky/tools /out/ && cp /work/inkling-ikv-cuda/tools/*.sh /out/tools/ 2>/dev/null;"
                 " echo '%s' > /out/COMMIT; ls -la /out/target/release; tar czf /tmp/a.tar.gz -C /out . && ls -la /tmp/a.tar.gz" % note.replace("'", ""))
    log += out
    cache.commit()
    return True, log, open("/tmp/a.tar.gz", "rb").read()


@app.local_entrypoint()
def main(out: str = "inkling-ikv-linux.tar.gz"):
    def head(d):
        return subprocess.run(["git", "-C", d, "log", "-1", "--format=%h %s"], text=True, capture_output=True).stdout.strip()

    ok, log, data = build.remote(f"engine {head(ENGINE)} | inkling-ikv {head(HERE)}")
    print(log)
    if not ok:
        raise SystemExit("build failed")
    open(out, "wb").write(data)
    print(f"{len(data) / 1e6:.1f} MB -> {out}")
