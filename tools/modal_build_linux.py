"""Build the Linux x86-64 binaries of the engine (`inkling`) and of `inkling-ikv` on Modal (CPU only), from the
two local checkouts, and bring them back as one archive: target/release/{inkling,inkling-ikv} + ref/ + tools/.

    modal run tools/modal_build_linux.py --out inkling-ikv-linux.tar.gz          # from this directory

The engine checkout is the one Cargo.toml names (the path of the `inkling` dependency; INK_ENGINE_DIR=dir takes
another checkout, a git worktree with a change under review for example). Nothing has to be pushed: the build
uses the files as they are on disk. Ubuntu 22.04 (glibc 2.35), so the binaries run in the nvidia/cuda:*-ubuntu22.04 images.
The archive is what tools/runpod_gpu_test.py of the engine repository sends to a pod.
"""
import os
import re
import subprocess

import modal

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def engine_path():
    """The path of the `inkling` dependency as Cargo.toml has it ("" inside the container, where the files are
    already in the image)."""
    try:
        m = re.search(r'^inkling\s*=\s*\{\s*path\s*=\s*"([^"]+)"', open(os.path.join(HERE, "Cargo.toml")).read(), re.M)
    except OSError:
        return ""
    return m.group(1) if m else ""


ENGINE_REL = engine_path()
ENGINE = os.environ.get("INK_ENGINE_DIR") or os.path.realpath(os.path.join(HERE, ENGINE_REL or "../inkling-engine"))
SKIP = ["target", ".git", "kernels-out", "third_party", "models", "benchmarks", "**/*.gguf", "**/*.ikv"]

image = (
    modal.Image.from_registry("ubuntu:22.04", add_python="3.11")
    .apt_install("curl", "git", "build-essential", "ca-certificates")
    .run_commands("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    .env({"PATH": "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
          "CARGO_HOME": "/cache/cargo", "CARGO_TARGET_DIR": "/cache/target-ikv", "RUSTUP_HOME": "/root/.rustup",
          # quick builds: the GPU does the work, link-time optimization of the host code changes little
          "CARGO_PROFILE_RELEASE_LTO": "off", "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "16", "CARGO_PROFILE_RELEASE_DEBUG": "0"})
    .add_local_dir(ENGINE, "/src/engine", ignore=SKIP)
    .add_local_dir(HERE, "/src/ikv", ignore=SKIP)
)
app = modal.App("inkling-ikv-build")
cache = modal.Volume.from_name("inkling-build-cache", create_if_missing=True)


@app.function(image=image, cpu=16, memory=16384, timeout=2400, volumes={"/cache": cache})
def build(note: str, engine_name: str) -> tuple[bool, str, bytes]:
    # engine_name: the directory name Cargo.toml expects beside this repository
    def sh(cmd, cwd=None):
        r = subprocess.run(cmd, shell=True, cwd=cwd, text=True, capture_output=True)
        return r.returncode, (r.stdout + r.stderr)

    sh(f"rm -rf /work && mkdir -p /work && cp -r /src/engine /work/{engine_name} && cp -r /src/ikv /work/ikv")
    log = ""
    for name, d in (("engine", f"/work/{engine_name}"), ("inkling-ikv", "/work/ikv")):
        rc, out = sh("cargo build --release 2>&1", cwd=d)
        keep = [l for l in out.split("\n") if not l.lstrip().startswith(("Compiling", "Downloading", "Downloaded", "Updating", "Locking"))]
        log += f"===== {name}: cargo build --release (exit {rc})\n" + "\n".join(keep[-120:]) + "\n"
        if rc != 0:
            cache.commit()
            return False, log, b""
    rc, out = sh("mkdir -p /out/target/release && cp /cache/target-ikv/release/inkling /cache/target-ikv/release/inkling-ikv /out/target/release/"
                 " && strip /out/target/release/inkling /out/target/release/inkling-ikv"
                 f" && cp -r /work/{engine_name}/ref /work/{engine_name}/tools /out/ && cp /work/ikv/tools/*.sh /out/tools/ 2>/dev/null;"
                 " echo '%s' > /out/COMMIT; ls -la /out/target/release; tar czf /tmp/a.tar.gz -C /out . && ls -la /tmp/a.tar.gz" % note.replace("'", ""))
    log += out
    cache.commit()
    return True, log, open("/tmp/a.tar.gz", "rb").read()


@app.local_entrypoint()
def main(out: str = "inkling-ikv-linux.tar.gz"):
    def head(d):
        return subprocess.run(["git", "-C", d, "log", "-1", "--format=%h %s"], text=True, capture_output=True).stdout.strip()

    ok, log, data = build.remote(f"engine {head(ENGINE)} | inkling-ikv {head(HERE)}", os.path.basename(os.path.normpath(ENGINE_REL)) or "inkling-engine")
    print(log)
    if not ok:
        raise SystemExit("build failed")
    open(out, "wb").write(data)
    print(f"{len(data) / 1e6:.1f} MB -> {out}")
