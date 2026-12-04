# inkling-ikv

Pre-compiled `.ikv` KV-cache cartridges, instant multi-file stitching, an interactive coding/document-search agent TUI, and a local **OpenAI-compatible HTTP API server** for **Thinking Machines' Inkling 2 Mini** (`inkling2_loop`), built on top of [`erisinky` (`../inkling-engine`)](https://github.com/Eriskii/erisinky).

- **Part 1 — KV Cartridges & Sparse Paging:** [Pre-Processed KV Cartridges & Sparse Paging (`eriskii.net/research/inkling-ikv`)](https://eriskii.net/research/inkling-ikv)
- **Part 2 — Faster Decoding & Mechanistic Compression:** [Accelerating Inkling 2 Mini (`eriskii.net/research/inkling-turbo`)](https://eriskii.net/research/inkling-turbo)

Compile source files or document archives **once** (offline or while the GPU is idle) into content-hashed, 4 KiB-aligned `IKV1` cartridges on disk, then stitch whole files or arbitrary `sed`/`head`/`tail`/`cat` line ranges directly into live KV context in milliseconds — skipping full prompt prefill.

## `--fast` (Default ON) vs `--slow`

Interactive and serving commands (`tui`, `harness`, `serve`, `api`) enable **`--fast` by default**:

- **`--fast` *(default ON)*:** Activates the flagship faster interp'd preset:
  - **DSpark + `.ikv`-SAM speculative decoding** (`../inkling-engine/models/mtp.safetensors`) with M5 Pro cost-aware Adaptive-$K$ and exact rejection sampling (`dt = 1.00`).
  - **`--turbo ws3p`** (`WS3P(mass)`): all 3 recurrent passes intact, stage-differential batch-invariant MoE routing `[m85, tk2, m70, m75, m85]`, and QuaRot block-32 WHT `moe_down` Q4_0 (`dnQ4wht`, decode-only — prefill and `.ikv` packing stay exact Q8/Q5).
  - **`--think-compress 5.0 --think-compress-coda`** (`L17-Coda`): mechanistic thinking-only steering along the layer-17 effort/density direction (`../inkling-engine/models/think_effort_l17.f32`), gated strictly to `<|content_thinking|>` (`0.000%` effect on final answers or tool calls).
- **`--slow` *(alias `--no-fast`)*:** Negates `--fast` and runs the **unmodified exact 3-pass lossless** Inkling 2 Mini baseline (no speculative drafter, no MoE pruning/WHT, no thinking steering). If both `--fast` and `--slow` are passed, the last flag wins.
- **Explicit overrides still win:** Passing `--turbo ws2p`, `--think-compress 0`, `--think-compress 3.0`, or `--slow --spec` (lossless DSpark without Turbo or L17 compression) overrides only the corresponding component.
- **Verification & packing commands** (`pack`, `read`, `inspect`, `check`, `task-bench`) always remain 100% unmodified exact lossless.

## OpenAI-Compatible HTTP API (`serve` / `api`)

`inkling-ikv serve` (alias `inkling-ikv api`) runs a zero-dependency local OpenAI-compatible HTTP/1.1 server on `http://127.0.0.1:8080/v1` with **`--fast` ON by default**:

```sh
# OpenAI API with auto .ikv workspace matching & stitching (--fast ON by default)
./target/release/inkling-ikv serve --dir /path/to/repo --port 8080

# Pure standalone OpenAI API (no .shadow-ikv/ directory or workspace scanning)
./target/release/inkling-ikv serve --port 8080 --no-ikv

# Unmodified exact 3-pass lossless baseline
./target/release/inkling-ikv serve --port 8080 --slow
```

**Endpoints (`http://127.0.0.1:8080`):**
- `GET /health` — active backend label (e.g. `SPARSE 262.1K (KV4·P64·TopK=128)+WS3P(mass)+L17c(5.0)`), context ceiling, `.shadow-ikv` counts, and cumulative `.ikv` stitch stats.
- `GET /v1/models` and `GET /v1/models/inkling-2-mini` (aliases `/models`, `/models/<id>`).
- `POST /v1/chat/completions` (alias `/chat/completions`) — supports non-streaming JSON and `stream: true` SSE, `reasoning_content`, OpenAI `tools` / `tool_calls`, `effort` / `reasoning_effort` (`0.0..1.0` or `none|low|medium|high|max`), CORS (`OPTIONS`), and transparent rolling-hash `.ikv` stitching for workspace files present in `messages`.

**Python (`openai` SDK):**
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
resp = client.chat.completions.create(
    model="inkling-2-mini",
    messages=[{"role": "user", "content": "Explain QuaRot in two sentences."}],
    temperature=1.0,
    extra_body={"effort": 0.2},
    stream=True,
)
for chunk in resp:
    delta = chunk.choices[0].delta
    if delta.content:
        print(delta.content, end="", flush=True)
```

**`curl`:**
```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"What is 17 * 23?"}],"effort":0.1}'
```

### From the harness you already use (this branch)

The server answers in three formats on the one port, so a harness that is set up for one of them needs a new
address and nothing else:

| The harness speaks | Give it | Checked with |
|---|---|---|
| OpenAI chat completions | base URL `http://127.0.0.1:8080/v1` | OpenCode 2.2.5 |
| Anthropic Messages | `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` | Claude Code 2.1.335 |
| Ollama | `OLLAMA_HOST=127.0.0.1:8080`, or start the server with `--port 11434` when Ollama itself is not running | `ollama list`, `show`, `ps`, `run` (0.32) |

```sh
# Claude Code
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=local claude --model inkling-2-mini

# OpenCode: a provider in opencode.json, then `opencode -m inkling/inkling-2-mini`
#   "provider": {"inkling": {"npm": "@ai-sdk/openai-compatible", "options": {"baseURL": "http://127.0.0.1:8080/v1"},
#                            "models": {"inkling-2-mini": {}}}}

# a program written for Ollama
OLLAMA_HOST=127.0.0.1:8080 ollama run inkling-2-mini
```

Any model name is accepted. More endpoints than the list above: `POST /v1/messages` and
`/v1/messages/count_tokens` (Anthropic), `POST /api/chat` and `/api/generate`, `GET /api/tags`, `/api/ps`,
`/api/version`, `POST /api/show` (Ollama). `stop`, `stream_options.include_usage` and `tool_choice: "none"` are
understood. Not there: images, structured output (`response_format`, `format`), embeddings, OpenAI's Responses API
(`/v1/responses`), Ollama's model management.

**The conversation stays in the context between requests.** A harness sends the whole conversation again with
every turn. The server keeps the context of the last prompt (as a fork of the pool's session; needs the engine's
`fork_session`), and a request whose prompt begins with all of it reads only what is new. Text that a cartridge
covers is mounted as before; the two combine. Measured on an Apple M4 Max with the stock model, sparse pool:

| | Tokens of the prompt | Time until the answer starts |
|---|---|---:|
| Claude Code, first request of a task | 13,641 read | 15.5 s |
| Claude Code, the request after its tool call | 13,640 kept, 1,768 read | 3.9 s (19.6 s without the kept context) |
| OpenCode, the request after its tool call | 10,582 kept, 3,875 read | 9.2 s |
| A file of 15,645 tokens pasted into the first message | 15,645 mounted from its cartridge, 47 read | 0.65 s |
| The next turn, with a second file of 8,463 tokens | 15,691 kept, 8,463 mounted, 55 read | 0.88 s |
| A turn after that | 24,208 kept, 25 read | 0.22 s |

- The pool keeps two conversations (`INK_SERVE_KEEP`, at most 4) and takes the one that covers most of a prompt.
  A prompt under 1,024 tokens (`INK_SERVE_KEEP_MIN`) is not kept: a harness sends small requests of its own
  between turns (a title, a topic check), and they must not push the conversation out. With `--dense` one
  conversation is kept and any other request writes over it.
- With the pool, the answer after a kept context can differ from the answer after reading the same prompt from
  the start: its K/V has 4 bits per value and depends on the calls that built the context. With `--dense` the
  two gave the same answer.
- `INK_SERVE_REUSE=0` starts every request from an empty context, as upstream's server does.
- The server prints one line per request (`INK_SERVE_QUIET=1`: none):
  `[serve] #2 prompt 15408 tok: kept 13640, read 1768, mounted 0 (0 cartridges) in 3942 ms | answer 65 tok at 29.5 tok/s (stop) | 1 kept contexts`.
  `INK_SERVE_DEBUG=1` adds where a prompt and a kept context differ when none fits; `INK_SERVE_DUMP=dir` writes
  every request body to a file.

For tools, the server follows the model's chat template in both directions: a tool call reaches the client as the
function name and the arguments object (the model writes `{"name":..,"args":{..}}`), also in a streaming response,
and the calls and results a client sends back go into the context in the model's own form. `reasoning_effort`
names have the template's values (`low` 0.2, `medium` 0.7, `high` 0.9, `xhigh` and `max` 0.99).

Run so far: an Apple M4 Max (Metal) with the stock model, exact and fast mode, the three clients of the table
with one small task each; the Q2_K model with a test client (three turns, a tool call). An RTX 5080 (CUDA) with
the Q2_K model and the test client: pool and dense, exact and fast mode, cartridges, the three formats; there a
turn that finds its conversation kept starts after 0.2 s and answers at 122 tokens/s. On an AMD card (a contributor's
Radeon RX 6750 XT, ROCm) `check` and `read --sparse` ran, with cartridges mounted on the GPU; the server did not.
Not run: the harnesses against a server on an NVIDIA card, the server on an AMD card, long sessions, two
conversations at once, a conversation that reaches the context limit.

## When to Use What

| Goal | Command | Notes |
|---|---|---|
| **Coding agent on a real repo** *(recommended)* | `inkling-ikv tui --dir <repo>` | Defaults to `--fast` (`WS3P + L17-Coda`), `--sparse -c 262144`, `WHT-KV4` end-to-end (`--kv-bits 4 --pool-bits 4`), incremental `.shadow-ikv/`, `/diff` + `/undo`, Seatbelt sandbox ON. |
| **Local OpenAI API endpoint** | `inkling-ikv serve --port 8080` *(or add `--no-ikv`)* | Drop-in `http://127.0.0.1:8080/v1` endpoint (`--fast` ON by default; auto-stitches fresh workspace `.ikv` cartridges unless `--no-ikv` is set). |
| **Exact unmodified lossless baseline** | Add `--slow` to `tui` or `serve` | Disables `WS3P`, `DSpark`, and `L17-Coda` for bit-exact 3-pass inference. |
| **Multi-file document search (read-only)** | `inkling-ikv tui --dir <docs> -c 262016 --notools` | Exposes only `list_files` + `read_file`. Ingested 20 full essays (`118.1K` tok) in `9.35 s` (`25.5×` faster/byte than Sparse raw; `410 ms` vs `40.7 s` on a 42K-token glossary). |
| **Disk-tight archive / fast gist** | Add `--kv-bits 3` *(keep `--pool-bits 4`)* | `WHT-K3V2` on disk (`5.25 KiB/tok`, `6.10×` compression). Faster & 35% smaller on SSD, with softer verbatim proper-noun recall (`78/100` vs `89/100` on `KV4`). |
| **Short cold session (`< 70K`) without `.ikv`** | `inkling-ikv tui --dense -c 128000 --no-ikv` | Dense FP16 wins raw prefill & decode under ~70K when no cartridges exist. |
| **One-shot cartridge Q&A** | `inkling-ikv pack` + `inkling-ikv read --ikv a.ikv,b.ikv -p "..."` | Mounts and stitches standalone files behind any `--system` prompt at `seam = 0`. |

**Defaults & pitfalls:**
- Keep **`--pool-bits 4`** (live `WHT-KV4` pool) whenever mounting `.ikv` cartridges — `--pool-bits 3` double-quantizes 2-bit Values (`16.3×` worse slice KL).
- Keep **`--temp 1.0`** (Inkling's default) for agent loops; `--greedy` (`--temp 0`) tends to loop on overlapping slices and scored worst in `matrix_v2`.
- Keep **`--seam 0`** (cartridges strip an 8-token BOS sink prefix offline, halving blind stitch KL to `0.015`).

## Storage Codecs (`--kv-bits`)

| Flag | Codec | Bytes / Token (Global) | Compression vs FP16 | Best For |
|---|---|---:|---:|---|
| `--kv-bits 4` *(CLI default)* | `WHT_KV4` | `8.25 KiB/tok` | `3.88×` | **Default** for coding agents & exact entity/quote search (`M9`) |
| `--kv-bits 43` / `42` / `32` | `WHT_DELTA43/42/32` | `7.27 / 6.27 / 5.25 KiB/tok` | `4.4× / 5.1× / 6.1×` | Experimental cross-pass delta KV codecs |
| `--kv-bits 3` | `WHT_K3V2` | `5.25 KiB/tok` | **`6.10×`** | Archival disk savings & fast topical browsing (`M3`) |
| `--kv-bits 16` | `FP16` | `32.0 KiB/tok` | `1.00×` | Bit-exact roundtrip verification |

## Models & Auto-Download

On first run (or explicitly via `inkling-ikv download`), missing model weights are **automatically downloaded** (resumable via system `curl` with atomic `.part` rename) into **`~/.inkling/models/`**:

| File | Size | Purpose | Auto-Download Source |
|---|---:|---|---|
| `Inkling-2-Mini-Q4_K_M.gguf` | `16.3 GiB` | Base model weights | [`lmstudio-community/Inkling-2-Mini-GGUF`](https://huggingface.co/lmstudio-community/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-Q4_K_M.gguf) |
| `mtp.safetensors` | `606 MiB` | Official DSpark MTP drafter (used by `--fast` / `--spec`) | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/mtp.safetensors) |
| `think_effort_l17.f32` | `9 KiB` | Layer-17 thinking compression vector | **Built directly into the binary** (no download needed) |

**Manual placement:** Drop `Inkling-2-Mini-Q4_K_M.gguf` and `mtp.safetensors` into **`~/.inkling/models/`** (or `./models/` next to the binary). Existing local copies are reused automatically before downloading, in this priority order:
1. Explicit CLI flags (`-m PATH`, `--dspark PATH`, `--think-compress-dir PATH`)
2. `$INKLING_MODELS_DIR/` (if set)
3. `<exe_dir>/models/` and `<exe_dir>/`
4. `./models/` and `../inkling-engine/models/`
5. `~/.inkling/models/` *(canonical default)*
6. LM Studio cache (`~/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/` for the base GGUF)

**Controls:** Set `INKLING_MODELS_DIR=/custom/path` to change the cache/download folder, `INKLING_NO_AUTO_DOWNLOAD=1` to disable auto-downloads, or `HF_TOKEN=...` if authenticating with Hugging Face.

## Build & Usage

Requires macOS on Apple Silicon with Metal 4 and a sibling checkout of `../inkling-engine`.

On Linux with an NVIDIA card (CUDA) or an AMD card (ROCm) the same commands work with the engine's CUDA / ROCm
backend. The engine's `docs/nvidia_guide.md` is the short guide for a card with 12 to 24 GB: which model to use, how
to pack cartridges ahead of time, how large a pool (`-c`) a card holds, and what speeds to expect. On those cards a
`--kv-bits 4` cartridge is mounted on the GPU from the bytes of the file (0.2 s for 29,000 tokens on an RTX 4070 Ti).

```sh
cargo build --release

# Optional: pre-download base GGUF (16.3 GiB) + DSpark drafter (606 MiB) into ~/.inkling/models/
./target/release/inkling-ikv download

# Interactive coding agent (--fast ON by default: Sparse 256K + WHT-KV4 + WS3P + L17-Coda)
./target/release/inkling-ikv tui --dir /path/to/repo

# Local OpenAI-compatible HTTP API (http://127.0.0.1:8080/v1, --fast ON by default)
./target/release/inkling-ikv serve --dir /path/to/repo --host 127.0.0.1 --port 8080

# Standalone OpenAI API without workspace .ikv scanning, or exact baseline (--slow)
./target/release/inkling-ikv serve --port 8080 --no-ikv
./target/release/inkling-ikv serve --port 8080 --slow

# Read-only document search (--notools: list_files + read_file only)
./target/release/inkling-ikv tui --dir /path/to/docs -c 262016 --notools

# Pack, inspect, and query standalone .ikv cartridges
./target/release/inkling-ikv pack -i ../inkling-engine/src/engine.rs -o engine.ikv
./target/release/inkling-ikv inspect engine.ikv
./target/release/inkling-ikv read --ikv engine.ikv,session.ikv -p "How does KV reservation work?"

# Verification & benchmarks (always exact lossless)
./target/release/inkling-ikv check -n 32 -c 8192
./target/release/inkling-ikv task-bench --effort 0.1 --with-kv4
```

### TUI Harness Commands & Options

Interactive slash commands: `/help`, `/tokens` (Dual Token Telemetry), `/shadow` (`.shadow-ikv/` status), `/pack-now`, `/mount <path>`, `/diff` (latest edit diff), `/undo` (LIFO atomic undo + shadow sync), `/sparse`, `/dense`, `/sandbox [on|off]`, `/effort <f>`, `/temp <f>`, `/transcript`, `/clear`, `/quit`.

| Option | Description |
|---|---|
| `--fast` / `--slow` (`--no-fast`) | Flagship `WS3P + L17-Coda` preset (**default ON** for `tui`/`harness`/`serve`/`api`) vs unmodified exact 3-pass lossless baseline |
| `--spec` / `--dspark PATH` / `--spec-k N` | Lossless DSpark + `.ikv`-SAM drafter override (`--spec-k 0` = M5 Pro cost-aware Adaptive-$K$, `1..=7` = fixed) |
| `--turbo MODE` / `--ws-patch PATH` / `--n-pass N` | Turbo / weight-space preset override (`lossless`, `clean`, `ws-clean`, `ws3p`, `ws3p-lcd`, `ws2p`, `ws2p-exact`, `safe`, `balanced`, `fast`, `max`) |
| `--think-compress F` / `--think-compress-coda` / `--think-compress-dir P` | Mechanistic thinking-only `L17` steering scale (`0.0` = off; default `5.0` coda-only under `--fast`) |
| `--loop-cd MODE` / `--loop-cd-omega F` / `--loop-cd-alpha F` | Opt-in Loop-wise Contrastive Decoding (`off`, `hidden`, `logits`, `adaptive`) |
| `--dir PATH` / `--shadow PATH` | Workspace root & `.shadow-ikv/` cache path |
| `--host ADDR` / `--port N` | Bind address & port for `serve` / `api` (defaults: `127.0.0.1:8080`) |
| `--sparse` / `--dense` | Live KV backend (`Kv256k-Sparse` 256K default vs. Dense FP16 32K) |
| `--kv-bits 4\|3\|16\|43\|42\|32` / `--pool-bits 4\|3` | On-disk `.ikv` codec & live sparse RAM pool codec (both default `4`) |
| `--notools` | Read-only mode: expose only `list_files` and `read_file` |
| `--no-ikv` / `--no-slice-ikv` / `--no-shadow` | Disable `.ikv` caching/stitching (works in `tui` and `serve`), disable `sed`/`head`/`tail` slicing, or pause background packing |
| `--sandbox` / `--no-sandbox` | macOS Seatbelt workdir-only no-net shell jail (default ON) |
| `--effort F` / `--temp T` / `--greedy` | Reasoning effort (default `0.1`) and sampling temperature (default `1.0`) |
| `-c, --ctx N` / `-n N` / `--plain` | Context ceiling, max tokens per turn, and line-based non-TUI REPL |

## Benchmarks Summary (Apple M5 Pro, 48 GB)

### Paired Official Reasoning Benchmarks: `--slow` Baseline vs `--fast` Default (`temp = 1.0`)

310 paired tasks (`620` live runs) evaluated with deterministic graders on `inkling-ikv serve`:

| Benchmark | `N` | `--slow` Baseline | `--fast` (`WS3P + L17-Coda`) | Exact McNemar $p$ | Tokens | Decode Speed | Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **HumanEval+** (`eff=0.15`) | 164 | 92.68% (`152/164`) | 90.85% (`149/164`) | `0.453` | `-12.3%` | `62.1 → 100.2 tok/s` | **`1.78×`** (`25.3m → 14.2m`) |
| **AIME 2025** (`eff=0.50`) | 30 | 83.33% (`25/30`) | 80.00% (`24/30`) | `1.000` | `-12.4%` | `58.0 → 80.6 tok/s` | **`1.58×`** (`54.0m → 34.1m`) |
| **GPQA Diamond** (`eff=0.50`) | 100 | 79.00% (`79/100`) | 75.00% (`75/100`) | `0.523` | `-25.1%` | `59.6 → 83.1 tok/s` | **`1.85×`** (`82.4m → 44.6m`) |
| **GraphWalks BFS** (`64K`, `eff=0.50`) | 16 | 50.00% (`8/16`) | **56.25% (`9/16`)** | `1.000` | `+11.2%` | **`36.3 → 119.7 tok/s`** (`3.30×`) | **`2.97×`** (`19.5m → 6.6m`) |
| **Combined** | **310** | **85.16%** (`264`) | **82.90%** (`257`) | **`0.281`** | **`-17.8%`** | **`1.35×–3.30×`** | **`1.82×`** (`181.2m → 99.5m`) |

### `.ikv` Cartridge & Sparse Context Benchmarks

- **Multi-file Rust coding (`matrix_v2`):** `M3` finished fastest overall (`366.4 s` vs `467.7 s` Sparse control / `402.3 s` Dense control; `54×` faster 3-file read); `M9` (`WHT-KV4` end-to-end) achieved the lowest TTFT (`24.9 s`) and a clean `6.0/6` zero-warning patch.
- **Multi-file `--notools` document search (47-file Ziz archive):** `M9` read 20 files (`118.1K` tok) in `9.35 s` total wait (`25.5×` faster/byte than Sparse control `M4`, `12.5×` faster/byte than Dense control `M2`) with `A- (89/100)` factual accuracy; `M3` finished in `143.7 s` (`5.90 s` read wait, `B- 78/100`).
- **Hybrid `sed` / `tail` slicing:** EOF `tail` ran `8.9×` faster on dense (`KL 0.014`, `16/16` argmax); mid-file `sed` ran `3.04×` faster (`KL 0.020`, `16/16` argmax; `75.5K` tok across 25 live slices in `1.21 s`).
- **25-task multi-hop eval:** Sparse + CoT (`effort=0.1`) hit **`25/25 (100%)`**; blind `K3V2` `.ikv` hit `14/15` on real code at `29.7×` faster TTFT.

## License

Licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — Copyright (C) 2026 Eris. See [LICENSE](LICENSE) for the full text.

This license covers the source code only; Inkling 2 Mini model weights are not included in this repository and remain under their own terms.
