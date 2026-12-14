# CUDA Rust agent instructions

Repository-wide guidance. When a subdirectory has its own `AGENTS.md`, that file
is the primary guide for the conventions and workflows of that component; this
one covers what applies everywhere.

## Choose the workspace before running Cargo

The root `Cargo.toml` is the stable host workspace. Its members are
`cuda-bindings`, `cuda-core`, `cuda-core-derive`, `cuda-async`, and
`cuda-repr`. `cuda-oxide/` and `cutile-rs/` are separate nested workspaces,
excluded from the root workspace. Running `cargo test` at the root tests the
host workspace; it does not test either kernel programming model.

Run commands from the workspace that owns the package. For example, from the
repository root:

```bash
cargo check -p cuda-core
(cd cuda-oxide && cargo test -p cuda-macros)
(cd cutile-rs && cargo test -p cutile-ir)
just -f cuda-oxide/Justfile check
```

These commands have different prerequisites; see each component's README and
contribution guide. There is no root `Justfile`. The SIMT recipes live in
`cuda-oxide/Justfile` and run with `cuda-oxide/` as their working directory.

## Component map

- `cuda-bindings/`, `cuda-core/`, `cuda-core-derive/`, `cuda-async/`, and
  `cuda-repr/` — shared host crates in the root workspace. Both kernel stacks
  depend on these by path.
- `cuda-oxide/` — the SIMT model. Its `Cargo.toml` explicitly lists workspace
  members under `crates/`; its `rust-toolchain.toml` pins the stable release
  (`1.99.1`) and `rustc-dev` / `llvm-tools` components needed for `rustc_private`
  (unlocked via `RUSTC_BOOTSTRAP=1`). The book is `cuda-oxide/cuda-oxide-book/`, and
  `cuda-oxide/intrinsics/` holds the intrinsic catalog and ABI ledger.
  `cuda-oxide/crates/rustc-codegen-cuda/` declares its own workspace and inherits
  the SIMT toolchain pin. Examples and test fixtures can also declare separate
  workspaces; a parent `--workspace` command does not include them.
- `cutile-rs/` — the Tile model, with its own workspace and stable toolchain
  pin. Its member crates are directly under `cutile-rs/`, and its book is
  `cutile-rs/cutile-book/`. `cuda-tile-rs` is outside `default-members` because
  its build downloads and compiles LLVM; `--workspace` includes it unless
  explicitly excluded.
- `docs/` — the umbrella landing page and `docs/build_all_docs.sh`, which builds
  the combined documentation site. The component books retain their own sources.
  `docs/testing/concurrency-audit.md` gives the rules for concurrency tests
  (write handshakes and failing watchdogs, never sleeps or latency as proof).

## Architecture

Both kernel models share the host runtime at the repository root and can run on
the same stream over the same device buffers:

- `cuda-bindings` generates types and constants from CUDA headers with bindgen
  and loads `libcuda`/`libcurand` at run time through `libloading`. It needs
  the CUDA headers (`cuda.h`, `curand.h`) at build time but not a driver or
  `libcuda.so` at link time; driver-dependent tests are `#[ignore]`d.
- `cuda-core` is the safe RAII layer (contexts, streams, events, modules,
  `DeviceBuffer`, pinned memory, VMM, launches) and re-exports
  `cuda_bindings as sys` and `oxide_artifacts as artifacts`.
  `cuda-core-derive` provides `#[derive(DeviceCopy)]`.
- `cuda-async` adds lazy `DeviceOperation` values, futures, CUDA graphs,
  scheduling policies, and a reactor backed by pinned slots. Its slot-table
  protocol is model-checked with loom (`loom_compat.rs`, `slot_table.rs`).
- `cuda-repr` is the dependency-free `no_std` `DeviceRepr` contract that lets
  `cuda-core` reinterpret a device allocation's element type safely.

`cuda-oxide` (SIMT) compiles ahead of time with a custom rustc backend:

- `cuda-macros` rewrites `#[kernel]`/`#[device]` symbols into the reserved
  `cuda_oxide_kernel_<hash>_` namespace (`reserved-oxide-symbols`).
- `rustc-codegen-cuda` is a thin `CodegenBackend` (its own workspace, because
  it links `rustc_private` via `rustc_public`/stable MIR). It splits device
  code from host code: host code goes to rustc's LLVM backend, device code goes
  to `mir-importer`.
- The rustc-free device pipeline runs on pliron: `mir-importer` translates
  stable MIR to `dialect-mir`, then `mem2reg`, `mir-transforms` passes,
  `mir-lower` to the LLVM dialect, and `llvm-export` to textual `.ll`, which
  `llc` turns into PTX. libdevice/LTOIR builds add `nvvm-transforms`,
  `cuda-artifact-finalizer`, and `libnvvm-sys`/`nvjitlink-sys`. Add analysis
  and transforms in `dialect-mir`/`mir-transforms`, not the backend; see
  `cuda-oxide/AGENTS.md`.
- `cuda-device` is the device-side API and `cuda-host` loads modules and
  launches kernels. `cuda-intrinsics`/`cuda-intrinsics-gen` and
  `intrinsics/` generate the intrinsic catalog and ABI ledger; never hand-edit
  generated files, and use the generator plus `just check-intrinsics`.
- Preview stacks live under `cuda-oxide/`: `cute-rs-preview/` (`cute-layout` →
  `cute-rs`/`cutlass-primitives` → `dialect-cute` → `cuda-oxide-mlir-export` →
  CUTLASS compiler) and `oxide-proofs-preview/` (Lean 4 verification). Follow
  `cuda-oxide/AGENTS.md` and `cuda-oxide/cute-rs-preview/AGENTS.md`; native
  SIMT kernels must never route through the CUTLASS backend.

`cutile-rs` (Tile) compiles kernels at first launch:

- `cutile-macro` provides `#[cutile::module]` and `#[cutile::entry]`.
  `cutile-compiler` parses the kernel AST, runs specialization passes, and
  builds Tile IR through `cutile-ir`'s builder and bytecode writer. At launch
  the selected `tileiras` assembles that bytecode to a cubin.
- `cutile` is the user-facing crate: tensors and partitions, lazy launches
  built on `cuda-async`/`cuda-core`, and the JIT cache (in-process L1 plus an
  explicit opt-in disk L2 through `cutile::jit_cache`).
- The specialization key covers entry type/const generics (including tile
  shapes), target SM, compile options, constant grid, and tensor/scalar
  hints. Read `cutile-book/guide/jit-compilation.md` before changing launcher
  codegen or cache keys. `CUDA_TOOLKIT_PATH` (or `CUDA_HOME`) and
  `CUTILE_TILEIRAS_PATH` select the toolkit and assembler; `CUTILE_DUMP=ir`
  dumps Tile IR.
- `cutile-kernels` holds reusable kernels (such as fused QKV and NVFP4 MoE),
  with runnable `cutile-examples` and benchmarks. `cuda-tile-rs` wraps the C++
  `cuda-tile` library (a submodule) and is outside `default-members` because
  its build downloads and compiles LLVM.

The component books (`cuda-oxide/cuda-oxide-book/`, `cutile-rs/cutile-book/`)
are the detailed reference for pipeline internals, compatibility matrices, and
API surfaces. Guard scripts cross-check books, crate inventories, CLI docs, and
the intrinsic catalog against the code, so doc and public-surface changes often
need `just check-guards`.

## Running the checks

Use `just -f cuda-oxide/Justfile --list` from the repository root to list the
SIMT recipes. The commands below are run from `cuda-oxide/`:

| Recipe | What it covers |
| --- | --- |
| `just check` | SIMT formatting, clippy, tests, guards, intrinsics, and rustdoc checks |
| `just fmt` / `just fmt-check` | Formatting scopes selected by `cargo oxide fmt` |
| `just clippy` | SIMT and backend lints, with warnings as errors |
| `just test` | Unit-test packages that need no CUDA toolkit, plus backend library tests |
| `just test-cuda` | Toolkit-dependent packages; no GPU or driver required |
| `just check-guards` | Repository guards and dependency/license checks |
| `just check-intrinsics` | Catalog currency, PTX routes, and the ABI ledger |
| `just doc-check` | SIMT rustdoc/doctests and backend rustdoc |
| `just book` | Builds the cuda-oxide book with warnings as errors |

`just check` needs a CUDA toolkit, `cargo-deny`, and Python. It does not cover
all CI: example compilation, additional example lint scopes, book builds, and
CodeQL have separate jobs. Read the recipe and relevant workflow when choosing
validation for a change.

For Tile and shared-host changes, follow the cutile-rs section of
`CONTRIBUTING.md` and `.github/workflows/cutile-rs.yml`. The CPU and assembler suite in
`cutile-rs/scripts/run_cpu_tests.sh` runs with `cutile-rs/` as its working
directory and includes the CPU-safe shared-host tests. CPU-only does not mean
toolkit-free: some suites require CUDA headers and the Tile IR assembler. GPU tests have a separate
`cutile-rs/scripts/run_gpu_tests.sh` entry point. A bare root `cargo test` can
include tests that require a GPU.

Dependency checks must cover each affected workspace's dependency graph and
lockfile. `just check-guards` runs `cargo deny` for the host workspace, SIMT
workspace, backend, and device-only fixture; use its actual invocations and
`.github/workflows/cargo-deny.yml` rather than assuming one root check covers
nested workspaces.

A new SIMT example must print a `SUCCESS`/`PASS`/`Complete` marker and be
listed in the `*_EXAMPLES` arrays in `cuda-oxide/scripts/smoketest.sh`;
`error*` examples are tracked in
`cuda-oxide/crates/rustc-codegen-cuda/STATUS.md` (`just check-errors`).

### Running one test or example

Run commands from the workspace that owns the package so rustup selects the
right toolchain pin.

- Host crates (root): `cargo test -p cuda-core --test stream_query`, or add a
  test-name filter after the target.
- SIMT (`cd cuda-oxide`): `cargo test -p dialect-mir <filter>`,
  `cargo test -p cuda-device --test thread_index_safety`, or
  `cd crates/rustc-codegen-cuda && cargo test --lib <filter>` for the backend.
  Run examples with `cargo oxide run <example>` (or `build`, `inspect`,
  `pipeline`). `cargo oxide` is a workspace alias in
  `cuda-oxide/.cargo/config.toml` and sets `RUSTC_BOOTSTRAP=1`, so invoke it
  from `cuda-oxide/`.
- Tile (`cd cutile-rs`): `cargo test -p cutile-ir <filter>`,
  `cargo test -p cutile --test basics_and_inlining <filter>`, or
  `cargo run -p cutile-examples --example saxpy`. Reserve
  `cutile-rs/scripts/run_cpu_tests.sh`, `cutile-rs/scripts/run_gpu_tests.sh`,
  and `cutile-rs/scripts/run_all.sh` for full suites; `run_all.sh` is the
  expected check before a Tile PR is ready.

## Toolchains

The root `rust-toolchain.toml` and `cutile-rs/rust-toolchain.toml` carry matching
stable `1.98.0` pins. `cuda-oxide/rust-toolchain.toml` pins `1.99.1` and
supplies the compiler components (`rustc-dev`, `llvm-tools`), including for its
nested backend workspace. Do not float a pin to work around a failure.
`cuda-oxide/scripts/check-toolchain-parity.sh` checks the SIMT pin against its
scaffold, development container, and documentation.
`cuda-oxide/scripts/check-ci-image-pins.sh` checks that the `rust:<version>`
container images in the workflows match the root pin.

rustup normally resolves the toolchain from the working directory; an explicit
override can change that. `--manifest-path` does not change the working directory,
so pointing a root Cargo command at the SIMT manifest does not select the SIMT
toolchain pin. Change directory first or select the required toolchain explicitly.

Nix environments live in `cuda-oxide/flake.nix` and `cutile-rs/flake.nix`.
Run `nix develop` from the relevant component.

## Commits and pull requests

- **Sign off every commit** (`git commit -s`). The DCO is required; see
  `CONTRIBUTING.md`.
- **New first-party source files need an SPDX header** — the NVIDIA copyright
  notice plus `Apache-2.0`, in the form shown under "License Headers" in
  `CONTRIBUTING.md`. Preserve existing and third-party notices.
  `cuda-oxide/scripts/check-spdx-headers.sh` enforces the policy.
- **Create new branches from the user's fork of this repository.** Synchronize
  the fork's `main` with upstream before branching. For stacked work, base the
  next branch on the preceding feature branch in that same fork.
- **Never push to the canonical upstream repository, `NVIDIA/cuda-rust`.
  Treat it as read-only.** Branch and push to a fork. Before pushing, run
  `git remote -v` and confirm the push remote is a fork of the base, comparing
  full `OWNER/REPOSITORY` names — not remote names like `origin` or `upstream`,
  and not the owner alone. Transplanting a cutile-rs pull request, below, is
  the exception: that feature branch is pushed to `NVIDIA/cuda-rust`.

## Transplanting a cutile-rs pull request

Use this when replaying a pull request from `NVlabs/cutile-rs` onto current
`NVIDIA/cuda-rust` `main`. The result is one commit by the original author,
a feature branch on `NVIDIA/cuda-rust`, and a pull request that links both
ways with the source pull request.

Do this from a clean tree, on a new branch based on current `main`. Do not
stack it on another transplant.

### Author

The commit's author, committer, and `Signed-off-by` trailer are the original
author's. Read them from the source commit (`git log -1 --format=fuller`).
Pass `GIT_AUTHOR_*` and `GIT_COMMITTER_*` into `git commit-tree` and
`git cherry-pick --continue`. Do not pass `git cherry-pick -s` or
`git commit -s`: that records whoever is running the transplant. Do not change
git config.

If the pull request has several commits and every one has that same author,
squash them first: the squashed tree is the pull-request head, the parent is
the first commit's parent, and the message is the source pull request's
description plus that author's existing sign-off. If the commits have
different authors, stop and leave them unsquashed.

### Paths

History was imported with `git filter-repo --to-subdirectory-filter cutile-rs`,
then these directories were moved to the repository root:

- `cutile-rs/cuda-async` → `cuda-async`
- `cutile-rs/cuda-bindings` → `cuda-bindings`
- `cutile-rs/cuda-core` → `cuda-core`
- `cutile-rs/cuda-core-derive` → `cuda-core-derive`

Everything else from that repository, including `CHANGELOG.md`, stayed under
`cutile-rs/`. Replay both steps. Prefix the squashed commit's trees with
`cutile-rs/`, then cherry-pick so rename detection applies the later move.
`merge.directoryRenames=true` carries new files (for example
`cuda-async/src/reaper.rs`) into the renamed directory. Turn rerere off so a
remembered resolution is not applied.

```bash
git fetch https://github.com/NVlabs/cutile-rs.git "pull/<n>/head:pr-<n>"
# PARENT is the squashed commit's parent; HEAD is the squashed commit.
# For a one-commit pull request, PARENT is that commit's parent.

IDX=$(mktemp -u)
export GIT_INDEX_FILE="$IDX"
git read-tree --prefix=cutile-rs/ "$PARENT^{tree}"
PARENT_TREE=$(git write-tree)
rm -f "$IDX"
git read-tree --prefix=cutile-rs/ "$HEAD^{tree}"
COMMIT_TREE=$(git write-tree)
rm -f "$IDX"
unset GIT_INDEX_FILE

PREFIX_PARENT=$(git commit-tree "$PARENT_TREE" \
  -m "cutile-rs subdirectory snapshot of the pull request parent")
PREFIXED=$(git log -1 --format=%B "$HEAD" \
  | GIT_AUTHOR_NAME="$AUTHOR_NAME" \
    GIT_AUTHOR_EMAIL="$AUTHOR_EMAIL" \
    GIT_AUTHOR_DATE="$AUTHOR_DATE" \
    git commit-tree "$COMMIT_TREE" -p "$PREFIX_PARENT")

git switch -c "feat/<short-name>" main
git -c rerere.enabled=false -c merge.directoryRenames=true \
  cherry-pick -X find-renames=50% "$PREFIXED"
```

### Conflicts

Accept files Git auto-merges. Leave conflict markers in code for a developer
to resolve. Do not edit those files, and do not finish the cherry-pick while
they are unmerged.

A `cutile-rs/CHANGELOG.md` conflict is resolvable when the new note is the
only addition and `main` has already published the surrounding section.
Put that note under `## [Unreleased]`. Leave a released section as it is,
including bullets that already describe the same change. Then continue:

```bash
git add cutile-rs/CHANGELOG.md
GIT_EDITOR=true \
GIT_COMMITTER_NAME="$AUTHOR_NAME" \
GIT_COMMITTER_EMAIL="$AUTHOR_EMAIL" \
GIT_COMMITTER_DATE="$AUTHOR_DATE" \
  git cherry-pick --continue
```

Confirm `git log -1 --format=fuller` shows the original author as both author
and committer, and that the message has only that author's sign-off.

### Pull request

Push the feature branch to `NVIDIA/cuda-rust`. The local `upstream` URL may
still say `NVlabs/cuda-oxide`; that repository redirects there. Push the
branch, not `main`.

```bash
git remote -v
git push -u upstream HEAD:feat/<short-name>
gh pr create --repo NVIDIA/cuda-rust --base main --head feat/<short-name>
gh pr comment <n> --repo NVlabs/cutile-rs
```

The new pull request says it is on behalf of the original author and links
the source pull request. The comment on the source pull request links back.

## CI

Workflows run on NVIDIA self-hosted runners, which reject `pull_request`. They
trigger on `push` to `main` and to `pull-request/<n>`, the branches copy-pr-bot
mirrors trusted pull requests to. Do not add `pull_request` triggers or
`runs-on: ubuntu-latest`; use `linux-amd64-cpu4` (`linux-amd64-cpu16` for the
Tile test jobs). The one exception is the `deploy` job in `book.yml`, which stays
on `ubuntu-latest` for GitHub Pages and runs only for `refs/heads/main`.

Copy-pr-bot creates `pull-request/<n>` at an existing SHA, which GitHub can treat
as having no path changes, so no workflow uses a workflow-level `paths:` filter.
`ci.yml`, `examples-compile.yml`, `docs.yml`, `codeql.yml`, `book.yml`,
`naming-guard.yml`, and `cutile-rs.yml` gate their jobs on a `changes` job
(`dorny/paths-filter` against `main`); an undetectable diff runs the jobs
conservatively. The SIMT lanes include shared-host paths as well as `cuda-oxide/`;
book filters follow documentation sources and build scripts. SIMT-only changes can
skip the Tile and shared-host jobs when the diff is available. The reusable
`clippy.yml`, `fmt.yml`, `unit-tests.yml`, and `cargo-deny.yml` workflows inherit
the caller's trigger. Check the `changes` job and job conditions before
interpreting a missing run as either a failure or successful validation.

Pull requests need cryptographically signed commits (SSH or GPG, Verified on
GitHub) as well as the `Signed-off-by` line; copy-pr-bot holds a pull request with
unsigned commits for validation. A history rewrite drops signatures, so re-sign
with `git rebase --signoff -S` or `git commit --amend -s -S`.

## Historical references and fixtures

- Issue and pull-request permalinks may retain historical repository names such
  as `NVlabs/cuda-oxide`. Preserve a historical reference unless its destination
  is demonstrably wrong; use `NVIDIA/cuda-rust` for current repository links.
- Trybuild `.stderr` files can contain `$WORKSPACE`-relative paths. Moving a
  crate can change those diagnostics. `TRYBUILD=overwrite cargo test ...`
  regenerates snapshots; read the diff before accepting it, because it can also
  bless a real regression.

## Paths

Tools resolve repository data relative to the component that owns it.
`cuda-intrinsics-gen` discovers the directory holding `intrinsics/upstream.lock`,
and `cargo-oxide` discovers the one holding `crates/rustc-codegen-cuda`.
Follow the owning tool's root-discovery convention instead of assuming every
command starts at the repository root.

## MetaX MACA backend (this fork)

This repository is MetaX's fork of NVIDIA's CUDA Rust repository. The SIMT
toolchain in `cuda-oxide/` adds a `maca` target backend for MXMACA GPUs; `cuda`
remains the default. This tree is re-ported onto upstream `6450374` (2026-12-14); earlier
snapshots were upstream `85ddf6c2` (2026-11-18) and `1f4d8137` (2026-08-14).

### MACA environment

```bash
export MACA_PATH=/opt/maca
export CUCC_PATH=$MACA_PATH/tools/cu-bridge
export CUDA_PATH=$CUCC_PATH
export CUDA_TOOLKIT_PATH=$CUCC_PATH
export LIBCLANG_PATH=/usr/lib/x86_64-linux-gnu
export LD_LIBRARY_PATH=$CUCC_PATH/lib:$MACA_PATH/lib:$LD_LIBRARY_PATH
export BINDGEN_EXTRA_CLANG_ARGS="-I/usr/lib/gcc/x86_64-linux-gnu/11/include -I$MACA_PATH/include/mcr -I$MACA_PATH/include"
```

`--target maca` sets `CUDA_OXIDE_TARGET_BACKEND=maca` for the child build and
adds the `cuda_oxide_target_maca` cfg to device code. `CUDA_OXIDE_MXCC` pins
the `mxcc` binary (default: `$MACA_PATH/mxgpu_llvm/bin/mxcc`, then `PATH`).
Only the `xcore1000` target is accepted.

```bash
cargo oxide run vecadd --target maca
cargo oxide build maca_gemm --target maca
cargo oxide run maca_mma_smoke --target maca
cuda-oxide/scripts/smoketest.sh -t maca              # full suite on MXMACA
cuda-oxide/scripts/smoketest.sh -t maca --compile-only
```

### How the backend works

- `cuda-device` selects `WAVE_SIZE = 64` and `WaveMask = u64` under
  `cuda_oxide_target_maca`.
- `mir-lower` selects `BackendTarget::Maca`, emitting `llvm.mxc.*` and
  `mc_math_func_*` forms instead of NVVM/libdevice. CUDA warp-matrix/MMA ops
  fail closed; `cuda_device::wmma::mma_m16n16k16_*` lower to the native
  `maca.mma` op defined in `dialect-nvvm` and translated by `mir-importer`.
- `llvm-export` emits `mxc-metax-macahca` LLVM IR with the MXMACA data layout.
  `cuda-oxide-codegen/src/maca.rs` then runs `mxcc` twice (`-O3 -emit-llvm`,
  then `-input-is-device -offload-arch=xcore1000 -device-bin`) and validates
  the produced ELF (`ET_DYN`, `e_machine=0x00fd`) before publishing it.
- The rustc backend embeds the `.devbin` as `ArtifactPayloadKind::MacaDeviceBinary`;
  `cuda-core`/`cuda-host` load it through cu-bridge. `cuda-bindings/build.rs`
  detects the cu-bridge header layout and generates a static `wcu*`/`mcDrv*`
  bindgen surface; `src/cu_bridge_compat.rs` maps it back to CUDA names.

### Intrinsic ABI and generator

The fork widens the Wave64 public masks to 64 bits, so the raw intrinsic ABI
is v2 (`cuda-oxide/intrinsics/overlay.toml`, `cuda-oxide/intrinsics/abi-v2.toml`; `abi-v1.toml` stays
as the untouched history). `cuda-intrinsics-gen` renders the MACA lowering
branches; regenerate with `cargo run -p cuda-intrinsics-gen -- generate`
instead of editing files under `*/generated/`, and run `just check-intrinsics`
before sending changes. `cuda-oxide/crates/dialect-nvvm/src/ops/maca_mma.rs` is a
hand-written extension outside the generated directory.

### Limitations (fail closed by design)

Inline PTX, TMA, clusters, `cp.async`, `mbarrier`, HMM/ATS host-memory access,
NVVM IR/LTOIR/cubin materialization, `cargo oxide sanitize`, and metadata
interop are CUDA-only. `cuda-oxide/scripts/smoketest.sh -t maca` remaps those categories
to `maca-skip`. Device `printf`, Blackwell f32 `redux.sync`, sparse cooperative
groups, and reentrant libdevice entry points (e.g. `lgamma_r`) also fail closed;
see `cuda-oxide/cuda-oxide-book/appendix/supported-features.md`.
