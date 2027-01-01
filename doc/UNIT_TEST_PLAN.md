# Plan: unit tests, coverage and performance checks for turbo-offloader, on the GitHub CI

## Context

turbo-offloader has no automatic test: `tests/` holds scripts run by hand, most with a real model.
A regression only shows up in turboCLI, on a GPU. We add a unit test suite that runs on each push,
as turboCLI's does, without a GPU or a model. It guarantees two things:

- **Strong coverage**: each of the 222 functions of `offloader/*.py` has its own test, every line
  and branch is run, and what we mirror from ComfyUI is compared with ComfyUI itself.
- **No performance regression**: the instructions and the memory of each function that does real
  work are measured, and the speed and the VRAM on a GPU. The run fails when one goes up.

Rules: efficient, minimal, clean and simple; the same structure as turboCLI's suite; 99 columns.

## What runs where

**All that can run on GitHub runs there, every time. Only what needs a GPU is run by hand.**

| | On GitHub, on each push | By hand, on your PC or a Modal L40S |
|---|---|---|
| Tests | every function, ComfyUI's copy, the comparisons with ComfyUI, whole runs on the CPU | `unit.sh test gpu`: real streaming to VRAM |
| Coverage | every line and branch, its minimums | |
| Performance | instructions, memory, start, whole runs | `unit.sh bench gpu`: time per step, load, VRAM |

What needs a GPU is also tested on GitHub with stand-ins, so its code is covered there too. Nothing
is scheduled: no Modal cost unless one of us starts a run.

## Coverage

**Our code**, `offloader/*.py` (5,400 lines): one test class per function, one test file per
module, named as in turboCLI (`Edges` for `_edges`).

- **The goal is 100% of the functions, lines and branches of each module**, as turboCLI's suite
  reached for all its modules but one. The cases: normal, empty, invalid, limits.
- The CUDA, MPS and VBAR branches are reached with stand-ins. Linux, Windows and macOS are merged.
- **The run fails** when a function is never called, or a module goes under its minimum in
  `coverage.tsv`: 100, unless a line can't be reached. I give you the list of those, with why.

**ComfyUI's copy**, `offloader/comfy/` (45,000 lines):

- Each file is compared with ComfyUI v0.50.0. Only the two edits that `resync.md` lists may differ.
  I compared the 106 files while writing this plan: they match. Our `__init__.py` has its tests.
- Its functions get no test of their own, but every engine's model, text encoder and VAE runs in
  the tests. What that covers of the copy is measured too, and its total can't go down.

**What we mirror from ComfyUI** is the riskiest part: a re-sync compares it by eye today. The
tests run ComfyUI's original next to ours, on the same input, and expect the same result:

| Ours | ComfyUI's original |
|---|---|
| `FlowSampler`: schedules and steps | `comfy/samplers.py`, `k_diffusion/sampling.py` |
| `detect` of each model | `comfy/model_detection.py` |
| `forward`, `extra_conds` and `lora_keys` of each model | `comfy/model_base.py`, `lora.py` |
| `ComfyVAE`, `CLIP` and each `TextEncoder` | `comfy/sd.py` |
| `preview` | `latent_preview.py` |

The models are tiny, with random weights and a fixed seed. Where an original can't be imported
without all of ComfyUI (its nodes), the expected values are worked out by hand.

**Whole runs**, on a tiny pipeline on the CPU: `load_pipe` and `load_pipe_comfy`, then prepare,
generate, reclaim and release. The same image offloaded, streamed from the disk, or not at all; a
repeated prompt encoded once; a LoRA applied; the VAE in tiles after it runs out of memory.

## Performance

### On GitHub, on each push

Timings vary too much on GitHub's machines, so we count what doesn't. `benchmark.tsv` holds the
reference. The run fails above +5%, and asks to lower a value that went down by more, so a gain is
kept and small slowdowns can't add up.

| Measured | How | What it catches |
|---|---|---|
| **Instructions** of each function that does real work | valgrind's callgrind | a slower function |
| **Python and numpy memory**, at its peak | `tracemalloc` | an extra copy |
| **torch memory**, at its peak | torch's profiler (tried: exact, and the same on each run) | an extra copy of the weights or a latent |
| **One step of each of the 11 models**, and one decode of each VAE | instructions, torch memory | a slower model, a re-sync's included |
| **The start**: `import offloader`, then its adapter | instructions, modules imported | an import that slows each launch |
| **A whole run**, 4 steps then 8, offloaded and streamed | instructions, torch memory | our cost per run, and per step |

- torch's memory is new: turboCLI's suite doesn't measure it, and here it matters the most.
- Every function is measured, or named as trivial. A new one that is neither fails the run.
- Ordinary tests check what costs seconds: `import offloader` doesn't import torch, a streamed
  model's weights stay in their file, a repeated prompt isn't encoded again, a model already loaded
  isn't loaded twice.

### By hand, on a GPU

On your PC (free) or a Modal L40S (a few cents a run, estimated), for instance after a re-sync or a
change to the streaming:

- **`unit.sh test gpu`**: a tiny model streamed with almost no VRAM gives the same result as one
  that fits; two runs at a seed are identical; LoRAs, Qwen-Image 2.1's prefix cache, the VAE's
  tiles, and the VRAM given back at the end. GitHub skips it.
- **`unit.sh bench gpu`**: a model of about 2 GB of random weights, made on the spot, runs resident
  then streamed. It measures the load, the time per step and the VRAM at its peak, against this
  GPU's own reference, `benchmark-<gpu>.tsv`. It fails above +5% of VRAM or +10% of time.

Your A1000 slows down as it heats up, so there its times are shown but only its VRAM is judged. The
L40S judges both, on the best of several runs. On Modal it goes through what exists already:
`test/modal.sh exec --gpu 'sh turbo-offloader/tests/unit.sh bench gpu'` from turboCLI's folder.

The images and the speed of the real models stay with turboCLI's `test/run.sh`.

## Files

In `tests/`, the repository's own folder name:

| File | What it holds |
|---|---|
| `unit.sh` | `sh tests/unit.sh <test \| coverage \| bench> [module]`, POSIX |
| `unit/helper.py` | what the tests share: tiny models and their files, ComfyUI's originals, a stand-in backend |
| `unit/test_<module>.py` | one per module of `offloader/`, and `test_gpu.py` |
| `unit/test_unit.py` | each function has its class and its benchmark, the copy matches ComfyUI |
| `unit/bench.py`, `check.py` | turboCLI's, cut to what is needed here, with torch's memory and the GPU added |
| `unit/benchmark.tsv`, `benchmark-<gpu>.tsv`, `coverage.tsv`, `coverage.ini` | the references |
| `.github/workflows/test.yml` | the CI |

- `unit.sh` downloads ComfyUI's tag once into `tests/results/unit/`, which git ignores, with the
  few packages its modules need. Nothing goes into the install.
- ComfyUI's originals load next to our copy: `comfy.samplers`, which we don't have, comes from the
  download, and `comfy.ops`, which we do, stays ours.
- About 7,000 lines (estimated; turboCLI's suite took 9,500 for as many functions).
- **Removed**: `tests/bridge_parity.py`, its check becoming a test of `adapter.py`. The other
  scripts stay.

Also changed: `turbo-offloader.pro`, `.gitignore` (`tests/results/`), `README.md` (the badge),
`implementation.md` (a Tests section), `resync.md` (the steps the suite now does, the tag to
change in `unit.sh`), `doc/observation.md` (the bugs left as they are).
**This plan goes to `doc/UNIT_TEST_PLAN.md`, the first file written.** `offloader/` doesn't change,
unless a test finds a nasty bug.

## CI

`.github/workflows/test.yml`, as turboCLI's: each push to `master`, each pull request, or by hand.
`contents: read` is its only permission, and it uses no secret.

| Job | Runs |
|---|---|
| `test`, on `ubuntu-24.04`, `windows-latest` and `macos-15` | the install, pyflakes on our files, the tests |
| `coverage`, after the three | merges their measures, checks the minimums |
| `bench`, on `ubuntu-24.04` | the benchmarks |

The install is turboCLI's: the workflow clones its `master` and runs its two `build.sh`, so the
versions stay pinned in one place. The tests then run this checkout's `offloader/`, not the one
that `build.sh` pins. The workflow is ready for what turboCLI's first run taught us.

Goal: the tests under two minutes per system and the benchmarks under ten, plus the install.

## Steps

One step at a time, each running only its own tests, with its benchmarks and its coverage.

1. **The whole chain on `FlowSampler`**: `unit.sh`, ComfyUI's originals, the benchmark with torch's
   memory, the workflow. This settles the risks below before the rest is written.
2. The comparison of ComfyUI's copy, and `comfy/__init__.py`.
3. `adapter.py`: the bridge, the loading, the VAE, the text encoder, the caches.
4. The 12 model modules.
5. `offloader/__init__.py` and the whole runs.
6. The GPU's tests and benchmarks, on the A1000, then on an L40S for its reference.
7. The docs, and the list of the lines not covered.

## Bugs found on the way

As for turboCLI. Only a nasty bug is fixed: one that real use hits, and that crashes, gives a wrong
result or hangs. I tell you first, and the fix is the smallest one, in its own commit. Any other
goes in `doc/observation.md`, its test marked `expectedFailure`.

A difference with ComfyUI counts as a bug, unless our docs explain it.

## Verification

- **The suite catches what it should**, on a copy: a wrong sign in a sampler step, an edited file
  in ComfyUI's copy, an extra copy of the weights, a 10% slowdown, torch imported too early, a test
  removed, and on the GPU a step that waits or keeps VRAM. Each one must fail.
- **On this PC**: each module as it is written, then the whole suite once, the GPU tests included.
- **On Linux**: one small CPU container on Modal (a few cents, estimated), for dash and valgrind.
- **On the CI**: after your push. The saved benchmarks are then GitHub's own, as the smallest
  functions count up to 11% more there than on Modal.
- **macOS** is only tested by the CI.

## Risks

- **ComfyUI's originals may need more than expected**: `sd.py` imports most of ComfyUI. I read its
  imports and two or three small packages seem to be enough, but it hasn't been run. Where one
  doesn't load, its expected values are worked out by hand.
- **Stand-ins check our logic, not the GPU.** A streaming bug can pass the CI, and only show in
  the GPU's tests or `test/run.sh`.
- **turboCLI's `master` can break this CI**, since the install comes from it. It would also be the
  first sign that the two no longer work together.

## What changed on the way

- The commit of ComfyUI is read from `offloader/comfy/__init__.py`: a re-sync has no tag to change
  in `unit.sh`.
- Valgrind counts the measured calls only: the benchmarks take 7 minutes instead of 31.
- `bench gpu` keeps the time in microseconds, and the load is the best of three.
- The suite has about 9,000 lines.

## Commits

On request only, no Claude trailer, no push without "push". `update.sh` in turboCLI stays yours.
