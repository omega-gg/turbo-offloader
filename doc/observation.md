# turbo-offloader observations

Measures, comparisons and findings, as recorded: wall-clocks, parity against ComfyUI, memory and
swap readings, things tried and dropped. `implementation.md` describes the code; how turbo is
compared with ComfyUI is in [BENCHMARKING.md](BENCHMARKING.md).

## The seam

- **`prepare`, a model declaring `memory_usage_factor`.** Without sampler_helpers' estimate a big
  latent's activations pushed part of Z-Image out every step at 4096² on an L40S, which then
  streamed it back (0.25 s a step, +2 to 3% against ComfyUI); with it the model stays resident.
- **`reclaim`, a VAE decode before sampling.** Such a decode is bound as an encode, as IC's
  reverted `decode_input` did, 603811f.

## The adapter bridge

- **`add_lora`.** A patch its weight cannot take is computed, logged and skipped at its first
  cast, as ComfyUI's: the MiniMax H3 Turbo LoRA's 50 AdaLN patches on the pruned file cost ~5 s
  there.
- **`install_unpadded_encode`.** diffusers' krea2 pipeline pads every prompt to a fixed 512, so
  the DiT dragged ~500 dead tokens through all 28 blocks: **1536 tokens at 512² where ComfyUI
  runs ~1054**, which was the entire per-step gap (**5.17 → 3.50 s/it**).
- **`load_comfy_single_file`.** Assigning the file's tensors everywhere, not only under a dynamic
  patcher, once left bf16 weights under fp32 inputs on CPU, an error on the first matmul. The fp8
  dequant emulated on a device without fp8 tensor cores: MPS untested.
  The practical blocker to a *full* CPU run is unrelated to the quant path. On CPU
  `load_torch_file` takes its non-aimdo branch — a full-file `safetensors.safe_open` mmap — and
  mmapping the 39GB transformer can exceed Windows' commit limit on a 32GB box, OS error 1455
  "paging file too small", intermittently. On CUDA `aimdo_enabled` routes to comfy-aimdo's
  file-slice `load_safetensors` instead, so there is no full host mmap and no 1455 — the same
  reason ComfyUI-on-CUDA is fine. A larger page file fixes the CPU case; a 39GB model on a 32GB box
  is edge either way, since materializing it wouldn't fit RAM.
  A file in the model's dtype is assigned off VBAR too. comfy-flux2-4b on the CPU of a 32 GB
  Windows box crashed while loading, on Windows' low virtual memory warning: its two bf16 files
  were copied beside their mapping. Loading them, copied then assigned: 22 s and under 1 s, 28.5
  and 24.0 GB of commit at the peak (safetensors maps a file twice as it opens it), 21.0 and
  16.6 GB after, the same image. Assigning alone, without the lazy layers, peaked at 32.9 GB: torch
  keeps the memory of the weights it built. MPS is untested.
- **`install_encode_cache`.** Validated against ComfyUI's own `generate.sh`: identical cold time,
  encode skipped on a repeat prompt in both.

## Compute parity with ComfyUI

- **`manual_cast_dtype` / `install_manual_cast`.** On a GPU without bf16 tensor cores (e.g.
  Turing sm_75) a bf16 checkpoint's matmuls fall off the tensor cores and run ~5× slower than
  fp16. z-image 1024×768 warm: ~10.4 → ~2.3 s/step, matching ComfyUI; output seed-valid.
- **`install_prefetch`.** It is why we beat ComfyUI per-step under memory pressure — parity at
  512² (3.50 vs 3.62 s/it, streaming mostly hidden either way) growing to ~25% ahead at 1024×768
  (6.97 vs ~8.5–9.8 s/it, same-seed same-image runs, both cool-started): bigger activations leave
  less VRAM for weight residency, more re-streaming per step, and we hide it behind compute while
  ComfyUI pays it serially.
- **`use_comfy_attention`.** Forcing cuDNN on *every* attention (incl. small inputs, which comfy
  skips) makes the first z-image forward after a flux2→z-image switch pick a nondeterministic
  cuDNN plan and diverge; copying comfy's gate verbatim is deterministic.
- **`use_kitchen_rope`.** It engages for comfy-krea2-turbo but buys no measurable per-step there
  (rope is a small slice of a 12B DiT; `OFFLOADER_KITCHEN_ROPE=0` leaves the per-step unchanged,
  4.96 vs 4.93 s/it). Its init is ~0.3 s marginal per process (torch is already imported; an
  earlier ~16 s reading was a cold-cache/thermal artifact -- order-reversed A/B totals are equal,
  55 s vs 55 s). comfy's `apply_rope1` is NOT bit-equivalent to diffusers' native rope (measured:
  different image md5, each path individually deterministic). Caching the packed freqs_cis: 56
  rebuilds/step on krea2 (~9 ms, ~90 MB fp32 churn) collapse to one per generation. Verified
  bit-identical.
- **fused RMSNorm.** ComfyUI's fused `F.rms_norm` is ≈ 3.5× the eager `mul`/`rsqrt`
  diffusers/transformers use.

## Benchmarks

Reference wall-clock (load + generate, seed-fixed, `offloader` mode) on the boxes below -- yours
will differ with disk/RAM/VRAM and thermal state. Both models exceed VRAM (and, at fp32, RAM) on
both, so CUDA runs VBAR partial residency and CPU auto-selects `stream` (bf16 mmap + fp32
`manual_cast`); neither fits a plain full load.

### i7-4770K, RTX 2070 SUPER (Turing)

**Machine:** Intel i7-4770K (4c/8t, 3.5 GHz) · 16 GB RAM · RTX 2070 SUPER (8 GB, Turing sm_75) ·
Windows 10 · torch 2.12 + cu130.

| Engine (on-disk bf16) | Device | Res | Steps | Wall-clock | Path |
|---|---|---|---|---|---|
| flux2-4b (15 GB) | CUDA | 1024×768 | 4 | ~140 s warm (~65 s gen) | VBAR stream |
| z-image-turbo (20 GB) | CUDA | 1024×768 | 8 | ~197 s warm (~104 s gen) | VBAR stream |
| flux2-4b | CPU | 512×512 | 4 | ~576 s | stream |
| flux2-4b | CPU | 256×256 | 4 | ~400 s | stream |
| z-image-turbo | CPU | 256×256 | 8 | ~669 s | stream |

Notes: **CUDA** is streaming-bound on an 8 GB card (the GPU idles between steps waiting on the
VBAR disk/RAM→VRAM fault); the first (cold) generation is ~30–50 % slower than warm as the DiT
streams cold from disk. **CPU** is fp32 `manual_cast` compute (hence minutes/image); it runs at all
only because `stream` keeps weights mmap-backed — a plain fp32 full load OOMs both models on 16 GB.

### i7-12800H, RTX A1000 Laptop (Ampere)

**Machine:** Intel i7-12800H (14c/20t) · 32 GB RAM · RTX A1000 Laptop (4 GB, Ampere sm_86) ·
Windows 11 · torch 2.12 + cu130.

| Engine (on-disk bf16) | Device | Res | Steps | Wall-clock | Path |
|---|---|---|---|---|---|
| flux2-4b (15 GB) | CUDA | 512×512 | 4 | ~30 s warm (~7 s gen) | VBAR stream |
| flux2-4b | CUDA | 1024×768 | 4 | ~60 s warm (~22 s gen) | VBAR stream |
| comfy-z-image-turbo (20 GB) | CUDA | 1024×768 | 8 | ~4.5 s/it (≈ z-image-turbo) | VBAR stream |
| comfy-qwen-image-edit-2511-quality-lightning (41 GB DiT + 9 GB fp8 TE) | CUDA | 512×512 | 4 | ~22 s/it (vs stock ~31) | VBAR stream |
| comfy-qwen-image-edit-2511-lightning (20.5 GB fp8mixed DiT, 2026-12-08) | CUDA | 512×512 | 4 | ~13.6 s/it (ComfyUI ~13.6) | VBAR stream, fp8 emulated |
| comfy-qwen-image-edit-2511-lightning + a LoRA, two images | CUDA | 1376×576 | 10 | ~35.4 s/it (ComfyUI ~35.8) | VBAR stream, fp8 emulated |
| comfy-krea2-turbo (13 GB fp8 DiT + 9 GB fp8 TE) | CUDA | 512×512 | 8 | ~3.5 s/it (ComfyUI ~3.6) | VBAR stream, both fp8 |
| comfy-krea2-turbo | CUDA | 1024×768 | 8 | ~7.0 s/it (ComfyUI ~8.5–9.8) | VBAR stream, both fp8 |
| flux2-4b | CPU | 512×512 | 4 | ~220 s | stream |
| flux2-4b | CPU | 1024×768 | 4 | ~325 s | stream |
| z-image-turbo (20 GB) | CPU | 512×512 | 8 | ~315 s | stream |

The undated rows predate the v0.39 re-sync (ComfyUI v0.27, torch 2.12). The current head-to-head
against ComfyUI v0.39.1 on torch 2.14.1 (same files and graphs, interleaved) is in the v0.39
re-sync note under Notes: turbo on par or faster end to end, comfy-flux2-4b sampling faster than
ComfyUI.

Notes: the A1000 is **Ampere** (sm_86, bf16 tensor cores), so CUDA compute stays bf16 -- no
`manual_cast` (unlike the Turing box above, which runs fp16); with 32 GB RAM the ≤20 GB models fit
the page cache, so VBAR streaming is RAM-fed. **The ComfyUI-reuse engines match or beat their stock
counterparts per-step** (same weights + offloader path): `comfy-z-image-turbo` ≈ `z-image-turbo`
(~4.5 s/it), and `comfy-qwen-image-edit-2511(-lightning)` is actually **~30% faster** than stock
(rigorous cool back-to-back, 2 reps each: ~21.6 vs ~31.1 s/it @512²). Both only **after fixing the
fp8 text-encoder offload** — `load_quant_single_file` must `comfy_ize` the non-Linear leaves too,
else the ~1 GB input `Embedding` stays pinned resident and starves the 41 GB DiT's VBAR budget
(free VRAM 3.2 → 2.1 GB), ~2.5× slower per step.
**comfy-krea2-turbo has no stock counterpart** (krea2 is comfy-reuse only), so it is quoted against
**ComfyUI itself**: ~3.5 vs ~3.6 s/it @512², i.e. per-step parity, and marginally ahead. That was
5.17 s/it until `install_unpadded_encode` stopped feeding the DiT 500 padding tokens. It is quoted
from two independent thermal states rather than one reading — cool 3.50 vs 3.62, mid-session
throttled 13.33 vs 13.46 — because on this laptop a single number says more about temperature than
about code (z-image measured 13.4 against its ~4.5 row in that same window). At 1024×768 (both
cool-started, 58/61 °C, same-seed same-image) the parity becomes a ~25% lead — the prefetch
advantage above grows with memory pressure. The qwen speed-up over
stock is because its DiT **exceeds the 32 GB RAM** (disk-stream-bound), where comfy has two edges:
the fp8 TE is 9 GB vs
stock's 16.6 GB bf16, leaving ~7 GB more page cache for the DiT; and it streams from one contiguous
40 GB file vs stock's scattered shards (better readahead). z-image (12 GB DiT, fits RAM) shows
parity because neither edge matters when it isn't disk-bound. **These rows quote per-step, not
total wall-clock, on purpose:** the A1000 throttles across a long qwen run (a hot back-to-back gen
measured 62 s/it vs ~22 s/it cool), so per-step at a cool start is the
stable number; the qwen 41 GB DiT also exceeds the 32 GB page cache, so it disk-streams (unlike the
≤20 GB models). **CPU** per-step *climbs within a run* as the laptop throttles the i7-12800H from
~3.6 → ~1.05 GHz over ~5 min (flux2 1024×768: 61 → 90 s/step). Forcing `comfy` CPU mode (fp32
full-load) is slower at high res and OOM-thrashes z-image (fp32 working set ~48 GB > 32 GB RAM), so
the auto-picker correctly stays on `stream`.

### Apple M1, 8 GB

**Machine:** Apple M1 (Mac mini, 8-core) · 8 GB unified RAM · MPS · macOS 15.5 · torch 2.12 ·
Python 3.14.

| Engine (on-disk bf16) | Device | Res | Steps | Wall-clock | Path |
|---|---|---|---|---|---|
| flux2-4b (15 GB) | MPS | 512×512 | 4 | ~185 s (~106 s gen) | direct-load, TE-CPU |
| flux2-4b | MPS | 1024×768 | 4 | ~249 s | direct-load, TE-CPU |
| comfy-flux2-4b (single files) | MPS | 512×512 | 4 | ~233 s (`sequential_cpu` ~458 s) | direct-load, TE-CPU |

Notes: MPS runs **fp16-resident** (no `manual_cast`) — the transformer is direct-loaded onto the
device (file mapped on the CPU, each tensor copied once onto MPS) and stays resident; there is no
VBAR/stream path (MPS has no separate VRAM pool). The text encoder runs on **CPU** (ComfyUI's
`text_encoder_device()` under `vram_state` SHARED), so residency is the transformer alone (~7 GB,
down from ~15 GB with both on-device) and only the conditioning crosses to MPS. On this 8 GB box
the run still spills to swap and **that** is the scaling wall, not compute: peak swap ~5.3 GB at
512×512, ~9.7 GB at 1024×768 (both produce clean images — the 1024 corruption seen in
image-to-image *edit* is that mode's larger footprint, not text-to-image). The faithful fp16-on-CPU
encode (~50 s) dominates the non-gen time and is cached (`install_encode_cache`), so a repeated
prompt skips it. Output is bit-deterministic across runs at a fixed seed (verified: two seed-42
runs, identical SHA-256). z-image-turbo (20 GB) is not benchmarked here — its working set exceeds
this 8 GB box's usable RAM+swap headroom, so it belongs on a larger-RAM Mac.

Re-measured on torch 2.14.1 (with the MPS load fix): comfy-flux2-4b 512×512 ~264 s
(`sequential_cpu` ~451 s), 1024×768 ~292 s (`sequential_cpu` ~475 s).

Known limit on 8 GB: the VAE decode takes ~15–40 s at 512×512 (vs ~1 s possible). MPS keeps a
memory heap alive while any tensor in it lives, and the VAE shares heaps with the resident
transformer, so its swapped memory is never returned. Left as is: releasing it would mean deviating
from ComfyUI.

### L40S on Modal

**Machine:** NVIDIA L40S (48 GB, Ada sm_89) on Modal · 64 GB RAM · Debian · torch
2.14.1 + cu130 · models on a network Volume. Measured on 2026-11-17 with turboCLI's
`test/modal.sh run --record --repeat 2 --comfy /opt/ComfyUI`: one container per engine, turbo and
ComfyUI v0.45.4 alternating on the same GPU, each side's fastest of two runs, 1024², seed 42.
Sampling only (the sampler's first to last step, stamped as printed), turbo against ComfyUI:

| Engine | Mode | turbo | ComfyUI | turbo vs ComfyUI | images |
|---|---|---|---|---|---|
| comfy-flux2-4b | text to image | 4.69 s | 5.64 s | −16% | 47.8 dB |
| comfy-flux2-9b-distilled | text to image | 3.04 s | 3.31 s | −8% | 38.3 dB |
| comfy-flux3-6b | text to image | 3.75 s | 3.80 s | −1% | 42.0 dB |
| comfy-krea2-turbo | text to image | 8.50 s | 8.54 s | 0% | 28.0 dB |
| comfy-krea2-turbo-edit-identity | image to image | 13.48 s | 13.93 s | −3% | 27.7 dB |
| comfy-krea2-turbo-edit-general | image to image | 15.59 s | 14.40 s | +8% | 34.9 dB |
| comfy-qwen-image-2-1-turbo | text to image | 3.72 s | 3.76 s | −1% | 43.7 dB |
| comfy-qwen-image-2-1-turbo | image to image | 3.84 s | 3.93 s | −2% | (sizes differed) |
| comfy-qwen-image-edit-2511 | image to image | 51.38 s | 51.85 s | −1% | identical |
| comfy-qwen-image-edit-2511-lightning | image to image | 11.71 s | 11.86 s | −1% | identical |
| comfy-qwen-image-edit-2511-quality | image to image | 52.48 s | 53.60 s | −2% | identical |
| comfy-qwen-image-edit-2511-quality-lightning | image to image | 14.82 s | 15.44 s | −4% | identical |
| comfy-z-image-turbo | text to image | 5.92 s | 6.26 s | −5% | 47.6 dB |
| comfy-moss-image | text to image | 9.17 s | 9.28 s | −1% | 40.4 dB |
| comfy-moss-image | image to image | 11.17 s | 11.13 s | 0% | 30.8 dB |
| comfy-minimax-h3-image | text to image | 5.22 s | 5.19 s | +1% | identical |
| comfy-minimax-h3-image | image to image | 8.81 s | 8.76 s | +1% | identical |
| comfy-seedvr2-3b-upscale | image to image (2x) | 1.88 s | 1.94 s | −3% | 40.3 dB |
| comfy-seedvr2-7b-upscale | image to image (2x) | 3.80 s | 4.01 s | −5% | 45.2 dB |

The Qwen-Image-Edit-2511 family was added on 2026-12-08 (ComfyUI v0.46.4) with `--warmup` and one
run a side: its 30 to 50 GB stream from the Volume in the first step, so whichever side runs first
would take that read in its measured run.

MiniMax-H3-Image, added after on the 224 GiB container (`modal.sh run --big`), is made for 4 to
20 MP: at 2048² sampling took 8.07 s against 8.11 s (edit 12.29 against 12.32), at 4096² (16 MP)
19.30 s against 19.32 s (edit 25.94 against 26.53), the images identical to ComfyUI's at every
size. From launch to image turbo is ahead: 22.3 s against 23.1 s at 1024², 26.5 against 27.2 at
2048², 42.1 against 43.5 at 4096² (edits 28.3 / 31.9 / 52.1 against 29.3 / 32.6 / 54.6). At
2048² both sides' text to image move by one level on a few pixels between a cold and a warm run
(ComfyUI's VAE sizes its tiles to the free VRAM), the same on both.

SeedVR2's dB came before `ComfyVAE.encode` took ComfyUI's float32 cast ahead of `format_encoded`
(it scaled the latent in fp16): with it, the 3B's image is identical to ComfyUI's on the A1000.

MiniMax H3 video (comfy-minimax-h3, ComfyUI's template files), measured after at 512², 5 s, on
the 224 GiB container with `--warmup --repeat 2`: sampling 38.36 s against 38.86 s (−1%) for
text to video, 41.69 s against 41.39 s (+0%) for image to video, the videos identical with
ComfyUI's (frames and sound decoded); from launch to the saved video 60.3 s against 61.6 s and
64.8 s against 64.8 s. comfy-minimax-h3-quality is identical with the experimental H3's graph in
ComfyUI too.

Re-recorded on 2026-12-30 for the v0.50 re-sync, turbo and ComfyUI v0.50.0 both warm (`--warmup
--repeat 2`, each side's fastest of two runs). FLUX.2 9B Distilled and FLUX.3 were measured the
same way without being recorded:

| Engine | Mode | turbo | ComfyUI | turbo vs ComfyUI | launch to image | images |
|---|---|---|---|---|---|---|
| comfy-flux2-4b | text to image | 2.29 s | 2.65 s | −13% | 13.4 / 14.3 s | 47.9 dB |
| comfy-flux2-9b-distilled | text to image | 3.18 s | 3.32 s | −4% | 13.3 / 13.6 s | 39.1 dB |
| comfy-flux3-6b | text to image | 3.39 s | 3.44 s | −1% | 12.2 / 12.2 s | 36.6 dB |
| comfy-qwen-image-2-1-turbo | text to image | 3.60 s | 3.62 s | 0% | 16.5 / 16.6 s | 43.6 dB |
| comfy-qwen-image-2-1-turbo | image to image | 3.72 s | 3.95 s | −5% | 21.5 / 25.5 s | 47.7 dB |
| comfy-minimax-h3-image | text to image | 4.99 s | 5.48 s | −8% | 19.0 / 20.7 s | identical |
| comfy-minimax-h3-image | image to image | 8.71 s | 8.85 s | −1% | 24.3 / 24.7 s | identical |
| comfy-seedvr2-3b-upscale | image to image (2x) | 1.72 s | 1.79 s | −3% | 11.1 / 10.7 s | identical |

FLUX.3 was at 42.0 dB before. Its model did not change upstream nor did ours, the int8 ops and
kernels under it did on both sides; the cause was not traced. Without `--warmup` the side that
runs first reads the transformer cold: turbo was +58% on FLUX.2 9B Distilled and +38% on FLUX.3.

Turbo-only on the same run (no ComfyUI graph, or a stock engine): comfy-flux2-9b 5.99 s (edit
6.53), comfy-flux2-4b edit 5.73, comfy-flux2-9b-distilled edit 3.57, comfy-flux3-6b edit 5.18,
comfy-qwen-image-2-1 7.90 (edit 8.92), flux2-4b 4.52 (edit 4.57), flux2-9b 4.90 (edit 5.60),
flux3-6b 7.76 (edit 11.94), z-image-turbo 20.05 (its pinned revision's fp32 transformer,
computed in fp32, as published; installed with `bfloat16`, about 5.4 s). MOSS-Image, added
after on another L40S: moss-image 33.36 (50 steps, CFG 3). MiniMax-H3-Image on the 224 GiB
container, its 66 GB bf16 transformer streamed through the card every step: minimax-h3-image 28.12
(edit 34.31) at 1024², rendered on a 4 MP canvas as diffusers does, 23.25 (33.56) at 2048², 86.37
(119.66) at 4096², a single cold run.

Read with care:

- turbo is at parity or faster everywhere. The Krea 2 general edit's +8% above was noise: three
  runs a side on a fresh host put it at −4% (14.53 s against 15.19 s; to the saved image 16.04
  against 16.60), the identity edit at −2%, the same images. A container's runs spread ±0.6 s
  (about 4%), and turbo's first run there is 5 to 7 s slower, reading the weights off the Volume
  that ComfyUI then finds cached: compare with `--warmup --repeat 2` (`--warmup` runs each side
  once, uncounted, before measuring; repeats swap which side goes first, and the side running
  last gets the warmest first step). With `--repeat 1` turbo always goes first, and the cold read
  grows with the files: comfy-minimax-h3-image at 4096² (49 GB) sampled 23.27 s against 18.90 s
  (+23%) that way, the
  first step streaming its weights off the Volume, and 19.30 s against 19.32 s with two repeats.
  Cold against cold, each side alone in a fresh container, turbo starts faster:
  comfy-minimax-h3-image at 1024² reached its first step in 31.5 s against 33.9 s, its image in
  45.8 s against 48.4 s.
- From launch to image, timed alike (ComfyUI from its server's launch, turbo to its `Saved:`
  line), turbo is ahead: comfy-moss-image 20.3 s against 22.6 s, edit 25.0 to 25.2 s against 26.3
  to 26.7 s. Only the first run, turbo's, reading the files cold, is behind (29.6 s against 28.4
  s). The earlier harness timed ComfyUI from its server's readiness and turbo to its process's
  exit, which put turbo 6 to 10 s behind.
- The same engine on two L40S hosts at once sampled 2× apart (comfy-flux2-4b: 4.69 / 5.64 s and
  2.25 / 2.57 s), the ratio holding (−16%, −12%): on Modal, compare turbo with ComfyUI in one
  container, not a time with another host's.
- CUDA runs ahead of the step lines, so the end of sampling can land in the decode that follows
  (on the A1000, 1.8 s of comfy-flux2-4b's sampling was still queued at its `4/4` line); sampling
  to the saved image would be the sturdier measure.
- Images sit further from ComfyUI's here than on the A1000 for Krea 2 (27.7 to 34.9 dB, 37.4 to
  42.1 there) and FLUX.2 9B distilled (38.3, 48.3 there); the others match. Not yet explained.
- The stock z-image-turbo (diffusers' model on `load_pipe`) samples 3.4× slower than
  comfy-z-image-turbo on the same weights. Not yet explained.

## MiniMax H3 video

- **`res_multistep`.** `FlowSampler`'s `res_multistep` (eta 0), the template's sampler, checked
  bit for bit against ComfyUI's on the shift-12 schedule.
- **Ref2VA.** Loading, resampling and the beta schedule are bit for bit ComfyUI's on the
  experiment's voice reference.
- **cuDNN attention.** turboCLI's `attention=cudnn` is on the H3 engines only: measured there
  alone. On a B200 at 1376x576, 2.23 s a step against 4.6.
- **A take refined at 2x (`comfy-minimax-h3-upscale`).** Identical with ComfyUI at 512 to 1024,
  with and without references; at 2752x1152 on par (201.2 s each from launch, B200), the refined
  latents bit-identical and the frames 46-48.8 dB apart: ComfyUI's decode there depends on the
  process's history (the same decode alone gives turbo's frames exactly), rounding-level
  (turboCLI's doc/minimax-h3-upscale-plan.md).
- **No pinned copy (`OFFLOADER_DISABLE_PINNED_MEMORY=1`).** comfy-minimax-h3-quality on a B200
  (a take, 1376x576, 5 s): the RAM peak 189 GiB to 100 (the files' mapped pages without
  comfy-aimdo's pinned copy of them), the first video 138 s to 94 (the pinning skipped), the next
  one 52.5 s to 51, the videos identical. `--highvram`, as the experiment ran ComfyUI, would leave
  10 GiB once loaded but turns dynamic VRAM off, a second path whose videos differ from the
  default's (45.1 dB).

## The node boundary

- **Each node loads its own model.** Loading all of them once in `prepare` left the transformer
  as inactive as the encoder while sampling, so on the 4 GB card (Qwen-Image 2.1, 1024×768) it
  held 4.1-6.0 of its 7.26 GB pinned and swapped pins between its own blocks every step, where
  ComfyUI pins all of it and trims the idle encoder to 5.3 GB. With the sampling models loaded in
  `prepare` and again after the encode boundary's teardown: the same pins as ComfyUI, same md5 on
  flux2-4b and comfy-krea2-turbo.
- **z-image was non-deterministic at a fixed seed — fixed by honouring ComfyUI's node boundary.**
  Two runs, same seed, differed (meandiff ~6–14/255: chaotic amplification of a small drift over 8
  steps, not different noise). Both `z-image-turbo` and `comfy-z-image-turbo`, never krea2 (fp8
  quant route), only at 512²+ (needs VBAR eviction pressure), diverging at **forward 3** — the
  first eviction. Pre-dates the krea2 work (present at `82508b2`).
  With `node_teardown()` after `encode_prompt`, result at 512²: both z-image engines
  **bit-identical across runs** (3/3, same md5) and **faster** -- 1.83 → ~1.4 s/it -- with the
  default 2 streams kept. Clamping `--async-offload` to 1/0 also cured it (+37/46% cost), which is
  how the race was pinned before the real boundary was found. Ruled out on the way, each by test:
  `install_prefetch`, `use_comfy_attention`, cuDNN attention, `_assign_sd` vs
  `load_state_dict(assign=True)`, VBAR itself (comfy is deterministic on it), seeding, the text
  encoder (conditioning hash identical across runs), `_rmsnorm_matches_fused`, stochastic
  rounding, `cudnn.benchmark`, and the cast/uncast pairing (measured: 2460/2460 Linear, 1785/1785
  RMSNorm).
- **The sampler→VAE boundary (`install_tiled_vae_fallback`) — krea2 1600×1200 OOM'd + aborted.**
  With `vae.decode` inside the same `__call__`, the DiT stayed pinned (measured: 2.66 GB held, 0
  free) and a 1600×1200 decode died after all 8 steps. With the teardown, estimate and
  `free_memory` at `vae.decode`/`encode`: krea2 1600×1200 decodes clean — untiled, the fallback
  never even fires — and z-image stays bit-identical. Running a diffusers VAE into a sure OOM
  ending in the uncatchable abort was measured on a 4 GB card.
- **ComfyUI's own VAE (`comfy_vae`).** A resident VAE decoded 2.5x slower on a small card (Krea 2,
  2.37 s against ComfyUI's 0.91 s), hence staged in RAM. comfy-qwen-image-2-1's Wan 2.2 decoder,
  in row strips, runs a single image in a quarter of diffusers' memory (1.4 against 5.5 GB at
  1024×768), where diffusers' tiles had bent the alpha along their seams. On the 4 GB card at
  1024×768, warm: Krea 2 0.95 s (ComfyUI 0.91 s, diffusers tiled 3.4 s), the 2511 edit 0.72 s
  (diffusers 2.9 s), Qwen-Image 2.1 1.55-1.75 s (ComfyUI 1.61 s); on an L4 at 1024², Qwen-Image
  2.1 0.73 s (ComfyUI 0.70 s).

## Notes

- **MPS direct-to-device load.** Halves placement (flux2-4B ~103s → ~51s), flipping offloader
  one-shot from ~70s slower than a plain `.to("mps")` to ~1min faster (also ~15% faster diffusion
  from the comfy operator swaps → ~21% total). LoRA patches merging on top via
  `patch_weight_to_device`: verified bit-identical. ComfyUI's own models (`load_pipe_comfy`) on
  MPS are untested.
- **Text encoder on CPU on MPS.** Was materialising both transformer + TE on MPS (~15GB); now the
  TE is CPU-resident. Measured on an 8GB M1 (512×512): MPS residency ~15 → 7GB, peak swap 12.8 →
  5.3GB, diffusion 2:26 → 1:46, total 247 → 188s. A streamed TE keeps its file's bf16, and flux2
  takes its latent dtype from `prompt_embeds`, which then mismatched the fp16 VAE.
- **The execution device.** It was pinned for an off-device text encoder only, elsewhere assigned
  (a no-op on the property): SeedVR2's transformer built its latents on the CPU and sampled
  there, 1334 s against 3.
- **Count tokens before blaming diffusers' compute.** A residual gap vs ComfyUI on some engines is
  diffusers' unfused-qkv compute, not the offloader -- but **do not reach for that explanation
  before counting tokens.** comfy-krea2-turbo was 32% off ComfyUI and "diffusers compute" was the
  assumed cause; it was wrong (krea2: 1536 tokens vs ~1054, the whole gap -- see
  `install_unpadded_encode`). Checking `prompt_embeds.shape[1]` against the mask's `.sum()` costs
  a print.
- **Pinning matches ComfyUI (measured).** Probed on the A1000: full budget pins 12.33/13.6GB;
  capped to a 16GB-Turing-like 6GB budget it pins 5.49GB (flux2) / 4.94GB (z-image) with gen2/gen3
  first-step == steady step (no re-fault). (An older note claimed turbo under-pinned ~4.7/6.4GB
  with a ~30s re-fault; stale — that was the materialized era.) These figures predate the v0.39
  re-sync: since v0.39, off a fast disk (`fast_disk` False, as on the A1000) comfy also pins
  VBAR-backed weights, so re-measure before quoting them.
- **Why not the static ModelPatcher.** Its per-layer peak OOMs a small card on a big model, e.g.
  z-image's 12GB DiT crashes on 4GB VRAM where VBAR streams it fine.
- **Regression this fixed (materialized).** commit `25dbb6c` materialized fits-RAM components via
  `from_pretrained` instead of mmap; materialized host tensors stream **pageable** (~2x slower per
  step). Reverting to always-mmap restores pinned streaming. Measured on an RTX A1000 (4GB VRAM /
  33GB RAM): flux2 1024×768 ~4 → ~2.3 s/step; z-image ~5.6 → ~5 s/step, both fit.

### ComfyUI re-syncs

- **v0.39 re-sync (v0.27.0 → v0.39.1).** Measured on the A1000 at 512² (seed 42, interleaved
  old/new runs, cool-ish starts): flux2-4b CUDA and CPU and comfy-krea2-turbo CUDA give
  **bit-identical images** across the two stacks, and per-step time is at parity (krea2 ~2.2 s/it
  both, flux2 ~12 s generation both, flux2 CPU ~25 s/step both). z-image stays bit-identical
  across runs. The runtime then moved to ComfyUI's own torch (2.12.1 → **2.14.1**+cu130,
  torchvision 0.29.1; new kernels, so new reference images) so the comparison below runs on the
  same torch. Against ComfyUI v0.39.1 (same files and graph from its templates, fresh process
  each, interleaved, ms phase logs) turbo is on par or faster end to end, images matching
  visually. comfy-flux2-4b's sampling first trailed by ~2 s, all in step 1: profiling ComfyUI's
  and turbo's first forward side by side showed 60 extra weight copies on turbo's side, the q/k/v
  weights diffusers' converter cuts out of ComfyUI's fused qkv with `torch.chunk`. Those views
  are not whole file slices, so comfy's cast rejected its direct file→device read
  (`read_tensor_file_slice_into`) and paged them through the mmap instead. `_own_file_slice`
  rebuilds each such view the way comfy's `load_safetensors` builds every tensor (own buffer over
  the mmap + own `TensorFileSlice`), so they take comfy's own fast path: same bytes (image md5
  unchanged), and turbo now samples faster than ComfyUI (7.0/10.1 vs 8.8/11.3 s; end to end
  33.9/38.2 vs 35.7/39.8 s). comfy-krea2-turbo's convert only renames, so it was unaffected and
  stays at parity (57.8 vs 58.6 s). (`_own_file_slice` went with the converters, once the comfy
  engines ran ComfyUI's own models on their files as they are.) flux2-4b from the diffusers repo
  trails by a further ~2-4 s for the same reason: a plain sequential read of its text-encoder
  file is ~2 s slower than ComfyUI's byte-identical copy here (disk/page cache, not code).
  Profiling it found a real leak, fixed: `assign_streamed_weights` now re-ties tied weights
  (Qwen3's `lm_head`), which otherwise kept `from_pretrained`'s ~8 GB load buffer alive (flux2-4b
  peak private memory 29.9 → 22.4 GB, image unchanged). Upstream's malloc graph for prefetch was
  tried and dropped: ComfyUI only enables it for forwards it owns (never flux2/krea2), and inside
  a diffusers block it aborts on a CUDA sync during recording.
- **v0.41 re-sync (v0.39.1 → v0.41.2).** On the A1000 at 512² (seed 42), flux2-4b CUDA and CPU
  and comfy-krea2-turbo CUDA give the same md5 on both stacks. One caution from that check:
  comfy-krea2-turbo's image changed when it ran right after another engine in the same sequence,
  on either stack, so compare its runs under the same conditions.
- **v0.45 re-sync (v0.41.2 → v0.45.4).** On the A1000 at 512² (seed 42, old and new stacks
  interleaved twice), flux2-4b CUDA and CPU give the same md5 on both. comfy-krea2-turbo gave two
  images on the old stack alone, the new stack's one among them, the run-order caution above:
  under the same conditions both stacks match. Those runs were on v0.45.0.
- **v0.46 re-sync (v0.45.4 → v0.46.4).** On the L40S at 1024, comfy-flux2-4b, comfy-moss-image
  and comfy-minimax-h3-image are `SAME` as their references on both sides, turbo's H3-Image
  identical to ComfyUI v0.46.4's; single runs, so their timings say nothing
  (`doc/COMFYUI_046_RESYNC_PLAN.md`).
- **v0.50 re-sync (v0.46.4 → v0.50.0).** On the L40S at 1024 every engine measured samples level
  with ComfyUI v0.50.0 or faster, the figures under "L40S on Modal". Both sides' images differ
  from their v0.46.4 references, so those were recorded again. comfy-krea2-turbo-edit-identity,
  run once a side, took 14.22 s against 14.47 s.

### Found by the unit tests

Left as they are:

- **A Mac keeps a file's dtype.** `load_pipe` copies the weights straight to the device there
  (`_direct_load`), in the dtype of the file, bf16, where the pipeline asks for fp16. On a CPU
  stand-in, a text encoder and a transformer of two dtypes then fail ("mat1 and mat2 must have
  the same dtype"). Metal takes that mix: flux2-4b runs so on the M1, its images clean.
  `LoadPipe.test_mac_dtype` is the expected failure. The fix would be a cast in `_direct_load`.
- **`load_image` decodes with Pillow**, as ComfyUI's LoadImage did. Since v0.50 that node uses
  PyAV: a greyscale picture is up to 1/255 apart.
- **`load_video` decodes to 8-bit RGB**, ComfyUI to floats from the YUV planes: the same frames
  for full range video, a mean of 0.03 apart at most on random blocks, at the edges of colours.
- **`load_video` doesn't mirror.** A video can say that it is mirrored, besides its rotation.
  ComfyUI reads that through a filter and a TIFF encoder, PyAV only gives the rotation: a video
  mirrored left to right comes upside down. `LoadVideo.test_mirror` is the expected failure.
- **`ComfyVAE` always takes the dynamic patcher** and passes no `fast_disk`. `sd.py` takes the
  static one for a VAE with `disable_offload`, which is SeedVR2's.

One branch of ours can't be reached: in `install_tiled_vae_fallback`, the second `do_tile` is
always true by the time it is tested. It has the form of `sd.py`'s.

### What the unit tests measure

`test_gpu.Cache` on the A1000: without our `PrefixCache` fix a streamed Qwen-Image 2.1 is 0.0011
away from a resident one, with it under the limit of 0.0001.

`bench gpu` on the A1000, five runs: 2330 MiB resident, 698 streamed, 714 with a LoRA, the same
each time. A step takes 115 to 194 ms resident and 203 to 268 ms streamed: it slows down as it
heats up, so its times aren't judged.

On a Modal L40S, six runs in three containers: 2330, 702 and 718 MiB each time, a step in 11.2 to
11.8 ms resident and 74 to 75 ms streamed, 75 to 80 with a LoRA. A single load took 438 to 559
ms, hence the best of three, 404 and 454, and a reference between them.

`unit.sh bench` on Linux took 31 minutes on 6 cores when callgrind counted everything, torch's
import and the warm-up calls included, and 7 once switched on for the measured calls only. The
counts are the same within 0.5%, but for functions of a few million instructions. Callgrind
clears its counts when it is switched off, so they are written before, and keeps its last total,
hence the reset at each start. Torch's profiler misses the end of a tensor made before it
started, unless an older one had the same address: a call gave 6 or 7 MB, hence the two calls.
Torch's convolutions also take more memory on some processors, a VAE decode 3385 KiB on GitHub's
against 2868 here, unless `ONEDNN_MAX_CPU_ISA` is set before torch is imported.

### Weights straight to VRAM

comfy-ideogram-4-6 on a Modal L40S (48 GB, its 19 GB of weights on a Volume, which ComfyUI does
not count as a fast disk), warm, 2026-12-30: launch to image 16.6-17.2 s with the weights pinned
in RAM on their way, 11.7-12.2 s with ComfyUI's `fast_disk` or `--disable-pinned-memory`, the same
image. The pinned buffers' pages, 19 GB of new memory to fault in, cost more than the read. Not
measured: a card that just holds the models and evicts the text encoder while sampling, whose
next prompt reads it again from the files instead of its pins.

With a LoRA, comfy-qwen-image-edit-2511-lightning (720 patches on 20.5 GB of fp8 weights, an edit
at 1024) gives the same image both ways. It is no longer its L40S reference of 2026-12-08, which
predates the v0.50 re-sync.

### ComfyUI's own models

- **Qwen-Image-Edit 2511 (`qwen_image.py`).** On `comfy_sampler`: diffusers' scheduler and
  pipeline left the images 37.8 dB apart. Each reference framed as sd.py frames an image batch:
  29.4 dB against ComfyUI, 33.2 framed, the transformer's first call then identical; 2026-12-07.
  On a GPU that holds only part of the transformer (a 4 GB A1000), the LoRA-patched fp8 weights
  requantized as residency follows the free VRAM: two ComfyUI runs differ there too (33.8 dB),
  turbo within that.
- **Qwen-Image 2.1's prefix cache with little VRAM.** An edit at 1056x1728 turned into noise on
  the A1000, not on the L40S, in ComfyUI v0.50.0 too. The offload streams take turns on two VRAM
  buffers, each waiting for the compute of the turn before; the cache takes a turn beside each
  block's weights, so its next layer loaded over the one the GPU still read. On the L40S with
  3.6 GB free: step 1 exact, step 2 55% off, the cache's copy in RAM intact. Without a cache, or
  with the stream made to wait after each layer, every step is identical to the run with all the
  memory, at the same speed (0.77 s a step). Waiting before each layer alone left 1.6%; waiting on
  both streams was exact and slower (0.84 s). A check that slows the steps down hides the race.
  ComfyUI's PR 18686 adds the same wait. Without that cache (CPU, MPS, or no room for it) the
  v0.50 re-sync had the engine fail at its first step, `prefix_cache` passed as None; 2026-12-30.
- **MOSS-Image.** Its VAE is ComfyUI's own: an edit turned a 1% difference in its reference
  (diffusers' VAE in bf16 against ComfyUI's in fp16) into another picture.
- **Archived dtypes (`load_comfy_single_file`).** Without it MiniMax-H3-Image's float32 biases
  stayed float32, a 2e-3 difference its 6 steps turned into another picture (20 dB against
  ComfyUI, bit-identical with it).
- **Ideogram 4.6 (`ideogram4.py`).** A tiny random transformer on the CPU gives what diffusers'
  own gives with the same weights, within 1e-6, on text, one reference and two. The FLUX.2 VAE's
  statistics scaled by ComfyUI's `Ideogram46` latent format are those of Ideogram's own VAE file.
  On the L40S at 1024, 48.4 dB from ComfyUI's image and an edit 39.4, at its speed (5.71 s against
  5.90, 5.85 against 5.93).
- **diffusers v0.44.0.** Its pipelines pass `cache_context` a `timestep`, which the adapters' did
  not take: comfy-qwen-image-2-1-turbo failed until they did. With it, on the L40S, flux2-4b,
  flux3-6b, z-image-turbo, minimax-h3-image, comfy-flux2-4b, comfy-qwen-image-2-1-turbo and
  comfy-z-image-turbo are `SAME`; comfy-flux3-6b and comfy-krea2-turbo are not, their references
  of 2026-11-17 predating the v0.50 re-sync, and neither pipeline's code changed.
- **`install_prefetch`, blocks only.** MiniMax-H3-Image's six PDD heads, bare Linears of which a
  step runs one, were prefetched as a sequence, so the head a step ran raced its copy and the
  image changed between runs.
- **ComfyUI's text encoders.** Transformers' Qwen3-VL and its image processing put a grounded
  prompt 25-125% off and dropped the face from an identity edit.

### Against ComfyUI, on the A1000 (seed 42, interleaved)

ComfyUI's progress bar moves its start back by one step after the second (`model_trange`,
utils.py:1299-1319), so its rate understates the later steps: real sampling time is its first
step plus `elapsed_N - elapsed_2 / 2`. Sampling times, turbo against ComfyUI: Qwen-Image-2.1-Turbo
at 1024² edits in 38-40 s (42.5-43.5 s; the engine's own forward took 57-60 s) and generates in
29-33 s (28-31.5 s); FLUX.3 Image Klein SD at 1024² in 32-33 s (31-32 s); Krea 2 Turbo at 512² in
31-34 s (30-32.5 s, 31.75 against 31.5 on average), an identity edit in 84 s (89.5 s), a general
edit in 75 s (75.5 s); FLUX.2 Klein 4B at 1024² in 13 s (21 s), Klein 9B distilled in 25-32 s
(25.5-30.5 s); Z-Image Turbo at 1024² in 54-58 s (52.5-58 s). Images from ComfyUI's, with
ComfyUI's text encoders: Qwen-Image 2.1 43.5 dB and edit 48.6, FLUX.3 44.5, Krea 2 42.1 and
identity edit 37.4, FLUX.2 4B 48.5 and 9B 48.3, Z-Image 49.7 (on euler, the sampler of diffusers'
scheduler, in place of the template's res_multistep).
