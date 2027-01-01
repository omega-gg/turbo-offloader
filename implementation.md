# offloader (v2)

GPL offload backend for the turboCLI diffusion runner. Instead of cherry-picking lines from ComfyUI
(v1, see `doc/aimdo_v1.md`), v2 **vendors ComfyUI's offloading subsystem verbatim** and adds a
**thin adapter** so turboCLI's diffusers pipelines reuse ComfyUI's own memory manager with 1:1
parity. The same code runs a model larger than VRAM by streaming its weights to VRAM per forward
with partial GPU residency — from host RAM when the model fits (ComfyUI's UNet offload), else
disk→VRAM via comfy-aimdo file-slices for a model larger than RAM.

**Style:** code and comments wrap at 99 columns.

**Scope:** this file describes the code as it is now; measures, comparisons and things tried
go in [doc/observation.md](doc/observation.md).

**New here?** `dummy.md` is the plain-English introduction — what the offloader does and why, step
by step, no diffusion background required. It is kept up to date with each iteration of this doc.

## Layout

```
offloader/
  __init__.py   backend seam the runner drives (pre_torch_init/available/supports/load_pipe/...)
  adapter.py    the thin middleman -- the only real logic in the package
  <model>.py    one adapter per ComfyUI model an engine runs as ComfyUI's own (qwen_image,
                qwen_image21, flux2, flux3, ideogram4, krea2, lumina2, moss_image,
                minimax_h3_image, minimax_h3, seedvr2)
  comfy/        byte-for-byte ComfyUI offloading snapshot (see resync.md)
tests/
  unit.sh       the unit tests, their coverage and their benchmarks (see Tests)
  unit/         a file per module of offloader/, a class per function; helper.py what they share
```

`offloader/comfy/` is a pristine mirror of ComfyUI's `model_management.py`, `model_patcher.py`,
`ops.py`, `memory_management.py`, `model_prefetch.py`, `lora.py`, `utils.py`, etc. Aliased to the
top-level `comfy` package via a `sys.modules` entry in `comfy/__init__.py`, so the vendored
`import comfy.X` lines resolve unchanged. The **only** edits over upstream (all documented in
`resync.md`): three commented-out off-path imports, `try/except` shims for the optional
`comfy_aimdo` / `comfy_kitchen`, and a stubless `cli_args`+`options` (vendored, parses no argv).

This doc describes the code. Measures, comparisons and findings (benchmarks, parity against
ComfyUI) are in [`doc/observation.md`](doc/observation.md); how they are taken, in
[`doc/BENCHMARKING.md`](doc/BENCHMARKING.md).

## The seam (`__init__.py`)

The runner discovers `backend/<mode>/` and drives it through this interface only:

| fn | v2 behavior |
|---|---|
| `pre_torch_init()` | init comfy-aimdo's global CUDA hooks **before torch import** (its allocator can't hook afterwards); imports nothing that pulls torch. Optional -- absent/failed → native path. |
| `available()` | True once the vendored offloader imports (any device) |
| `supports(engine)` | `True` -- model-agnostic; offload eligibility is a turboCLI-side call |
| `load_pipe(model, dtype, pipeline_cls, transformer_cls, device, lora_files)` | build a fully-placed diffusers pipeline (below); runner supplies the classes |
| `load_pipe_comfy(pipeline_cls, transformer, text_encoder, components, dtype, device, lora_files)` | the pipeline of a ComfyUI-reuse engine, its transformer and text encoder ComfyUI's own models. **Model-agnostic**: the engine names each by its ComfyUI model (`{model, file, config}` for the transformer, `{model, file}` for the text encoder, with an optional `dtype` as ComfyUI's `--bf16-text-enc` and kin set it, or `None` for a model whose file holds its text, SeedVR2) plus prebuilt small `components` (vae/tokenizer/scheduler). Each model's adapter in `offloader/` (`qwen_image.py`, `qwen_image21.py`, `flux2.py`, `flux3.py`, `ideogram4.py`, `krea2.py`, `lumina2.py`, `moss_image.py`, `minimax_h3_image.py`, `minimax_h3.py`, `seedvr2.py`) runs ComfyUI's transformer behind the pipeline's call, and its `TextEncoder` loads ComfyUI's text encoder as CLIPLoader does, the pipeline encoding through it. |
| `preview(latent_format, clean, width, height)` | a small RGB image of a denoised estimate, for step previews: ComfyUI's `Latent2RGBPreviewer` on the color factors of its `latent_format` (a class name of `comfy/latent_formats.py`), from a latent or from its tokens, packed as the diffusers pipelines pack them. Needs no loaded model, so the runner calls it for the pipes it places itself too |
| `prepare(pipe)` | `load_models_gpu` of the sampling models (the encoder loads at encode, as each ComfyUI node loads its own model): place them on the compute device; mark them the current prompt (`PromptModelTracker`); `pre_run` each patcher, as a sampling run does, so a model declaring `current_patcher` can ask it for `get_free_memory`. A model declaring `memory_usage_factor` (supported_models.py's, `lumina2.py`: 2.8) is left out: it loads once right after the pipeline's `prepare_latents`, before the first step, through `BaseModel.prepare_sampling`, with sampler_helpers' estimate for that latent (model_base.memory_required), as KSampler loads it once the noise exists, so a big latent's activations do not push part of the model out every step |
| `reclaim(pipe)` | end a run the VAE decode did not end (`_end_sampling`: `current_patcher = None` as ComfyUI's `cleanup` does, then `node_teardown`; a VAE decode *before* sampling ends the run too, and the transformer then never loads, so bound such a decode as an encode), then `free_memory` + `soft_empty_cache` between generations; end the prompt |
| `release(pipe)` | `detach` each patcher |
| `comfy_vae(path, config)` | opt in to ComfyUI's own VAE: the model comfy/sd.py builds for the VAE file (its code vendored under `comfy/ldm/`), read as VAELoader reads it (`load_torch_file`, file slices under VBAR) and run as sd.py's VAE class runs it, behind the calls a diffusers pipeline makes. `adapter.ComfyVAE` mirrors sd.py: the model and settings a file gets (`_comfy_vae_model`), device, dtype and patcher (dynamic under VBAR), `decode` / `encode` through `load_models_gpu` with the out-of-memory fallback to its tiles; `resync.md` lists the mirrored lines. Used by `comfy-qwen-image-2-1` (Wan 2.2 layout), `comfy-krea2-turbo` and `comfy-qwen-image-edit-2511` (Wan 2.1), `comfy-moss-image` (FLUX.2, its small decoder, in fp16 as ComfyUI picks it), `comfy-minimax-h3-image` (the MiniMax-H3-Image VAE, a 2D ViT decoder that tiles itself and decodes to [0, 1]), the comfy-seedvr2 upscalers (the SeedVR2 causal 3D VAE, its latent scaled by `format_encoded`), the comfy-minimax-h3 engines (MiniMax H3's video VAE, a causal 3D encoder and ViT decoder writing its chunks into the output, int8 through ComfyUI's mixed-precision ops, and its audio VAE). The file's metadata comes along, as VAELoader reads it; a model decoding to its own range declares an identity `process_output`, the others' output is clamped to the [-1, 1] a diffusers pipeline takes. |
| `comfy_sampler(model, sampler, scheduler, file=None)` | opt in to ComfyUI's own KSampler for a template that samples otherwise than diffusers' schedulers: `adapter.FlowSampler`, behind the scheduler calls a pipeline makes (`set_timesteps`, `timesteps`, `sigmas`, `step`), on ComfyUI's model `model`'s flow shift, or on the model sampling its adapter reads off the transformer's `file` (`sampling`: MiniMax-H3-Image's PDD grid, or only a multiplier, the shift then its module's `SHIFT`, 1 without one: MiniMax H3, SeedVR2); the pipeline sets its `seed`. The `simple`, `normal` and `beta` schedulers, `euler`, `res_multistep` and `er_sde` with its seeded noise, bit-identical to ComfyUI's on CUDA; `resync.md` lists the mirrored lines. Used by `comfy-moss-image`, `comfy-minimax-h3-image`, the comfy-seedvr2 upscalers and the comfy-minimax-h3 engines. |

All GPL-derived code lives in this package; the calling runner stays GPL-free.

## Two paths, one code

- **Native (device-agnostic: CPU / CUDA / MPS).** Weights load onto the offload device (CPU,
  mmap); a `ModelPatcher` streams them to the compute device per forward via ComfyUI's cast path
  (`cast_bias_weight` → `cast_to`). Needs the model to fit RAM. `comfy_aimdo` not required.
- **VBAR (optional, CUDA).** When comfy-aimdo is present, `load_pipe` flips
  `comfy.memory_management.aimdo_enabled` and uses `ModelPatcherDynamic`, which keeps as much of
  the model GPU-resident as fits (partial residency, sized from live free VRAM) and streams the
  rest per forward. Every component is meta-loaded and mmap file-sliced (`load_streamed` /
  `assign_streamed_weights`), so its weights fault straight from the file — from the **OS page
  cache** when the model fits host RAM, else **disk→VRAM** when it doesn't (no materialization, no
  explicit per-component gate; the page cache makes the choice). This is ComfyUI's "dynamic VRAM
  loading" path.

The seam picks VBAR automatically on CUDA-with-comfy-aimdo, native otherwise. `set_device()` maps
the seam's `device=` arg onto `comfy.model_management.cpu_state`, the single knob that switches the
whole device stack.

## CPU placement (`comfy` / `stream`)

On CPU there is no device boundary to manage, so ComfyUI itself just full-loads (its lowvram path
is `DISABLED` on CPU) at fp32 — fast when the model fits RAM, an OOM when it doesn't. `load_pipe`
offers both, and picks the way ComfyUI decides on GPU (full-load when it fits, stream otherwise),
applied to CPU:

- **`comfy`** — ComfyUI's default: fp32 storage, materialised. Faster (weights cast to fp32 once at
  load, then plain forwards), but needs the whole model resident.
- **`stream`** — bf16 storage (ComfyUI `--bf16-unet`) + mmap-keep (weights never materialise, RAM
  bounded) + fp32 compute cast per forward via `manual_cast`. Runs a model larger than RAM; slower
  per step (casts every forward instead of once).

The default auto-selects via `adapter.cpu_fits_full_load()` — the fp32 model (~2× the on-disk bf16
size) against ComfyUI's `get_total_memory(cpu)`, 85% headroom. `OFFLOADER_CPU_MODE=comfy|stream`
forces one. The dtype is ComfyUI's own call: flip `args.bf16_unet` for the chosen mode and read
`mm.unet_dtype()` (bf16 or fp32); `manual_cast_dtype` (`mm.unet_manual_cast`) then picks fp32
compute on CPU. The VAE runs fp32 either way (ComfyUI's `vae_dtype(cpu)`); `stream` upcasts its
input latents to match.

## The adapter bridge (`adapter.py`)

turboCLI's models are vanilla diffusers/transformers `nn.Module`s; ComfyUI's offloader expects its
own `comfy.ops` modules and a `ModelPatcher`. The adapter closes that gap, minimally:

- **`comfy_ize(model)`** — re-class each offloadable leaf (`Linear`/`Conv`/`LayerNorm`/`GroupNorm`/
  `Embedding`/`RMSNorm`, incl. custom `*RMSNorm`) to its `comfy.ops.disable_weight_init.*`
  counterpart, so its forward routes through ComfyUI's cast path with 1:1 parity. Injects the
  `comfy_cast_weights`/`weight_function`/`bias_function` attrs ModelPatcher reads. A custom
  `*RMSNorm` is only re-classed when the fused op **provably** reproduces its forward
  (`_rmsnorm_matches_fused` probes it structurally: real random weight in, module forward vs the
  exact `F.rms_norm` call the re-class would make — which also guards the eps/`normalized_shape`
  `_prep_rmsnorm` inferred). comfy's `RMSNorm` applies the weight verbatim, so a norm with its own
  weight convention (diffusers' `Krea2RMSNorm` normalizes by `1 + weight`, scale stored
  zero-centered) keeps its own forward — as ComfyUI runs it: comfy hands a model `operations` for
  its `Linear`/`Conv` leaves, it never swaps out the model's norm. `keep_uncastable_resident` then
  places it (a norm's weight is tiny). The re-class can only ever be a no-op speedup.
- **`build_patcher` / `build_dynamic_patcher`** — wrap in `ModelPatcher` / `ModelPatcherDynamic`.
  `make_patchable` shadows diffusers/HF's read-only `.device` property (which ComfyUI assigns to)
  while keeping `str(cls)` identical so transformers' output-capture registry still fires.
- **`keep_uncastable_resident`** — move every non-castable param/buffer (custom norms, pad tokens,
  rotary caches) to the compute device so nothing is stranded on the offload device mid-forward.
  Under manual_cast (below) it also casts float stragglers to the compute dtype, matching ComfyUI's
  params being built in that dtype.
- **`add_lora`** — on-cast LoRA: build the `{lora_key → model_weight_key}` map the way ComfyUI's
  `model_lora_keys_unet` does (same generic aliases: bare / `transformer.` / `diffusion_model.` /
  `lora_unet_`), hand it whole to `comfy.lora.load_lora` (vendored `weight_adapter`), register via
  `ModelPatcher.add_patches`. `load_lora` picks only the bases present in the file, so every
  published naming and format loads — lora_up/down, lora_A/B, `diff`, **LoKr/LoHa** — from one
  path. The engine may supply extra namings via the `lora_keys` spec (below); Krea2 uses it to map
  ComfyUI-native keys onto the diffusers module tree. An entry may target a slice as ComfyUI's do,
  `(weight_key, (dim, offset, size))`: FLUX.3 maps q/k/v LoRAs onto thirds of its fused qkv. A
  patch its weight cannot take (its shape) is computed, logged and skipped at its first cast, as
  ComfyUI's. Deltas apply while each weight streams in: no fuse, no resident copy.
- **`install_unpadded_encode`** — drop padded text tokens from the conditioning before the
  transformer sees them. ComfyUI never pads the modern LLM text encoders
  (`pad_to_max_length=False`: qwen3vl/qwen_image/flux-t5; only CLIP keeps `SDTokenizer`'s default
  `True`, since its 77-token pad is required) and drops an all-ones mask outright
  (`text_encoders/krea2.py:65-66`); diffusers' own qwen pipeline agrees (`if
  prompt_embeds_mask.all(): prompt_embeds_mask = None`). Its **krea2** pipeline is the outlier --
  `padding="max_length"` pads every prompt to a fixed 512 -- ~500 dead tokens the DiT would drag
  through all 28 blocks, and per-step time is linear in the sequence length. Model-agnostic:
  keyed only off the mask the pipeline itself returns. Sound because a key-padding mask *means*
  those tokens are excluded as attention keys, so removing them is a no-op for any model that
  honours it. Gathers (krea2 pads mid-template), re-pads ragged batches, and falls through
  untouched for a pipeline returning a second embeds tensor instead of a mask (z-image's
  `prompt_embeds, negative_prompt_embeds`).
- **`load_comfy_single_file` / `mixed_precision_operations`** — a model of ComfyUI's own from its
  single file (or shards), as sd.py's `load_diffusion_model_state_dict` loads it: mmap the file,
  `convert_old_quants` (the fp8 markers from either the classic `scaled_fp8` + `scale_weight` keys
  or the file's `_quantization_metadata`; `load_clip_sd` runs it on a text encoder's file too, as
  sd.py's `load_clip` does: of the text encoders, only Qwen-Image-Edit-2511's scaled-fp8
  Qwen2.5-VL needs it, the Krea 2, Qwen-Image 2.1 and Klein 9B ones carry their `.comfy_quant`
  markers in the file, which it leaves as they are), `detect_layer_quantization`, ComfyUI's ops
  for it (`comfy.ops.mixed_precision_ops` for a quantized file, cast ops otherwise), build, then
  `load_state_dict`, so each quantized Linear builds a comfy `QuantizedTensor`. The weights stay
  fp8 or int8 (mmap, never materialized) and dequantize per forward, as ComfyUI does. As sd.py
  does too, the model is built in the storage dtype `_prepare_offload` picks (ComfyUI's
  `unet_dtype`: fp32 on a CPU unless streamed), computes in its manual_cast dtype where that
  differs, and takes the file's tensors as they are (`assign`) under a dynamic patcher
  (`model_patcher.is_dynamic()`) or when they are all in the model's dtype; otherwise they are
  copied in.
  **Device-agnostic like the rest:** the `disabled` set is computed from comfy's
  `supports_fp8_compute(load_device)` (& nvfp4/mxfp8), so a device without fp8 tensor cores — CPU,
  MPS, Ampere sm_86 — emulates the dequant to the compute dtype, as ComfyUI does. On CPU
  `load_torch_file` takes its non-aimdo branch, a full-file `safetensors.safe_open` mmap; on CUDA
  `aimdo_enabled` routes to comfy-aimdo's file-slice `load_safetensors`, so there is no full host
  mmap, as in ComfyUI.
- **`install_encode_cache`** — wrap the pipeline's `encode_prompt` so a repeated prompt returns
  cached text embeddings and never re-runs (nor re-streams) the encoder — the diffusers analogue of
  ComfyUI's default node cache. Copies `comfy_execution/caching.py::RAMPressureCache`:
  full-input-signature key, embeddings held on CPU, eviction under host-RAM pressure via
  `comfy.model_management.get_free_memory` (below `min(10GB, max(2GB, 10% RAM))`, worst
  `1.3**age × bytes` first). An image or tensor argument is keyed by its content
  hash, as ComfyUI's `LoadImage` keys its output by the file's, and the VAE encode of an edit's
  references goes through the same store (vae.encode takes no generator), so a repeated edit with
  a new seed skips both encodes as ComfyUI's cached edit node does.

### Compute parity with ComfyUI

Diffusers runs some ops on slower kernels than ComfyUI. Copied from ComfyUI, not reimplemented.
Measures: [doc/observation.md](doc/observation.md#compute-parity-with-comfyui).

- **`manual_cast_dtype` / `install_manual_cast`** — ComfyUI's storage-vs-compute dtype split
  (`comfy.model_management.unet_manual_cast`). On a GPU without bf16 tensor cores (e.g. Turing
  sm_75) a bf16 checkpoint's matmuls fall off the tensor cores; ComfyUI computes such a model in
  **fp16** while the weights stay bf16. We do the same: storage stays bf16 (mmap — no load-time
  cast, so no RAM blow-up), compute runs fp16. ComfyUI enforces this *inside* its native model; the
  diffusers model doesn't, so we reproduce the same dtype discipline from outside via forward
  hooks, each mirroring a specific comfy cast:
    - input cast ← `model_base.py:219` (`xc = xc.to(dtype)`);
    - **per-leaf input cast** ← `lumina/model.py:859` (`t_embedder(..., dtype=x.dtype)`) — the
      crux: diffusers computes the time-embed/adaLN in fp32, so `norm(x) * scale` promotes to fp32
      and `cast_bias_weight` then casts weights to fp32, dropping every matmul onto the fp32
      `volta_sgemm` path; casting each comfy-ized leaf's input back to the compute dtype forces
      fp16 tensor cores (`s1688gemm`);
    - straggler cast (in `keep_uncastable_resident`) ← lumina params built `dtype=x.dtype`;
    - `clamp_fp16` ← `lumina/model.py:71-74` — guards fp16 overflow (→ NaN → black image) after
      each block; without it the output is all-zero;
    - output cast back to the storage dtype (diffusers pipeline latent-dtype contract).
  The per-layer weight cast itself is comfy's own `cast_bias_weight`, unchanged. Which leaves take
  it is comfy's too: under manual_cast `comfy_ize` re-classes each leaf to `comfy.ops.manual_cast`
  (the namespace ComfyUI's `pick_operations` selects), so **every** leaf casts — resident ones
  included — exactly as ComfyUI builds a manual_cast model; on Ampere `pick_operations` returns
  `disable_weight_init` (plain forward, no cast). Applied to both the transformer and the text
  encoder (ComfyUI runs the TE fp16 too — `text_encoder_dtype`). Gated by `unet_manual_cast`, so
  **Ampere+ is unchanged** (returns None → compute stays bf16).
- **`install_prefetch`** — drives ComfyUI's `comfy.model_prefetch` (`prefetch_queue_pop`) via
  forward hooks on the transformer's block lists, so block N+1's weights stream while block N
  computes (overlap; helps when streaming-bound). This is comfy's own mechanism applied to models
  ComfyUI doesn't enable it for: in their codebase only Lightricks/LTXV calls
  `prefetch_queue_pop`; their krea2 forward stalls each block on its weights. Under memory
  pressure bigger activations leave less VRAM for weight residency, so more re-streaming per
  step, which we hide behind compute while ComfyUI pays it serially.
- **`use_comfy_attention`** — a verbatim copy of `comfy.ops.scaled_dot_product_attention`
  (`comfy/ops.py:67-118`): on CUDA it forces ComfyUI's SDPA priority (`ops.SDPA_BACKEND_PRIORITY`,
  `[FLASH, CUDNN, EFFICIENT, MATH]` since v0.39, cuDNN first on some NVIDIA GPUs under Windows
  since v0.50, read from the vendored ops so a re-sync carries it) **per call**, but only for
  large inputs (`q.nelement() >= 1024*128`); small attentions use torch's default backend, and a
  masked GQA call repeats K/V when no backend runs GQA natively (`ops.repeat_kv_for_gqa`, as comfy
  does). We reproduce it (rather than import it) because it calls `F.sdpa` internally, so pointing
  torch's `F.sdpa` at it self-recurses; instead we patch
  `torch.nn.functional.scaled_dot_product_attention` once (diffusers calls it by attribute) and
  delegate to the saved original. **The per-call size gate matters:** forcing cuDNN on *every*
  attention (incl. small inputs, which comfy skips) can pick a nondeterministic cuDNN plan; copying
  comfy's gate verbatim is deterministic.
  **Dtype-mismatch coercion:** under manual_cast (fp16 compute on a bf16 checkpoint) some native HF
  models leave the attention inputs mismatched (transformers' qwen3 RoPE, in flux2's text encoder,
  promotes q,k to fp32 while v stays fp16), and torch's SDPA requires one dtype. We coerce
  mismatched q/k/v to the lowest-precision float present (the compute dtype); ComfyUI never hits
  this because it runs its OWN qwen3, but its attention does the same class of thing (upcasts
  q/k/v, `comfy/ldm/modules/attention.py:259-302`). Model/GPU- agnostic: fires only on a real
  mismatch, no-op on Ampere+ / non-manual-cast.
- **`use_kitchen_rope`** — routes the diffusers transformer's RoPE through comfy-kitchen's fused
  `apply_rope1` (the kernel ComfyUI's `comfy/ldm/flux/math.py` uses), via a `(cos,sin)→freqs_cis`
  shim + a module-scoped patch of `diffusers.models.embeddings.apply_rotary_emb`. Lazy:
  comfy-kitchen is imported only on a matching call, so engines with their own rope (z-image) never
  touch it. It is kept on for numerics, not speed (`OFFLOADER_KITCHEN_ROPE=0` turns it off):
  comfy's `apply_rope1` is NOT bit-equivalent to diffusers' native rope, so it is what keeps the
  output on ComfyUI's exact numerics. The packed freqs_cis is cached by
  (cos, sin) tensor identity — ComfyUI builds `freqs` once per forward and hands it to every block
  (`ldm/krea2/model.py:364`), and diffusers passes one (cos, sin) tuple to all blocks, so the
  pack is loop-invariant and is built once per generation.
- **fused RMSNorm** — routing custom norms through `disable_weight_init.RMSNorm` gives ComfyUI's
  fused `F.rms_norm` in place of the eager `mul`/`rsqrt` diffusers/transformers use.

## Engines

The offloader is **model-agnostic**: it places whatever diffusers pipeline the runner hands it,
keying its mechanics off module structure (leaf type, detected rope/attention symbols, file-sliced
streaming), never a model name. The engines below are the ones **turboCLI** currently wires -- each
declaring its `PIPELINE`/`TRANSFORMER` classes -- so adding one is a turboCLI-side edit with no
change here.

- **flux2** (`Flux2KleinPipeline`) — text-to-image and image-input (edit); the pipeline accepts
  `image=`, so the seam is unchanged.
- **z-image** (`ZImagePipeline`) — text-to-image, Turbo (few-step).
- **qwen-image-edit** (`QwenImageEditPlusPipeline`) — image-edit; on-cast Lightning 4-step LoRA;
  ~55GB of weights (transformer + Qwen2.5-VL TE). Both components are mmap file-sliced, so their
  weights fault straight from the file — page cache when the working set fits RAM, disk when it
  doesn't — and run where they wouldn't fit VRAM. (The transformer is meta-loaded so it never sits
  in RAM; the text encoder is loaded by `from_pretrained` then swapped for slices, a transient ~1×
  peak.) The ComfyUI-reuse engines (`comfy-*`) go through `load_pipe_comfy`
  instead: their transformer and text encoder are ComfyUI's own models, loaded from a ComfyUI
  install's files as they are. All model-specifics live engine-side or in each model's adapter.

Benchmarks of the engines: [doc/observation.md](doc/observation.md#benchmarks).

## MiniMax H3 video

Measures and parity: [doc/observation.md](doc/observation.md#minimax-h3-video).

- **MiniMax H3, video with its soundtrack (`minimax_h3.py`), as ComfyUI samples it.** The same
  DiT as MiniMax-H3-Image with its audio stream (model_detection's audio branch), sampled on the
  flat pack of its two latents as `CFGGuider.sample` packs a NestedTensor: the video
  (1, 24, t, h/16, w/16) and the audio (1, 32, 2, t), one sigma schedule at shift 12
  (`ModelSamplingAV`, the default ×1000 multiplier), the audio carried at 12 / 3 =
  `audio_scale`, which `model_base.MiniMaxH3` scales in and out and the DiT undoes inside its
  forward. `MiniMaxH3.forward` is `_apply_model`'s: the pack cast to the compute dtype,
  unpacked, the DiT run on both latents, its two velocities packed back in float32. The
  keyframes and their latents ride the payload, the noise is RandomNoise's (the seed's CPU
  draws, video then audio), and the transformer loads with the noise, before `extra_conds`, as
  KSampler loads it before `process_conds`. `FlowSampler` gained `res_multistep` (eta 0), the
  template's sampler. The text encoder is the image one's with the video node's encode
  (`"<Picture n>: "`, the keyframes at canvas size); a spec's `dtype` runs it in bf16, as the
  experimental H3 ran ComfyUI with `--bf16-text-enc`. The audio VAE is vendored
  (`ldm/minimax/audio_vae.py`).
- **MiniMax H3 with references (Ref2VA).** `MiniMaxH3.reference_to_video` mirrors
  MiniMaxH3ReferenceToVideo (the pictures sized to the output's area, or with `ref_image_size`
  "max" to a 2048 short edge, never up, and encoded, the videos on
  the 768 canvas cut to the output's frames on the 17k+5 grid, LoadVideo's frames, turned as the
  file says (`adapter.load_video`), with the file's soundtrack whole, the audio loaded as
  LoadAudio loads it, resampled by the vendored `comfy/audio.py` and encoded as `VAE.encode`
  takes it),
  `add_guide` MiniMaxH3AddGuide (a frame or an audio anchored at a frame), and `extra_conds`
  carries the `refs`; the text encoder takes the reference items.
  `FlowSampler` gained the beta scheduler (the experiment's Ref2VA). The encode cache keys a
  dict (a reference item) by its content. `encode_video` makes a video a take's latents: its
  frames, the output's at most, through the video VAE, and with an audio VAE its soundtrack's
  latent and the soundtrack itself (turboCLI's `source=`).
- **cuDNN attention for a generation.** `BaseModel.attention("cudnn")`, on every model
  adapter, puts cuDNN ahead of flash in `comfy.ops.SDPA_BACKEND_PRIORITY`, as the
  experiment's cudnn_attention.py node does, and restores ComfyUI's order after (turboCLI's
  `attention=cudnn`, on the H3 engines only).
- **A take refined at 2x (turboCLI's `comfy-minimax-h3-upscale` engines).**
  `comfy_latent_upscaler` builds the community MiniMax H3 Latent Upscaler (3D) node's network
  (`minimax_h3_upscaler.py`, the node @ 40316cf): a take's video latent enlarged in fp16 on
  H3's normalized latent, the model on the GPU for that call only. The pipe then samples from
  it with `FlowSampler.set_timesteps(denoise=0.45)`, BasicScheduler's last steps of a longer
  schedule, as the experimental H3's `--hires` does.
- **No pinned copy (`OFFLOADER_DISABLE_PINNED_MEMORY=1`).** The adapter sets ComfyUI's
  `--disable-pinned-memory` before `model_management` imports, for a card that holds the
  whole model: RAM then holds the files' mapped pages without comfy-aimdo's pinned copy of them,
  and the pinning is skipped. `--highvram`, as the experiment ran ComfyUI, turns dynamic VRAM
  off, a second path: not mirrored.

## The node boundary (`node_teardown`)

Measures and the findings behind it: [doc/observation.md](doc/observation.md#the-node-boundary).

- **Each node loads its own model.** ComfyUI's teardown also marks every model's pins inactive
  (`execution.py:578-580`), and only the next node's `load_models_gpu`
  marks its model active again; CLIPTextEncode loads the encoder, KSampler the sampling models
  (`prepare_sampling`). Loading all of them once in `prepare` would leave the transformer as
  inactive as the encoder while sampling, swapping pins between its own blocks every step. So
  `prepare` loads the sampling models, the encode boundary loads the encoder first and the
  sampling models again after its teardown: the same pins as ComfyUI.

- **The encode→sampler boundary, honoured: a fixed seed is deterministic.**
  Root cause: **ComfyUI tears down the offload state after every node**
  (`execution.py:573-582`: `cleanup_prefetch_queues` + `reset_cast_buffers` + the
  pins marked inactive + `vbars_reset_watermark_limits` + `cleanup_ephemeral_models`, in that
  order), so CLIPTextEncode's per-stream cast buffers,
  prefetch queues and VBAR watermarks are gone before KSampler starts. A diffusers pipeline has
  **no node boundary**: `encode_prompt` flows straight into the denoise loop, so the text encoder's
  stream/buffer state would leak into the transformer's forwards: with 2 async offload streams it
  races (non-determinism) **and** starves the DiT of VRAM the encoder still holds.

  Fix: `node_teardown()` -- the same three comfy calls, verbatim -- runs after `encode_prompt`
  (installed in `_finalize_pipe`, under the encode cache so a cache hit, like a cached comfy node,
  skips it) and in `reclaim()`, with the default 2 streams kept.

- **The sampler→VAE boundary (`install_tiled_vae_fallback`).**
  Same bug class at the pipeline's other seam: ComfyUI's KSampler node ENDS before VAEDecode, so
  the teardown has run and `VAE.decode` then hands its working-memory estimate to
  `load_models_gpu(memory_required=memory_used_decode(...))` (comfy/sd.py:1419-1421), whose guts
  are `free_memory(max(inference_memory, memory_required + extra_reserved_memory()))`
  (model_management.py:947,997) — the DiT is evicted through free_memory's CONTROLLED path before
  the VAE's first kernel. A diffusers pipeline calls `vae.decode` inside the same `__call__`, so
  the DiT stays pinned into the decode, and both halfway fixes crash: without the pre-free, the
  OOM poisons the context and even the tiled retry / tensor deallocs abort (C++ throw in a
  destructor → terminate); with only the watermark reset, the first cudnn workspace request evicts
  on demand INSIDE the allocator and aborts on the VAE's first conv3d. Fix, comfy verbatim: at
  `vae.decode`/`encode`, `node_teardown()` + the `memory_used` estimate (comfy's own Wan-2.1 /
  AutoencoderKL constants, sd.py:918-919 / :510-511, keyed only off tensor rank) + `free_memory`,
  then comfy's OOM fallback (sd.py:1453-1460: `raise_non_oom`, warn, flag-retry OUTSIDE the except
  so the exception's tensor refs can gc, tiled via diffusers' `enable_tiling`: the same 256px/64px
  tile comfy starts from, sd.py:1476-1477, though since v0.39 comfy then resizes a 3D tile to its
  VRAM budget). A VAE may carry its own estimates, as comfy's VAE class does (`memory_used_decode`
  / `memory_used_encode(shape, dtype)`). When even that cannot be freed, the call tiles up front:
  the one deviation from comfy, which only tiles after an OOM, because running a diffusers VAE into
  a sure OOM can end in the uncatchable abort above. An engine can also opt in to ComfyUI's own
  VAE, `comfy_vae`: comfy's model (`comfy/ldm/*`, vendored verbatim) built and run as sd.py does,
  mirrored in `adapter.py` (see `resync.md`), under ComfyUI's model management, so it decodes what
  ComfyUI decodes. It loads through `load_models_gpu` as a dynamic patcher, staged in RAM rather
  than kept on the GPU, so on a small card the transformer keeps that room. comfy-qwen-image-2-1's
  Wan 2.2 decoder runs a single image in row strips, exact.

## Tests

`tests/unit.sh` checks the code on tiny models with random weights, which each test makes. On
GitHub it runs for every push, on Linux, Windows and macOS, without a GPU. turboCLI's
`test/run.sh` checks the images and the speed of the real models.

```
sh tests/unit.sh test [module]        the tests; "gpu" has those that need one, run by hand
sh tests/unit.sh coverage [module]    what the last tests covered, against coverage.tsv
sh tests/unit.sh bench [module]       the benchmarks; Linux and valgrind, or "gpu"
```

It runs this checkout's `offloader/` with the python and the packages of a turboCLI install, which
GitHub makes with the `build.sh` of turboCLI's `master`. On an L40S, from turboCLI's folder:
`test/modal.sh exec --gpu 'sh turbo-offloader/tests/unit.sh test gpu'`.
It downloads ComfyUI, at the commit of `offloader/comfy/__init__.py`, and its tools to
`tests/results/unit`.

- **Structure** (`test_unit.py`): every function has a test class of its name (`Edges` for
  `_edges`), and is measured in `benchmark.tsv` or named there as too small to be.
- **ComfyUI's copy** (`test_comfy.py`): each file is ComfyUI's, but for the edits of `resync.md`.
- **What we mirror** is compared with ComfyUI's original, run next to ours on the same input.
  `helper.original` loads a module that our copy leaves out (`comfy.samplers`, a node): what it
  imports is ours where we have it. `helper.models` loads one file both ways, `helper.step` runs
  a step as ComfyUI's sampler does, and the outputs are the same to the last bit, or the test
  says why not.
- **Whole runs** (`test_offloader.py`): `load_pipe` against diffusers, `load_pipe_comfy` against
  ComfyUI's own sampling, whole in the RAM and streamed, with a LoRA, after an error, a second
  time. What needs a GPU has stand-ins there.
- **On a GPU** (`test_gpu.py`): a model streamed through a few MiB gives the image of one that
  fits. `ModelVBAR.set_watermark` sets that limit, the same on a card of any size. Qwen-Image
  2.1's prefix cache streams there too.
- **Coverage**: all the lines and branches of a module, or its minimum in `coverage.tsv`.
  ComfyUI's copy counts as one, `comfy`: what the tiny models go through can't go down.
- **Benchmarks** (`bench.py`): a time varies on GitHub's machines, so it counts the instructions
  (callgrind, switched on for the measured call only), Python's memory (tracemalloc) and torch's
  (its profiler). Over 5% more fails, and so does 5% less: the new value has to be kept. The run
  writes the file to copy over `benchmark.tsv` in `tests/results/unit`, GitHub as an artifact: the
  values are GitHub's, another machine counts a little differently.
  `bench gpu` measures the VRAM and the time of a 2 GB model, resident then streamed, against the
  file of this GPU, `benchmark-<gpu>.tsv`. A `-` there is a time that is not judged, on a laptop
  that slows down as it heats up.

`helper.py` starts comfy-aimdo before torch, as the runner does: a test imports `helper` first.

## Notes

- **MPS direct-to-device load.** On MPS (unified memory) `load_pipe` copies the transformer onto
  the device at load: ComfyUI's `load_torch_file` maps the file on the CPU, each tensor is copied
  once onto MPS, then `load_state_dict(assign=True)` — how ComfyUI places a model it builds on
  Apple Silicon — instead of diffusers' CPU load followed by `load_models_gpu`'s per-leaf
  CPU→device copy; `load_models_gpu` then no-ops on the resident weights.
  MPS-only: CUDA's separate VRAM pool needs `load_models_gpu`'s partial-residency / VBAR decisions
  (a full direct load would OOM), CPU already loads there. Model-agnostic (globs component
  shards); LoRA-safe (patches still merge on top via `patch_weight_to_device`); gated off
  `manual_cast`; any mismatch falls back to normal placement.
  `assign=True` breaks tied weights (Qwen3 `lm_head`), so it re-ties after — on MPS the Qwen3
  text encoder now lands on CPU (next note), so only the transformer takes this direct-load path.
  ComfyUI's own models (`load_pipe_comfy`) load as sd.py loads them. The VAE shares MPS memory
  heaps with the resident transformer, and MPS keeps a heap alive while any tensor in it lives,
  so its swapped memory is never returned: left as is, since releasing it would mean deviating
  from ComfyUI.
- **Text encoder on CPU on MPS (ComfyUI's `text_encoder_device()`).** ComfyUI runs the text encoder
  on `text_encoder_device()` — CPU under `vram_state` SHARED (Apple Silicon), the compute device
  otherwise — keeping only the transformer resident on the compute device and moving just the
  conditioning across. `load_pipe` honors that selector for the resident (non-streamed) path:
  `te_dev = text_encoder_device()`. When it lands the TE off the compute device (MPS → CPU) the TE
  patcher is built on `te_dev`, `encode_prompt` runs there (native forward) and only the small
  embeddings move to the compute device — cast to the compute dtype (`manual_cast`, else the
  model dtype, never the storage one fp8 weights keep), as ComfyUI's `_apply_model` casts the
  conditioning (a streamed TE keeps its file's bf16, and flux2 takes its latent dtype from
  `prompt_embeds`, which would then mismatch the fp16 VAE). Gated on `te_dev != load_device`, so
  the streamed paths (VBAR / CPU-stream, TE placed their own way) and plain CPU
  (`text_encoder_device()` → CPU == `load_device`) are unchanged; the effect is MPS, where the TE
  is CPU-resident rather than materialised on the device beside the transformer. ComfyUI's own
  text encoders (`load_pipe_comfy`) sit where their CLIPLoader puts them.
- **The execution device is the compute device (ComfyUI's `CFGGuider.sample`).** Diffusers reads
  `_execution_device` (read-only) from where the first module sits, and the offloader moves them:
  a text encoder on CPU (MPS), a transformer that loads once sampling starts (`prepare_sampling`),
  no text encoder. `_finalize_pipe` pins it to `load_device` for every pipeline (per-instance
  subclass), as ComfyUI samples on its patcher's `load_device` whatever sits where. Assigning it
  is a no-op on the property, so a pipeline left unpinned would build its latents where its
  first module sits, the CPU.
- **Streaming is mmap file-sliced + pinned (comfy-aimdo VBAR).** Every big model has its weights
  swapped for mmap file-slices (`load_streamed` / `assign_streamed_weights`), then wrapped in
  ComfyUI's `ModelPatcherDynamic`. The transformer is meta-loaded first (`load_streamed`), so it
  never materialises in RAM; the text encoder is built by `from_pretrained` and then swapped, so
  it briefly peaks at ~1× its size before the slices replace it. comfy-aimdo pins the slices in its
  host buffers, so per-forward streaming is **pinned** (fast async HtoD); the slices come from the
  page cache when the model fits
  RAM, or straight from disk when it doesn't (qwen-image-edit ~55GB). VBAR also sizes partial GPU
  residency from live free VRAM, so a model larger than VRAM runs on any card. **Before blaming
  diffusers' compute for a gap vs ComfyUI, count tokens:** diffusers pipelines may pad the text
  sequence to a fixed width where ComfyUI never pads, and the DiT then chews the padding in every
  block (see `install_unpadded_encode`). Check `prompt_embeds.shape[1]` against the mask's
  `.sum()` first; per-step time is linear in the sequence length. The attention mask such padding
  forces is a symptom, not a cause.
- **Single files (ComfyUI-reuse engines).** `load_pipe_comfy` loads a ComfyUI install's split
  single files rather than a diffusers component dir, each big model through its adapter
  (`adapter.load_comfy_single_file` for the transformer, `adapter.CLIP` for the text encoder),
  the file mmapped and its weights file slices, loaded as they are. Off VBAR too when the file is
  in the model's dtype (a bf16 file streamed on the CPU), built with ComfyUI's lazy layers
  (`adapter.lazy_layers`), since a copy counts against Windows' commit limit beside the mapped
  file; a file in another dtype is copied into the model's. The VAE, scheduler and
  tokenizer come from the scaffold, or the VAE is ComfyUI's own (`comfy_vae`), handed in as a
  prebuilt `component`. It shares both ends with `load_pipe`: the `_prepare_offload` setup (device
  / CPU comfy-vs-stream mode / dtype / VBAR / builder) and the `_finalize_pipe` tail (VAE
  placement, execution device, encode bridge/cache), the CPU full-load fit sized from the single
  files.
- **Pinning matches ComfyUI.** comfy-aimdo pins the streamed working set lazily per
  module up to `MAX_PINNED_MEMORY` (40% RAM on Windows), degrading via `_steal_pin` past that; the
  weight VBAR survives `reset_cast_buffers` between gens, so there is **no per-gen re-fault**.
  Since v0.39, off a fast disk (`fast_disk` False) comfy also pins VBAR-backed weights. Where
  the card holds every model of the pipe, `_finalize_pipe` sets `fast_disk` whatever the disk:
  each weight is read once, straight to VRAM, and only one that finds no room there is pinned.
  turbo drives the same vendored path ComfyUI does — see
  [`doc/COMFYUI_OFFLOAD_MAP.md`](doc/COMFYUI_OFFLOAD_MAP.md).
- **Why not the static ModelPatcher.** The static lowvram path pins the full model up front
  (`model_management`: `total_pins_required += model_memory()`, gated on `not is_dynamic()`) and is
  a touch faster per step, but its per-layer peak OOMs a small card on a big model. VBAR exists
  precisely for that, so it stays the default; static is not agnostic.
- **Always mmap, never materialized.** Every component stays mmap file-sliced, even one that fits
  RAM: materialized host tensors stream **pageable**, where file slices stream pinned.
- **comfy-kitchen** is ComfyUI's kernel library (fused RoPE, fp8/fp4 quant), unrelated to
  offloading itself. It is pip-installed, not vendored, at the version the ComfyUI tag pins: an
  older one makes v0.39's `quant_ops.py` import block fail as a whole, which silently drops fp8
  and the kitchen RoPE.
- **Re-syncing** a newer ComfyUI: re-copy the files and re-apply the short edit set in
  `resync.md`; bump the commit pins there, in `comfy/__init__.py`, and in `README.md`.
- **v0.39 re-sync (v0.27.0 → v0.39.1, comfy-aimdo 0.4.10 → 0.5.5, comfy-kitchen 0.2.16 →
  0.2.37).** Besides the re-copy, upstream behavior that reaches the adapter was mirrored:
  `pinned_memory`'s per-subset pin state (`install_pin_rollback_guard`); the quant formats a
  device can't run now come from `ops.get_disabled_quant_formats`; the SDPA wrapper reads
  `ops.SDPA_BACKEND_PRIORITY` (flash first, any OS) and does comfy's GQA repeat; `node_teardown`
  runs `cleanup_prefetch_queues` first, as `execution.py` now does; aimdo inits with
  `nvml_pressure=True` (ComfyUI's default); `ModelPatcherDynamic` gets comfy's per-model
  `fast_disk` (`comfy.storage.model_fast_disk` over the files each loader streams; False on the
  A1000 laptop, as ComfyUI decides there); and `prepare`/`reclaim` drive comfy's
  `PromptModelTracker`, so pin eviction spares the running generation's models. The runtime
  then moved to ComfyUI's own torch (2.12.1 → **2.14.1**+cu130, torchvision 0.29.1; new
  kernels, so new reference images), so turbo is compared with ComfyUI on the same torch.
  `assign_streamed_weights` re-ties tied weights (Qwen3's `lm_head`), which otherwise keep
  `from_pretrained`'s load buffer alive. Upstream's malloc graph for prefetch is not used:
  ComfyUI only enables it for forwards it owns (never flux2/krea2), and inside a diffusers block
  it aborts on a CUDA sync during recording. Each re-sync's checks against the old stack and
  ComfyUI: [doc/observation.md](doc/observation.md#comfyui-re-syncs).
- **v0.41 re-sync (v0.39.1 → v0.41.2, comfy-aimdo 0.5.5 → 0.5.6, comfy-kitchen stays 0.2.37,
  torch unchanged), for FLUX.3 Image Klein.** Five vendored files changed upstream (`ops.py`,
  `model_patcher.py`, `lora.py`, `cli_args.py`, `weight_adapter/bypass.py`) and one joins the
  copy, `configurable.py`, which `model_patcher.py` now imports. Mirrored: a file's attention
  config may be a list (the first method that runs wins) and may name comfy-kitchen's `sol`
  attention besides int8 (then `use_comfy_attention_config`, since gone with the files that
  used it running as ComfyUI's own models), and the SDPA wrapper copies a strided K/V that would
  spill the L2 cache first (AMD gfx1151 only). The other mirrored lines only moved; their
  citations follow.
- **v0.45 re-sync (v0.41.2 → v0.45.4, comfy-aimdo 0.5.6 → 0.6.0, comfy-kitchen 0.2.37 →
  0.2.41, torch unchanged).** Ten vendored files changed upstream (`ops.py`, `model_patcher.py`,
  `model_management.py`, `model_prefetch.py`, `memory_management.py`, `pinned_memory.py`,
  `utils.py`, `lora.py`, `cli_args.py`, `ldm/modules/diffusionmodules/model.py`) and one joins
  the copy, `anonymous_file.py`, which `utils.py` now imports. Mirrored: `ComfyVAE` hands its
  model its patcher (`current_patcher`), as sd.py's VAE now does. The writable models sampling
  now runs under, which only ComfyUI's Qwen-Image 2.1 uses, came with its transformer (below).
  The other mirrored lines only moved; their citations follow. v0.45.1 to v0.45.4 change
  nothing the offloader copies or mirrors (partner nodes only).
- **v0.46 re-sync (v0.45.4 → v0.46.4, comfy-aimdo and comfy-kitchen unchanged, torch
  unchanged).** Seven vendored files changed upstream (`cli_args.py`, `model_management.py`,
  `model_patcher.py`, `ops.py`, `sd1_clip.py`, `text_encoders/llama.py`,
  `text_encoders/qwen35.py`: DirectML gone, buffer backups keeping their owner, Qwen3.5's tokens
  read off its vocabulary, the same ids as before) and none joins the copy. Nothing to port: the
  mirrored lines only moved, re-pointed with a line map of the two tags (`difflib`, a range
  that crosses a change or lands on a repeated block checked by hand). Not mirrored: a
  tokenizer embedded in a file's metadata, which none of the engines' text encoders carries
  (resync.md).
- **v0.50 re-sync (v0.46.4 → v0.50.0, comfy-aimdo 0.6.0 → 0.6.2, comfy-kitchen 0.2.41 → 0.2.45,
  torch unchanged).** 32 vendored files changed upstream and five join the copy (`model_state.py`,
  `ldm/modules/torus.py`, `text_encoders/dflash.py`, `token_stream.py`, `tokenizer.py`: ComfyUI's
  own tokenizers in place of transformers'). Mirrored: the node teardown marks the pins inactive
  itself and releases the models kept for one node (`cleanup_ephemeral_models`); Qwen-Image 2.1's
  prefix cache loads as a `ModelState`, its uncond named (`cond_or_uncond`) so ComfyUI leaves it
  out of its allocation graph; a VAE that tiles itself gets ComfyUI's tile sizes on an
  out-of-memory retry (SeedVR2, whose template left the tiled VAE nodes, `comfy_vae`'s `tiled`
  going with them); Krea 2 gives its dynamic units, and its edits run in the allocation
  graph ComfyUI's forward opens around the node pack; the SDPA body's priority overrides. The
  vendored package takes the name `comfy`: `from comfy import X` loaded X twice, which v0.50's
  relative imports turned into an error. The other mirrored lines only moved.
- **ComfyUI's own models: Qwen-Image 2.1, FLUX.3, Krea 2, FLUX.2, Z-Image, Qwen-Image and
  MOSS-Image (v0.45.4).** An engine names ComfyUI's model instead of building a diffusers one
  (`transformer["model"]`), and its adapter runs ComfyUI's transformer (vendored with what it
  imports, resync.md) behind the call the diffusers pipeline makes, on `adapter.BaseModel`,
  ComfyUI's BaseModel for what every model shares. The engines lost their hand-copied forwards
  and key remaps, and `comfy_api()` and `use_comfy_attention_config` went with them. For
  Qwen-Image 2.1 (`qwen_image21.py`) the packed tokens become ComfyUI's latents, the reference's
  vision tokens leave the text as `image_slots`, and the prefix K/V cache, its v0.45 writable slots
  and the per-block prefetch are ComfyUI's own, but for the wait its `PrefixCache.layer` misses
  (`FIXME` in `qwen_image21.py`, gone once ComfyUI has it); the run ends before the VAE decodes,
  as KSampler ends before VAEDecode, so the cache is gone by then. For FLUX.3 (`flux3.py`) the
  grids come off the pipeline's ids and a flow map's step target goes in as ComfyUI's
  `sample_sigmas`. Ideogram 4.6 (`ideogram4.py`, v0.50) stands behind diffusers' packed sequence of
  text, references and image: the grids come off its ids, the tokens go back to latents, and
  ComfyUI's model drops the prompt's assistant turn itself when there are references. Krea 2's file
  loads as it is (430/430), and its edits run the comfyui-krea2edit node pack's forward, pixel fit
  and grounded encode. FLUX.2 (`flux2.py`) is ComfyUI's Flux with model_base.Flux2's conditions
  (the text left-padded to 512, references by index); Z-Image (`lumina2.py`) is ComfyUI's NextDiT,
  the diffusers call's 1 - sigma and negated output mapped onto ComfyUI's. Qwen-Image
  (`qwen_image.py`) runs Qwen-Image-Edit 2511 as TextEncodeQwenImageEditPlus does, under a short
  loop of the engine's own on `comfy_sampler` (KSampler, the template's ModelSamplingAuraFlow given
  as its `shift` over the model's `SHIFT`; diffusers' scheduler and pipeline do not give its
  images). Its references go to the transformer through `edit`, VAE-encoded before the text as the
  node does (it matters below), each image framed as sd.py frames an image batch (cuDNN picks a
  convolution's kernel by the strides, so the same pixels with the frame axis inserted otherwise
  round the VAE's first layer differently). On a GPU that holds only part of the transformer (a 4
  GB A1000), the weights the VBAR makes resident in each step follow the free VRAM of the moment,
  and a resident LoRA-patched fp8 weight is requantized with stochastic rounding (ops.py
  `post_cast`) where a streamed one is patched at full precision, so two runs differ there,
  ComfyUI's too. MOSS-Image (`moss_image.py`) runs behind the official MOSS-Image pipeline's call,
  its uncond's skipped block as SkipLayerGuidanceDiTSimple replaces it, an edit's reference keys
  and values computed once as extra_conds does, and samples through ComfyUI's own KSampler
  (`comfy_sampler`): its template's er_sde draws noise every step, which no diffusers scheduler
  reproduces. Its VAE is ComfyUI's own too (`comfy_vae`), in fp16 as ComfyUI runs it: an edit
  amplifies a small difference in its reference. MiniMax-H3-Image (`minimax_h3_image.py`) has no
  diffusers call to stand behind (diffusers' H3 transformer takes packed rows and position ids,
  ComfyUI's packs them itself), so its engine runs a short loop on ComfyUI's call: `edit` sizes
  each source to 4 MP as the template does (with `match`, the engine's `reference=match`, one under
  it keeps its size), `extra_conds` encodes an edit's reference (after the text encoder: the H3 VAE
  sizes its tiles to the free VRAM, and only that order gives ComfyUI's images exactly), refines
  the text and builds the payload once, as model_base does, and each step passes the sampler's
  sigmas, from which the PDD heads pick theirs. Its sampler runs on the grid in the file's metadata
  (`sampling`, `FlowSampler(sigma=)`), and its VAE, ComfyUI's own, tiles itself (`handles_tiling`).
  A stock repo may keep its diffusers transformer elsewhere than `transformer/` (MiniMax-H3-Image's
  `transformer_diffusers`): the pipeline names it (`transformer_folder`) and `load_pipe` streams it
  from there. `load_comfy_single_file` archives the model's dtypes as it builds it, as model_base
  does (model_base.py:205): the patcher loads a file's tensor in its layer's archived dtype, so a
  float32 bias in a bf16 layer is bf16, as in ComfyUI. `load_streamed` keeps a diffusers model's
  `_keep_in_fp32_modules` in float32, as `from_pretrained` does. `install_prefetch` takes a
  top-level `ModuleList` of blocks only (each with layers of its own): a list of bare Linears of
  which a step runs one (MiniMax-H3-Image's six PDD heads) would be prefetched as a sequence, the
  head a step runs racing its copy. Every text encoder is ComfyUI's own too
  (`text_encoder["model"]`, `adapter.CLIP` mirroring sd.py's): the conditioning is ComfyUI's
  exactly. A diffusers VAE gets its input in its own dtype, as ComfyUI's VAE casts it, since
  ComfyUI's models sample in float32. `load_pipe_comfy` takes nothing else any more:
  `stream_single_file`, `load_quant_single_file`, `wire_streamed`, `keep_declared_fp32`, the
  engines' `convert` and `_own_file_slice` went; FLUX's QK norm fix runs as its
  `process_unet_state_dict` does (`process`). **`load_pipe` and its diffusers-side helpers stay**
  (`load_streamed`, `comfy_ize`, `install_prefetch`, `use_comfy_attention`, `use_kitchen_rope`,
  ...): turboCLI's stock engines run diffusers' own models through them: the published models at
  full precision for powerful hardware, and no dependency on ComfyUI. ComfyUI's models are for its
  `comfy-*` engines, fast on a reasonable computer; never move a stock engine onto them to drop
  that path.
- **License.** ComfyUI is GPLv3; the vendored copies live in this already-GPLv3 package.
