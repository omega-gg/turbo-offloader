#==================================================================================================
#
#   Copyright (C) 2026-2026 turbo-offloader authors. <https://omega.gg/turbo-offloader>
#
#   Author: Benjamin Arnaud. <https://bunjee.me> <bunjee@omega.gg>
#
#   This file is part of turbo-offloader.
#
#   - GNU General Public License Usage:
#   This file may be used under the terms of the GNU General Public License version 3 as published
#   by the Free Software Foundation and appearing in the LICENSE.md file included in the packaging
#   of this file. Please review the following information to ensure the GNU General Public License
#   requirements will be met: https://www.gnu.org/licenses/gpl.html.
#
#==================================================================================================

# What the unit tests share (tests/unit.sh).

import importlib
import json
import os
import sys
import tempfile
import types
import unittest

from unittest import mock

import offloader

# NOTE: unit.sh hides the GPU but from its own tests. What streams to it starts before torch.
GPU = os.environ.get("CUDA_VISIBLE_DEVICES") != "-1"

if GPU:
    offloader.pre_torch_init()

import torch

# NOTE: The same results everywhere: on the CPU, a Mac's too, and without comfy-aimdo, which is
#       only installed with CUDA.
if not GPU:
    sys.modules["comfy_aimdo"] = None

from offloader import comfy
from comfy.cli_args import args

args.cpu = not GPU

COMFY = os.environ["COMFY_PATH"]


class Test(unittest.TestCase):
    """The test of one function of offloader/, the class named after it: Edges for _edges,
    FlowSamplerStep for FlowSampler.step. Its bench(), when the function does real work, returns
    the call that bench.py measures."""

    bench = None

    def folder(self):
        """A temporary folder, removed after the test."""
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

        self.addCleanup(folder.cleanup)

        return os.path.realpath(folder.name)

    def patch(self, target, name, value):
        """Replaces an attribute for the time of the test."""
        patch = mock.patch.object(target, name, value, create=True)

        self.addCleanup(patch.stop)

        return patch.start()

    def same(self, value, expected):
        """Checks that two results are identical: each bit of their tensors, in any list, tuple
        or dict."""
        if isinstance(expected, torch.Tensor):
            self.assertEqual((value.dtype, value.shape), (expected.dtype, expected.shape))

            if not torch.equal(value, expected):
                self.fail("up to %g apart" % (value - expected).abs().max())
        elif isinstance(expected, dict):
            self.assertEqual(set(value), set(expected))

            for name in expected:
                self.same(value[name], expected[name])
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(value), len(expected))

            for pair in zip(value, expected):
                self.same(*pair)
        else:
            self.assertEqual(value, expected)

    def test_bench(self):
        # NOTE: The benchmarks run once here, so they can't break silently.
        if self.bench:
            self.bench()()


def original(name):
    """A module of ComfyUI that our copy leaves out: comfy.samplers, nodes. What it imports is
    ours where we have it."""
    if COMFY not in sys.path:
        import comfy.ldm.modules.diffusionmodules as diffusion
        import comfy_aimdo.host_buffer

        sys.path.append(COMFY)

        # NOTE: The nodes make a class of theirs out of it.
        vars(comfy_aimdo.host_buffer).setdefault("HostBuffer", object)

        for package, *folder in (comfy,), (diffusion, "ldm", "modules", "diffusionmodules"):
            package.__path__.append(os.path.join(COMFY, "comfy", *folder))

    return importlib.import_module(name)


def noise(*shape, seed=0, dtype=torch.float32):
    """Random values, the same on each run."""
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def weights(model, dtype=None):
    """Random weights for a model, {name: tensor}, in their own dtype or another."""
    return {name: noise(*tensor.shape, seed=index).mul_(0.1).to(dtype or tensor.dtype)
            for index, (name, tensor) in enumerate(model.state_dict().items())}


def smaller(config, **sizes):
    """One of ComfyUI's config classes, with these sizes."""
    class Config(config):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

            vars(self).update(sizes)

    return Config


def tiny(test, module, name, **sizes):
    """Makes a model of ComfyUI's small: its config class has these sizes during the test."""
    test.patch(module, name, smaller(getattr(module, name), **sizes))


def tiny_qwen3(test, layers=3):
    """Makes ComfyUI's Qwen3 4B small."""
    from comfy.text_encoders import llama

    tiny(test, llama, "Qwen3_4BConfig", hidden_size=32, intermediate_size=32,
         num_hidden_layers=layers, num_attention_heads=2, num_key_value_heads=1, head_dim=16)


def tiny_qwen3vl(test, name):
    """Makes ComfyUI's Qwen3-VL small: "qwen3vl_4b"."""
    from comfy.text_encoders import qwen3vl

    config = smaller(qwen3vl.QWEN3VL_CONFIGS[name], hidden_size=32, intermediate_size=32,
                     num_attention_heads=1, num_key_value_heads=1)

    vision = dict(hidden_size=32, intermediate_size=32, depth=3,
                  deepstack_visual_indexes=[0, 1, 2])

    for sizes, values in (qwen3vl.QWEN3VL_CONFIGS, {name: config}), \
            (qwen3vl.QWEN3VL_VISION, {name: vision}), \
            (qwen3vl.QWEN3VL_VISION_COMMON, {"num_heads": 2}):
        test.enterContext(mock.patch.dict(sizes, values))


def tiny_model(test, module, config):
    """Makes a transformer small when its file doesn't tell all its sizes: our detect and ComfyUI's
    both give this config."""
    for target, name in (module, "detect"), \
            (original("comfy.model_detection"), "detect_unet_config"):
        test.patch(target, name, lambda *args, **kwargs: dict(config))


def detect(test, module, model, metadata=None, **config):
    """Checks that our detect reads the settings of a model as ComfyUI's does, off the names and
    the shapes of its file, and the settings in its metadata when it has some."""
    sd = model(**config, device="meta", dtype=torch.float32,
               operations=importlib.import_module("comfy.ops").disable_weight_init).state_dict()

    settings = module.detect(sd) if metadata is None else module.detect(sd, metadata)

    expected = original("comfy.model_detection").detect_unet_config(sd, "", header(metadata))

    # NOTE: Some of ours leave out the name of the model, which nothing reads.
    test.assertEqual({"image_model": expected["image_model"], **settings}, expected)


def header(metadata):
    """The metadata of a file, for the settings of its transformer."""
    return metadata and {"config": json.dumps({"transformer": metadata})}


def save_model(test, model, metadata=None, dtype=torch.float32, **config):
    """Saves the file of one of ComfyUI's models, a class of it, with random weights and maybe
    settings in its metadata. Returns its path."""
    from comfy import ops
    from safetensors.torch import save_file

    path = os.path.join(test.folder(), "a.safetensors")

    save_file(weights(model(**config, device="cpu", dtype=dtype,
                            operations=ops.disable_weight_init)), path, header(metadata))

    return path


def models(module, path, dtype=torch.float32):
    """The transformer of a file as one of our modules loads it, and as ComfyUI does."""
    from offloader import adapter

    device = torch.device("cpu")

    # NOTE: Without a patcher, nothing else casts the weights of the file to the dtype.
    model, unexpected = module.load(path, {}, device, dtype, dynamic=False,
                                    compute_dtype=adapter.manual_cast_dtype(dtype, device))

    assert not unexpected, unexpected

    return model, original("comfy.sd").load_diffusion_model(path, {"dtype": dtype}).model


def step(model, x, sigma, options={}, **conds):
    """What the transformer of ComfyUI's model gives for a step, run as its sampler does."""
    device, outputs = torch.device("cpu"), []

    conds = {name: cond.process_cond(batch_size=len(x), area=None, device=device).cond
             for name, cond in model.extra_conds(noise=x, device=device, **conds).items()}

    hook = model.diffusion_model.register_forward_hook(lambda *args: outputs.append(args[2]))

    model.apply_model(x, sigma, transformer_options=options, **conds)

    hook.remove()

    return outputs[0]


def lora_keys(model):
    """The weights that the keys of a LoRA stand for, for one of ComfyUI's models."""
    keys = original("comfy.lora").model_lora_keys_unet(model, {})

    # NOTE: ComfyUI also names what is not a weight by itself, which no LoRA has.
    return {name: key for name, key in keys.items() if name != key}


def save_clip(test, clip):
    """Saves the file of one of ComfyUI's text encoders, with random weights. Returns its path."""
    from safetensors.torch import save_file

    path = os.path.join(test.folder(), "a.safetensors")

    clip = clip(device="cpu", dtype=torch.float32)

    save_file(weights(getattr(clip, clip.clip).transformer), path)

    return path


def clips(test, module, path, kind, name):
    """The text encoder of a file as one of our modules loads it, and as ComfyUI's CLIPLoader does
    for its type: "flux2". As a tiny file has no size to be told by, its name is given: QWEN3_4B.
    """
    sd = original("comfy.sd")

    test.patch(sd, "detect_te_model", lambda state_dict: sd.TEModel[name])

    return module.TextEncoder(path), sd.load_clip([path], clip_type=sd.CLIPType[kind.upper()])


class Pictures:
    """A VAE that only shrinks pictures, 8 times: diffusers' for us, ComfyUI's for its nodes."""

    def __init__(self, latent_format=None, comfy=False, channels=16):
        self.calls, self.comfy, self.channels = [], comfy, channels

        if latent_format:
            self.config = types.SimpleNamespace(
                latents_mean=latent_format.latents_mean.flatten().tolist(),
                latents_std=latent_format.latents_std.flatten().tolist())

    def encode(self, pixels):
        if self.comfy:
            # NOTE: As ComfyUI's VAE takes a batch of pictures, from 0 to 1.
            pixels = pixels.movedim(-1, 1).movedim(1, 0)[None] * 2 - 1

        self.calls.append(pixels)

        latent = torch.nn.functional.avg_pool3d(pixels, (1, 8, 8)).repeat(
            1, self.channels, 1, 1, 1)[:, :self.channels]

        if self.comfy:
            return latent

        return types.SimpleNamespace(latent_dist=types.SimpleNamespace(mode=lambda: latent))


def picture(width, height, seed=0):
    """A random picture."""
    from PIL import Image

    return Image.fromarray((noise(height, width, 3, seed=seed).sigmoid() * 255).byte().numpy())


def z_image(folder, dtype=torch.bfloat16):
    """Saves a diffusers Z-Image of a few thousand random weights, in bf16 as the real one."""
    import diffusers
    import tokenizers
    import transformers

    torch.manual_seed(0)

    words = tokenizers.models.WordLevel({"<pad>": 0, "<unk>": 1, "a": 2, "cat": 3}, "<unk>")

    tokenizer = tokenizers.Tokenizer(words)

    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()

    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer,
                                                     pad_token="<pad>", unk_token="<unk>")

    tokenizer.chat_template = "{% for message in messages %}{{ message.content }}{% endfor %}"

    text_encoder = transformers.Qwen3Model(transformers.Qwen3Config(
        vocab_size=8, hidden_size=16, intermediate_size=16, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=8))

    transformer = diffusers.ZImageTransformer2DModel(
        in_channels=16, dim=32, n_layers=2, n_refiner_layers=1, n_heads=2, n_kv_heads=2,
        cap_feat_dim=16, axes_dims=[8, 4, 4], axes_lens=[256, 32, 32])

    vae = diffusers.AutoencoderKL(
        down_block_types=["DownEncoderBlock2D"] * 2, up_block_types=["UpDecoderBlock2D"] * 2,
        block_out_channels=[32, 64], latent_channels=16, scaling_factor=0.36, shift_factor=0.11)

    pipe = diffusers.ZImagePipeline(diffusers.FlowMatchEulerDiscreteScheduler(shift=3.0), vae,
                                    text_encoder, tokenizer, transformer)

    pipe.to(dtype).save_pretrained(folder)


def write(folder, name, text=""):
    """Writes a file in the folder, its own folders made. Returns its path."""
    path = os.path.join(folder, name)

    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

    return path


def add_sound(container, codec="pcm_s16le", channels=2, samples=2000):
    """Adds a random sound to a file being written. Returns its samples."""
    import av
    import numpy as np

    kind = {"pcm_s16le": np.int16, "pcm_s32le": np.int32, "pcm_f32le": np.float32,
            "pcm_u8": np.uint8}[codec]

    sound = noise(samples, channels).numpy() * 0.1

    if kind != np.float32:
        sound = sound * 100 + 128 if kind == np.uint8 else sound * np.iinfo(kind).max

    sound = sound.astype(kind)

    stream = container.add_stream(codec, rate=8000, layout="stereo" if channels == 2 else "mono")

    frame = av.AudioFrame.from_ndarray(sound.reshape(1, -1), stream.format.name,
                                       stream.layout.name)

    frame.sample_rate = 8000

    container.mux(stream.encode(frame))
    container.mux(stream.encode())

    return sound


def save_audio(folder, *args, **options):
    """Saves a random sound in the folder. Returns its path and its samples."""
    import av

    path = os.path.join(folder, "a.wav")

    with av.open(path, "w") as container:
        return path, add_sound(container, *args, **options)


def save_video(folder, frames=1, codec="mpeg4", pixels="yuv420p", sound=False):
    """Saves a video of random pictures in the folder. Returns its path."""
    import av

    path = os.path.join(folder, "a.mov")

    with av.open(path, "w") as container:
        stream = container.add_stream(codec, rate=25, width=64, height=48, pix_fmt=pixels)

        # NOTE: The file's header wants both streams before the first frame.
        if sound:
            add_sound(container)

        for index in range(frames):
            picture = (noise(6, 8, 3, seed=index) * 60 + 128).clamp(0, 255).byte()

            picture = picture.repeat_interleave(8, 0).repeat_interleave(8, 1).numpy()

            container.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")))

        container.mux(stream.encode())

    return path
