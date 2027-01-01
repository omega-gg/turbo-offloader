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

# The tests of offloader/flux2.py.

import torch

import helper

from offloader import adapter, flux2

import comfy.text_encoders.flux

from comfy.ldm.flux.model import Flux


CONFIG = {"in_channels": 128, "out_channels": 128, "vec_in_dim": None, "context_in_dim": 48,
          "hidden_size": 128, "mlp_ratio": 3.0, "num_heads": 1, "depth": 1,
          "depth_single_blocks": 2, "axes_dim": [32] * 4, "theta": 2000, "patch_size": 1,
          "qkv_bias": False, "guidance_embed": False, "txt_ids_dims": [3],
          "global_modulation": True, "mlp_silu_act": True, "ops_bias": False,
          "default_ref_method": "index", "ref_index_scale": 10.0}


class Model(helper.Test):
    """A tiny Klein."""

    def setUp(self):
        self.enterContext(torch.inference_mode())

    def save(self, **config):
        return helper.save_model(self, Flux, **{**CONFIG, **config})


class Detect(helper.Test):
    def test(self):
        """The settings that ComfyUI reads off the same file."""
        for config in {}, {"guidance_embed": True}, {"vec_in_dim": 16}, {"txt_norm": True}, \
                {"yak_mlp": True}, {"hidden_size": 256, "num_heads": 2, "depth": 2}:
            helper.detect(self, flux2, Flux, **{**CONFIG, **config})


class Process(helper.Test):
    def test(self):
        config = helper.original("comfy.supported_models").Flux2({"hidden_size": 128})

        sd = {"double_blocks.0.img_attn.norm.query_norm.scale": 1, "norm.scale": 2, "a.weight": 3}

        self.assertEqual(flux2.process(sd), config.process_unet_state_dict(dict(sd)))


class Flux2Init(Model):
    def test(self):
        model = flux2.Flux2(torch.nn.Identity(), {"in_channels": 128}, torch.float32)

        self.assertEqual((model.config.in_channels, model._shapes), (128, (None, None)))


def ids(*grids):
    """The ids of the tokens of each (t, h, w) grid, as diffusers' pipeline makes them."""
    return torch.cat([torch.cartesian_prod(torch.tensor([t]), torch.arange(h), torch.arange(w),
                                           torch.arange(1)) for t, h, w in grids])


def pack(*latents):
    return torch.cat([latent.flatten(2).transpose(1, 2) for latent in latents], 1)


class Flux2Forward(Model):
    def check(self, model, original, batch=1, length=5, refs=()):
        x, context = helper.noise(batch, 128, 4, 6), helper.noise(batch, length, 48, seed=1)

        sigma = torch.full((batch,), 0.7)

        refs = [helper.noise(1, 128, *size, seed=2) for size in refs]

        grids = ids((0, 4, 6), *((10 * index, *ref.shape[2:])
                                 for index, ref in enumerate(refs, 1)))

        if batch > 1:
            grids = grids.expand(batch, -1, -1)

        tokens = pack(x, *(ref.expand(batch, -1, -1, -1) for ref in refs))

        expected = helper.step(original, x, sigma, cross_attn=context,
                               reference_latents=refs or None)

        # NOTE: The pipeline gives the same ids at each step.
        for _ in range(2):
            value, = model(tokens, sigma, context, grids)

            self.same(value, pack(expected.float()))

    def test(self):
        for dtype in torch.float32, torch.bfloat16:
            model, original = helper.models(flux2, self.save(), dtype)

            self.check(model, original)
            self.check(model, original, batch=2, refs=[(4, 2), (2, 2)])
            self.check(model, original, length=520, refs=[(4, 6)])

    def test_guidance(self):
        self.check(*helper.models(flux2, self.save(guidance_embed=True)))

    def bench(self):
        model, _ = flux2.load(self.save(), {}, torch.device("cpu"), torch.float32)

        x, context = pack(helper.noise(1, 128, 8, 8)), helper.noise(1, 16, 48)

        grid, sigma = ids((0, 8, 8)), torch.ones(1)

        return torch.inference_mode()(lambda: model(x, sigma, context, grid))


class Flux2LoraKeys(Model):
    def test(self):
        models = helper.models(flux2, self.save())

        for model in models:
            model.diffusion_model.img_in.bias = torch.nn.Parameter(torch.zeros(1), False)

        self.assertEqual(models[0].lora_keys(), helper.lora_keys(models[1]))

    def bench(self):
        return flux2.load(self.save(), {}, torch.device("cpu"), torch.float32)[0].lora_keys


class TextEncoderInit(helper.Test):
    def test(self):
        helper.tiny_qwen3(self, 28)

        path = helper.save_clip(self, comfy.text_encoders.flux.klein_te(model_type="qwen3_4b"))

        clip, original = helper.clips(self, flux2, path, "flux2", "QWEN3_4B")

        self.same(clip.encode("a cat"), original.encode("a cat"))

    def test_8b(self):
        """The 8B is told by its width, its own tokenizer and model."""
        sd = {"model.layers.0.post_attention_layernorm.weight": torch.zeros(4096)}

        self.patch(adapter, "load_clip_sd", lambda path: sd)

        clips = []

        self.patch(adapter.CLIP, "__init__", lambda *args: clips.append(args[1:]))

        flux2.TextEncoder("")

        (clip, tokenizer, state_dict), = clips

        self.assertIs(tokenizer, comfy.text_encoders.flux.KleinTokenizer8B)
        self.assertIs(state_dict, sd)

        with torch.device("meta"):
            self.assertEqual(clip(device="meta", dtype=torch.float16).clip, "qwen3_8b")


class Load(Model):
    def test(self):
        model, unexpected = flux2.load(self.save(), {"a": 1}, torch.device("cpu"), torch.float32,
                                       compute_dtype=torch.bfloat16)

        self.assertEqual((unexpected, model.config.a, model.dtype), ([], 1, torch.bfloat16))
