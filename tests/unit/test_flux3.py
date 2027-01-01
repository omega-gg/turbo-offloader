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

# The tests of offloader/flux3.py.

import torch

import helper

from offloader import flux3
from test_flux2 import ids, pack

import comfy.text_encoders.flux

from comfy.ldm.flux3.model import Flux3

CPU = torch.device("cpu")


class Model(helper.Test):
    """A tiny FLUX.3, which its file tells all of."""

    def setUp(self):
        self.enterContext(torch.inference_mode())

    def save(self, **config):
        return helper.save_model(self, Flux3, **{"hidden_size": 128, "num_heads": 1, "depth": 1,
                                                 "depth_single_blocks": 2, **config})


class Detect(helper.Test):
    def test(self):
        """The settings that ComfyUI reads off the same file."""
        for config in {}, {"hidden_size": 256, "num_heads": 2, "depth": 2, "fused_qkv": True,
                           "flow_map": True}:
            helper.detect(self, flux3, Flux3, **config)


class Flux3Init(helper.Test):
    def test(self):
        model = flux3.Flux3(torch.nn.Identity(), {"a": 1}, torch.float32)

        self.assertEqual((model.config.a, model._shapes), (1, ((None, None), None)))


def grids(*sizes, first=0):
    """The ids of the tokens of each grid, l telling them apart, as diffusers' pipeline does."""
    return torch.cat([ids((0, h, w)) * torch.tensor([1, 0.5, 0.5, 1])
                      + torch.tensor([0, 0, 0, first - index])
                      for index, (h, w) in enumerate(sizes)])


class Flux3GetShapes(Model):
    def test(self):
        model, _ = flux3.load(self.save(), {}, CPU, torch.float32)

        image, references = grids((4, 6)), grids((2, 3), (5, 1), first=-1)

        self.assertEqual(model._get_shapes(image, None), [(4, 6)])

        shapes = model._get_shapes(image, references)

        self.assertEqual(shapes, [(4, 6), (2, 3), (5, 1)])

        # NOTE: The same ids are only read once.
        self.assertIs(model._get_shapes(image, references), shapes)


class Flux3Forward(Model):
    def check(self, models, batch=1, refs=(), target=None):
        x, context = helper.noise(batch, 128, 4, 6), helper.noise(batch, 5, 20480, seed=1)

        sigma = torch.full((batch,), 0.7)

        refs = [helper.noise(1, 128, *size, seed=2) for size in refs]

        options = {}

        if refs:
            options["image_cond_ids"] = grids(*(ref.shape[2:] for ref in refs), first=-1)

            options["image_cond_hidden_states"] = pack(
                *(models[1].process_latent_in(ref).expand(batch, -1, -1, -1) for ref in refs))

        sigmas = {}

        if target is not None:
            options["target_timestep"] = torch.full((batch,), target)

            sigmas["sample_sigmas"] = torch.tensor([0.7, target])

        value, = models[0](pack(x), context, sigma, grids((4, 6)), None, **options)

        expected = helper.step(models[1], x, sigma, sigmas, cross_attn=context,
                               reference_latents=refs or None)

        # NOTE: Both are given the same values, ours in another order in the memory, which the
        #       CPU adds up in another order.
        self.assertLess((value - pack(expected.float())).abs().max(), 1e-5)

    def test(self):
        for dtype in torch.float32, torch.bfloat16:
            models = helper.models(flux3, self.save(), dtype)

            self.check(models)
            self.check(models, batch=2, refs=[(4, 2), (2, 2)])

    def test_flow_map(self):
        """A distilled model is told the step it goes to."""
        models = helper.models(flux3, self.save(flow_map=True, fused_qkv=True))

        self.check(models, refs=[(4, 2)], target=0.4)
        self.check(models, target=0.0)

    def bench(self):
        model, _ = flux3.load(self.save(), {}, CPU, torch.float32)

        x, context = pack(helper.noise(1, 128, 16, 16)), helper.noise(1, 16, 20480)

        grid, sigma = grids((16, 16)), torch.ones(1)

        return torch.inference_mode()(lambda: model(x, context, sigma, grid, None))


class Flux3LoraKeys(Model):
    def test(self):
        for config in {}, {"fused_qkv": True}:
            model, original = helper.models(flux3, self.save(**config))

            self.assertEqual(model.lora_keys(), helper.lora_keys(original))

    def bench(self):
        return flux3.load(self.save(fused_qkv=True), {}, CPU, torch.float32)[0].lora_keys


class TextEncoderInit(helper.Test):
    def test(self):
        helper.tiny_qwen3vl(self, "qwen3vl_4b")

        path = helper.save_clip(self, comfy.text_encoders.flux.flux3_te())

        clip, original = helper.clips(self, flux3, path, "flux3", "QWEN3VL_4B")

        self.same(clip.encode("a cat"), original.encode("a cat"))


class Load(Model):
    def test(self):
        model, unexpected = flux3.load(self.save(), {"a": 1}, CPU, torch.float32,
                                       compute_dtype=torch.bfloat16)

        self.assertEqual((unexpected, model.config.a, model.dtype), ([], 1, torch.bfloat16))
