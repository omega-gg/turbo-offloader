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

# The tests of offloader/krea2.py.

import math

import torch
import torch.nn.functional as F

from einops import rearrange

import helper

from offloader import adapter, krea2

import comfy.text_encoders.krea2
import comfy.utils

from comfy import latent_formats
from comfy.ldm.krea2.model import SingleStreamDiT

CPU = torch.device("cpu")


class Model(helper.Test):
    """A tiny Krea 2, which its file tells all of."""

    def setUp(self):
        self.enterContext(torch.inference_mode())

    def save(self):
        return helper.save_model(self, SingleStreamDiT, features=128, heads=1, kvheads=1,
                                 layers=2, txtlayers=3, txtdim=40)


class Detect(helper.Test):
    def test(self):
        """The settings that ComfyUI reads off the same file."""
        for config in {"features": 256, "heads": 2, "kvheads": 1, "layers": 3}, \
                {"features": 128, "heads": 1, "kvheads": 1, "txtlayers": 5, "txtdim": 40}:
            helper.detect(self, krea2, SingleStreamDiT, **config)


class Imgids(helper.Test):
    def test(self):
        value = krea2._imgids(2, 3, 2, 2, CPU)

        self.assertEqual(value.tolist(), [[[3, 0, 0], [3, 0, 1], [3, 1, 0], [3, 1, 1]]] * 2)


class ImgidsOffset(helper.Test):
    def test(self):
        """A reference is centered on a larger target, and starts where a smaller one does."""
        value = krea2._imgids_offset(2, 1, 1, 2, 4, 5, CPU)

        self.assertEqual(value.tolist(), [[[1, 1.5, 1.5], [1, 1.5, 2.5]]] * 2)

        self.same(krea2._imgids_offset(1, 1, 4, 4, 2, 4, CPU), krea2._imgids(1, 1, 4, 4, CPU))


class PlaceRefs(helper.Test):
    def test(self):
        """Those beside the target follow it from left to right, the others stay on it."""
        ids = [krea2._imgids_offset(1, frame, 2, 3, 4, 6, CPU) for frame in (1, 2, 3)]

        value = krea2._place_refs(ids, ["beside", "aligned", "beside"], 6)

        self.assertEqual([grid[0, :3, 2].tolist() for grid in value],
                         [[6, 7, 8], [1.5, 2.5, 3.5], [9, 10, 11]])

        self.assertIs(value[1], ids[1])

        # NOTE: The ones given stay as they are.
        self.assertEqual(ids[0][0, 0].tolist(), [1, 1, 1.5])


class FitEncodeImage(helper.Test):
    def fit(self, width, height):
        """The picture, and what the VAE gets of it for a target of 128x64."""
        image = adapter.load_image(helper.picture(width, height))

        vae = helper.Pictures(latent_formats.Wan21())

        latent = krea2._fit_encode_image(image, vae, 8, 16)

        pixels, = vae.calls

        self.assertEqual(latent.shape, (1, 16, pixels.shape[3] // 8, pixels.shape[4] // 8))

        return image.movedim(-1, 1), pixels[:, :, 0]

    def close(self, pixels, image):
        self.assertEqual(pixels.shape, image.shape)

        self.assertLess((pixels - (image * 2 - 1)).abs().max(), 1e-5)

    def test(self):
        # NOTE: About the shape of the target: it is filled, the sides cut.
        image, pixels = self.fit(130, 64)

        self.close(pixels, image[..., 1:129])

        # NOTE: Another shape: it is whole, but for what the grid of 16 pixels takes.
        image, pixels = self.fit(64, 64)

        self.close(pixels, image)

        image, pixels = self.fit(110, 200)

        self.close(pixels, F.interpolate(image[..., 5:105], (64, 32), mode="bicubic",
                                         antialias=True).clamp(0, 1))

        # NOTE: Never under one cell of the grid.
        _, pixels = self.fit(4, 400)

        self.assertEqual(pixels.shape, (1, 3, 64, 16))

    def bench(self):
        image = adapter.load_image(helper.picture(512, 512))

        vae = helper.Pictures(latent_formats.Wan21())

        def bench():
            krea2._fit_encode_image(image, vae, 64, 64)

            vae.calls.clear()

        return bench


class RefAttnBias(helper.Test):
    def test(self):
        value = krea2._ref_attn_bias([1.0, 2.0, 0.0], 2, [1, 2, 1], 3, CPU, torch.float64)

        expected = torch.zeros(1, 1, 9, 9, dtype=torch.float64)

        expected[..., 6:, 3:5] = math.log(2)
        expected[..., 6:, 5:6] = math.log(1e-4)

        self.same(value, expected)

    def bench(self):
        return lambda: krea2._ref_attn_bias([2.0], 64, [1024], 1024, CPU, torch.float32)


class Krea2Init(helper.Test):
    def test(self):
        model = krea2.Krea2(torch.nn.Identity(), {"a": 1}, torch.float32)

        self.assertEqual((model.config.a, model._grid, model._edit), (1, (None, None), None))


class Krea2GetDynamicVramUnits(Model):
    def test(self):
        model, original = helper.models(krea2, self.save())

        units, rest = model.get_dynamic_vram__units()

        self.assertEqual((units, rest), (list(model.diffusion_model.blocks), []))

        self.assertEqual((len(units), rest), (len(original.get_dynamic_vram__units()[0]), []))


class Krea2Edit(helper.Test):
    def test(self):
        model = krea2.Krea2(torch.nn.Identity(), {}, torch.float32)

        latent = latent_formats.Wan21()

        vae, pictures = helper.Pictures(latent), [helper.picture(128, 64), helper.picture(64, 64)]

        with model.edit(pictures, vae, 64, 128, [1.0, 2.0], ["aligned", "beside"]):
            references, boosts, positions = model._edit

            self.assertEqual((boosts, positions), ([1.0, 2.0], ["aligned", "beside"]))

            for reference, picture in zip(references, pictures):
                expected = krea2._fit_encode_image(adapter.load_image(picture), vae, 8, 16)

                self.assertLess((reference[:, :, None]
                                 - latent.process_in(expected[:, :, None])).abs().max(), 1e-6)

        self.assertIsNone(model._edit)


class Krea2GetGrid(helper.Test):
    def test(self):
        model = krea2.Krea2(torch.nn.Identity(), {}, torch.float32)

        ids = torch.cat([torch.zeros(5, 3), krea2._imgids(1, 0, 4, 6, CPU)[0]])

        grid = model._get_grid(ids)

        self.assertEqual(grid, (4, 6))

        # NOTE: The same ids are only read once.
        self.assertIs(model._get_grid(ids), grid)


def pack(latent):
    return rearrange(latent, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)


def run(model, x, context, sigma):
    """A step, called as diffusers' pipeline does for a latent of (batch, 16, 8, 12)."""
    value, = model(pack(x), context.unflatten(2, (3, 40)), sigma,
                   krea2._imgids(1, 0, 4, 6, CPU)[0])

    return value


class Krea2Forward(Model):
    def test(self):
        path = self.save()

        for dtype in torch.float32, torch.bfloat16:
            model, original = helper.models(krea2, path, dtype)

            for batch in 1, 2:
                x, context = helper.noise(batch, 16, 8, 12), helper.noise(batch, 5, 120, seed=1)

                sigma = torch.full((batch,), 0.7)

                expected = helper.step(original, x, sigma, cross_attn=context)

                self.same(run(model, x, context, sigma), pack(expected.float()))

    def bench(self):
        model, _ = krea2.load(self.save(), {}, CPU, torch.float32)

        x, context = helper.noise(1, 256, 64), helper.noise(1, 16, 3, 40)

        ids = krea2._imgids(1, 0, 16, 16, CPU)[0]

        return torch.inference_mode()(lambda: model(x, context, torch.ones(1), ids))


class Krea2EditForward(Model):
    def test(self):
        """The references of the target's size, as ComfyUI's own forward has them, after the
        target. It has none of the rest: the boosts, the positions."""
        model, original = helper.models(krea2, self.save())

        for batch in 1, 2:
            x, context = helper.noise(batch, 16, 8, 12), helper.noise(batch, 5, 120, seed=1)

            refs = [helper.noise(1, 16, 1, 8, 12, seed=seed) for seed in (2, 3)]

            sigma = torch.full((batch,), 0.7)

            for count in range(3):
                # NOTE: In the model's latent space already.
                model._edit = ([original.process_latent_in(ref)[:, :, 0] for ref in refs[:count]],
                               [1.0] * count, ["aligned"] * count)

                expected = helper.step(original, x, sigma, cross_attn=context,
                                       reference_latents=refs[:count],
                                       reference_latents_method="index")

                self.assertLess((run(model, x, context, sigma)
                                 - pack(expected)).abs().max(), 1e-5)

    def test_options(self):
        """Each block is given the positions of the references, and how much they count."""
        model, _ = krea2.load(self.save(), {}, CPU, torch.float32)

        transformer, calls = model.diffusion_model, []

        positions = []

        transformer.pe_embedder.register_forward_pre_hook(
            lambda module, args: positions.append(args[0]))

        transformer.blocks[1].register_forward_pre_hook(
            lambda module, args: calls.append(args[3]))

        x, context = helper.noise(1, 16, 8, 12), helper.noise(1, 5, 120, seed=1)

        refs = [helper.noise(1, 16, *size) for size in ((8, 4), (4, 12))]

        values = []

        for boosts in [1.0, 1.0], [1.0, 3.0]:
            model._edit = (refs, boosts, ["beside", "aligned"])

            values.append(run(model, x, context, torch.ones(1)))

        grids = krea2._place_refs([krea2._imgids_offset(1, 1, 4, 2, 4, 6, CPU),
                                   krea2._imgids_offset(1, 2, 2, 6, 4, 6, CPU)],
                                  ["beside", "aligned"], 6)

        self.same(positions[0], torch.cat([torch.zeros(1, 5, 3), *grids,
                                           krea2._imgids(1, 0, 4, 6, CPU)], 1))

        self.assertIsNone(calls[0])

        self.same(calls[1], krea2._ref_attn_bias([1.0, 3.0], 5, [8, 12], 24, CPU, torch.float32))

        self.assertGreater((values[0] - values[1]).abs().max(), 1e-3)

    def bench(self):
        model, _ = krea2.load(self.save(), {}, CPU, torch.float32)

        x, context = helper.noise(1, 256, 64), helper.noise(1, 16, 3, 40)

        ids = krea2._imgids(1, 0, 16, 16, CPU)[0]

        model._edit = ([helper.noise(1, 16, 32, 32)], [2.0], ["aligned"])

        return torch.inference_mode()(lambda: model(x, context, torch.ones(1), ids))


class Krea2LoraKeys(Model):
    def test(self):
        names = comfy.utils.krea2_to_diffusers

        # NOTE: Both only take the weights.
        self.patch(comfy.utils, "krea2_to_diffusers",
                   lambda *args, **kwargs: {**names(*args, **kwargs), "a.bias": "b"})

        models = helper.models(krea2, self.save())

        self.assertEqual(models[0].lora_keys(), helper.lora_keys(models[1]))

    def bench(self):
        return krea2.load(self.save(), {}, CPU, torch.float32)[0].lora_keys


class Encoder:
    """A tiny Qwen3-VL of random weights, ours and ComfyUI's."""

    def save(self):
        helper.tiny_qwen3vl(self, "qwen3vl_4b")

        return helper.save_clip(self, comfy.text_encoders.krea2.te())

    def both(self):
        return helper.clips(self, krea2, self.save(), "krea2", "QWEN3VL_4B")


class TextEncoderInit(Encoder, helper.Test):
    def test(self):
        clip, original = self.both()

        self.same(adapter.CLIP.encode(clip, "a cat"), original.encode("a cat"))


class TextEncoderEncode(Encoder, helper.Test):
    def test(self):
        clip, original = self.both()

        cond, mask = clip.encode("a cat")

        self.same(cond, original.encode("a cat"))

        self.same(mask, torch.ones(cond.shape[:2], dtype=torch.bool))

        pictures = [helper.picture(120, 80), helper.picture(64, 96, seed=1)]

        # NOTE: The node pack's graph: each picture under a size, in its own template.
        images = [comfy.utils.common_upscale(adapter.load_image(pictures[0]).movedim(-1, 1), 96,
                                             64, "area", "disabled").movedim(1, -1),
                  adapter.load_image(pictures[1])]

        vision = "<|vision_start|><|image_pad|><|vision_end|>"

        template = comfy.text_encoders.krea2.KREA2_TEMPLATE.replace("{}", vision * 2 + "{}")

        tokens = original.tokenize("a cat", images=images, llama_template=template)

        cond, mask = clip.encode("a cat", pictures, 96)

        self.same(cond, original.encode_from_tokens(tokens))

        self.assertTrue(mask.all())

        self.assertEqual(clip.encode("a cat", pictures, 0)[0].shape[1], cond.shape[1] + 2)

    def test_mask(self):
        clip = krea2.TextEncoder(self.save())

        self.patch(clip, "encode_from_tokens",
                   lambda tokens: (torch.zeros(1, 2, 4),
                                   {"attention_mask": torch.tensor([[1, 0]])}))

        self.same(clip.encode("a cat")[1], torch.tensor([[True, False]]))

    def bench(self):
        """What goes around the model: the picture, the template and the tokens."""
        clip, picture = krea2.TextEncoder(self.save()), helper.picture(1024, 512)

        self.patch(clip, "encode_from_tokens", lambda tokens: (torch.zeros(1, 2, 4), {}))

        return lambda: clip.encode("a cat", [picture])


class Load(Model):
    def test(self):
        model, unexpected = krea2.load(self.save(), {"a": 1}, CPU, torch.float32,
                                       compute_dtype=torch.bfloat16)

        self.assertEqual((unexpected, model.config.a, model.dtype), ([], 1, torch.bfloat16))
