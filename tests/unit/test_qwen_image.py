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

# The tests of offloader/qwen_image.py.

import torch

from einops import rearrange

import helper

from offloader import adapter, qwen_image

import comfy.text_encoders.qwen_image

from comfy import latent_formats
from comfy.ldm.qwen_image.model import QwenImageTransformer2DModel

CPU = torch.device("cpu")

CONFIG = {"image_model": "qwen_image", "in_channels": 64, "num_layers": 2,
          "default_ref_method": "index_timestep_zero", "num_attention_heads": 1,
          "joint_attention_dim": 48}


class Model(helper.Test):
    def setUp(self):
        self.enterContext(torch.inference_mode())

    def save(self):
        helper.tiny_model(self, qwen_image, CONFIG)

        return helper.save_model(self, QwenImageTransformer2DModel, **CONFIG)


class Detect(helper.Test):
    def test(self):
        """The settings that ComfyUI reads off the same file: the first one, 2511, the Layered."""
        for config in {}, {"default_ref_method": "index_timestep_zero"}, \
                {"use_additional_t_cond": True}:
            helper.detect(self, qwen_image, QwenImageTransformer2DModel, num_layers=3, **config)


class Scale(helper.Test):
    def test(self):
        image = helper.noise(1, 48, 32, 3)

        value = qwen_image._scale(image, 24 * 16, 8)

        # NOTE: Each pixel is the mean of those it covers.
        self.assertEqual(value.shape, (1, 24, 16, 3))

        self.assertLess((value[0, 1, 2] - image[0, 2:4, 4:6].mean((0, 1))).abs().max(), 1e-6)

        for (height, width), area, multiple, size in ((100, 50), 200 * 100, 8, (200, 96)), \
                ((30, 30), 31 * 31, 1, (31, 31)):
            value = qwen_image._scale(torch.zeros(1, height, width, 3), area, multiple)

            self.assertEqual(value.shape[1:3], size)

    def bench(self):
        image = helper.noise(1, 512, 512, 3)

        return lambda: qwen_image._scale(image, 384 * 384, 1)


class QwenImageInit(helper.Test):
    def test(self):
        model = qwen_image.QwenImage(torch.nn.Identity(), {"a": 1}, torch.float32)

        self.assertEqual((model.config.a, model._refs), (1, None))


class Edit:
    """An edit of two pictures, as ComfyUI's node makes it."""

    pictures = [helper.picture(120, 80), helper.picture(64, 96, seed=1)]

    def node(self, pictures, clip, vae=None):
        """What ComfyUI's node gives: the prompt's conditioning, and all it has with it."""
        node = helper.original("comfy_extras.nodes_qwen").TextEncodeQwenImageEditPlus

        images = [adapter.load_image(picture) for picture in pictures]

        (cond, options), = node.execute(clip, "a cat", vae, *images).result[0]

        return cond, options


class QwenImageEdit(Edit, helper.Test):
    def test(self):
        model = qwen_image.QwenImage(torch.nn.Identity(), {}, torch.float32)

        latent = latent_formats.Wan21()

        vae, original = helper.Pictures(latent), helper.Pictures(latent, comfy=True)

        class Clip:
            tokenize = staticmethod(lambda *args, **options: None)

            encode_from_tokens_scheduled = staticmethod(lambda tokens: [[None, {}]])

        _, options = self.node(self.pictures, Clip, original)

        with model.edit(self.pictures, vae):
            self.same(vae.calls, original.calls)

            for value, expected in zip(model._refs, options["reference_latents"]):
                self.assertLess((value - latent.process_in(expected)).abs().max(), 1e-6)

            self.assertEqual(len(model._refs), 2)

        self.assertIsNone(model._refs)

        with self.assertRaises(KeyError), model.edit([], vae):
            raise KeyError

        self.assertIsNone(model._refs)

    def bench(self):
        model = qwen_image.QwenImage(torch.nn.Identity(), {}, torch.float32)

        vae = helper.Pictures(latent_formats.Wan21())

        def bench():
            with model.edit(self.pictures[:1], vae):
                vae.calls.clear()

        return bench


def pack(latent):
    return rearrange(latent, "b c 1 (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)


class QwenImageForward(Model):
    def check(self, models, batch=1, refs=(), mask=None):
        model, original = models

        x, context = helper.noise(batch, 16, 1, 8, 12), helper.noise(batch, 5, 48, seed=1)

        sigma = torch.full((batch,), 0.7)

        refs = [helper.noise(1, 16, 1, *size, seed=2) for size in refs]

        model._refs = [original.process_latent_in(ref) for ref in refs] or None

        value, = model(pack(x), sigma, context, mask, [[(1, 4, 6)]])

        expected = helper.step(original, x, sigma, cross_attn=context, reference_latents=refs
                               or None, attention_mask=mask if mask is None else mask.long())

        self.same(value, pack(expected.float()))

    def test(self):
        path = self.save()

        for dtype in torch.float32, torch.bfloat16:
            models = helper.models(qwen_image, path, dtype)

            self.check(models)
            self.check(models, refs=[(8, 4), (4, 4)])

            self.check(models, batch=2, mask=torch.tensor([[1, 1, 1, 1, 1],
                                                           [1, 1, 1, 0, 0]]).bool())

    def bench(self):
        model, _ = qwen_image.load(self.save(), {}, CPU, torch.float32)

        x, context = helper.noise(1, 256, 64), helper.noise(1, 16, 48)

        return torch.inference_mode()(lambda: model(x, torch.ones(1), context,
                                                    img_shapes=[[(1, 16, 16)]]))


class QwenImageLoraKeys(Model):
    def test(self):
        models = helper.models(qwen_image, self.save())

        for model in models:
            # NOTE: Qwen-Image 2.1's, whose two halves are one weight.
            block = model.diffusion_model.transformer_blocks[0].img_mlp

            block.gate_up = torch.nn.Linear(4, 6, bias=False)

        self.assertEqual(models[0].lora_keys(), helper.lora_keys(models[1]))

        models[0].other = torch.nn.Linear(1, 1)

        self.assertEqual(models[0].lora_keys(), helper.lora_keys(models[1]))

    def bench(self):
        return qwen_image.load(self.save(), {}, CPU, torch.float32)[0].lora_keys


class Encoder(Edit):
    """A tiny Qwen2.5-VL of random weights, ours and ComfyUI's."""

    def save(self):
        from comfy.text_encoders import llama, qwen_vl

        helper.tiny(self, llama, "Qwen25_7BVLI_Config", hidden_size=32, intermediate_size=32,
                    num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1)

        vision = qwen_vl.Qwen2VLVisionTransformer

        self.patch(qwen_vl, "Qwen2VLVisionTransformer", lambda **options: vision(
            **{**options, "hidden_size": 64, "intermediate_size": 64, "num_heads": 1,
               "num_layers": 2}))

        return helper.save_clip(self, comfy.text_encoders.qwen_image.te())

    def both(self):
        return helper.clips(self, qwen_image, self.save(), "qwen_image", "QWEN25_7B")


class TextEncoderInit(Encoder, helper.Test):
    def test(self):
        clip, original = self.both()

        self.same(adapter.CLIP.encode(clip, "a cat"), original.encode("a cat"))


class TextEncoderEncode(Encoder, helper.Test):
    def test(self):
        clip, original = self.both()

        for count in range(3):
            cond, mask = clip.encode("a cat", self.pictures[:count])

            expected, options = self.node(self.pictures[:count], original)

            self.same((cond, mask), (expected, options.get("attention_mask")))

    def bench(self):
        """What goes around the model: the picture, the template and the tokens."""
        clip = qwen_image.TextEncoder(self.save())

        self.patch(clip, "encode_from_tokens", lambda tokens: (None, {}))

        return lambda: clip.encode("a cat", self.pictures[:1])


class Load(Model):
    def test(self):
        model, unexpected = qwen_image.load(self.save(), {"a": 1}, CPU, torch.float32,
                                            compute_dtype=torch.bfloat16)

        self.assertEqual((unexpected, model.config.a, model.dtype), ([], 1, torch.bfloat16))
