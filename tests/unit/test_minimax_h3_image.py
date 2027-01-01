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

# The tests of offloader/minimax_h3_image.py.

import os

import torch

from safetensors.torch import save_file

import helper

from offloader import adapter, minimax_h3_image as h3_image

import comfy.text_encoders.minimax

from comfy.ldm.minimax.model import MiniMaxH3ImageModel

CPU = torch.device("cpu")

# A tiny H3, and the grid its heads were made for.
CONFIG = {"hidden_size": 64, "num_layers": 2, "token_refiner_num_layers": 1,
          "num_attention_heads": 2, "attention_head_dim": 32, "ffn_hidden_size": 64,
          "text_dim": 40, "time_embed_hidden_size": 32, "time_embed_dim": 32,
          "rope_inv_freq_len": 4}

PDD = {"pdd_steps": 4, "pdd_sigmas": [1.0, 0.9, 0.7, 0.4, 0.0]}


class Model(helper.Test):
    def setUp(self):
        self.enterContext(torch.inference_mode())

    def save(self, **config):
        return helper.save_model(self, MiniMaxH3ImageModel, PDD, **CONFIG, **PDD, **config)

    def payloads(self, conds, expected):
        """Checks what the transformer gets besides the latent, against ComfyUI's."""
        expected = {name: cond.cond for name, cond in expected.items()}

        expected["context"] = expected.pop("c_crossattn")

        for value in conds, expected:
            value["minimax_payload"] = {**value["minimax_payload"],
                                        "layout": vars(value["minimax_payload"]["layout"])}

        self.same(conds, expected)


class Config(helper.Test):
    def test(self):
        for metadata, expected in (None, {}), ({"a": "b"}, {}), ({"config": "{}"}, {}), \
                (helper.header(PDD), PDD):
            path = os.path.join(self.folder(), "a.safetensors")

            save_file({"a": torch.ones(1)}, path, metadata)

            self.assertEqual(h3_image._config(path), expected)


class Detect(helper.Test):
    def test(self):
        """The settings that ComfyUI reads off the same file."""
        for config in {}, {"adaln_curve_grid": 8, "gate_compress": True}:
            helper.detect(self, h3_image, MiniMaxH3ImageModel, PDD, **CONFIG, **PDD, **config)


class Sampling(Model):
    def test(self):
        from comfy.ldm.minimax.sampling import MiniMaxH3ImageModelSampling

        config = helper.original("comfy.supported_models").MiniMaxH3Image(PDD)

        original = MiniMaxH3ImageModelSampling(config)

        value = h3_image.sampling(self.save())

        self.assertEqual(value["multiplier"], original.multiplier)

        timesteps = torch.linspace(0, 1000, 33)

        self.same(value["sigma"](timesteps), original.sigma(timesteps))

        # NOTE: The heads' own sigmas are on it.
        self.assertEqual(value["sigma"](torch.linspace(1000, 0, 5)).tolist(),
                         torch.tensor(PDD["pdd_sigmas"]).tolist())


class LoraKeys(Model):
    def test(self):
        """A LoRA goes to the first head, where there are several."""
        model, _ = h3_image.load(self.save(), {}, CPU, torch.float32)

        keys = h3_image.lora_keys(model, {})

        name = "diffusion_model.final_layer.video_out.weight"

        self.assertEqual(keys["final_layer.video_out"], (name, (0, 0, 96)))

        self.assertEqual(keys["final_layer.norm"], "diffusion_model.final_layer.norm.weight")

        self.patch(type(model.diffusion_model.final_layer), "pdd_steps", 1)

        self.assertEqual(h3_image.lora_keys(model, {})["final_layer.video_out"], name)


class Upscale(helper.Test):
    def test(self):
        image = helper.noise(1, 4, 4, 3)

        value = h3_image._upscale(image, 2, 1, "area")

        self.assertLess((value - image.view(1, 1, 4, 2, 2, 3).mean((2, 4))).abs().max(), 1e-6)


class Source(helper.Test):
    def test(self):
        """The template's two nodes: 4 MP, then the grid."""
        nodes = helper.original("comfy_extras.nodes_post_processing")

        self.patch(h3_image, "_SOURCE_MEGAPIXELS", 0.02)

        for size in (128, 128), (400, 100), (100, 300), (150, 140):
            picture = helper.picture(*size)

            expected = nodes.scale_to_multiple_cover(nodes.scale_total_pixels(
                adapter.load_image(picture), 0.02, "area"), 32, "area")

            self.same(h3_image._source(picture), expected)

            # NOTE: With match, one that is larger still shrinks.
            if size[0] * size[1] > 0.02 * 1024 * 1024:
                self.same(h3_image._source(picture, True), expected)

        picture = helper.picture(64, 96)

        self.same(h3_image._source(picture, True), adapter.load_image(picture))

    def bench(self):
        picture = helper.picture(256, 256)

        self.patch(h3_image, "_SOURCE_MEGAPIXELS", 0.1)

        return lambda: h3_image._source(picture)


class ShortEdge(helper.Test):
    def test(self):
        nodes = helper.original("comfy_extras.nodes_minimax_h3")

        for width, height in (64, 64), (50, 200), (300, 260), (128, 96):
            image = helper.noise(1, height, width, 4).sigmoid()

            self.same(h3_image._short_edge(image, 64, 128), nodes._resize_to(
                image, nodes._size_short_edge(width, height, 64, 128)))


class MiniMaxH3ImageInit(helper.Test):
    def test(self):
        model = h3_image.MiniMaxH3Image(torch.nn.Identity(), {"a": 1}, torch.float32)

        self.assertEqual((model.config.a, model._edit), (1, None))


class MiniMaxH3ImageEdit(helper.Test):
    def test(self):
        model = h3_image.MiniMaxH3Image(torch.nn.Identity(), {}, torch.float32)

        pictures = [helper.picture(64, 96), helper.picture(32, 32, seed=1)]

        with model.edit(pictures, "vae", match=True) as sources:
            self.same(sources, [adapter.load_image(picture) for picture in pictures])

            self.assertEqual(model._edit, (sources, "vae"))

        self.assertIsNone(model._edit)

        with model.edit([], "vae") as sources:
            self.assertEqual((sources, model._edit), ([], None))


def references(test, pictures, clip, prompt="a"):
    """What ComfyUI's node gives for pictures, at small sizes: our sources, the conditioning and
    its options."""
    nodes = helper.original("comfy_extras.nodes_minimax_h3")

    for name, value in ("IMAGE_REF_SHORT_EDGE", 64), ("IMAGE_REF_VAE_MAX_SHORT_EDGE", 96):
        test.patch(nodes, name, value)

    test.patch(h3_image, "_VISION", (64, 64))
    test.patch(h3_image, "_VAE", (64, 96))

    sources = [h3_image._source(picture, True) for picture in pictures]

    (cond, options), = nodes.MiniMaxH3ImageConditioning.execute(
        clip, prompt, 64, 64, helper.Pictures(comfy=True, channels=24),
        {"image_%d" % index: source for index, source in enumerate(sources)}).result[0]

    return sources, cond, options


class Blind:
    """A text encoder of ComfyUI that says nothing."""

    def tokenize(self, prompt, **options):
        return options

    def encode_from_tokens_scheduled(self, tokens):
        return [[None, {"tokens": tokens}]]


class MiniMaxH3ImageExtraConds(Model):
    def test(self):
        model, original = helper.models(h3_image, self.save())

        x, context = helper.noise(1, 24, 1, 5, 6), helper.noise(1, 5, 40)

        pictures = [helper.picture(64, 96), helper.picture(130, 128, seed=1)]

        for count, tags in (0, None), (2, torch.tensor([1, 0, 0, 1, 1])):
            _, _, options = references(self, pictures[:count], Blind())

            options.pop("tokens")

            if tags is not None:
                options["minimax_token_tags"] = tags

            expected = original.extra_conds(noise=x, device=CPU, cross_attn=context, seed=7,
                                            **options)

            with model.edit(pictures[:count], helper.Pictures(channels=24), match=True):
                value = model.extra_conds(context, tags, x.shape, 7, CPU)

            self.payloads(value, expected)


class MiniMaxH3ImageForward(Model):
    def test(self):
        """Each step takes the heads of its own sigmas."""
        refs = [{"kind": "image", "latent_h": 4, "latent_w": 2,
                 "latent": helper.noise(1, 24, 1, 4, 2, seed=2)}]

        x, context = helper.noise(1, 24, 1, 5, 6), helper.noise(1, 5, 40, seed=1)

        for dtype, config in (torch.float32, {}), (torch.bfloat16, {"adaln_curve_grid": 8}):
            model, original = helper.models(h3_image, self.save(**config), dtype)

            for sigma, sigmas in (1.0, [1.0, 0.7, 0.0]), (0.4, PDD["pdd_sigmas"]):
                options = {"sample_sigmas": torch.tensor(sigmas)}

                conds = {name: cond.cond for name, cond in original.extra_conds(
                    noise=x, device=CPU, cross_attn=context, minimax_refs=refs).items()}

                value, = model(x, torch.tensor(sigma * 1000), conds["c_crossattn"],
                               conds["minimax_payload"], options["sample_sigmas"])

                expected = helper.step(original, x, torch.tensor([sigma]), options,
                                       cross_attn=context, minimax_refs=refs)

                self.same(value, expected.float())

    def bench(self):
        model, _ = h3_image.load(self.save(), {}, CPU, torch.float32)

        x, sigmas = helper.noise(1, 24, 1, 16, 16), torch.tensor(PDD["pdd_sigmas"])

        conds = model.extra_conds(helper.noise(1, 16, 40), None, x.shape, 0, CPU)

        return torch.inference_mode()(
            lambda: model(x, torch.tensor(1000.0), sample_sigmas=sigmas, **conds))


class MiniMaxH3ImageLoraKeys(Model):
    def test(self):
        model, original = helper.models(h3_image, self.save())

        self.assertEqual(model.lora_keys(), helper.lora_keys(original))

    def bench(self):
        return h3_image.load(self.save(), {}, CPU, torch.float32)[0].lora_keys


def encoders(test, module):
    """The text encoder of a tiny file, as one of our modules loads it and as ComfyUI does."""
    helper.tiny_qwen3vl(test, "qwen3vl_32b")

    path = helper.save_clip(test, comfy.text_encoders.minimax.te())

    return helper.clips(test, module, path, "minimax", "QWEN3VL_32B")


class TextEncoderInit(helper.Test):
    def test(self):
        clip, original = encoders(self, h3_image)

        self.assertIs(type(clip.tokenizer), type(original.tokenizer))

        self.same(clip.encode("a cat")[0], original.encode("a cat"))


class TextEncoderEncode(helper.Test):
    def test(self):
        clip, original = encoders(self, h3_image)

        pictures = [helper.picture(64, 96), helper.picture(130, 128, seed=1)]

        for count in 0, 2:
            sources, cond, options = references(self, pictures[:count], original, "a cat")

            self.same(clip.encode("a cat", sources), (cond, options.get("minimax_token_tags")))


class Load(Model):
    def test(self):
        model, unexpected = h3_image.load(self.save(), {"a": 1}, CPU, torch.float32,
                                          compute_dtype=torch.bfloat16)

        self.assertEqual((unexpected, model.config.a, model.dtype), ([], 1, torch.bfloat16))

        self.assertEqual(model.diffusion_model.pdd_sigmas, PDD["pdd_sigmas"])
