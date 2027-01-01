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

# The tests of offloader/qwen_image21.py.

import contextlib

from types import SimpleNamespace

import torch

import helper

from offloader import adapter, qwen_image21

import comfy.model_prefetch
import comfy.model_state
import comfy.text_encoders.qwen_image21

from comfy import latent_formats, model_management as mm
from comfy.ldm.qwen_image21 import model as transformer
from comfy.ldm.qwen_image21.model import QwenImage21Transformer2DModel

CPU = torch.device("cpu")


class Model(helper.Test):
    """A tiny Qwen-Image 2.1, which its file tells all of."""

    def setUp(self):
        self.enterContext(torch.inference_mode())

    def save(self, **config):
        return helper.save_model(self, QwenImage21Transformer2DModel, **{
            "num_layers": 2, "num_attention_heads": 1, "context_in_dim": 48, **config})

    def patcher(self, **options):
        """What the model asks a dynamic patcher, on a device that has room."""
        return SimpleNamespace(**{"is_dynamic": lambda: True, "hook_patches": {},
                                  "load_device": CPU,
                                  "get_free_memory": lambda device: 1 << 50, **options})


class Detect(helper.Test):
    def test(self):
        """The settings that ComfyUI reads off the same file."""
        for config in {"num_layers": 3}, {"fused_mlp": False, "mlp_ratio": 4}, \
                {"num_attention_heads": 2, "attention_head_dim": 64, "context_in_dim": 48,
                 "in_channels": 32, "out_channels": 16, "axes_dims_rope": (16, 24, 24)}:
            helper.detect(self, qwen_image21, QwenImage21Transformer2DModel, **config)


class PrefixCacheLayer(helper.Test):
    def test(self):
        """The stream that loads a layer is waited for once it is used, then cleaned."""
        self.assertIs(transformer.PrefixCache, qwen_image21.PrefixCache)

        calls = []

        cache = qwen_image21.PrefixCache([["a", "b"], ["c", "d"]])

        stream = SimpleNamespace(wait_stream=lambda current: calls.append("wait"))

        @contextlib.contextmanager
        def layer(cache, index, device, write):
            calls.append((index, write))

            yield

            calls.append("end")

        self.patch(qwen_image21.PrefixCache.__mro__[1], "layer", layer)
        self.patch(mm, "current_stream", lambda device: None)

        self.patch(comfy.model_prefetch, "cleanup_prefetched_modules",
                   lambda owner, layers: calls.append(("clean", layers)))

        for expected, stream in (["wait"], stream), ([], None):
            calls.clear()

            self.patch(comfy.model_prefetch, "pin_modules",
                       lambda layers, device: calls.append(layers) or (stream, True))

            with cache.layer(1, CPU, True):
                calls.append("use")

            self.assertEqual(calls, [["b", "d"], (1, True), "use", "end", *expected,
                                     ("clean", ["b", "d"])])


class QwenImage21Init(helper.Test):
    def test(self):
        model = qwen_image21.QwenImage21(torch.nn.Identity(), {"a": 1}, torch.float32)

        self.assertEqual((model.config.a, model._context, model._writable, model.current_patcher),
                         (1, "cond", {}, None))


class QwenImage21TransformerBlocks(Model):
    def test(self):
        model, _ = qwen_image21.load(self.save(), {}, CPU, torch.float32)

        self.assertIs(model.transformer_blocks, model.diffusion_model.transformer_blocks)


class QwenImage21GetDynamicVramUnits(Model):
    def test(self):
        model, original = helper.models(qwen_image21, self.save())

        units, rest = model.get_dynamic_vram__units()

        self.assertEqual((units, rest), (list(model.transformer_blocks), []))

        self.assertEqual((len(units), rest), (len(original.get_dynamic_vram__units()[0]), []))


class QwenImage21CurrentPatcher(Model):
    def test(self):
        """A new run has a new cache, and none when a hook changes the weights during it."""
        for model in helper.models(qwen_image21, self.save()):
            model._writable = {"cond": 1}

            for patcher, enabled in (self.patcher(), True), \
                    (self.patcher(hook_patches={"a": 1}), False), (None, False):
                model.current_patcher = patcher

                self.assertIs(model.current_patcher, patcher)
                self.assertIs(model.diffusion_model.current_patcher, patcher)
                self.assertIs(model.diffusion_model.prefix_cache_enabled, enabled)

        model, _ = qwen_image21.load(self.save(), {}, CPU, torch.float32)

        model._writable = {"cond": 1}

        model.current_patcher = None

        self.assertEqual(model._writable, {})


class QwenImage21CacheContext(helper.Test):
    def test(self):
        model = qwen_image21.QwenImage21(torch.nn.Identity(), {}, torch.float32)

        with model.cache_context("uncond", other=1):
            self.assertEqual(model._context, "uncond")


def inputs(batch, sizes, slots, seed=0):
    """A target of 4x6 and its references, for the pipeline's call and for ComfyUI's."""
    x = helper.noise(batch, 64, 4, 6, seed=seed)

    latents = [helper.noise(1, 64, *size, seed=2) for size in sizes]

    refs = [latent_formats.QwenImage21().process_in(latent) for latent in latents]

    text = helper.noise(batch, 7, 48, seed=1)

    # NOTE: The text encoder leaves rows of zeros where the vision tokens were, 2x2 latents each.
    parts, mask, start = [], [], 0

    for ref, slot in zip(refs, slots):
        count = ref.shape[2] * ref.shape[3] // 4

        parts += [text[:, start:slot], torch.zeros(batch, count, 48)]

        mask += [False] * (slot - start) + [True] * count

        start = slot

    parts.append(text[:, start:])

    # NOTE: The mask goes on with the target.
    mask = torch.tensor([mask + [False] * (7 - start) + [True] * 6])

    tokens = torch.cat([latent.expand(batch, -1, -1, -1).flatten(2).transpose(1, 2)
                        for latent in (*refs, x)], 1)

    grids = [[(1, *latent.shape[2:]) for latent in (*refs, x)]]

    return ((tokens, torch.full((batch,), 0.7), torch.cat(parts, 1), grids, mask),
            {"x": x, "sigma": torch.full((batch,), 0.7), "cross_attn": text,
             "reference_latents": latents, "image_slots": slots})


class QwenImage21GetWritable(Model):
    def load(self):
        self.patch(mm, "register_ephemeral_model", lambda state: None)

        model, _ = qwen_image21.load(self.save(), {}, CPU, torch.float32)

        model.current_patcher = self.patcher()

        return model

    def get(self, model, **options):
        return model._get_writable(torch.zeros(2, 7, 48), [torch.zeros(2, 64, 2, 4)], 2, CPU,
                                   options)

    def test(self):
        """One slot for each cond of the run, of the prefix's size."""
        model = self.load()

        cache = self.get(model)

        slot, = cache[CPU]

        self.assertEqual((slot.cache_shape, len(slot)), ((2, 2, 15, 1, 128), 2))

        self.assertIs(self.get(model), cache)

        with model.cache_context("uncond"):
            self.assertIsNot(self.get(model), cache)

        self.assertEqual(set(model._writable), {"cond", "uncond"})

    def test_memory(self):
        """Without the VRAM it needs the RAM, and there is no cache when both are full."""
        for room in True, False:
            model = self.load()

            model.current_patcher = self.patcher(get_free_memory=lambda device: 0)

            self.patch(mm, "ensure_pin_budget", lambda size, evict_active: room)

            self.assertEqual(self.get(model) is not None, room)

    def test_none(self):
        model = self.load()

        self.assertIsNone(self.get(model, qwen_image21_cache={"device": "off"}))
        self.assertIsNone(self.get(model, patches={"post_input": [1]}))

        for patcher in None, self.patcher(is_dynamic=lambda: False):
            model.current_patcher = patcher

            self.assertIsNone(self.get(model))


class QwenImage21Forward(Model):
    def check(self, models, batch=1, sizes=(), slots=()):
        ours, theirs = inputs(batch, sizes, list(slots))

        if not sizes:
            theirs.pop("reference_latents")
            theirs.pop("image_slots")

        value, = models[0](*ours)

        expected = helper.step(models[1], **theirs)

        # NOTE: A Mac doesn't round the two in the same way.
        self.assertLess((value - expected.flatten(2).transpose(1, 2)).abs().max(), 1e-5)

    def test(self):
        path = self.save()

        for dtype in torch.float32, torch.bfloat16:
            models = helper.models(qwen_image21, path, dtype)

            self.check(models)
            self.check(models, batch=2)
            self.check(models, sizes=[(4, 4), (2, 6)], slots=[3, 3])
            self.check(models, sizes=[(4, 4), (2, 6)], slots=[2, 5])

    def test_cache(self):
        """The text and the references are only run at the first step."""
        model, original = helper.models(qwen_image21, self.save())

        model.current_patcher = self.patcher()

        # NOTE: A real one is in the VRAM, or streamed to it (test_gpu.py).
        class State:
            def load(self, cache, device):
                for layer in cache.modules():
                    if hasattr(layer, "weight"):
                        layer.weight = torch.nn.Parameter(torch.empty_like(
                            layer.weight, device=device), False)

        self.patch(comfy.model_state, "ModelState", State)
        self.patch(mm, "register_ephemeral_model", lambda state: None)

        self.patch(comfy.model_prefetch, "pin_modules", lambda layers, device: (None, True))
        self.patch(comfy.model_prefetch, "cleanup_prefetched_modules", lambda owner, layers: None)

        lengths = []

        model.transformer_blocks[0].register_forward_pre_hook(
            lambda module, args: lengths.append(args[0].shape[1]))

        for seed in range(3):
            ours, theirs = inputs(1, [(4, 4)], [3], seed)

            value, = model(*ours)

            expected = helper.step(original, **theirs)

            self.assertLess((value - expected.flatten(2).transpose(1, 2)).abs().max(), 1e-5)

        # NOTE: 7 of text and 16 of the reference, then the 24 of the target.
        self.assertEqual(lengths[-2:], [24, 24])

    def bench(self):
        model, _ = qwen_image21.load(self.save(), {}, CPU, torch.float32)

        ours, _ = inputs(1, [(4, 4), (2, 6)], [2, 5])

        return torch.inference_mode()(lambda: model(*ours))


class Encoder:
    """A tiny Qwen3-VL of random weights, ours and ComfyUI's."""

    def save(self):
        helper.tiny_qwen3vl(self, "qwen3vl_8b")

        return helper.save_clip(self, comfy.text_encoders.qwen_image21.te())

    def both(self):
        return helper.clips(self, qwen_image21, self.save(), "qwen_image", "QWEN3VL_8B")


class TextEncoderInit(Encoder, helper.Test):
    def test(self):
        clip, original = self.both()

        self.same(adapter.CLIP.encode(clip, "a cat"), original.encode("a cat"))


class TextEncoderEncode(Encoder, helper.Test):
    def test(self):
        clip, original = self.both()

        node = helper.original("comfy_extras.nodes_qwen").TextEncodeQwenImage21

        vae = SimpleNamespace(encode=lambda image: image)

        pictures = [helper.picture(128, 96), helper.picture(64, 96, seed=1)]

        for count in range(3):
            images = {"image_%d" % index: adapter.load_image(picture)
                      for index, picture in enumerate(pictures[:count], 1)}

            (expected, options), = node.execute(original, "a cat", "", vae, 0, images).result[0]

            cond, mask, vision = clip.encode("a cat", pictures[:count])

            # NOTE: The pictures have rows of zeros, one for 32x32 pixels.
            self.assertEqual(vision.sum(), [0, 12, 18][count])

            self.assertFalse(cond[vision].any())

            self.same((cond[~vision][None], mask), (expected, options.get("attention_mask")))

            slots, before = [], 0

            for size in [12, 6][:count]:
                start = vision[0, before:].nonzero()[0].item() + before

                slots.append((~vision[0, :start]).sum().item())

                before = start + size

            self.assertEqual(slots, options.get("image_slots", []))

        self.assertEqual(clip.encode("")[0].shape[1], clip.encode(" ")[0].shape[1])

    def bench(self):
        """What goes around the model: the picture, the template and the tokens."""
        clip, picture = qwen_image21.TextEncoder(self.save()), helper.picture(1024, 512)

        self.patch(clip, "encode_from_tokens",
                   lambda tokens: (torch.zeros(1, 20, 4), {"image_slots": [5]}))

        return lambda: clip.encode("a cat", [picture])


class Load(Model):
    def test(self):
        model, unexpected = qwen_image21.load(self.save(), {"a": 1}, CPU, torch.float32,
                                              compute_dtype=torch.bfloat16)

        self.assertEqual((unexpected, model.config.a, model.dtype), ([], 1, torch.bfloat16))
