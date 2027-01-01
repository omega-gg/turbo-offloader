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

# The tests that need a GPU, and what bench.py measures on it.

import gc
import os
import time
import unittest

import torch

from safetensors.torch import save_file

import helper

import offloader
import test_qwen_image21 as qwen

from test_offloader import ComfyPipes, Loads, Pipeline, Pipes, generate, run

from offloader import adapter, qwen_image21

from comfy import model_management as mm

GPU = torch.device("cuda:0")


@unittest.skipUnless(helper.GPU and torch.cuda.is_available(), "no GPU")
class Gpu(helper.Test):
    """What only a GPU can tell. Run by hand: unit.sh test gpu."""

    def cap(self, size):
        """Leaves this much VRAM for the weights of each model, from the next time it is loaded:
        the others are streamed."""
        from comfy_aimdo.model_vbar import ModelVBAR

        prioritize = ModelVBAR.prioritize

        def capped(vbar, *args):
            prioritize(vbar, *args)

            vbar.free_memory(1 << 40)
            vbar.set_watermark(size)

        self.patch(ModelVBAR, "prioritize", capped)

    def loaded(self, pipe):
        """The VRAM that the weights of each model stay in."""
        return [patcher._vbar_get().loaded_size() for patcher in pipe._offloader_patchers]


class Comfy(Gpu, ComfyPipes):
    """ComfyUI's Z-Image, 9 pages of VRAM that take 32 MiB each."""

    sizes = {"dim": 1536, "n_heads": 12, "n_kv_heads": 12}

    def start(self, **options):
        return self.load(device="cuda:0", **options)

    def test(self):
        """The same latent when the weights are streamed, run after run."""
        pipe = self.start()

        expected = run(pipe)

        self.same(run(pipe), expected)

        whole, _ = self.loaded(pipe)

        self.cap(64 << 20)

        for _ in range(3):
            self.same(run(pipe), expected)

        self.assertLess(self.loaded(pipe)[0], whole // 3)

        self.same(run(self.start()), expected)

    def lora(self):
        size = self.sizes["dim"]

        path = os.path.join(self.folder(), "a.safetensors")

        save_file({"diffusion_model.layers.%d.attention.out.lora_%s.weight" % (index, side):
                   helper.noise(*shape) * 0.1
                   for side, shape in (("down", (2, size)), ("up", (size, 2)))
                   for index in range(2)}, path)

        return [(path, 1.0)]

    def test_lora(self):
        """It is added to the weights on their way to the GPU."""
        plain, pipe = run(self.start()), self.start(lora_files=self.lora())

        expected = run(pipe)

        self.assertGreater((expected - plain).abs().max(), 1e-2)

        self.cap(0)

        self.same(run(pipe), expected)

    def test_memory(self):
        """All of the VRAM is given back."""
        def used():
            gc.collect()

            mm.soft_empty_cache()

            free, total = torch.cuda.mem_get_info()

            return total - free

        # NOTE: What CUDA itself takes stays until the end.
        run(self.start())

        before = used()

        for _ in range(3):
            pipe = self.start()

            run(pipe)

            offloader.release(pipe)

            del pipe

        self.assertLess(used() - before, 32 << 20)


class Diffusers(Gpu, Pipes):
    def test(self):
        """The image of the CPU, the text encoder and the VAE included, whole or streamed."""
        pipe = self.load("cuda:0")

        first = run(pipe, generate)

        self.assertLess((first.cpu().float() - self.expected()).abs().max(), 0.05)

        for patcher in pipe._offloader_patchers:
            self.assertTrue(patcher.is_dynamic())

        self.cap(0)

        pipe = self.load("cuda:0")

        self.same(run(pipe, generate), first)

        self.assertEqual(self.loaded(pipe), [0, 0])

    def test_vae(self):
        """A picture that is too large for the VRAM is decoded in tiles."""
        pipe = self.load("cuda:0")

        calls = []

        pipe.vae.tile_latent_min_size, pipe.vae.tile_sample_min_size = 12, 24

        pipe.vae.decoder.register_forward_pre_hook(
            lambda module, args: calls.append(tuple(args[0].shape[2:])))

        expected = run(pipe, generate)

        self.assertEqual(calls, [(16, 24)])

        free = mm.get_free_memory

        self.patch(mm, "get_free_memory", lambda device=None, **options:
                   0 if device == GPU and not options else free(device, **options))

        value = run(pipe, generate)

        self.assertGreater(len(calls), 3)

        self.assertLess((value - expected).abs().mean(), 0.05)


class Cache(Gpu, Loads, qwen.Model):
    def test(self):
        """Qwen-Image 2.1 keeps its references from step to step, in the VRAM or streamed."""
        path = self.save(num_layers=6, num_attention_heads=8)

        adapter.set_device("cuda:0")

        adapter.enable_vbar("cuda:0")

        model, _ = qwen_image21.load(path, {}, GPU, torch.float32, dynamic=True)

        patcher = adapter.build_dynamic_patcher(model)

        lengths = []

        model.transformer_blocks[0].register_forward_pre_hook(
            lambda module, args: lengths.append(args[0].shape[1]))

        def steps(cached):
            mm.load_models_gpu([patcher])

            model.current_patcher = patcher if cached else None

            values = []

            for seed in range(4):
                (x, timestep, context, grids, mask), _ = qwen.inputs(1, [(64, 64)], [3], seed)

                value, = model(x.to(GPU), timestep.to(GPU), context.to(GPU), grids, mask.to(GPU))

                values.append(value.cpu())

            model.current_patcher = None

            offloader.node_teardown()

            return values

        expected = steps(False)

        self.assertEqual(len(set(lengths)), 1)

        for size in None, 0:
            if size is not None:
                self.cap(size)

            lengths.clear()

            for value, other in zip(steps(True), expected):
                self.assertLess((value - other).abs().max() / other.abs().max(), 1e-4)

            # NOTE: The text and the references run once, then the target at each step.
            self.assertEqual(lengths, [7 + 64 * 64] + [24] * 4)


class Speed(Comfy):
    """What bench.py measures: 2 GB of weights, in layers as large as the real ones."""

    sizes = {"dim": 3840, "n_heads": 30, "n_kv_heads": 30}

    # NOTE: The tests are in Comfy.
    test = test_lora = test_memory = None

    def measure(self, **options):
        """Loads the model and runs it twice. Returns the VRAM it takes at most, in MiB, the
        microseconds up to the end of the first step, and those of the fastest step."""
        gc.collect()

        mm.soft_empty_cache()

        def used():
            free, total = torch.cuda.mem_get_info()

            return total - free

        before, start = used(), time.perf_counter()

        pipe = self.start(**options)

        times, sizes = [], []

        def step(*args):
            torch.cuda.synchronize()

            times.append((time.perf_counter() - start) * 1000000)
            sizes.append(used() - before)

        pipe.transformer.register_forward_hook(step)

        for _ in range(2):
            run(pipe, steps=8)

        offloader.release(pipe)

        steps = [end - begin for begin, end in zip(times, times[1:])]

        return max(sizes) >> 20, times[0], min(steps)


def measure():
    """{name: [MiB of VRAM, microseconds]}."""
    test = Speed()

    test.setUp()

    try:
        test.patch(Pipeline, "size", (64, 64))

        # NOTE: The first run also prepares CUDA.
        test.measure()

        # NOTE: A load happens once a run, and its time varies more than a step's: the best of 3.
        size, load, step = map(min, zip(*(test.measure() for _ in range(3))))

        values = {"load": [size, load], "step": [size, step]}

        test.cap(256 << 20)

        for name, options in ("streamed", {}), ("streamed.lora", {"lora_files": test.lora()}):
            size, _, step = test.measure(**options)

            values[name] = [size, step]
    finally:
        test.doCleanups()

    return {"gpu." + name: list(map(round, value)) for name, value in values.items()}
