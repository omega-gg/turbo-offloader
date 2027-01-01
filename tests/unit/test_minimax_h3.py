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

# The tests of offloader/minimax_h3.py.

from types import SimpleNamespace

import torch

import helper

from test_minimax_h3_image import CONFIG, CPU, Blind, Model, encoders

from offloader import adapter, minimax_h3

from comfy.ldm.minimax.model import MiniMaxH3Model

import comfy.utils


class Model(Model):
    """A tiny H3, and the latents of its video and its sound."""

    def save(self, **config):
        return helper.save_model(self, MiniMaxH3Model, **CONFIG, **config)

    def setUp(self):
        super().setUp()

        self.latents = helper.noise(1, 24, 7, 3, 4), helper.noise(1, 32, 2, 37, seed=1)

        self.shapes = [latent.shape for latent in self.latents]

        self.pack = comfy.utils.pack_latents(self.latents)[0]


class Sounds:
    """An audio VAE that only shrinks sounds, 8 times: ours, and ComfyUI's for its nodes."""

    audio_sample_rate, downscale_ratio = 8000, 8

    output_channels, pad_channel_value = 2, "replicate"

    crop_input = True

    def __init__(self, comfy=False):
        self.comfy = comfy

    def spacial_compression_encode(self):
        return self.downscale_ratio

    def encode(self, samples):
        if self.comfy:
            samples = helper.original("comfy.sd").VAE.vae_encode_crop_pixels(self, samples)
            samples = samples.movedim(-1, 1)

        latent = samples.unfold(-1, 8, 8).mean(-1)[:, None].repeat(1, 32, 1, 1)

        return latent if self.comfy else SimpleNamespace(
            latent_dist=SimpleNamespace(mode=lambda: latent))


def nodes():
    return helper.original("comfy_extras.nodes_minimax_h3")


def network():
    return minimax_h3.MiniMaxH3(torch.nn.Identity(), {}, torch.float32)


class Detect(helper.Test):
    def test(self):
        """The settings that ComfyUI reads off the same file."""
        for metadata, config in ({}, {}), ({"pdd_steps": 4}, {"adaln_curve_grid": 8}):
            helper.detect(self, minimax_h3, MiniMaxH3Model, metadata, **CONFIG, **metadata,
                          **config)


class Resize(helper.Test):
    def test(self):
        image = helper.noise(2, 48, 64, 4).sigmoid()

        for crop in "disabled", "center":
            self.same(minimax_h3._resize(image, 32, 64, crop),
                      nodes()._resize(image, 32, 64, crop))

    def bench(self):
        image = helper.noise(2, 128, 128, 3).sigmoid()

        return lambda: minimax_h3._resize(image, 96, 64, "center")


class Canvas(helper.Test):
    def test(self):
        for size in (1920, 1080), (1080, 1920), (500, 500), (3000, 100), (640, 480):
            self.assertEqual(minimax_h3._canvas(*size), nodes().adapt_canvas(*size))


class Encode(helper.Test):
    def test(self):
        frames = helper.noise(5, 32, 48, 3).sigmoid()

        self.same(minimax_h3._encode(helper.Pictures(channels=24), frames),
                  helper.Pictures(comfy=True, channels=24).encode(frames))


class Soundtrack(helper.Test):
    def test(self):
        path = helper.save_video(self.folder(), sound=True)

        value = minimax_h3._soundtrack(path)

        self.assertEqual(value["waveform"].shape, (1, 2, 2000))

        self.same(value, adapter.load_audio(path))

        self.assertIsNone(minimax_h3._soundtrack(helper.save_video(self.folder())))


class EncodeAudio(helper.Test):
    def test(self):
        for channels, samples, rate in (2, 800, 8000), (1, 805, 8000), (3, 803, 6000):
            audio = {"waveform": helper.noise(2, channels, samples), "sample_rate": rate}

            self.same(minimax_h3._encode_audio(Sounds(), audio),
                      nodes()._encode_ref_audio(Sounds(comfy=True), audio))


class Sampling(helper.Test):
    def test(self):
        config = helper.original("comfy.supported_models").MiniMaxH3({})

        original = helper.original("comfy.model_sampling").ModelSamplingAV(config)

        self.assertEqual(minimax_h3.sampling(""), {"multiplier": original.multiplier})

        model = minimax_h3.MiniMaxH3

        self.assertEqual((minimax_h3.SHIFT, model.audio_scale, model.memory_usage_factor),
                         (original.shift, original.audio_scale, config.memory_usage_factor))


class MiniMaxH3ReferenceToVideo(helper.Test):
    def check(self, references, size="match", **images):
        """Checks the references against what ComfyUI's node gives its text encoder and its
        model."""
        value = network().reference_to_video(references, helper.Pictures(channels=24), Sounds(),
                                             96, 64, 22, size)

        (_, options), = nodes().MiniMaxH3ReferenceToVideo.execute(
            Blind(), "", 96, 64, 22, size, helper.Pictures(comfy=True, channels=24),
            Sounds(comfy=True), **images).result[0]

        self.same(value, (options["tokens"]["minimax_ref_items"], options["minimax_refs"]))

        return value

    def test_images(self):
        pictures = [helper.picture(300, 100), helper.picture(40, 64, seed=1)]

        images = {"ref_image_%d" % index: adapter.load_image(picture)
                  for index, picture in enumerate(pictures)}

        for size in "match", "max":
            for module in minimax_h3, nodes():
                self.patch(module, "REF_IMAGE_SHORT_EDGE", 64)

            self.check(pictures, size, ref_images=images)

    def test(self):
        """All kinds at once, in the order that the model knows."""
        video, silent = (helper.save_video(self.folder(), frames, sound=sound)
                         for frames, sound in ((30, True), (7, False)))

        sound, _ = helper.save_audio(self.folder())

        picture = helper.picture(64, 64)

        def check():
            return self.check(
                [sound, {"video": video}, picture, {"video": silent}],
                ref_images={"ref_image_1": adapter.load_image(picture)},
                ref_videos={"ref_video_1": adapter.load_video(video),
                            "ref_video_2": adapter.load_video(silent)},
                ref_video_audios={"ref_video_audio_1": adapter.load_audio(video)},
                ref_audios={"ref_audio_1": adapter.load_audio(sound)})

        items, refs = check()

        self.assertEqual([item["type"] for item in items],
                         ["image", "audio", "video", "video", "audio"])

        self.assertEqual([ref["kind"] for ref in refs], ["image", "video_audio", "video", "audio"])

        # NOTE: A video that is larger than the canvas shrinks to it.
        for module in minimax_h3, nodes():
            self.patch(module, "BASE_SHORT_EDGE", 32)

        self.assertEqual(check()[1][1]["latent_w"], 2)

    def test_error(self):
        with self.assertRaisesRegex(ValueError, "at least 5 frames"):
            self.check([{"video": helper.save_video(self.folder(), 4)}])

    def bench(self):
        references = [{"video": helper.save_video(self.folder(), 22, sound=True)}]

        return lambda: network().reference_to_video(references, helper.Pictures(channels=24),
                                                    Sounds(), 96, 64, 22)


class MiniMaxH3EncodeVideo(helper.Test):
    def test(self):
        vae, video = helper.Pictures(channels=24), helper.save_video(self.folder(), 7, sound=True)

        latent = minimax_h3._encode(vae, adapter.load_video(video, 5))

        self.same(network().encode_video(video, vae, 5), (latent, None, None))

        audio = adapter.load_audio(video)

        self.same(network().encode_video(video, vae, 5, Sounds()),
                  (latent, minimax_h3._encode_audio(Sounds(), audio)[0], audio))

        silent = helper.save_video(self.folder(), 7)

        self.same(network().encode_video(silent, vae, 5, Sounds()), (latent, None, None))


class MiniMaxH3AddGuide(Model):
    def check(self, index, picture=None, sound=None):
        keyframes = [1]

        network().add_guide(keyframes, self.shapes, index, helper.Pictures(channels=24), picture,
                            Sounds(), sound)

        NestedTensor = helper.original("comfy.nested_tensor").NestedTensor

        (_, options), = nodes().MiniMaxH3AddGuide.execute(
            [[None, {"minimax_keyframes": [1]}]], {"samples": NestedTensor(self.latents)}, index,
            helper.Pictures(comfy=True, channels=24), Sounds(comfy=True),
            picture and adapter.load_image(picture),
            sound and adapter.load_audio(sound)).result[0]

        self.same(keyframes, options["minimax_keyframes"])

        return keyframes[1]

    def test(self):
        picture, (sound, _) = helper.picture(100, 64), helper.save_audio(self.folder())

        self.assertEqual(self.check(0, picture)["resolved_frame_index"], 0)

        # NOTE: 7 latents are 22 frames, the sound is cut to what is left of them.
        keyframe = self.check(-2, picture, sound)

        self.assertEqual((keyframe["resolved_frame_index"], keyframe["audio_latent"].shape[-1]),
                         (20, 3))

        short, _ = helper.save_audio(self.folder(), samples=80)

        self.assertEqual(self.check(3, sound=short)["audio_latent"].shape[-1], 10)

    def test_errors(self):
        for index in 22, -23:
            with self.assertRaisesRegex(ValueError, "outside the video's 22 frames"):
                network().add_guide([], self.shapes, index)

        self.shapes[1] = (1, 32, 2, 10)

        with self.assertRaisesRegex(ValueError, "past the end of the video's audio"):
            network().add_guide([], self.shapes, 20, audio_vae=Sounds(),
                                audio=helper.save_audio(self.folder())[0])


class Conds(Model):
    """A video with keyframes and references of each kind."""

    def setUp(self):
        super().setUp()

        image, audio = helper.noise(1, 24, 1, 4, 4, seed=2), helper.noise(1, 32, 2, 3, seed=3)

        self.keyframes = [{"resolved_frame_index": 0, "latent": image},
                          {"resolved_frame_index": 9, "audio_latent": audio}]

        video = {"latent_t": 2, "latent_h": 2, "latent_w": 4,
                 "latent": helper.noise(1, 24, 2, 2, 4, seed=4)}

        self.refs = [{"kind": "image", "latent_h": 4, "latent_w": 4, "latent": image},
                     {"kind": "video", "ref_audio_t": 0, "audio_latent": None, **video},
                     {"kind": "video_audio", "ref_audio_t": 3, "audio_latent": audio, **video},
                     {"kind": "audio", "ref_audio_t": 3, "audio_latent": audio}]

        self.tags = torch.tensor([1, 0, 0, 2, 1])

        self.context = helper.noise(1, 5, 40, seed=5)

    def models(self, dtype=torch.float32, **config):
        model, original = helper.models(minimax_h3, self.save(**config), dtype)

        # NOTE: As ComfyUI's sampler does.
        original.latent_shapes = self.shapes

        return model, original


class MiniMaxH3ExtraConds(Conds):
    def test(self):
        model, original = self.models()

        for tags, keyframes, refs in (None, [], None), (self.tags, self.keyframes, self.refs):
            options = {"minimax_token_tags": tags, "minimax_keyframes": keyframes or None,
                       "minimax_refs": refs}

            expected = original.extra_conds(noise=self.pack, device=CPU, cross_attn=self.context,
                                            seed=7, latent_shapes=self.shapes, **options)

            self.payloads(model.extra_conds(self.context, tags, keyframes, self.shapes, 7, CPU,
                                            refs), expected)


class MiniMaxH3Forward(Conds):
    def test(self):
        for dtype, config in (torch.float32, {}), (torch.bfloat16, {"adaln_curve_grid": 8}):
            model, original = self.models(dtype, **config)

            conds = model.extra_conds(self.context, self.tags, self.keyframes, self.shapes, 7, CPU,
                                      self.refs)

            for sigma in 1.0, 0.3:
                value, = model(self.pack, torch.tensor(sigma * 1000), sample_sigmas=None, **conds)

                expected = helper.step(
                    original, self.pack, torch.tensor([sigma]), cross_attn=self.context, seed=7,
                    latent_shapes=self.shapes, minimax_token_tags=self.tags,
                    minimax_keyframes=self.keyframes, minimax_refs=self.refs)

                self.same(value, comfy.utils.pack_latents(expected)[0].float())

    def bench(self):
        model, _ = minimax_h3.load(self.save(), {}, CPU, torch.float32)

        conds = model.extra_conds(self.context, self.tags, [], self.shapes, 7, CPU)

        return torch.inference_mode()(
            lambda: model(self.pack, torch.tensor(700.0), sample_sigmas=None, **conds))


class MiniMaxH3LoraKeys(Model):
    def test(self):
        model, original = helper.models(minimax_h3, self.save())

        self.assertEqual(model.lora_keys(), helper.lora_keys(original))

    def bench(self):
        return minimax_h3.load(self.save(), {}, CPU, torch.float32)[0].lora_keys


class TextEncoderEncode(helper.Test):
    def test(self):
        clip, original = encoders(self, minimax_h3)

        def check(images=(), items=None):
            (cond, options), = original.encode_from_tokens_scheduled(original.tokenize(
                "a cat", images=list(images), minimax_ref_items=items))

            self.same(clip.encode("a cat", images, items),
                      (cond, options.get("minimax_token_tags")))

        check()

        image = helper.noise(1, 64, 64, 3).sigmoid()

        check([image, image])

        check(items=[{"type": "image", "data": image}, {"type": "audio"},
                     {"type": "video", "data": image.expand(4, -1, -1, -1),
                      "timestamps": [0.0, 0.5, 1.0, 1.5]}])


class Load(Model):
    def test(self):
        model, unexpected = minimax_h3.load(self.save(), {"a": 1}, CPU, torch.float32,
                                            compute_dtype=torch.bfloat16)

        self.assertEqual((unexpected, model.config.a, model.dtype), ([], 1, torch.bfloat16))
