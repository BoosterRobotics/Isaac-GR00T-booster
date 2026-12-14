from types import SimpleNamespace
from unittest.mock import MagicMock

import albumentations as A
from gr00t.model.gr00t_n1d7 import processing_gr00t_n1d7 as processing
from gr00t.model.gr00t_n1d7.image_augmentations import (
    FractionalCenterCrop,
    LetterBoxPad,
    apply_with_replay,
)
from gr00t.model.gr00t_n1d7.inference_images import EvalImageReplayCache, QwenImagePreprocessCache
import numpy as np
import pytest
import torch


class ImageProcessor:
    def __call__(self, *, images, return_tensors):
        return {
            "image_grid_thw": torch.tensor(
                [[1, image.shape[-2], image.shape[-1]] for image in images]
            ),
            "pixel_values": torch.cat([image.reshape(-1) for image in images]),
        }


class Processor:
    def __init__(self):
        self.tokenizer = SimpleNamespace(padding_side="left")
        self.image_processor = ImageProcessor()
        self.calls = 0

    def __call__(self, *, text, images, return_tensors, padding):
        self.calls += 1
        return {
            **self.image_processor(images=images, return_tensors=return_tensors),
            "input_ids": torch.tensor([[len(value)] for value in text]),
            "attention_mask": torch.ones(len(text), 1, dtype=torch.long),
        }


@pytest.fixture
def collator(monkeypatch):
    monkeypatch.setattr(processing, "Qwen3VLProcessor", Processor)
    instance = object.__new__(processing.Gr00tN1d7DataCollator)
    instance.processor = Processor()
    instance.enable_inference_cache()
    return instance


def test_text_cache_reprocesses_new_pixels_and_does_not_alias_tokens(collator):
    first = collator._process_vlm(["pick up"], [torch.zeros(3, 4, 4)])
    first["input_ids"].fill_(99)
    second = collator._process_vlm(["pick up"], [torch.ones(3, 4, 4)])
    assert collator.processor.calls == 1
    assert second["input_ids"].item() == 7
    assert torch.all(second["pixel_values"] == 1)
    second["input_ids"].fill_(88)
    third = collator._process_vlm(["pick up"], [torch.ones(3, 4, 4)])
    assert third["input_ids"].item() == 7


def test_prompt_shape_grid_and_disable_invalidate_text_cache(collator):
    collator._process_vlm(["pick up"], [torch.ones(3, 4, 4)])
    collator._process_vlm(["place"], [torch.ones(3, 4, 4)])
    collator._process_vlm(["place"], [torch.ones(3, 8, 4)])
    assert collator.processor.calls == 3
    collator.processor.image_processor = lambda **kwargs: {
        "image_grid_thw": torch.tensor([[1, 8, 8]]),
        "pixel_values": torch.ones(3, 8, 4),
    }
    collator._process_vlm(["place"], [torch.ones(3, 8, 4)])
    assert collator.processor.calls == 4
    collator.enable_inference_cache(False)
    collator._process_vlm(["place"], [torch.ones(3, 8, 4)])
    assert collator.processor.calls == 5


def test_non_qwen_processor_keeps_original_path(collator):
    collator.processor = MagicMock()
    collator._process_vlm(["pick up"], [torch.ones(3, 4, 4)])
    collator.processor.assert_called_once()


def test_collator_uses_exact_bf16_patch_results_and_resets_to_original_path(collator):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import (
        Qwen2VLImageProcessorFast,
    )

    collator.processor.image_processor = Qwen2VLImageProcessorFast(patch_size=16)
    collator.enable_inference_cache(dtype=torch.bfloat16)
    images = [torch.randint(256, (3, 256, 311), dtype=torch.uint8) for _ in range(3)]
    collator._process_vlm(["pick up"], images)
    for iteration in range(2):
        images[0].fill_(iteration * 255)
        actual = collator._process_vlm(["pick up"], images)
        reference = collator.processor.image_processor(images=images, return_tensors="pt")
        assert torch.equal(actual["pixel_values"], reference["pixel_values"].to(torch.bfloat16))
        assert actual["pixel_values"].dtype == torch.bfloat16
        assert collator.last_image_preprocess_mode == "uint8_lut_bf16"
    collator.enable_inference_cache(False)
    actual = collator._process_vlm(["pick up"], images)
    assert actual["pixel_values"].dtype == torch.float32
    assert collator.last_image_preprocess_mode == "original"


def test_chat_template_cache_is_inference_only():
    processor = object.__new__(processing.Gr00tN1d7Processor)
    processor.processor = MagicMock()
    processor.state_action_processor = MagicMock()
    processor.processor.apply_chat_template.return_value = "rendered"
    processor.inference_cache_enabled = True
    processor.eval()
    for _ in range(2):
        processor._apply_vlm_processing(torch.ones(3, 3, 4, 4), "pick up")
    assert processor.processor.apply_chat_template.call_count == 1
    processor._apply_vlm_processing(torch.ones(3, 3, 4, 4), "place")
    processor._apply_vlm_processing(torch.ones(2, 3, 4, 4), "place")
    assert processor.processor.apply_chat_template.call_count == 3
    processor.train()
    processor._apply_vlm_processing(torch.ones(2, 3, 4, 4), "place")
    assert processor.processor.apply_chat_template.call_count == 4


@pytest.mark.parametrize("letterbox", [False, True])
def test_eval_image_plan_matches_original_replay_for_mixed_sizes_and_new_pixels(letterbox):
    operations = [LetterBoxPad()] if letterbox else []
    transform = A.ReplayCompose(
        [
            *operations,
            A.SmallestMaxSize(max_size=256),
            FractionalCenterCrop(0.95),
            A.SmallestMaxSize(max_size=256),
        ]
    )
    cache = EvalImageReplayCache()
    generator = np.random.default_rng(42)
    keys = ("ego_view", "wrist_left", "wrist_right")
    first_plan = None
    for iteration in range(3):
        images = {
            view: generator.integers(0, 256, size=(2, *shape, 3), dtype=np.uint8)
            for view, shape in zip(keys, ((448, 544), (508, 676), (508, 676)))
        }
        if iteration == 2:
            images["ego_view"] = images["ego_view"][:, :400, :500]
        replay = None
        expected = {}
        for view in keys:
            tensors, replay = apply_with_replay(transform, images[view], replay=replay)
            expected[view] = torch.stack(tensors)
        actual = cache.apply(transform, keys, images)
        for view in keys:
            assert torch.equal(expected[view], actual[view])
        if iteration == 0:
            first_plan = cache.transform
        elif iteration == 1:
            assert cache.transform is first_plan
        else:
            assert cache.transform is not first_plan
    assert cache._executor is not None
    cache.close()
    assert cache._executor is None


def test_eval_image_cache_falls_back_for_random_transforms_masks_and_plain_compose():
    cache = EvalImageReplayCache()
    images = {"ego": [np.zeros((12, 16, 3), dtype=np.uint8)]}
    assert cache.apply(A.ReplayCompose([A.RandomCrop(8, 8)]), ["ego"], images) is None
    assert cache.apply(A.Compose([A.SmallestMaxSize(8)]), ["ego"], images) is None
    assert cache.apply(A.ReplayCompose([A.SmallestMaxSize(8)]), ["ego"], images, masks={}) is None


@pytest.mark.parametrize("temporal", [1, 2, 3])
@pytest.mark.parametrize("normalization", [([0.5] * 3, [0.5] * 3), ([0.48, 0.45, 0.4], [0.27] * 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_patch_lookup_matches_real_processor_exactly_for_new_pixels_and_mixed_sizes(
    temporal, normalization, dtype
):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import (
        Qwen2VLImageProcessorFast,
    )

    mean, std = normalization
    processor = Qwen2VLImageProcessorFast(
        patch_size=16,
        temporal_patch_size=temporal,
        image_mean=mean,
        image_std=std,
        size={"shortest_edge": 1024, "longest_edge": 65536},
    )
    cache = QwenImagePreprocessCache()
    for shapes in ([(3, 64, 64)] * 3, [(3, 80, 112), (3, 96, 64)], [(3, 80, 112)]):
        for _ in range(2):
            images = [
                torch.randint(256, (shape[1], shape[2], 3), dtype=torch.uint8).permute(2, 0, 1)
                for shape in shapes
            ]
            expected = processor(images=images, return_tensors="pt")
            actual = cache.apply(processor, images, dtype=dtype)
            assert actual is not None
            assert all(
                torch.equal(actual[name], value.to(dtype) if name == "pixel_values" else value)
                for name, value in expected.items()
            )
            assert actual["pixel_values"].dtype == dtype


def test_single_frame_replay_skips_stack_without_aliasing_observation(monkeypatch):
    cache = EvalImageReplayCache()
    transform = A.ReplayCompose([A.SmallestMaxSize(max_size=32)])
    image = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
    expected = image.copy()
    monkeypatch.setattr(np, "stack", MagicMock(side_effect=AssertionError("redundant stack")))
    first = cache.apply(transform, ["ego"], {"ego": [image]})["ego"]
    second = cache.apply(transform, ["ego"], {"ego": [image]})["ego"]
    assert torch.equal(first[0], torch.from_numpy(expected).permute(2, 0, 1))
    second.zero_()
    assert np.array_equal(image, expected)
    assert first.any()


@pytest.mark.parametrize("dtype", [None, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("numpy_input", [False, True])
def test_single_sample_collation_skips_numpy_stack_and_owns_results(
    collator, monkeypatch, dtype, numpy_input
):
    collator.enable_inference_cache(dtype=dtype)
    state = torch.arange(12, dtype=torch.float32).reshape(1, 12)
    mask = torch.ones(40, dtype=torch.float32)
    embodiment = torch.tensor(31, dtype=torch.int32)
    feature = {"state": state, "action_mask": mask, "embodiment_id": embodiment}
    if numpy_input:
        feature = {key: value.numpy() for key, value in feature.items()}
    monkeypatch.setattr(np, "stack", MagicMock(side_effect=AssertionError("redundant stack")))
    first = collator([feature])["inputs"]
    second = collator([feature])["inputs"]
    for key, value in first.items():
        expected = torch.as_tensor(feature[key]).unsqueeze(0)
        if torch.is_floating_point(expected) and dtype is not None:
            expected = expected.to(dtype)
        assert torch.equal(value, expected)
        assert value.dtype == expected.dtype
        second[key].zero_()
        assert torch.equal(value, expected)
    assert state.sum() > 0
    assert mask.sum() == 40
    assert embodiment.item() == 31


def test_single_sample_collation_preserves_negative_stride_numpy_inputs(collator):
    state = np.arange(12, dtype=np.float32).reshape(1, 12)[:, ::-1]
    collator.enable_inference_cache(dtype=torch.bfloat16)
    result = collator([{"state": state}])["inputs"]["state"]
    assert torch.equal(result, torch.from_numpy(np.stack([state])).to(torch.bfloat16))


def test_batched_collation_keeps_original_stack_and_integer_dtypes(collator):
    collator.enable_inference_cache(dtype=torch.bfloat16)
    features = [
        {"state": torch.full((1, 12), float(index)), "embodiment_id": torch.tensor(index)}
        for index in range(2)
    ]
    result = collator(features)["inputs"]
    assert result["state"].dtype == torch.float32
    assert result["state"].shape == (2, 1, 12)
    assert torch.equal(result["embodiment_id"], torch.tensor([0, 1]))
    assert result["embodiment_id"].dtype == torch.int64


@pytest.mark.parametrize("resize", [False, True])
def test_patch_lookup_revalidates_dtype_and_configuration_without_touching_old_outputs(resize):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import (
        Qwen2VLImageProcessorFast,
    )

    processor = Qwen2VLImageProcessorFast(patch_size=16, do_resize=resize)
    cache = QwenImagePreprocessCache()
    images = [torch.randint(256, (3, 256, 320), dtype=torch.uint8)]
    first = cache.apply(processor, images)
    expected = first["pixel_values"].clone()
    for dtype in (torch.bfloat16, torch.float32, torch.bfloat16):
        result = cache.apply(processor, images, dtype=dtype)
        reference = processor(images=images, return_tensors="pt")
        assert torch.equal(result["pixel_values"], reference["pixel_values"].to(dtype))
        assert torch.equal(result["image_grid_thw"], reference["image_grid_thw"])
        assert result["pixel_values"].dtype == dtype
        assert torch.equal(first["pixel_values"], expected)


def test_bf16_patch_packing_skips_single_image_stack_and_does_not_reuse_outputs(monkeypatch):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import (
        Qwen2VLImageProcessorFast,
    )

    processor = Qwen2VLImageProcessorFast(patch_size=16)
    cache = QwenImagePreprocessCache()
    image = torch.randint(256, (3, 256, 320), dtype=torch.uint8)
    first = cache.apply(processor, [image], dtype=torch.bfloat16)
    expected = first["pixel_values"].clone()
    monkeypatch.setattr(np, "stack", MagicMock(side_effect=AssertionError("redundant stack")))
    second = cache.apply(processor, [torch.zeros_like(image)], dtype=torch.bfloat16)
    assert torch.equal(first["pixel_values"], expected)
    assert not torch.equal(second["pixel_values"], expected)
    assert first["pixel_values"].data_ptr() != second["pixel_values"].data_ptr()
    assert first["pixel_values"].element_size() == 2
    assert cache.apply(processor, [image], dtype=torch.float16) is None


def test_patch_lookup_revalidates_configuration_and_falls_back_on_mismatch(monkeypatch):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import (
        Qwen2VLImageProcessorFast,
    )

    processor = Qwen2VLImageProcessorFast(patch_size=16)
    cache = QwenImagePreprocessCache()
    images = [torch.arange(256, dtype=torch.uint8).repeat(3, 32, 1)]
    assert cache.apply(processor, images) is not None
    table = cache.table
    processor.image_mean = [0.5] * 3
    actual = cache.apply(processor, images)
    assert cache.table is not table
    assert torch.equal(actual["pixel_values"], processor(images=images)["pixel_values"])
    assert cache.apply(processor, [images[0].float()]) is None
    assert cache.apply(SimpleNamespace(), images) is None
    cache.validated_shapes = None
    original = processor.preprocess

    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        result["pixel_values"] += 1
        return result

    monkeypatch.setattr(processor, "preprocess", changed)
    assert cache.apply(processor, images) is None
    assert cache.disabled


def test_inference_frames_keep_time_then_camera_order_without_batch_stack(monkeypatch):
    processor = object.__new__(processing.Gr00tN1d7Processor)
    processor.use_albumentations = True
    processor.training = False
    processor.inference_cache_enabled = True
    keys = ["ego", "wrist"]
    frames = {
        "ego": torch.stack([torch.full((3, 4, 4), value, dtype=torch.uint8) for value in (1, 3)]),
        "wrist": torch.stack([torch.full((3, 4, 4), value, dtype=torch.uint8) for value in (2, 4)]),
    }
    processor._inference_image_cache = SimpleNamespace(apply=lambda *args: frames)
    processor._apply_vlm_processing = lambda images, language: images
    monkeypatch.setattr(torch, "stack", MagicMock(side_effect=AssertionError("redundant stack")))
    actual = processor._get_vlm_inputs(keys, {}, None, None, "pick up")
    assert [image[0, 0, 0].item() for image in actual] == [1, 2, 3, 4]
