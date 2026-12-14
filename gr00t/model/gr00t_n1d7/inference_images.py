"""Reuse deterministic evaluation replay plans without caching image pixels."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import warnings

import albumentations as A
import cv2
import numpy as np
import torch

from .image_augmentations import FractionalCenterCrop, LetterBoxPad


class EvalImageReplayCache:
    def __init__(self):
        self.key = None
        self.transform = None
        self._view_transforms = {}
        self._executor = None

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def __del__(self):
        self.close()

    def apply(self, transform, image_keys, images, masks=None):
        supported = (
            type(transform) is A.ReplayCompose
            and transform.p == 1.0
            and not getattr(transform, "mask_transforms", None)
            and all(
                type(operation) in (A.SmallestMaxSize, FractionalCenterCrop, LetterBoxPad)
                and operation.p == 1.0
                for operation in transform.transforms
            )
        )
        if not supported or masks is not None:
            return None
        if not image_keys or any(len(images[view]) == 0 for view in image_keys):
            return None
        if any(
            np.asarray(image).dtype != np.uint8 for view in image_keys for image in images[view]
        ):
            return None
        geometry = tuple(
            (view, tuple(np.asarray(image).shape for image in images[view])) for view in image_keys
        )
        key = (id(transform), repr(transform), geometry)
        if key != self.key:
            replay = transform(image=np.asarray(images[image_keys[0]][0]))["replay"]
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                self.transform = A.ReplayCompose._restore_for_replay(replay)
            self._view_transforms = {view: deepcopy(self.transform) for view in image_keys}
            self.key = key

        def process_view(view):
            transform = self._view_transforms[view]
            if len(images[view]) == 1:
                source = np.asarray(images[view][0])
                image = transform(force_apply=True, image=source)["image"]
                if np.shares_memory(image, source):
                    image = image.copy()
                return view, torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
            return view, torch.from_numpy(
                np.stack(
                    [
                        transform(force_apply=True, image=np.asarray(image))["image"]
                        for image in images[view]
                    ]
                )
            ).permute(0, 3, 1, 2)

        total_pixels = sum(
            np.asarray(image).shape[0] * np.asarray(image).shape[1]
            for view in image_keys
            for image in images[view]
        )
        if len(image_keys) > 1 and total_pixels >= 256 * 256 * 3:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=3, thread_name_prefix="gr00t-images"
                )
            return dict(self._executor.map(process_view, image_keys))
        return dict(map(process_view, image_keys))


class QwenImagePreprocessCache:
    """Exact uint8 normalization tables and patch packing for the CPU fast processor."""

    def __init__(self):
        self.key = None
        self.table = None
        self.output_table = None
        self.validated_shapes = None
        self.disabled = False

    def apply(self, processor, images, *, dtype=torch.float32):
        from transformers.image_utils import SizeDict, pil_torch_interpolation_mapping
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
        from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import (
            Qwen2VLImageProcessorFast,
        )

        if (
            type(processor) is not Qwen2VLImageProcessorFast
            or not images
            or dtype not in (torch.float32, torch.bfloat16)
        ):
            return None
        if getattr(processor, "do_center_crop", False) or any(
            not isinstance(image, torch.Tensor)
            or image.device.type != "cpu"
            or image.dtype != torch.uint8
            or image.ndim != 3
            or image.shape[0] != 3
            for image in images
        ):
            return None
        key = (
            id(processor),
            dtype,
            processor.do_resize,
            tuple(sorted(processor.size.items())),
            processor.resample,
            processor.do_rescale,
            processor.rescale_factor,
            processor.do_normalize,
            tuple(np.atleast_1d(processor.image_mean)),
            tuple(np.atleast_1d(processor.image_std)),
            processor.patch_size,
            processor.temporal_patch_size,
            processor.merge_size,
        )
        if key != self.key:
            ramp = torch.arange(256, dtype=torch.uint8).view(1, 1, 256).expand(3, 1, 256)
            table = processor.rescale_and_normalize(
                ramp,
                processor.do_rescale,
                processor.rescale_factor,
                processor.do_normalize,
                tuple(np.atleast_1d(processor.image_mean)),
                tuple(np.atleast_1d(processor.image_std)),
            )
            self.table = table.float().numpy()[:, 0]
            self.output_table = (
                torch.from_numpy(self.table).to(torch.bfloat16).view(torch.uint16).numpy()
                if dtype == torch.bfloat16
                else self.table
            )
            self.key = key
            self.validated_shapes = None
            self.disabled = table.dtype != torch.float32
        if self.disabled:
            return None

        groups = {}
        for index, image in enumerate(images):
            groups.setdefault(tuple(image.shape), []).append(index)
        packed = [None] * len(images)
        grids = [None] * len(images)
        patch, temporal, merge = (
            processor.patch_size,
            processor.temporal_patch_size,
            processor.merge_size,
        )
        for shape, indices in groups.items():
            batch = (
                images[indices[0]].unsqueeze(0)
                if len(indices) == 1
                else torch.from_numpy(np.stack([images[index].numpy() for index in indices]))
            )
            height, width = shape[-2:]
            if processor.do_resize:
                height, width = smart_resize(
                    height,
                    width,
                    factor=patch * merge,
                    min_pixels=processor.size["shortest_edge"],
                    max_pixels=processor.size["longest_edge"],
                )
                batch = processor.resize(
                    image=batch,
                    size=SizeDict(height=height, width=width),
                    interpolation=pil_torch_interpolation_mapping[processor.resample],
                )
            if height % (patch * merge) or width % (patch * merge):
                return None
            grid_h, grid_w = height // patch, width // patch
            patches = (
                batch.numpy()
                .reshape(
                    len(indices), 3, grid_h // merge, merge, patch, grid_w // merge, merge, patch
                )
                .transpose(0, 2, 5, 3, 6, 1, 4, 7)
                .reshape(len(indices), grid_h * grid_w, 3, patch, patch)
            )
            for local_index, index in enumerate(indices):
                packed[index] = patches[local_index]
                grids[index] = [1, grid_h, grid_w]

        count = sum(value.shape[0] for value in packed)
        pixels = np.empty(
            (count, 3, temporal, patch, patch),
            dtype=np.uint16 if dtype == torch.bfloat16 else np.float32,
        )
        offset = 0
        for patches in packed:
            end = offset + patches.shape[0]
            for channel in range(3):
                normalized = cv2.LUT(patches[:, channel], self.output_table[channel])
                pixels[offset:end, channel] = normalized[:, None]
            offset = end
        result = {
            "pixel_values": torch.from_numpy(pixels.reshape(count, -1)).view(dtype),
            "image_grid_thw": torch.tensor(grids, dtype=torch.int64),
        }
        shapes = tuple(tuple(image.shape) for image in images)
        if shapes != self.validated_shapes:
            reference = processor(images=images, return_tensors="pt")
            if any(
                not torch.equal(
                    value,
                    reference[name].to(dtype) if name == "pixel_values" else reference[name],
                )
                for name, value in result.items()
            ):
                self.disabled = True
                return None
            self.validated_shapes = shapes
        return result
