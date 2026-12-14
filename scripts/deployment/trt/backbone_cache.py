"""A bounded cache for token-dependent TRT backbone metadata, never image features."""

from functools import partial

import torch
from transformers.feature_extraction_utils import BatchFeature


class BackboneMetadataCache:
    def __init__(self):
        self.tokens = None
        self.metadata = None
        self.signature = None
        self.ready = False
        self.hits = 0
        self.misses = 0

    def prepare(self, inputs):
        values = tuple(
            inputs.get(name) for name in ("input_ids", "attention_mask", "image_grid_thw")
        )
        self.ready = all(
            isinstance(value, torch.Tensor) and value.device.type == "cpu" for value in values
        )
        if not self.ready:
            self.metadata = None
            self.tokens = None
            return
        if self.tokens is None or any(
            previous.dtype != current.dtype or not torch.equal(previous, current)
            for previous, current in zip(self.tokens, values)
        ):
            self.tokens = tuple(value.clone() for value in values)
            self.metadata = None
            self.signature = None

    def get(self, signature):
        if self.ready and self.metadata is not None and signature == self.signature:
            self.hits += 1
            return self.metadata
        self.misses += 1
        return None

    def put(self, signature, metadata):
        if self.ready:
            self.signature = signature
            self.metadata = metadata

    def clear(self):
        self.tokens = None
        self.metadata = None
        self.signature = None
        self.ready = False


def _prepare_cached_backbone_inputs(backbone, inputs):
    prepared = backbone._trt_original_prepare_input(inputs)
    prepared = BatchFeature(
        {
            name: prepared[name]
            for name in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
        }
    )
    backbone._trt_metadata_cache.prepare(prepared)
    return prepared


def enable_backbone_metadata_cache(backbone):
    if not hasattr(backbone, "_trt_original_prepare_input"):
        backbone._trt_original_prepare_input = backbone.prepare_input
    backbone._trt_metadata_cache = BackboneMetadataCache()
    backbone.prepare_input = partial(_prepare_cached_backbone_inputs, backbone)
