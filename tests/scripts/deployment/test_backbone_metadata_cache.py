from scripts.deployment.trt.backbone_cache import BackboneMetadataCache
import torch


def inputs():
    return {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.ones(1, 3, dtype=torch.long),
        "image_grid_thw": torch.tensor([[1, 4, 4]]),
        "pixel_values": torch.rand(16, 8),
    }


def test_metadata_cache_ignores_pixels_but_invalidates_tokens_mask_grid_and_device():
    cache = BackboneMetadataCache()
    batch = inputs()
    signature = ("cuda:0", torch.bfloat16)
    cache.prepare(batch)
    assert cache.get(signature) is None
    metadata = {"position_ids": torch.arange(3)}
    cache.put(signature, metadata)
    batch["pixel_values"] = torch.rand(16, 8)
    cache.prepare(batch)
    assert cache.get(signature) is metadata
    assert cache.get(("cuda:1", torch.bfloat16)) is None
    for name in ("input_ids", "attention_mask", "image_grid_thw"):
        batch[name].view(-1)[0] += 1
        cache.prepare(batch)
        assert cache.get(signature) is None
        cache.put(signature, metadata)
    assert cache.hits == 1


def test_unknown_metadata_disables_cache():
    cache = BackboneMetadataCache()
    batch = inputs()
    cache.prepare(batch)
    cache.put("signature", {})
    batch.pop("image_grid_thw")
    cache.prepare(batch)
    assert cache.get("signature") is None
