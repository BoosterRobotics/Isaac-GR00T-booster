"""CPU-only validation of the fixed visual input contract of a TensorRT engine."""

TRT_IMAGE_LAYOUT_HINT = (
    "Keep the checkpoint's image preprocessing and --shared-camera-crop setting unchanged. "
    "For managed online builds, set --trt-image-size HEIGHT WIDTH to the decoded camera RGB "
    "size (not image_target_size), then restart the server to rebuild and verify the cache. "
    "Manual synthetic builds use --synthetic-image-size HEIGHT WIDTH and also require "
    "re-export, rebuild, and verification. For mixed camera sizes, use "
    "--trt-build-on-first-observation, or pass --synthetic-image-sizes-json with every "
    "camera's [height, width] to manual export and verification. "
    "Do not force-resize images just to fit an old engine."
)


class TensorRTImageLayoutError(ValueError):
    """The processed observation cannot use the engine's export-time vision layout."""


def assert_vit_input_shape_matches(expected_shape, runtime_shape, *, source="ViT TRT forward"):
    """Reject static input mismatches before setting a TensorRT execution-context shape."""
    expected = tuple(int(size) for size in expected_shape)
    actual = tuple(int(size) for size in runtime_shape)
    if len(expected) != len(actual) or any(
        baked >= 0 and baked != current for baked, current in zip(expected, actual)
    ):
        raise TensorRTImageLayoutError(
            f"{source}: pixel_values shape mismatch: engine expects {expected}, "
            f"but preprocessing produced {actual}. Check camera aspect ratios, view/history "
            f"counts, and batch size. {TRT_IMAGE_LAYOUT_HINT}"
        )
