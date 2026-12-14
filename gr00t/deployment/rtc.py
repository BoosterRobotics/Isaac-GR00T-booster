"""RTC initialization shared by action-head denoising loops and tests."""

import torch


def initialize_rtc_actions(actions, action_input, options=None):
    """Initialize the previous-action prefix and optional runtime overlap ramp."""
    velocity_strength = torch.ones_like(actions)
    if "action" not in action_input:
        return actions, velocity_strength
    required = ("action_horizon", "rtc_overlap_steps", "rtc_frozen_steps", "rtc_ramp_rate")
    if options is None or any(key not in options for key in required):
        raise ValueError(f"RTC requires options {required}")
    horizon = options["action_horizon"]
    overlap = options["rtc_overlap_steps"]
    frozen = options["rtc_frozen_steps"]
    previous = action_input["action"]
    if not 0 <= frozen <= overlap <= horizon <= actions.shape[1]:
        raise ValueError("RTC requires 0 <= frozen <= overlap <= action_horizon <= model horizon")
    if previous.shape != actions.shape:
        raise ValueError("RTC previous action must match the padded model action shape")
    actions = actions.clone()
    actions[:, :overlap] = previous[:, horizon - overlap : horizon].to(actions)
    if options.get("rtc_apply_ramp", True):
        velocity_strength[:, :frozen] = 0.0
        ramp = torch.linspace(0.0, 1.0, overlap - frozen + 2, device=actions.device)
        ramp = 1 - torch.exp(-options["rtc_ramp_rate"] * ramp)
        ramp = ramp / ramp[-1].clamp_min(1e-8)
        velocity_strength[:, frozen:overlap] = ramp[None, 1:-1, None]
    else:
        velocity_strength[:, :overlap] = 0.0
    return actions, velocity_strength
