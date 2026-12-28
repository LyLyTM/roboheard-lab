"""roboheard-lab: exact-rational toy model of robot audio-visual
multi-speaker speech recognition (overlap, echo, occlusion, arrays,
streaming latency)."""

from .core import (  # noqa: F401
    active_distribution,
    aec_floor,
    array_noise_variance,
    attributed_error,
    attribution_accuracy,
    audio_error,
    expected_extra_speakers,
    fov_coverage,
    fusion_census,
    fusion_error,
    fusion_gain,
    hours_per_participant,
    latency_budget_frontier,
    occlusion_breakeven,
    overlap_probability,
    overlap_with_robot,
    session_minutes,
    speech_time_overlap_share,
    streaming_error,
    streaming_latency,
    visible_probability,
)

__version__ = "0.1.0"
