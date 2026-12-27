"""3D Spatial acoustics, synthetic physical Room Impulse Responses, convolution reverb, and panning."""

from .acoustics import ROOM_PRESETS, apply_room_reverb, generate_room_ir
from .panner import apply_distance_attenuation, apply_doppler, spatialize_stereo

__all__ = [
    "ROOM_PRESETS",
    "apply_distance_attenuation",
    "apply_doppler",
    "apply_room_reverb",
    "generate_room_ir",
    "spatialize_stereo",
]
