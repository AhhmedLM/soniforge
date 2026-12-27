"""CineForge <-> SoniForge timeline spotting and synchronization bridge."""

from .cineforge_sync import spot_from_cineforge, spot_from_pose_map, spot_from_shot

__all__ = [
    "spot_from_cineforge",
    "spot_from_pose_map",
    "spot_from_shot",
]
