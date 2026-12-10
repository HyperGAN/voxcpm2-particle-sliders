"""Paired training on native VoxCPM2 waveforms.

Fresh fits train the joint2 winner (``voxcpm2_paired.joint2``); archived
cycle28 (anima-2b-v2) RAWs and FULL packets replay through ``factory``.
"""

PROFILE = "anima-2b-v2"
PROTOCOL = "voxcpm2-native48k-cycle28-paired-raw-v1"
JOINT2_PROFILE = "particle-joint2-r16-v1"
JOINT2_PROTOCOL = "voxcpm2-native48k-joint2-paired-raw-v1"
