"""Native HNDL projection unions on a single VoxCPM2 waveform runtime."""
from particle_slider_merging.projections import routed_raw_provider

merge = routed_raw_provider("voxcpm-2", ("voxcpm2_native", "voxcpm2_native95"))
