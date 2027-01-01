"""EEG data pipeline: records -> 5 s windows -> patches / coords / valid.

A record is a ``(channels, time)`` tensor plus channel names and a sampling
rate.  Coordinates are resolved from a 10-20 table (or supplied explicitly),
normalised to a common head radius of 9 cm, and expanded to one ``(x, y, z, t)``
vector per patch token.

Preprocessing is deliberately lightweight and torch-only: an FFT band-pass /
notch, optional average reference, linear resampling to 256 Hz (the signal is
already band-limited), and per-channel z-scoring.  For a production corpus,
pre-shard the preprocessed records and keep this module as the windowing /
collation layer.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

__all__ = [
    "HEAD_RADIUS_M",
    "CHANNEL_3D_POSITIONS",
    "EEGRecord",
    "is_bipolar_montage",
    "coords_from_names",
    "canonicalize_coords",
    "fft_filter",
    "resample_signal",
    "preprocess_record",
    "window_record",
    "EEGAugment",
    "EEGWindowDataset",
    "EEGCollator",
    "split_by_subject",
    "build_dataloader",
    "load_edf",
    "resolve_pin_memory",
]

HEAD_RADIUS_M = 0.09

# Standard 10-20 / 10-10 / key 10-05 scalp electrode positions on a common
# sphere (x right, y anterior/frontal, z superior/up).  All 19 original 10-20
# coordinates are preserved verbatim; bilateral pairs share exact +/-x symmetry.
CHANNEL_3D_POSITIONS = {
    # Nasion / Prefrontal
    "Nz": (0.0, 0.870, -0.220),
    "Fp1": (-0.291, 0.831, -0.025),
    "Fpz": (0.0, 0.860, -0.025),
    "Fp2": (0.291, 0.831, -0.025),
    # Anterior Frontal (10-10 / 10-05)
    "AF9": (-0.540, 0.690, -0.210),
    "AF7": (-0.535, 0.698, -0.025),
    "AF5": (-0.435, 0.720, 0.140),
    "AF3": (-0.335, 0.742, 0.255),
    "AF1": (-0.170, 0.768, 0.305),
    "AFz": (0.0, 0.785, 0.320),
    "AF2": (0.170, 0.768, 0.305),
    "AF4": (0.335, 0.742, 0.255),
    "AF6": (0.435, 0.720, 0.140),
    "AF8": (0.535, 0.698, -0.025),
    "AF10": (0.540, 0.690, -0.210),
    # Frontal
    "F9": (-0.700, 0.540, -0.210),
    "F7": (-0.711, 0.553, -0.025),
    "F5": (-0.610, 0.600, 0.235),
    "F3": (-0.424, 0.642, 0.426),
    "F1": (-0.215, 0.695, 0.505),
    "Fz": (0.0, 0.734, 0.537),
    "F2": (0.215, 0.695, 0.505),
    "F4": (0.424, 0.642, 0.426),
    "F6": (0.610, 0.600, 0.235),
    "F8": (0.711, 0.553, -0.025),
    "F10": (0.700, 0.540, -0.210),
    # Fronto-Temporal / Fronto-Central
    "FT9": (-0.805, 0.295, -0.210),
    "FT7": (-0.800, 0.295, -0.025),
    "FC5": (-0.725, 0.310, 0.285),
    "FC3": (-0.545, 0.330, 0.485),
    "FC1": (-0.285, 0.350, 0.630),
    "FCz": (0.0, 0.365, 0.675),
    "FC2": (0.285, 0.350, 0.630),
    "FC4": (0.545, 0.330, 0.485),
    "FC6": (0.725, 0.310, 0.285),
    "FT8": (0.800, 0.295, -0.025),
    "FT10": (0.805, 0.295, -0.210),
    # Temporal / Central
    "T9": (-0.835, 0.0, -0.210),
    "T3": (-0.831, 0.0, -0.025),
    "C5": (-0.780, 0.0, 0.260),
    "C3": (-0.664, 0.0, 0.426),
    "C1": (-0.340, 0.0, 0.665),
    "Cz": (0.0, 0.0, 0.734),
    "C2": (0.340, 0.0, 0.665),
    "C4": (0.664, 0.0, 0.426),
    "C6": (0.780, 0.0, 0.260),
    "T4": (0.831, 0.0, -0.025),
    "T10": (0.835, 0.0, -0.210),
    # Temporo-Parietal / Centro-Parietal
    "TP9": (-0.805, -0.295, -0.210),
    "TP7": (-0.800, -0.295, -0.025),
    "CP5": (-0.725, -0.310, 0.285),
    "CP3": (-0.545, -0.330, 0.485),
    "CP1": (-0.285, -0.350, 0.630),
    "CPz": (0.0, -0.365, 0.675),
    "CP2": (0.285, -0.350, 0.630),
    "CP4": (0.545, -0.330, 0.485),
    "CP6": (0.725, -0.310, 0.285),
    "TP8": (0.800, -0.295, -0.025),
    "TP10": (0.805, -0.295, -0.210),
    # Parietal
    "P9": (-0.700, -0.540, -0.210),
    "T5": (-0.711, -0.553, -0.025),
    "P5": (-0.610, -0.600, 0.235),
    "P3": (-0.424, -0.642, 0.426),
    "P1": (-0.215, -0.695, 0.505),
    "Pz": (0.0, -0.734, 0.537),
    "P2": (0.215, -0.695, 0.505),
    "P4": (0.424, -0.642, 0.426),
    "P6": (0.610, -0.600, 0.235),
    "T6": (0.711, -0.553, -0.025),
    "P10": (0.700, -0.540, -0.210),
    # Parieto-Occipital (10-10 / 10-05)
    "PO9": (-0.540, -0.690, -0.210),
    "PO7": (-0.535, -0.698, -0.025),
    "PO5": (-0.435, -0.720, 0.140),
    "PO3": (-0.335, -0.742, 0.255),
    "PO1": (-0.170, -0.768, 0.305),
    "POz": (0.0, -0.785, 0.320),
    "PO2": (0.170, -0.768, 0.305),
    "PO4": (0.335, -0.742, 0.255),
    "PO6": (0.435, -0.720, 0.140),
    "PO8": (0.535, -0.698, -0.025),
    "PO10": (0.540, -0.690, -0.210),
    # Occipital / Inion / Mastoids
    "O1": (-0.291, -0.831, -0.025),
    "Oz": (0.0, -0.860, -0.025),
    "O2": (0.291, -0.831, -0.025),
    "I1": (-0.285, -0.820, -0.210),
    "Iz": (0.0, -0.855, -0.210),
    "I2": (0.285, -0.820, -0.210),
    "A1": (-0.855, -0.050, -0.260),
    "A2": (0.855, -0.050, -0.260),
    # --- 10-05 extension (249 entries, generated 2026-12-23) ---
    # Method: MNE standard_1005 relative geometry + inverse-distance-weighted
    # interpolation of this table's own anchor positions (k=6, angular weights);
    # bilateral pairs exact +/-x symmetrised, midline x=0. Generator:
    # eeg_work/gen_1005_extension.py. Existing entries unchanged.
    "AF10h": (0.542, 0.677, -0.085),
    "AF1h": (-0.088, 0.773, 0.301),
    "AF2h": (0.088, 0.773, 0.301),
    "AF3h": (-0.257, 0.753, 0.264),
    "AF4h": (0.257, 0.753, 0.264),
    "AF5h": (-0.377, 0.736, 0.176),
    "AF6h": (0.377, 0.736, 0.176),
    "AF7h": (-0.476, 0.708, 0.070),
    "AF8h": (0.476, 0.708, 0.070),
    "AF9h": (-0.542, 0.677, -0.085),
    "AFF1": (-0.192, 0.730, 0.390),
    "AFF10": (0.629, 0.595, -0.177),
    "AFF10h": (0.616, 0.614, -0.093),
    "AFF1h": (-0.095, 0.749, 0.386),
    "AFF2": (0.192, 0.730, 0.390),
    "AFF2h": (0.095, 0.749, 0.386),
    "AFF3": (-0.367, 0.696, 0.317),
    "AFF3h": (-0.275, 0.720, 0.345),
    "AFF4": (0.367, 0.696, 0.317),
    "AFF4h": (0.275, 0.720, 0.345),
    "AFF5": (-0.508, 0.666, 0.165),
    "AFF5h": (-0.432, 0.689, 0.236),
    "AFF6": (0.508, 0.666, 0.165),
    "AFF6h": (0.432, 0.689, 0.236),
    "AFF7": (-0.598, 0.634, -0.004),
    "AFF7h": (-0.533, 0.668, 0.080),
    "AFF8": (0.598, 0.634, -0.004),
    "AFF8h": (0.533, 0.668, 0.080),
    "AFF9": (-0.629, 0.595, -0.177),
    "AFF9h": (-0.616, 0.614, -0.093),
    "AFFz": (0.000, 0.748, 0.410),
    "AFp1": (-0.172, 0.791, 0.168),
    "AFp10": (0.529, 0.687, -0.135),
    "AFp10h": (0.498, 0.704, -0.062),
    "AFp1h": (-0.085, 0.798, 0.186),
    "AFp2": (0.172, 0.791, 0.168),
    "AFp2h": (0.085, 0.798, 0.186),
    "AFp3": (-0.242, 0.790, 0.122),
    "AFp3h": (-0.205, 0.790, 0.147),
    "AFp4": (0.242, 0.790, 0.122),
    "AFp4h": (0.205, 0.790, 0.147),
    "AFp5": (-0.320, 0.789, 0.050),
    "AFp5h": (-0.302, 0.789, 0.068),
    "AFp6": (0.320, 0.789, 0.050),
    "AFp6h": (0.302, 0.789, 0.068),
    "AFp7": (-0.401, 0.751, 0.030),
    "AFp7h": (-0.348, 0.774, 0.057),
    "AFp8": (0.401, 0.751, 0.030),
    "AFp8h": (0.348, 0.774, 0.057),
    "AFp9": (-0.529, 0.687, -0.135),
    "AFp9h": (-0.498, 0.704, -0.062),
    "AFpz": (0.000, 0.791, 0.216),
    "C1h": (-0.158, -0.004, 0.684),
    "C2h": (0.158, -0.004, 0.684),
    "C3h": (-0.467, -0.005, 0.552),
    "C4h": (0.467, -0.005, 0.552),
    "C5h": (-0.689, -0.003, 0.360),
    "C6h": (0.689, -0.003, 0.360),
    "CCP1": (-0.307, -0.179, 0.626),
    "CCP1h": (-0.150, -0.244, 0.658),
    "CCP2": (0.307, -0.179, 0.626),
    "CCP2h": (0.150, -0.244, 0.658),
    "CCP3": (-0.580, -0.168, 0.459),
    "CCP3h": (-0.441, -0.234, 0.541),
    "CCP4": (0.580, -0.168, 0.459),
    "CCP4h": (0.441, -0.234, 0.541),
    "CCP5": (-0.738, -0.159, 0.258),
    "CCP5h": (-0.658, -0.219, 0.360),
    "CCP6": (0.738, -0.159, 0.258),
    "CCP6h": (0.658, -0.219, 0.360),
    "CCPz": (0.000, -0.182, 0.685),
    "CP1h": (-0.140, -0.362, 0.637),
    "CP2h": (0.140, -0.362, 0.637),
    "CP3h": (-0.410, -0.345, 0.540),
    "CP4h": (0.410, -0.345, 0.540),
    "CP5h": (-0.625, -0.324, 0.368),
    "CP6h": (0.625, -0.324, 0.368),
    "CPP1": (-0.244, -0.527, 0.553),
    "CPP1h": (-0.121, -0.560, 0.569),
    "CPP2": (0.244, -0.527, 0.553),
    "CPP2h": (0.121, -0.560, 0.569),
    "CPP3": (-0.470, -0.494, 0.442),
    "CPP3h": (-0.354, -0.532, 0.496),
    "CPP4": (0.470, -0.494, 0.442),
    "CPP4h": (0.354, -0.532, 0.496),
    "CPP5": (-0.643, -0.482, 0.241),
    "CPP5h": (-0.538, -0.510, 0.354),
    "CPP6": (0.643, -0.482, 0.241),
    "CPP6h": (0.538, -0.510, 0.354),
    "CPPz": (0.000, -0.545, 0.590),
    "F10h": (0.692, 0.524, -0.124),
    "F1h": (-0.109, 0.677, 0.507),
    "F2h": (0.109, 0.677, 0.507),
    "F3h": (-0.322, 0.638, 0.449),
    "F4h": (0.322, 0.638, 0.449),
    "F5h": (-0.510, 0.599, 0.315),
    "F6h": (0.510, 0.599, 0.315),
    "F7h": (-0.643, 0.562, 0.097),
    "F8h": (0.643, 0.562, 0.097),
    "F9h": (-0.692, 0.524, -0.124),
    "FC1h": (-0.140, 0.359, 0.638),
    "FC2h": (0.140, 0.359, 0.638),
    "FC3h": (-0.410, 0.344, 0.540),
    "FC4h": (0.410, 0.344, 0.540),
    "FC5h": (-0.628, 0.322, 0.367),
    "FC6h": (0.628, 0.322, 0.367),
    "FCC1": (-0.306, 0.177, 0.626),
    "FCC1h": (-0.137, 0.171, 0.670),
    "FCC2": (0.306, 0.177, 0.626),
    "FCC2h": (0.137, 0.171, 0.670),
    "FCC3": (-0.580, 0.166, 0.458),
    "FCC3h": (-0.432, 0.194, 0.551),
    "FCC4": (0.580, 0.166, 0.458),
    "FCC4h": (0.432, 0.194, 0.551),
    "FCC5": (-0.738, 0.159, 0.258),
    "FCC5h": (-0.678, 0.159, 0.351),
    "FCC6": (0.738, 0.159, 0.258),
    "FCC6h": (0.678, 0.159, 0.351),
    "FCCz": (0.000, 0.180, 0.685),
    "FFC1": (-0.243, 0.529, 0.552),
    "FFC1h": (-0.121, 0.556, 0.571),
    "FFC2": (0.243, 0.529, 0.552),
    "FFC2h": (0.121, 0.556, 0.571),
    "FFC3": (-0.470, 0.498, 0.439),
    "FFC3h": (-0.353, 0.537, 0.494),
    "FFC4": (0.470, 0.498, 0.439),
    "FFC4h": (0.353, 0.537, 0.494),
    "FFC5": (-0.647, 0.466, 0.242),
    "FFC5h": (-0.558, 0.501, 0.341),
    "FFC6": (0.647, 0.466, 0.242),
    "FFC6h": (0.558, 0.501, 0.341),
    "FFCz": (0.000, 0.543, 0.590),
    "FFT10": (0.745, 0.410, -0.185),
    "FFT10h": (0.746, 0.408, -0.136),
    "FFT7": (-0.740, 0.431, -0.009),
    "FFT7h": (-0.679, 0.485, 0.110),
    "FFT8": (0.740, 0.431, -0.009),
    "FFT8h": (0.679, 0.485, 0.110),
    "FFT9": (-0.745, 0.410, -0.185),
    "FFT9h": (-0.746, 0.408, -0.136),
    "FT10h": (0.800, 0.237, -0.128),
    "FT7h": (-0.753, 0.308, 0.097),
    "FT8h": (0.753, 0.308, 0.097),
    "FT9h": (-0.800, 0.237, -0.128),
    "FTT10": (0.825, 0.113, -0.190),
    "FTT10h": (0.824, 0.104, -0.122),
    "FTT7": (-0.815, 0.119, -0.031),
    "FTT7h": (-0.787, 0.154, 0.088),
    "FTT8": (0.815, 0.119, -0.031),
    "FTT8h": (0.787, 0.154, 0.088),
    "FTT9": (-0.825, 0.113, -0.190),
    "FTT9h": (-0.824, 0.104, -0.122),
    "Fp1h": (-0.180, 0.816, 0.060),
    "Fp2h": (0.180, 0.816, 0.060),
    "I1h": (-0.143, -0.829, -0.183),
    "I2h": (0.143, -0.829, -0.183),
    "O1h": (-0.173, -0.823, 0.021),
    "O2h": (0.173, -0.823, 0.021),
    "OI1": (-0.277, -0.806, -0.120),
    "OI1h": (-0.141, -0.831, -0.107),
    "OI2": (0.277, -0.806, -0.120),
    "OI2h": (0.141, -0.831, -0.107),
    "OIz": (0.000, -0.845, -0.113),
    "P10h": (0.683, -0.555, -0.094),
    "P1h": (-0.109, -0.673, 0.510),
    "P2h": (0.109, -0.673, 0.510),
    "P3h": (-0.322, -0.635, 0.450),
    "P4h": (0.322, -0.635, 0.450),
    "P5h": (-0.509, -0.597, 0.315),
    "P6h": (0.509, -0.597, 0.315),
    "P7h": (-0.648, -0.576, 0.075),
    "P8h": (0.648, -0.576, 0.075),
    "P9h": (-0.683, -0.555, -0.094),
    "PO10h": (0.520, -0.693, -0.103),
    "PO1h": (-0.082, -0.774, 0.302),
    "PO2h": (0.082, -0.774, 0.302),
    "PO3h": (-0.257, -0.753, 0.264),
    "PO4h": (0.257, -0.753, 0.264),
    "PO5h": (-0.385, -0.732, 0.175),
    "PO6h": (0.385, -0.732, 0.175),
    "PO7h": (-0.476, -0.707, 0.072),
    "PO8h": (0.476, -0.707, 0.072),
    "PO9h": (-0.520, -0.693, -0.103),
    "POO1": (-0.125, -0.792, 0.196),
    "POO10": (0.406, -0.749, -0.184),
    "POO10h": (0.382, -0.765, -0.100),
    "POO1h": (-0.085, -0.797, 0.190),
    "POO2": (0.125, -0.792, 0.196),
    "POO2h": (0.085, -0.797, 0.190),
    "POO3": (-0.250, -0.780, 0.157),
    "POO3h": (-0.211, -0.784, 0.173),
    "POO4": (0.250, -0.780, 0.157),
    "POO4h": (0.211, -0.784, 0.173),
    "POO5": (-0.337, -0.771, 0.086),
    "POO5h": (-0.314, -0.773, 0.110),
    "POO6": (0.337, -0.771, 0.086),
    "POO6h": (0.314, -0.773, 0.110),
    "POO7": (-0.409, -0.753, 0.012),
    "POO7h": (-0.356, -0.767, 0.067),
    "POO8": (0.409, -0.753, 0.012),
    "POO8h": (0.356, -0.767, 0.067),
    "POO9": (-0.406, -0.749, -0.184),
    "POO9h": (-0.382, -0.765, -0.100),
    "POOz": (0.000, -0.799, 0.194),
    "PPO1": (-0.193, -0.729, 0.395),
    "PPO10": (0.607, -0.624, -0.171),
    "PPO10h": (0.612, -0.625, -0.110),
    "PPO1h": (-0.094, -0.747, 0.393),
    "PPO2": (0.193, -0.729, 0.395),
    "PPO2h": (0.094, -0.747, 0.393),
    "PPO3": (-0.371, -0.694, 0.317),
    "PPO3h": (-0.278, -0.718, 0.346),
    "PPO4": (0.371, -0.694, 0.317),
    "PPO4h": (0.278, -0.718, 0.346),
    "PPO5": (-0.510, -0.664, 0.171),
    "PPO5h": (-0.436, -0.687, 0.236),
    "PPO6": (0.510, -0.664, 0.171),
    "PPO6h": (0.436, -0.687, 0.236),
    "PPO7": (-0.621, -0.618, -0.000),
    "PPO7h": (-0.569, -0.644, 0.074),
    "PPO8": (0.621, -0.618, -0.000),
    "PPO8h": (0.569, -0.644, 0.074),
    "PPO9": (-0.607, -0.624, -0.171),
    "PPO9h": (-0.612, -0.625, -0.110),
    "PPOz": (0.000, -0.748, 0.415),
    "T10h": (0.829, -0.010, -0.132),
    "T7h": (-0.804, 0.024, 0.073),
    "T8h": (0.804, 0.024, 0.073),
    "T9h": (-0.829, -0.010, -0.132),
    "TP10h": (0.800, -0.247, -0.131),
    "TP7h": (-0.737, -0.362, 0.117),
    "TP8h": (0.737, -0.362, 0.117),
    "TP9h": (-0.800, -0.247, -0.131),
    "TPP10": (0.775, -0.340, -0.198),
    "TPP10h": (0.751, -0.421, -0.120),
    "TPP7": (-0.729, -0.472, -0.004),
    "TPP7h": (-0.697, -0.490, 0.076),
    "TPP8": (0.729, -0.472, -0.004),
    "TPP8h": (0.697, -0.490, 0.076),
    "TPP9": (-0.775, -0.340, -0.198),
    "TPP9h": (-0.751, -0.421, -0.120),
    "TTP10": (0.834, -0.098, -0.210),
    "TTP10h": (0.823, -0.122, -0.122),
    "TTP7": (-0.815, -0.120, -0.032),
    "TTP7h": (-0.788, -0.154, 0.086),
    "TTP8": (0.815, -0.120, -0.032),
    "TTP8h": (0.788, -0.154, 0.086),
    "TTP9": (-0.834, -0.098, -0.210),
    "TTP9h": (-0.823, -0.122, -0.122),
}

_NAME_ALIASES = {
    "t7": "T3",
    "t8": "T4",
    "p7": "T5",
    "p8": "T6",
    "m1": "A1",
    "m2": "A2",
}
_TABLE_LOWER = {name.lower(): value for name, value in CHANNEL_3D_POSITIONS.items()}
# Fixed template radius across the canonical 10-20/10-10/10-05 table so every
# named electrode maps to the exact same physical coordinate regardless of
# montage size or channel subsetting.  FROZEN LITERAL (2026-12-23): previously
# computed dynamically as the mean norm over CHANNEL_3D_POSITIONS, which
# silently rescaled every existing coordinate when the 10-05 extension entries
# were added.  The literal is the exact pre-extension value; do not recompute.
_TEMPLATE_RADIUS = 0.8567568063735962


def _canonical_name(name: str) -> Optional[str]:
    name = str(name).strip()
    upper = name.upper()
    for prefix in ("EEG ", "EEG-", "EEG"):
        if upper.startswith(prefix):
            name = name[len(prefix) :].strip()
            break
    for suffix in ("-REF", "-AVG", "-LE", "-RE", "-M1", "-M2"):
        if upper.endswith(suffix):
            name = name[: -len(suffix)].strip(" -")
            break
    # MNE pads EDF channel labels with trailing dots ("C3..", "Fc5."): no
    # 10-20/10-10/10-05 electrode name contains a dot, so stripping them is
    # collision-free.  Runs after suffix stripping because "Fp1.-REF" exposes
    # its dot only once "-REF" is gone.
    name = name.rstrip(".")
    upper = name.upper()
    for suffix in ("-REF", "-AVG", "-LE", "-RE", "-M1", "-M2"):
        if upper.endswith(suffix):
            name = name[: -len(suffix)].strip(" -")
            break
    key = name.lower()
    if key in _NAME_ALIASES:
        key = _NAME_ALIASES[key].lower()
    if key in _TABLE_LOWER:
        return key
    return None


def _bipolar_pair(name: str) -> Optional[Tuple[str, str]]:
    """Parse a bipolar derivation (e.g. ``FPz-Cz``, ``EEG FP1-F7``, ``T8-P8-0``).

    Returns ``(anode_key, cathode_key)`` resolved in ``_TABLE_LOWER`` or ``None``.
    """
    import re

    text = str(name).strip()
    upper = text.upper()
    for prefix in ("EEG ", "EEG-"):
        if upper.startswith(prefix):
            text = text[len(prefix) :].strip()
            break
    # Strip trailing duplicate-pair suffix used by CHB-MIT (e.g. "T8-P8-0").
    text = re.sub(r"-\d+$", "", text)
    if "-" not in text:
        return None
    parts = [p.strip() for p in text.split("-")]
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None
    a = _canonical_name(parts[0])
    b = _canonical_name(parts[1])
    if a is None or b is None:
        return None
    return a, b


def is_bipolar_montage(channel_names: Sequence[str]) -> bool:
    """Return ``True`` when a majority of resolvable channels are bipolar pairs."""
    n_mono = 0
    n_bipo = 0
    for name in channel_names:
        if _canonical_name(name) is not None:
            n_mono += 1
        elif _bipolar_pair(name) is not None:
            n_bipo += 1
    total = n_mono + n_bipo
    return total > 0 and n_bipo > total / 2.0


def canonicalize_coords(
    coords: torch.Tensor,
    head_radius: float = HEAD_RADIUS_M,
    normalize: bool = True,
) -> torch.Tensor:
    """Return ``(channels, 4)`` coordinates in metres in a common head frame."""
    coords = torch.as_tensor(coords).float()
    if coords.dim() != 2 or coords.shape[-1] not in (3, 4):
        raise ValueError("coords must be (channels, 3) or (channels, 4)")
    if coords.shape[0] == 0:
        return torch.zeros(0, 4, dtype=torch.float32)
    if not torch.isfinite(coords).all():
        raise ValueError("coords contain non-finite values")
    xyz = coords[:, :3]
    if normalize:
        xyz = xyz - xyz.mean(dim=0, keepdim=True)
        radius = xyz.norm(dim=-1).mean().clamp_min(1e-6)
        xyz = xyz / radius * head_radius
    out = torch.zeros(coords.shape[0], 4, dtype=torch.float32)
    out[:, :3] = xyz
    if coords.shape[-1] == 4:
        out[:, 3] = coords[:, 3]
    return out


def coords_from_names(
    channel_names: Sequence[str],
    strict: bool = True,
    head_radius: float = HEAD_RADIUS_M,
    normalize: bool = False,
    allow_bipolar: bool = True,
) -> torch.Tensor:
    """Resolve 10-20/10-10/10-05 names (and bipolar pairs) to ``(channels, 4)`` coords.

    By default (``normalize=False``), template coordinates are scaled by the
    fixed global template radius rather than re-centred per montage, so a given
    physical electrode (e.g. ``C3``) keeps the exact same 3D coordinate across
    1-channel, 19-channel, and 64-channel montages.  When ``allow_bipolar=True``,
    derivations such as ``FPz-Cz``, ``EEG FP1-F7``, ``C3-A2``, or ``T8-P8-0``
    are placed at the spherical midpoint of their anode and cathode.
    """
    if not channel_names:
        return torch.zeros(0, 4, dtype=torch.float32)
    xyz = []
    unknown = []
    for name in channel_names:
        key = _canonical_name(name)
        if key is not None:
            xyz.append(_TABLE_LOWER[key])
            continue
        pair = _bipolar_pair(name) if allow_bipolar else None
        if pair is not None:
            pa = torch.tensor(_TABLE_LOWER[pair[0]], dtype=torch.float64)
            pb = torch.tensor(_TABLE_LOWER[pair[1]], dtype=torch.float64)
            mid = 0.5 * (pa + pb)
            mid_norm = float(mid.norm().item())
            if mid_norm > 1e-6:
                target_r = 0.5 * (float(pa.norm().item()) + float(pb.norm().item()))
                mid = mid * (target_r / mid_norm)
            xyz.append((float(mid[0]), float(mid[1]), float(mid[2])))
            continue
        unknown.append(str(name))
        xyz.append((0.0, 0.0, 0.0))
    if unknown and strict:
        raise ValueError(
            "unknown electrode names: "
            + ", ".join(sorted(set(unknown)))
            + "; pass coords= explicitly or use strict=False"
        )
    tensor = torch.tensor(xyz, dtype=torch.float32)
    if normalize:
        return canonicalize_coords(tensor, head_radius, normalize=True)
    out = torch.zeros(len(channel_names), 4, dtype=torch.float32)
    out[:, :3] = tensor / _TEMPLATE_RADIUS * float(head_radius)
    return out


@dataclass
class EEGRecord:
    signal: torch.Tensor
    channel_names: Sequence[str]
    sfreq: float
    coords: Optional[torch.Tensor] = None
    subject_id: int = -1
    dataset_id: int = -1

    def __post_init__(self):
        signal = torch.as_tensor(self.signal).float()
        if signal.dim() != 2:
            raise ValueError("signal must be (channels, time)")
        if signal.shape[0] != len(self.channel_names):
            raise ValueError("signal channels must match channel_names")
        if not self.sfreq > 0:
            raise ValueError("sfreq must be positive")
        if not torch.isfinite(signal).all():
            raise ValueError("signal contains non-finite values")
        self.signal = signal.contiguous()
        self.channel_names = list(self.channel_names)
        if self.coords is None:
            self.coords = coords_from_names(self.channel_names)
        else:
            coords = torch.as_tensor(self.coords).float()
            if coords.shape[0] != signal.shape[0]:
                raise ValueError("coords channels must match signal")
            self.coords = canonicalize_coords(coords)
        self.subject_id = int(self.subject_id)
        self.dataset_id = int(self.dataset_id)

    @classmethod
    def from_numpy(
        cls,
        signal,
        channel_names: Sequence[str],
        sfreq: float,
        coords: Optional[torch.Tensor] = None,
        subject_id: int = -1,
        dataset_id: int = -1,
    ) -> "EEGRecord":
        tensor = torch.as_tensor(signal).float()
        if tensor.dim() == 2 and tensor.shape[0] != len(channel_names):
            if tensor.shape[1] == len(channel_names):
                tensor = tensor.transpose(0, 1)
        return cls(
            signal=tensor,
            channel_names=channel_names,
            sfreq=sfreq,
            coords=coords,
            subject_id=subject_id,
            dataset_id=dataset_id,
        )


def fft_filter(
    signal: torch.Tensor,
    sfreq: float,
    low: float = 0.5,
    high: float = 45.0,
    notch: Iterable[float] = (50.0, 60.0),
) -> torch.Tensor:
    """Brick-wall FFT band-pass plus notch.  ``signal`` is (channels, time)."""
    if signal.dim() != 2:
        raise ValueError("signal must be (channels, time)")
    length = signal.shape[-1]
    if length < 2:
        return signal
    nyquist = sfreq / 2.0
    high = min(high, 0.45 * sfreq)
    low = max(low, 0.0)
    freqs = torch.fft.rfftfreq(length, d=1.0 / sfreq)
    mask = (freqs >= low) & (freqs <= min(high, nyquist))
    for frequency in notch:
        if 0 < frequency < nyquist:
            mask &= ~(
                (freqs >= frequency - 1.0) & (freqs <= frequency + 1.0)
            )
    spectrum = torch.fft.rfft(signal, dim=-1)
    spectrum = spectrum * mask.to(spectrum.dtype)
    return torch.fft.irfft(spectrum, n=length, dim=-1)


def resample_signal(
    signal: torch.Tensor, sfreq: float, target_sfreq: float
) -> torch.Tensor:
    if sfreq == target_sfreq:
        return signal
    length = signal.shape[-1]
    new_length = max(1, int(round(length * target_sfreq / sfreq)))
    if new_length == length:
        return signal
    resampled = F.interpolate(
        signal.unsqueeze(0),
        size=new_length,
        mode="linear",
        align_corners=False,
    )
    return resampled.squeeze(0)


def preprocess_record(
    record: EEGRecord,
    target_sfreq: float = 256.0,
    bandpass: Tuple[float, float] = (0.5, 45.0),
    notch: Iterable[float] = (50.0, 60.0),
    reference: str = "average",
    normalization: str = "zscore",
    clamp: Optional[float] = None,
    asinh: bool = False,
) -> EEGRecord:
    """Filter, reference, resample and normalise one record.

    ``normalization="robust"`` uses median/IQR per channel, following the
    RobustScaler + clamp recipe in brain2qwerty
    (brain2qwerty_v2/config/xp_config.py:46-58).  ``asinh=True`` applies
    ``asinh`` after scaling, following granite PatchTST-FM's RevIN
    (tsfm_public/models/patchtst_fm/normalization.py:31-34).
    """
    if reference not in ("average", "none"):
        raise ValueError("reference must be 'average' or 'none'")
    if normalization not in ("zscore", "robust", "none"):
        raise ValueError("normalization must be 'zscore', 'robust' or 'none'")
    if clamp is not None and clamp <= 0:
        raise ValueError("clamp must be positive")

    signal = record.signal
    if bandpass is not None:
        low, high = bandpass
        if low > 0 or high < record.sfreq / 2:
            signal = fft_filter(
                signal, record.sfreq, low=low, high=high, notch=notch
            )
    if reference == "average":
        signal = signal - signal.mean(dim=0, keepdim=True)
    signal = resample_signal(signal, record.sfreq, target_sfreq)
    if normalization == "zscore":
        mean = signal.mean(dim=-1, keepdim=True)
        std = signal.std(dim=-1, keepdim=True).clamp_min(1e-6)
        signal = (signal - mean) / std
    elif normalization == "robust":
        # Quantile estimates over a subsample keep very long records cheap.
        sample = signal
        if sample.shape[-1] > 1_000_000:
            step = max(1, sample.shape[-1] // 1_000_000)
            sample = sample[..., ::step]
        median = sample.median(dim=-1, keepdim=True).values
        q1 = torch.quantile(sample, 0.25, dim=-1, keepdim=True)
        q3 = torch.quantile(sample, 0.75, dim=-1, keepdim=True)
        scale = (q3 - q1).clamp_min(1e-6)
        signal = (signal - median) / scale
    if clamp is not None:
        signal = signal.clamp(-float(clamp), float(clamp))
    if asinh:
        signal = torch.asinh(signal)

    return EEGRecord(
        signal=signal,
        channel_names=record.channel_names,
        sfreq=target_sfreq,
        coords=record.coords,
        subject_id=record.subject_id,
        dataset_id=record.dataset_id,
    )


def window_record(
    record: EEGRecord,
    window_index: int,
    window_samples: int,
    window_stride_samples: int,
    patch_samples: int,
    patch_stride: int,
) -> Dict[str, torch.Tensor]:
    """Patch one window; time coordinates are centred on the window."""
    if window_index < 0:
        raise ValueError("window_index must be >= 0")
    start = window_index * window_stride_samples
    segment = record.signal[:, start : start + window_samples]
    if segment.shape[-1] != window_samples:
        raise ValueError("window exceeds the record")

    patches = segment.unfold(
        dimension=-1, size=patch_samples, step=patch_stride
    )
    patches = patches.transpose(0, 1).contiguous()
    num_tokens, channels = patches.shape[0], patches.shape[1]

    centres = (
        torch.arange(num_tokens, dtype=torch.float32) * patch_stride
        + patch_samples / 2.0
        - window_samples / 2.0
    ) / record.sfreq
    coords = record.coords[None, :, :].expand(
        num_tokens, channels, 4
    ).clone()
    coords[..., 3] = centres[:, None]
    valid = torch.ones(num_tokens, channels, dtype=torch.bool)

    sample = {"patches": patches, "coords": coords, "valid": valid}
    if record.subject_id >= 0:
        sample["subject_id"] = record.subject_id
    if record.dataset_id >= 0:
        sample["dataset_id"] = record.dataset_id
    return sample


class EEGAugment:
    """Spatial and channel-level online augmentations for EEG windows.

    Operates on a single window dict ``(T, C, P)`` or a collated batch dict
    ``(B, T, C, P)``:
    - ``coord_jitter_std``: Gaussian 3D scalp position jitter in metres
      (constant across time windows for each channel, simulating cap shift).
    - ``channel_dropout``: randomly drop valid channels while always keeping
      at least one valid channel per sample.
    - ``scale_jitter``: per-channel multiplicative amplitude jitter in
      ``[1 - s, 1 + s]`` (clamped to ``>= 0.1``).
    - ``sign_flip_prob``: global polarity inversion probability.
    """

    def __init__(
        self,
        coord_jitter_std: float = 0.0,
        channel_dropout: float = 0.0,
        scale_jitter: float = 0.0,
        sign_flip_prob: float = 0.0,
    ):
        if coord_jitter_std < 0:
            raise ValueError("coord_jitter_std must be >= 0")
        if not 0.0 <= channel_dropout < 1.0:
            raise ValueError("channel_dropout must be in [0, 1)")
        if scale_jitter < 0:
            raise ValueError("scale_jitter must be >= 0")
        if not 0.0 <= sign_flip_prob <= 1.0:
            raise ValueError("sign_flip_prob must be in [0, 1]")
        self.coord_jitter_std = float(coord_jitter_std)
        self.channel_dropout = float(channel_dropout)
        self.scale_jitter = float(scale_jitter)
        self.sign_flip_prob = float(sign_flip_prob)

    def __call__(
        self,
        sample: Dict[str, torch.Tensor],
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        patches = sample["patches"].clone()
        coords = sample["coords"].clone()
        valid = sample["valid"].clone()
        batched = patches.dim() == 4
        if not batched:
            patches = patches.unsqueeze(0)
            coords = coords.unsqueeze(0)
            valid = valid.unsqueeze(0)

        batch, times, channels, _ = patches.shape
        device = patches.device
        eligible = valid.any(dim=1)

        if self.channel_dropout > 0 and channels > 1:
            drop = (
                torch.rand(
                    batch, channels, device=device, generator=generator
                )
                < self.channel_dropout
            ) & eligible
            # Always keep at least one valid electrode per sample.
            all_dropped = (eligible & ~drop).sum(dim=1) == 0
            if bool(all_dropped.any()):
                scores = torch.rand(
                    batch, channels, device=device, generator=generator
                )
                scores = torch.where(
                    eligible, scores, torch.full_like(scores, -1.0)
                )
                keep = scores.argmax(dim=1)
                drop[all_dropped, keep[all_dropped]] = False
            keep_mask = ~drop[:, None, :]
            valid = valid & keep_mask
            patches = patches.masked_fill(~valid.unsqueeze(-1), 0.0)
            eligible = valid.any(dim=1)

        if self.coord_jitter_std > 0:
            noise = (
                torch.randn(
                    batch, 1, channels, 3, device=device, dtype=coords.dtype,
                    generator=generator,
                )
                * self.coord_jitter_std
            )
            coords[..., :3] = coords[..., :3] + noise * eligible[
                :, None, :, None
            ].to(coords.dtype)

        if self.scale_jitter > 0:
            delta = (
                torch.rand(
                    batch, 1, channels, 1, device=device, dtype=patches.dtype,
                    generator=generator,
                )
                * 2.0
                - 1.0
            ) * self.scale_jitter
            scale = (1.0 + delta).clamp_min(0.1)
            patches = patches * scale

        if self.sign_flip_prob > 0:
            flip = (
                torch.rand(batch, device=device, generator=generator)
                < self.sign_flip_prob
            )
            sign = torch.where(
                flip,
                torch.full((batch,), -1.0, device=device, dtype=patches.dtype),
                torch.ones((batch,), device=device, dtype=patches.dtype),
            )
            patches = patches * sign.view(batch, 1, 1, 1)

        out = dict(sample)
        if batched:
            out["patches"] = patches
            out["coords"] = coords
            out["valid"] = valid
        else:
            out["patches"] = patches.squeeze(0)
            out["coords"] = coords.squeeze(0)
            out["valid"] = valid.squeeze(0)
        return out


class EEGWindowDataset(Dataset):
    """Map-style dataset over preprocessed record windows.

    Records are preprocessed lazily and kept in a small LRU cache; shuffle
    randomises windows, so for a very large corpus pre-shard records and use a
    per-shard dataset instead of one global record list.
    """

    def __init__(
        self,
        records: Sequence[EEGRecord],
        window_seconds: float = 5.0,
        window_stride_seconds: Optional[float] = None,
        patch_samples: int = 32,
        patch_stride: int = 32,
        target_sfreq: float = 256.0,
        preprocess: bool = True,
        bandpass: Tuple[float, float] = (0.5, 45.0),
        notch: Iterable[float] = (50.0, 60.0),
        reference: str = "average",
        normalization: str = "zscore",
        clamp: Optional[float] = None,
        asinh: bool = False,
        cache_size: int = 2,
        augment: Optional[EEGAugment] = None,
    ):
        if not records:
            raise ValueError("records must not be empty")
        if patch_samples < 1 or patch_stride < 1:
            raise ValueError("patch sizes must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if window_stride_seconds is None:
            window_stride_seconds = window_seconds
        if window_stride_seconds <= 0:
            raise ValueError("window_stride_seconds must be positive")
        if cache_size < 1:
            raise ValueError("cache_size must be >= 1")

        self.records = list(records)
        self.window_seconds = float(window_seconds)
        self.window_stride_seconds = float(window_stride_seconds)
        self.patch_samples = int(patch_samples)
        self.patch_stride = int(patch_stride)
        self.target_sfreq = float(target_sfreq)
        self.preprocess = bool(preprocess)
        self.bandpass = bandpass
        self.notch = tuple(notch)
        self.reference = reference
        self.normalization = normalization
        self.clamp = clamp
        self.asinh = bool(asinh)
        self.cache_size = int(cache_size)
        self.augment = augment

        self.window_samples = int(round(self.window_seconds * self.target_sfreq))
        self.window_stride_samples = int(
            round(self.window_stride_seconds * self.target_sfreq)
        )
        if self.window_samples < self.patch_samples:
            raise ValueError("window is shorter than one patch")

        self._offsets = [0]
        for record in self.records:
            if not self.preprocess and record.sfreq != self.target_sfreq:
                raise ValueError(
                    "preprocess=False requires records at target_sfreq"
                )
            length = record.signal.shape[-1]
            if self.preprocess and record.sfreq != self.target_sfreq:
                length = int(round(length * self.target_sfreq / record.sfreq))
            count = 0
            if length >= self.window_samples:
                count = (
                    (length - self.window_samples) // self.window_stride_samples
                    + 1
                )
            self._offsets.append(self._offsets[-1] + count)

        self._cache: "OrderedDict[int, EEGRecord]" = OrderedDict()

    def __len__(self) -> int:
        return self._offsets[-1]

    def _record(self, index: int) -> EEGRecord:
        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]
        record = self.records[index]
        if self.preprocess:
            record = preprocess_record(
                record,
                target_sfreq=self.target_sfreq,
                bandpass=self.bandpass,
                notch=self.notch,
                reference=self.reference,
                normalization=self.normalization,
                clamp=self.clamp,
                asinh=self.asinh,
            )
        self._cache[index] = record
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return record

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        record_index = bisect_right(self._offsets, index) - 1
        window_index = index - self._offsets[record_index]
        sample = window_record(
            self._record(record_index),
            window_index,
            self.window_samples,
            self.window_stride_samples,
            self.patch_samples,
            self.patch_stride,
        )
        if self.augment is not None:
            sample = self.augment(sample)
        return sample


class EEGCollator:
    """Pad variable channel counts and stack a batch of window samples."""

    def __init__(self, augment: Optional[EEGAugment] = None):
        self.augment = augment

    def __call__(self, samples: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        if not samples:
            raise ValueError("cannot collate an empty batch")
        times, _, patch = samples[0]["patches"].shape
        for sample in samples:
            if sample["patches"].shape[0] != times:
                raise ValueError("all windows in a batch must have the same length")
            if sample["patches"].shape[-1] != patch:
                raise ValueError("all patches in a batch must have the same size")

        batch = len(samples)
        max_channels = max(sample["patches"].shape[1] for sample in samples)
        patches = torch.zeros(batch, times, max_channels, patch)
        coords = torch.zeros(batch, times, max_channels, 4)
        valid = torch.zeros(batch, times, max_channels, dtype=torch.bool)

        for index, sample in enumerate(samples):
            count = sample["patches"].shape[1]
            patches[index, :, :count] = sample["patches"]
            coords[index, :, :count] = sample["coords"]
            valid[index, :, :count] = sample["valid"]

        out = {"patches": patches, "coords": coords, "valid": valid}
        if all("subject_id" in sample for sample in samples):
            out["subject_ids"] = torch.tensor(
                [sample["subject_id"] for sample in samples], dtype=torch.long
            )
        if all("dataset_id" in sample for sample in samples):
            out["dataset_ids"] = torch.tensor(
                [sample["dataset_id"] for sample in samples], dtype=torch.long
            )
        if all("window_uid" in sample for sample in samples):
            out["window_uids"] = torch.tensor(
                [sample["window_uid"] for sample in samples], dtype=torch.long
            )
        if all("generation" in sample for sample in samples):
            out["generations"] = torch.tensor(
                [sample["generation"] for sample in samples], dtype=torch.long
            )
        # Bucket sampling mixes studies, so a batch routinely holds a few
        # windows with a time-locked stimulus and many without.  Emit a zero row
        # plus a validity mask rather than refusing the batch; the objective
        # only scores the valid rows.
        if any("stimulus" in sample for sample in samples):
            present = [sample.get("stimulus") for sample in samples]
            widths = {tuple(t.shape) for t in present if t is not None}
            if len(widths) > 1:
                raise ValueError(
                    "stimulus feature width must be identical across a batch"
                )
            (width,) = widths
            features = torch.zeros(batch, *width)
            stimulus_valid = torch.zeros(batch, dtype=torch.bool)
            for index, tensor in enumerate(present):
                if tensor is None:
                    continue
                features[index] = tensor.reshape(*width).float()
                stimulus_valid[index] = True
            out["stimulus"] = features
            out["stimulus_valid"] = stimulus_valid
        if self.augment is not None:
            out = self.augment(out)
        return out


def split_by_subject(
    records: Sequence[EEGRecord],
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 0,
) -> Tuple[List[EEGRecord], List[EEGRecord], List[EEGRecord]]:
    """Split EEG records strictly by ``subject_id`` with zero subject leakage.

    Every record must carry a non-negative ``subject_id``; all records from the
    same subject are placed in the same split.
    """
    if not 0.0 <= val_fraction < 1.0 or not 0.0 <= test_fraction < 1.0:
        raise ValueError("split fractions must be in [0, 1)")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("val_fraction + test_fraction must be < 1.0")
    if any(record.subject_id < 0 for record in records):
        raise ValueError(
            "split_by_subject requires non-negative subject_id on every record"
        )
    unique_subjects = sorted({record.subject_id for record in records})
    n_subjects = len(unique_subjects)
    if n_subjects == 0:
        return [], [], []
    generator = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(n_subjects, generator=generator).tolist()
    ordered = [unique_subjects[i] for i in perm]

    n_test = int(round(n_subjects * test_fraction))
    n_val = int(round(n_subjects * val_fraction))
    if test_fraction > 0 and n_test == 0 and n_subjects >= 3:
        n_test = 1
    if val_fraction > 0 and n_val == 0 and n_subjects - n_test >= 2:
        n_val = 1
    while n_test + n_val >= n_subjects and (n_test > 0 or n_val > 0):
        if n_val >= n_test and n_val > 0:
            n_val -= 1
        elif n_test > 0:
            n_test -= 1

    test_set = set(ordered[:n_test])
    val_set = set(ordered[n_test : n_test + n_val])
    train_records, val_records, test_records = [], [], []
    for record in records:
        if record.subject_id in test_set:
            test_records.append(record)
        elif record.subject_id in val_set:
            val_records.append(record)
        else:
            train_records.append(record)
    return train_records, val_records, test_records


def resolve_pin_memory(pin_memory: Optional[bool] = None) -> bool:
    """Resolve DataLoader host pinning; disabled on MUSA.

    ``EEGTrainer._prepare_batch`` only enables asynchronous host uploads for
    CUDA tensors (``non_blocking = device.type == "cuda"``), so pinning gives
    no benefit on MUSA.  With block-level ``torch.compile``, the pin_memory
    prefetch thread also triggers MUSA illegal-memory-access failures when
    combined with DataLoader workers, so MUSA never pins.
    """
    musa = getattr(torch, "musa", None)
    if musa is not None and bool(musa.is_available()):
        return False
    if pin_memory is None:
        return torch.cuda.is_available()
    return bool(pin_memory)


def build_dataloader(
    records: Sequence[EEGRecord],
    batch_size: int = 8,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: Optional[bool] = None,
    **dataset_kwargs,
) -> DataLoader:
    dataset = EEGWindowDataset(records, **dataset_kwargs)
    pin_memory = resolve_pin_memory(pin_memory)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=EEGCollator(),
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=pin_memory,
    )


def load_edf(
    path: str,
    coords: Optional[torch.Tensor] = None,
    subject_id: int = -1,
    dataset_id: int = -1,
) -> EEGRecord:
    """Load an EDF/BDF via MNE (optional dependency)."""
    try:
        import mne
    except ImportError as error:  # pragma: no cover - depends on environment
        raise ImportError(
            "load_edf requires mne; install it or build an EEGRecord from arrays"
        ) from error

    raw = mne.io.read_raw(path, preload=True, verbose=False)
    signal = torch.from_numpy(raw.get_data())
    names = list(raw.ch_names)
    if coords is None:
        try:
            montage = raw.get_montage()
            positions = montage.get_positions()["ch_pos"] if montage else {}
            picked = [positions[name] for name in names if name in positions]
            if len(picked) == len(names):
                coords = torch.tensor(picked, dtype=torch.float32)
        except Exception:
            coords = None
    return EEGRecord(
        signal=signal,
        channel_names=names,
        sfreq=float(raw.info["sfreq"]),
        coords=coords,
        subject_id=subject_id,
        dataset_id=dataset_id,
    )
