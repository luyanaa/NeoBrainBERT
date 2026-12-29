#!/usr/bin/env python3
"""Prototype: EGI HydroCel -> average reference -> spherical-spline interpolate to 10-10.
Validates montage fit + interpolation on ONE Kaneshiro2015 file before pipeline integration."""
import mne, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

F = "mirrors/kaneshiro_proto/sub-10_ses-0_task-p300_run-0_eeg.edf"
mne.set_log_level("WARNING")

raw = mne.io.read_raw_edf(F, preload=True, verbose="ERROR")
print("orig chs:", len(raw.ch_names), "sfreq:", raw.info["sfreq"])
print("non-EEG/annot channels:", [c for c in raw.ch_names if not c.startswith("E")])
raw.pick("eeg")  # drop EDF Annotations / stim
print("after pick eeg:", len(raw.ch_names), "first/last:", raw.ch_names[0], raw.ch_names[-1])
# crop for prototype speed (spatial transform validation only)
raw.crop(tmin=0, tmax=60).load_data()

# 1) mount HydroCel-128 (data E1..E124 subset of template E1..E128)
mont = mne.channels.make_standard_montage("GSN-HydroCel-128")
raw.set_montage(mont, match_case=False, on_missing="warn")
# check mounted coords sanity: radius + z range
pos = np.array([raw.info["chs"][i]["loc"][:3] for i in range(len(raw.ch_names))])
r = np.linalg.norm(pos, axis=1)
print(f"mounted coords: radius min/median/max = {r.min():.4f}/{np.median(r):.4f}/{r.max():.4f} m")
print(f"  z range = {pos[:,2].min():.4f}..{pos[:,2].max():.4f} m  (head radius ~0.09m expected)")

# 2) average reference
raw.set_eeg_reference("average", projection=False)

# 3) target 10-10 subset
std = mne.channels.make_standard_montage("standard_1020")
posd = std.get_positions()
target_1010 = [
    "Fp1","Fpz","Fp2","AF7","AF3","AFz","AF4","AF8",
    "F7","F5","F3","F1","Fz","F2","F4","F6","F8",
    "FT7","FC5","FC3","FC1","FCz","FC2","FC4","FC6","FT8",
    "T7","C5","C3","C1","Cz","C2","C4","C6","T8",
    "TP7","CP5","CP3","CP1","CPz","CP2","CP4","CP6","TP8",
    "P7","P5","P3","P1","Pz","P2","P4","P6","P8",
    "PO7","PO3","POz","PO4","PO8","O1","Oz","O2",
]
target_1010 = [c for c in target_1010 if c in posd["ch_pos"]]
target_montage = mne.channels.make_dig_montage(
    ch_pos={c: posd["ch_pos"][c] for c in target_1010},
    nasion=posd["nasion"], lpa=posd["lpa"], rpa=posd["rpa"],
    coord_frame=posd["coord_frame"])
print("target 10-10 channels:", len(target_1010))

# 4) spherical spline interpolate to target
raw_1010 = raw.copy().interpolate_to(target_montage, origin="auto", method="spline")
print("after interpolate_to:", len(raw_1010.ch_names), "chs")

# numeric validation
data = raw_1010.get_data()  # ch x samples, in volts
print("any NaN/inf:", not np.isfinite(data).all())
std_uv = data.std(axis=1) * 1e6
print(f"per-ch std (uV): min={std_uv.min():.2f} median={np.median(std_uv):.2f} max={std_uv.max():.2f}")
# check target positions match template (by construction) + nonzero variance on key channels
for c in ["Cz","Fpz","Oz","T7","T8"]:
    if c in raw_1010.ch_names:
        i = raw_1010.ch_names.index(c)
        print(f"  {c}: std={data[i].std()*1e6:.2f}uV  loc={np.round(raw_1010.info['chs'][i]['loc'][:3],4)}")

# 5) sensor overlay plot for visual alignment check
fig = plt.figure(figsize=(12, 5))
ax1 = fig.add_subplot(121, projection="3d")
raw.plot_sensors(axes=ax1, show_names=False, show=False, title="EGI source (E1..E124)")
ax2 = fig.add_subplot(122)
raw_1010.plot_sensors(axes=ax2, kind="topomap", ch_type="eeg", show_names=True, show=False,
                      title="interpolated 10-10 target")
fig.suptitle("Kaneshiro2015 EGI->10-10 prototype")
fig.savefig("logs/kaneshiro_proto_sensors.png", dpi=110, bbox_inches="tight")
print("saved logs/kaneshiro_proto_sensors.png")
print("PROTOTYPE DONE")
