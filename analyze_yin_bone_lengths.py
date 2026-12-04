#!/usr/bin/env python3
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NPZ = ROOT.parent.parent / "sam3dbody/output/yin_mhr_result.npz"
OUT = ROOT.parent.parent / "sam3dbody/output/yin_bone_lengths.txt"

# MHR joint indices from the existing Aurora mapping.
J = {
    "pelvis": 1,
    "spine_01": 35,
    "spine_02": 36,
    "spine_03": 37,
    "neck": 110,
    "head": 113,

    "clavicle_l": 74,
    "upperarm_l": 75,
    "lowerarm_l": 76,
    "hand_l": 78,

    "clavicle_r": 38,
    "upperarm_r": 39,
    "lowerarm_r": 40,
    "hand_r": 42,

    "thigh_l": 2,
    "calf_l": 3,
    "foot_l": 4,
    "ball_l": 8,

    "thigh_r": 18,
    "calf_r": 19,
    "foot_r": 20,
    "ball_r": 24,
}

# Aurora reference lengths in centimeters.
AURORA = {
    "spine_01": 5.1829748,
    "spine_02": 11.3144439,
    "spine_03": 7.2800622,
    "neck": 19.6553937,
    "head": 6.1789590,

    "clavicle_l": 16.4708392,
    "upperarm_l": 9.1464233,
    "lowerarm_l": 25.8486482,
    "hand_l": 25.3459607,

    "clavicle_r": 16.4709418,
    "upperarm_r": 9.1464044,
    "lowerarm_r": 25.8487588,
    "hand_r": 25.3460637,

    "thigh_l": 9.7002958,
    "calf_l": 46.0007462,
    "foot_l": 42.2206675,
    "ball_l": 13.8594944,

    "thigh_r": 9.7001897,
    "calf_r": 46.0009903,
    "foot_r": 42.2208201,
    "ball_r": 13.8594894,
}

# Mapped parent-child relationships.
# Each reference value is the Aurora length_to_parent of the child.
SEGMENTS = [
    ("Spine01", "pelvis", "spine_01", "spine_01"),
    ("Spine02", "spine_01", "spine_02", "spine_02"),
    ("Spine03", "spine_02", "spine_03", "spine_03"),
    ("Neck", "spine_03", "neck", "neck"),
    ("Head", "neck", "head", "head"),

    ("Clavicle L", "spine_03", "clavicle_l", "clavicle_l"),
    ("UpperArm L", "clavicle_l", "upperarm_l", "upperarm_l"),
    ("LowerArm L", "upperarm_l", "lowerarm_l", "lowerarm_l"),
    ("Wrist L", "lowerarm_l", "hand_l", "hand_l"),

    ("Clavicle R", "spine_03", "clavicle_r", "clavicle_r"),
    ("UpperArm R", "clavicle_r", "upperarm_r", "upperarm_r"),
    ("LowerArm R", "upperarm_r", "lowerarm_r", "lowerarm_r"),
    ("Wrist R", "lowerarm_r", "hand_r", "hand_r"),

    ("Thigh L", "pelvis", "thigh_l", "thigh_l"),
    ("Calf L", "thigh_l", "calf_l", "calf_l"),
    ("Foot L", "calf_l", "foot_l", "foot_l"),
    ("Ball L", "foot_l", "ball_l", "ball_l"),

    ("Thigh R", "pelvis", "thigh_r", "thigh_r"),
    ("Calf R", "thigh_r", "calf_r", "calf_r"),
    ("Foot R", "calf_r", "foot_r", "foot_r"),
    ("Ball R", "foot_r", "ball_r", "ball_r"),
]

def fmt(v):
    return f"{v:9.3f}"

def main():
    if not NPZ.exists():
        raise FileNotFoundError(f"NPZ not found: {NPZ}")

    data = np.load(NPZ)
    joints = np.asarray(data["pred_joint_coords"], dtype=np.float64)

    if joints.ndim == 3:
        if joints.shape[0] != 1:
            raise ValueError(f"Expected one reconstruction, got {joints.shape}")
        joints = joints[0]

    if joints.shape != (127, 3):
        raise ValueError(f"Expected (127, 3), got {joints.shape}")

    if not np.isfinite(joints).all():
        raise ValueError("Joint coordinates contain NaN or Inf")

    def d(a, b):
        return float(np.linalg.norm(joints[J[a]] - joints[J[b]]))

    # Infer coordinate unit from overall body scale.
    # A human body is normally around 1.4–2.2 meters or 140–220 cm.
    pelvis_head = d("pelvis", "head")
    if 0.5 <= pelvis_head <= 3.0:
        unit_scale = 100.0
        unit_name = "meters -> centimeters"
    elif 50.0 <= pelvis_head <= 300.0:
        unit_scale = 1.0
        unit_name = "already centimeters"
    else:
        raise ValueError(
            f"Unrecognized coordinate scale: pelvis-head={pelvis_head:.4f}. "
            "Inspect the NPZ coordinate convention before comparing."
        )

    def cm(a, b):
        return d(a, b) * unit_scale

    lines = []
    add = lines.append

    add("YIN RECONSTRUCTED MHR SKELETON")
    add("=" * 88)
    add(f"Input: {NPZ}")
    add(f"Joint shape: {joints.shape}")
    add(f"Coordinate conversion: {unit_name}")
    add("All reported distances: centimeters")
    add("")

    add("1. MAPPED PARENT-CHILD SEGMENT LENGTHS")
    add("-" * 88)
    add(
        f"{'Segment':<20}"
        f"{'Yin(cm)':>12}"
        f"{'Aurora(cm)':>12}"
        f"{'Diff(cm)':>12}"
        f"{'Diff(%)':>12}"
    )
    add("-" * 88)

    for label, parent, child, ref_key in SEGMENTS:
        value = cm(parent, child)
        ref = AURORA[ref_key]
        diff = value - ref
        pct = diff / ref * 100.0

        add(
            f"{label:<20}"
            f"{value:>12.3f}"
            f"{ref:>12.3f}"
            f"{diff:>+12.3f}"
            f"{pct:>+11.2f}%"
        )

    add("")
    add("2. WIDTH MEASUREMENTS")
    add("-" * 88)

    clavicle_width = cm("clavicle_l", "clavicle_r")
    upperarm_width = cm("upperarm_l", "upperarm_r")
    hip_width = cm("thigh_l", "thigh_r")

    # Aurora component translations from the supplied mapping.
    aurora_clavicle_width = 7.07
    aurora_upperarm_width = 24.14
    aurora_hip_width = 15.64

    for label, value, ref in [
        ("Clavicle-to-clavicle", clavicle_width, aurora_clavicle_width),
        ("UpperArm-to-UpperArm", upperarm_width, aurora_upperarm_width),
        ("Thigh-to-Thigh", hip_width, aurora_hip_width),
    ]:
        add(
            f"{label:<25} Yin={value:8.3f}  "
            f"Aurora~={ref:8.3f}  "
            f"Diff={(value-ref):+8.3f} cm"
        )

    add("")
    add("3. LEFT / RIGHT SYMMETRY")
    add("-" * 88)

    symmetric_segments = [
        ("Clavicle", "spine_03", "clavicle_l", "clavicle_r"),
        ("UpperArm", "clavicle_l", "upperarm_l", "upperarm_r"),
        ("LowerArm", "upperarm_l", "lowerarm_l", "lowerarm_r"),
        ("Wrist", "lowerarm_l", "hand_l", "hand_r"),
        ("Thigh", "pelvis", "thigh_l", "thigh_r"),
        ("Calf", "thigh_l", "calf_l", "calf_r"),
        ("Foot", "calf_l", "foot_l", "foot_r"),
        ("Ball", "foot_l", "ball_l", "ball_r"),
    ]

    for label, parent_l, child_l, child_r in symmetric_segments:
        parent_r = parent_l.replace("_l", "_r") if parent_l.endswith("_l") else parent_l
        left = cm(parent_l, child_l)
        right = cm(parent_r, child_r)
        delta = abs(left - right)
        mean = (left + right) * 0.5
        asym = delta / mean * 100.0 if mean else 0.0

        add(
            f"{label:<15} L={left:8.3f}  R={right:8.3f}  "
            f"Delta={delta:7.3f} cm ({asym:.2f}%)"
        )

    add("")
    add("4. BODY PROPORTIONS")
    add("-" * 88)

    spine_length = sum(
        cm(a, b)
        for a, b in [
            ("pelvis", "spine_01"),
            ("spine_01", "spine_02"),
            ("spine_02", "spine_03"),
            ("spine_03", "neck"),
        ]
    )

    arm_upper = (cm("clavicle_l", "upperarm_l") +
                 cm("clavicle_r", "upperarm_r")) / 2.0
    arm_lower = (cm("upperarm_l", "lowerarm_l") +
                 cm("upperarm_r", "lowerarm_r")) / 2.0

    leg_upper = (cm("pelvis", "thigh_l") +
                 cm("pelvis", "thigh_r")) / 2.0
    leg_lower = (cm("thigh_l", "calf_l") +
                 cm("thigh_r", "calf_r")) / 2.0

    add(f"Mapped spine chain (pelvis -> neck): {spine_length:.3f} cm")
    add(f"Average upper arm / lower arm: {arm_upper:.3f} / {arm_lower:.3f}")
    add(f"Upper/lower arm ratio: {arm_upper / arm_lower:.4f}")
    add(f"Average thigh / calf: {leg_upper:.3f} / {leg_lower:.3f}")
    add(f"Thigh/calf ratio: {leg_upper / leg_lower:.4f}")

    add("")
    add("5. JOINT POSITIONS (MHR OUTPUT COORDINATES)")
    add("-" * 88)

    for name, index in J.items():
        x, y, z = joints[index]
        add(
            f"{name:<15} index={index:3d}  "
            f"X={x:10.5f} Y={y:10.5f} Z={z:10.5f}"
        )

    add("")
    add("6. INTERPRETATION NOTES")
    add("-" * 88)
    add("Measurements use predicted joint positions in the reconstructed pose.")
    add("They are not guaranteed to equal rest-pose structural bone lengths.")
    add("The mapped segments are landmark-to-landmark distances.")
    add("Width measurements are distances between the specified joint centers.")
    add("Aurora width references are approximate values derived from the supplied component translations.")
    add("")

    report = "\n".join(lines)
    print(report)
    OUT.write_text(report + "\n", encoding="utf-8")
    print(f"\nReport saved to: {OUT}")

if __name__ == "__main__":
    main()
