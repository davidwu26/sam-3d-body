import os
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

IMAGE_PATH = ROOT / "../../sam3dbody/data/yin_demo.png"
OUTPUT_DIR = ROOT / "../../sam3dbody/output"

CHECKPOINT = ROOT / "checkpoints/dinov3/model.ckpt"
MHR_DIR = ROOT.parent / "MHR"
MHR_MODEL = MHR_DIR / "assets/mhr_model.pt"

DEVICE = "mps"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().numpy()
    return np.asarray(value)


def first_person(value):
    """Remove batch dimension, retaining the first detected person."""
    value = to_numpy(value)
    if value.ndim > 0 and value.shape[0] == 1:
        value = value[0]
    return value


# --------------------------------------------------
# 1. Load model
# --------------------------------------------------

print("Loading SAM 3D Body...")

os.environ["MHR_ASSETS_DEST"] = str(MHR_DIR.resolve())

model, cfg = load_sam_3d_body(
    checkpoint_path=str(CHECKPOINT),
    device=DEVICE,
    mhr_path=str(MHR_MODEL),
)

estimator = SAM3DBodyEstimator(
    sam_3d_body_model=model,
    model_cfg=cfg,
)

print("Model loaded.")


# --------------------------------------------------
# 2. Run inference
# --------------------------------------------------

print("Running inference:", IMAGE_PATH)

outputs = estimator.process_one_image(
    str(IMAGE_PATH),
    inference_type="body",
)

print("Inference complete.")


# --------------------------------------------------
# 3. Extract MHR mesh and parameters
# --------------------------------------------------

vertices = first_person(outputs["pred_vertices"])

# SAM/MHR faces
faces = to_numpy(model.head_pose.faces).astype(np.int32)

# Some face arrays may have a leading batch dimension.
if faces.ndim == 3:
    faces = faces[0]

# SAM's faces are normally zero-based.
if faces.min() == 1 and faces.max() == len(vertices):
    faces = faces - 1

assert vertices.shape == (18439, 3), vertices.shape
assert faces.shape[1] == 3, faces.shape
assert faces.min() >= 0 and faces.max() < len(vertices)

print("Vertices:", vertices.shape)
print("Faces:", faces.shape)
print("Bounds:")
print("  Min:", vertices.min(axis=0))
print("  Max:", vertices.max(axis=0))


# --------------------------------------------------
# 4. Save raw inference data
# --------------------------------------------------

npz_path = OUTPUT_DIR / "yin_mhr_result.npz"

save_data = {}
for key, value in outputs.items():
    try:
        save_data[key] = first_person(value)
    except Exception:
        pass

save_data["faces"] = faces
save_data["pred_vertices"] = vertices

np.savez_compressed(npz_path, **save_data)

print("NPZ:", npz_path.resolve())


# --------------------------------------------------
# 5. Export raw OBJ
# --------------------------------------------------

raw_obj = OUTPUT_DIR / "yin_reconstructed_raw.obj"

with raw_obj.open("w") as fp:
    for x, y, z in vertices:
        fp.write(f"v {x:.8f} {y:.8f} {z:.8f}\n")

    for a, b, c in faces:
        fp.write(f"f {a+1} {b+1} {c+1}\n")

print("Raw OBJ:", raw_obj.resolve())


# --------------------------------------------------
# 6. Convert coordinate axes for preview/export
#
# Original:
#   X = horizontal
#   Y = vertical (negative direction is downward)
#   Z = depth
#
# Preview:
#   X = horizontal
#   Y = depth
#   Z = vertical (positive direction is upward)
#
# This is a coordinate-system conversion only.
# It does NOT change the predicted pose.
# --------------------------------------------------

vertices_view = vertices[:, [0, 2, 1]].copy()
vertices_view[:, 2] *= -1

axis_obj = OUTPUT_DIR / "yin_reconstructed_z_up.obj"

with axis_obj.open("w") as fp:
    for x, y, z in vertices_view:
        fp.write(f"v {x:.8f} {y:.8f} {z:.8f}\n")

    for a, b, c in faces:
        fp.write(f"f {a+1} {b+1} {c+1}\n")

print("Z-up OBJ:", axis_obj.resolve())


# --------------------------------------------------
# 7. Render four views
# --------------------------------------------------

triangles = vertices_view[faces]

center = vertices_view.mean(axis=0)
extent = np.ptp(vertices_view, axis=0)

# Independent axis limits preserve the actual body proportions.
margin = extent * 0.08
mins = vertices_view.min(axis=0) - margin
maxs = vertices_view.max(axis=0) + margin

views = [
    ("Front candidate", 0, -90),
    ("Back candidate", 0, 90),
    ("Right side", 0, 0),
    ("Left side", 0, 180),
]

fig = plt.figure(figsize=(14, 12), dpi=160)

for i, (name, elev, azim) in enumerate(views):
    ax = fig.add_subplot(2, 2, i + 1, projection="3d")

    mesh = Poly3DCollection(
        triangles,
        facecolor=(0.72, 0.76, 0.82, 1.0),
        edgecolor="none",
        linewidth=0,
    )

    ax.add_collection3d(mesh)

    ax.set_xlim(mins[0], maxs[0])
    ax.set_ylim(mins[1], maxs[1])
    ax.set_zlim(mins[2], maxs[2])

    ax.set_box_aspect(extent)
    ax.view_init(elev=elev, azim=azim)

    ax.set_title(name, color="white")
    ax.set_axis_off()
    ax.set_facecolor("#20242c")

fig.patch.set_facecolor("#20242c")
plt.tight_layout(pad=1.0)

preview = OUTPUT_DIR / "yin_reconstruction_four_views.png"

plt.savefig(
    preview,
    facecolor=fig.get_facecolor(),
    bbox_inches="tight",
    pad_inches=0.1,
)

plt.close(fig)

print("Preview:", preview.resolve())
print("RECONSTRUCTION COMPLETE")
