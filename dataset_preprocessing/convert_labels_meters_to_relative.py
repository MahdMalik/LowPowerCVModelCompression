
import json
import numpy as np

XYZ_FILE = "../training_dataset/training_xyz.json"
K_FILE = "../training_dataset/training_K.json"
OUTPUT_FILE = "training_mediapipe_relative.json"

IMAGE_WIDTH = 224
IMAGE_HEIGHT = 224

with open(XYZ_FILE, "r") as f:
    xyz = np.asarray(json.load(f), dtype=np.float32)

with open(K_FILE, "r") as f:
    K = np.asarray(json.load(f), dtype=np.float32)

if xyz.shape[1:] != (21, 3):
    raise ValueError(f"Unexpected XYZ shape: {xyz.shape}")

if K.shape != (xyz.shape[0], 3, 3):
    raise ValueError(f"Unexpected K shape: {K.shape}")

# Camera-space coordinates
X = xyz[:, :, 0]
Y = xyz[:, :, 1]
Z = xyz[:, :, 2]

# Camera intrinsics
fx = K[:, 0, 0:1]
fy = K[:, 1, 1:2]
cx = K[:, 0, 2:3]
cy = K[:, 1, 2:3]

# Project into image-space pixel coordinates.
# Do NOT divide by image dimensions: MediaPipe Identity
# outputs coordinates in approximately 0-224 pixel units.
x = fx * X / Z + cx
y = fy * Y / Z + cy

# Keep only X and Y.
landmarks = np.stack((x, y), axis=2)

with open(OUTPUT_FILE, "w") as f:
    json.dump(landmarks.tolist(), f)

print("Conversion complete!")
print("Shape:", landmarks.shape)
print("First wrist landmark (X, Y):", landmarks[0, 0])
print("X range:", landmarks[:, :, 0].min(), landmarks[:, :, 0].max())
print("Y range:", landmarks[:, :, 1].min(), landmarks[:, :, 1].max())
print("Saved:", OUTPUT_FILE)

assert landmarks.shape[1:] == (21, 2)
assert np.all(np.isfinite(landmarks))
