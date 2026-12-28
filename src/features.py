"""Feature engineering for 21-point hand landmarks (MediaPipe topology)."""
import numpy as np

FINGERTIPS = [4, 8, 12, 16, 20]
# MediaPipe hand connections, for plotting and angle features
CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),
               (10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),
               (18,19),(19,20),(0,17)]
# Joint triples (a, b, c): angle at b for each finger joint
JOINTS = [(1,2,3),(2,3,4),(5,6,7),(6,7,8),(9,10,11),(10,11,12),
          (13,14,15),(14,15,16),(17,18,19),(18,19,20)]

def normalise(landmarks: np.ndarray) -> np.ndarray:
    """Wrist-centre and scale-normalise landmarks shaped (n, 21, 3)."""
    lm = landmarks - landmarks[:, [0], :]
    scale = np.linalg.norm(lm[:, 9, :], axis=1, keepdims=True)  # wrist->middle MCP
    scale[scale == 0] = 1.0
    return lm / scale[:, :, None]

def featurise(landmarks: np.ndarray) -> np.ndarray:
    """Raw normalised coords + fingertip distances + joint angles.

    Input: (n, 63) or (n, 21, 3). Output: (n, 63 + 15 + 10).
    """
    lm = landmarks.reshape(len(landmarks), 21, 3).astype(float)
    lm = normalise(lm)
    raw = lm.reshape(len(lm), -1)
    # Pairwise fingertip distances (15) + fingertip-to-wrist (5 -> use first 15 pairs only for compactness)
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    dists = np.stack([np.linalg.norm(lm[:, FINGERTIPS[i]] - lm[:, FINGERTIPS[j]], axis=1)
                      for i, j in pairs], axis=1)
    angles = []
    for a, b, c in JOINTS:
        v1 = lm[:, a] - lm[:, b]; v2 = lm[:, c] - lm[:, b]
        cos = np.sum(v1 * v2, axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
        angles.append(np.arccos(np.clip(cos, -1, 1)))
    return np.hstack([raw, dists, np.stack(angles, axis=1)])
