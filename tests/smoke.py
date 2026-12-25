"""Offline checks for scene boundaries, title cards, return beats and the ending."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from film import COUNT, FPS, SHOTS, frame
from astra_inside_v2 import TRIPLES


def check():
    boundaries = [round(t * FPS) for t, _ in SHOTS]
    assert boundaries == sorted(set(boundaries)) and boundaries[-1] == COUNT
    assert len(TRIPLES) == 8
    points = {0, COUNT-1}
    for n in boundaries[:-1]:
        points.update([n-1, n])
    for triplet in TRIPLES:
        assert all(a < b for a, b in zip(triplet, triplet[1:]))
        points.update(round(t * FPS) for t in triplet)
    for t in [4.25, 9, 15, 22, 26, 30, 36, 39, 49.9, 56, 61, 78, 82, 85.9, 89,
              92, 95, 97, 101, 104, 106, 109, 115, 118, 123, 128, 131, 134,
              141, 151, 154, 156, 158, 160, 163, 165, 167.8]:
        points.add(round(t * FPS))
    for i in sorted(points):
        img = frame(i)
        assert img.shape == (1080, 1920, 4) and img.dtype == np.uint8, i
        if 60 <= i < 169*FPS and not 23*FPS <= i <= 26*FPS:
            assert np.ptp(img[:, :, :3]) > 10, i
    print(f"{len(points)} frames passed, including all eight round trips.")


if __name__ == "__main__":
    check()
