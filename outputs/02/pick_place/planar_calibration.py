"""Fit a residual 2D rigid calibration from measured board landmarks in metres."""
import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .perception import CubeDetection


@dataclass(frozen=True)
class PlanarCalibration:
    angle_rad: float
    translation_m: tuple[float, float]

    def __post_init__(self):
        if np.shape(self.translation_m) != (2,) or not np.isfinite(
            [self.angle_rad, *self.translation_m]
        ).all():
            raise ValueError("Calibration must have a finite angle and two finite translations")

    @property
    def rotation(self):
        c, s = np.cos(self.angle_rad), np.sin(self.angle_rad)
        return np.array([[c, -s], [s, c]])

    def position(self, xy):
        return np.asarray(xy) @ self.rotation.T + self.translation_m

    def detection(self, frame):
        return CubeDetection(frame.time, self.position(frame.xy), frame.yaw + self.angle_rad)

    @classmethod
    def fit(cls, observed, reference):
        seen, known = np.asarray(observed, dtype=float), np.asarray(reference, dtype=float)
        if seen.shape != known.shape or seen.ndim != 2 or seen.shape[1] != 2 or len(seen) < 3:
            raise ValueError("Supply at least three matching pairs of XY landmarks")
        if not np.isfinite(seen).all() or not np.isfinite(known).all():
            raise ValueError("Landmark coordinates must be finite")
        x = seen - seen.mean(axis=0)
        y = known - known.mean(axis=0)
        if min(np.linalg.matrix_rank(x), np.linalg.matrix_rank(y)) < 2:
            raise ValueError("Use landmarks spanning both board axes")
        dot = np.sum(x * y)
        cross = np.sum(x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0])
        if np.hypot(dot, cross) < np.finfo(float).eps:
            raise ValueError("The landmark correspondences do not determine a rotation")
        angle = float(np.arctan2(cross, dot))
        rotation = cls(angle, (0., 0.)).rotation
        shift = known.mean(axis=0) - rotation @ seen.mean(axis=0)
        return cls(angle, tuple(shift))

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload["angle_rad"], tuple(payload["translation_m"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--landmarks", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    with a.landmarks.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if any(row["split"] not in ("fit", "check") for row in rows):
        p.error("Each split must be fit or check")
    def points(split, prefix):
        return np.array([[float(r[prefix+"_x_m"]), float(r[prefix+"_y_m"])]
                         for r in rows if r["split"] == split])
    if not any(row["split"] == "check" for row in rows):
        p.error("Reserve at least one independently measured landmark as check")
    cal = PlanarCalibration.fit(points("fit","seen"), points("fit","base"))
    result = {"angle_rad": cal.angle_rad, "translation_m": cal.translation_m}
    for split in ("fit","check"):
        seen, known = points(split,"seen"), points(split,"base")
        for label, xy in (("before",seen),("after",cal.position(seen))):
            dist = 1000*np.linalg.norm(xy-known,axis=1)
            result[f"{split}_{label}_rmse_mm"] = float(np.sqrt(np.mean(dist**2)))
            result[f"{split}_{label}_max_mm"] = float(dist.max())
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
