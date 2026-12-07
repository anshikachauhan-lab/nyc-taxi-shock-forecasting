"""Every model's predictions are saved once as .npy, so later steps (evaluation, slides, the blog)
never retrain anything. Layout matches the team's files: flat, hour-major, length T * Z."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


class Store:
    def __init__(self, pred_dir: Path):
        self.dir = Path(pred_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.reg_path = self.dir / "registry.json"
        self.reg = json.loads(self.reg_path.read_text()) if self.reg_path.exists() else {}

    def key(self, name, h):
        return f"h{h}__{slug(name)}"

    def has(self, name, h) -> bool:
        return self.key(name, h) in self.reg and (self.dir / f"{self.key(name, h)}.npy").exists()

    def save(self, name, h, preds, **info):
        k = self.key(name, h)
        np.save(self.dir / f"{k}.npy", preds.astype("float32"))
        self.reg[k] = dict(name=name, h=h, **{a: (float(b) if isinstance(b, (np.floating, float)) else b)
                                              for a, b in info.items()})
        self.reg_path.write_text(json.dumps(self.reg, indent=1))

    def load(self, name, h) -> np.ndarray:
        return np.load(self.dir / f"{self.key(name, h)}.npy")

    def models(self, h) -> list[str]:
        return [v["name"] for k, v in self.reg.items() if v["h"] == h]

    def info(self) -> pd.DataFrame:
        return pd.DataFrame(self.reg.values())
