"""Torus and thin-disk presets."""

from __future__ import annotations

import json
from pathlib import Path

from .physics import figure2_scene, figure3_scene

ROOT = Path(__file__).resolve().parents[1]
LEVELS_DIR = ROOT / "levels"


def _figure2_preset() -> dict:
    scene = figure2_scene()
    return {
        "id": "figure2",
        "name": "Torus case",
        "description": (
            "Torus whose inner distance sits on the ISCO of a Kerr hole with a/M = 0.9, "
            "seen from 100 gravitational radii. Inclination, tube radius, "
            "field of view, and phase follow the Figure 2 estimated match."
        ),
        **scene,
    }


def _figure3_preset() -> dict:
    scene = figure3_scene()
    return {
        "id": "figure3",
        "name": "Figure 3 thin disk",
        "description": (
            "Thin disk around a Schwarzschild hole, inclination 70°, "
            "inner edge at the ISCO and outer edge at 20 times the ISCO, "
            "seen from 100 gravitational radii. "
            "Field of view 18° is the Gyoto disk-example value."
        ),
        **scene,
    }


PRESETS = [
    _figure2_preset(),
    _figure3_preset(),
]


def write_presets() -> None:
    LEVELS_DIR.mkdir(parents=True, exist_ok=True)
    keep = {f"{preset['id']}.json" for preset in PRESETS}
    for preset in PRESETS:
        path = LEVELS_DIR / f"{preset['id']}.json"
        path.write_text(json.dumps(preset, indent=2) + "\n")
    for path in LEVELS_DIR.glob("*.json"):
        if path.name not in keep:
            path.unlink()


def load_presets() -> list[dict]:
    write_presets()
    return list(PRESETS)


def ensure_assets() -> None:
    write_presets()
