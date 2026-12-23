"""Backward telescope tracing onto a torus or a thin accretion disk."""

from __future__ import annotations

import math
import threading
import warnings
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

warnings.filterwarnings("ignore", message="gyoto.python is not available")
warnings.filterwarnings("ignore", message="gyoto.gtk4 is not available")

STATUS_SOURCE = "source"
STATUS_MISS = "miss"
STATUS_CAPTURED = "captured"
STATUS_TIMEOUT = "timeout"

HORIZON_EPS_FACTOR = 0.02
SPIN_FRACTION_MAX = 0.999
# Geometric units with G = c = 1. Mass and length are both solar masses:
# one solar mass of length is GM_sun/c^2.
DEFAULT_MASS_MSUN = 1.0e6
DEFAULT_DISTANCE_RG = 1000.0
DEFAULT_SOURCE_SIZE_RG = 800.0
DEFAULT_MAX_TIME_RG = 8000.0
DEFAULT_SOURCE_TEMPERATURE_K = 2000.0
# Rays are followed out to this multiple of the telescope distance so a
# finite disk can still be missed and the ray can escape.
DISK_TRACE_REACH_FACTOR = 40.0
DISK_OUTER_ISCO_FACTOR = 20.0
DISK_TRANSMITTANCE_DEFAULT = 0.8
DISK_TRANSMIT_STOP = 0.1
DISK_OPACITY_FLOOR = 1e-3
DISK_OPACITY_SAMPLES = 512
DISK_HIT_CAP = 256
MIN_SOURCE_TEMPERATURE_K = 1000.0
MAX_SOURCE_TEMPERATURE_K = 50000.0
LIMB_DARKENING = 0.6
MAX_RESOLUTION = 2048
GYOTO_MAX_RESOLUTION = 64
# Figure 2 of arXiv:1109.4769. Spin, ISCO orbit, and observer radius are
# published. Inclination, star radius, field of view, and orbital phase are
# the values that best matched the published image.
FIGURE2_SPIN = 0.9
FIGURE2_OBSERVER_RG = 100.0
FIGURE2_INCLINATION = 66.0
FIGURE2_AZIMUTH = 0.0
FIGURE2_FOV = 8.2
FIGURE2_TUBE_RADIUS_RG = 0.58
FIGURE2_TORUS_PHI = 1.57
# Figure 3 of arXiv:1109.4769. Spin, inclination, ISCO inner edge, and the
# thin-disk model are published. Observer radius 100 M is the paper's screen
# distance. Field of view 18° is the Gyoto disk-example value; the paper does
# not state it.
FIGURE3_SPIN = 0.0
FIGURE3_OBSERVER_RG = 100.0
FIGURE3_INCLINATION = 70.0
FIGURE3_AZIMUTH = 0.0
FIGURE3_FOV = 18.0
SOURCE_TORUS = "torus"
SOURCE_DISK = "thin-disk"


def gravitational_radius(mass_msun: float) -> float:
    """GM/c^2 of a mass in solar masses, in solar geometric length units."""
    mass_msun = float(mass_msun)
    if mass_msun <= 0.0:
        return 0.0
    return mass_msun


def trace_unit(scene: "Scene") -> float:
    """Length of one black-hole mass unit. Minkowski traces stay in solar units."""
    radius = gravitational_radius(scene.mass)
    return radius if radius > 0.0 else 1.0


def default_distance(mass_msun: float = DEFAULT_MASS_MSUN) -> float:
    mass = float(mass_msun) if float(mass_msun) > 1e-8 else DEFAULT_MASS_MSUN
    return DEFAULT_DISTANCE_RG * gravitational_radius(mass)


def default_source_size(mass_msun: float = DEFAULT_MASS_MSUN) -> float:
    mass = float(mass_msun) if float(mass_msun) > 1e-8 else DEFAULT_MASS_MSUN
    return DEFAULT_SOURCE_SIZE_RG * gravitational_radius(mass)


def trace_time(mass_msun: float, reach: float) -> float:
    """Integration limit in solar geometric units."""
    reach = max(float(reach), 0.0)
    rg = gravitational_radius(mass_msun)
    if rg > 0.0:
        return max(4.0 * reach, DEFAULT_MAX_TIME_RG * rg)
    return max(4.0 * reach, 4.0 * DEFAULT_TELESCOPE_RADIUS)


DEFAULT_TELESCOPE_RADIUS = default_distance()
DEFAULT_SOURCE_DISTANCE = default_distance()
DEFAULT_SOURCE_SIZE = default_source_size()
DEFAULT_MAX_TIME = trace_time(
    DEFAULT_MASS_MSUN,
    2.0 * DEFAULT_TELESCOPE_RADIUS + 0.5 * DEFAULT_SOURCE_SIZE,
)


def _length_value(data: dict, key: str, default: float) -> float:
    if key in data and data[key] is not None:
        return float(data[key])
    return float(default)


def _length_vec(data: dict, key: str, default) -> np.ndarray:
    if key in data and data[key] is not None:
        return _as_vec3(data[key], default)
    return _as_vec3(default, default)


def _hole_from_data(data: dict, scene: "Scene") -> np.ndarray:
    return _as_vec3(data.get("hole", scene.hole), [0.0, 0.0, 0.0])


def _as_vec3(value, default) -> np.ndarray:
    if value is None:
        return np.asarray(default, dtype=float)
    arr = np.asarray(value, dtype=float).reshape(3)
    return arr


def default_source(
    inclination: float = 90.0,
    azimuth: float = 0.0,
    distance: float | None = None,
) -> np.ndarray:
    """Source center opposite the telescope, in solar geometric units from the hole."""
    if distance is None:
        distance = DEFAULT_SOURCE_DISTANCE
    theta = math.radians(float(inclination))
    phi = math.radians(float(azimuth))
    return -float(distance) * bl_to_cartesian(1.0, theta, phi)


def place_source_at_distance(
    source_msun,
    distance: float,
    inclination: float = 90.0,
    azimuth: float = 0.0,
) -> np.ndarray:
    """Keep the sun's direction from the hole and set its distance."""
    offset = np.asarray(source_msun, dtype=float).reshape(3)
    distance = float(distance)
    radius = float(np.linalg.norm(offset))
    if radius < 1e-18:
        return default_source(inclination, azimuth, distance)
    return offset * (distance / radius)


@dataclass
class Scene:
    hole: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    mass: float = DEFAULT_MASS_MSUN
    spin: float = 0.0
    telescope_radius_msun: float = DEFAULT_TELESCOPE_RADIUS
    source_msun: np.ndarray = field(default_factory=lambda: np.array([-DEFAULT_SOURCE_DISTANCE, 0.0, 0.0]))
    source_size_msun: float = DEFAULT_SOURCE_SIZE
    source_temperature_k: float = DEFAULT_SOURCE_TEMPERATURE_K
    inclination: float = 90.0
    azimuth: float = 0.0
    look_yaw_deg: float = 0.0
    look_pitch_deg: float = 0.0
    fov: float = 3.0
    max_time: float = DEFAULT_MAX_TIME
    resolution: int = 32
    source_orbit: bool = False
    source_kind: str = SOURCE_TORUS
    disk_inner_msun: float = 0.0
    disk_outer_msun: float = 0.0
    disk_transmittance: float = DISK_TRANSMITTANCE_DEFAULT

    def to_dict(self) -> dict:
        radius = source_radius(self)
        return {
            "hole": self.hole.tolist(),
            "mass": float(self.mass),
            "spin": float(self.spin),
            "telescope_radius_msun": float(self.telescope_radius_msun),
            "source_msun": self.source_msun.tolist(),
            "source_distance_msun": float(source_distance(self)),
            "source_size_msun": float(self.source_size_msun),
            "source_temperature_k": float(self.source_temperature_k),
            "inclination": float(self.inclination),
            "azimuth": float(self.azimuth),
            "look_yaw_deg": float(self.look_yaw_deg),
            "look_pitch_deg": float(self.look_pitch_deg),
            "fov": float(self.fov),
            "max_time": float(self.max_time),
            "resolution": int(self.resolution),
            "source_orbit": bool(self.source_orbit),
            "source_kind": str(self.source_kind),
            "disk_inner_msun": float(disk_inner_radius(self)),
            "disk_outer_msun": float(disk_outer_radius(self)) if self.source_kind == SOURCE_DISK else 0.0,
            "disk_transmittance": float(disk_transmittance(self)),
            "telescope_radius": float(telescope_radius(self)),
            "source": source_position(self).tolist(),
            "source_width": float(2.0 * radius),
            "source_height": float(2.0 * radius),
            "source_radius": float(radius),
            "observer": observer_position(self).tolist(),
            "gravitational_radius": float(gravitational_radius(self.mass)),
            "mass_unit": "M_sun",
            "length_unit": "M_sun",
        }


def clamp_spin(mass: float, spin: float) -> float:
    """Clamp the Kerr spin a/M. Mass is in solar masses."""
    mass = float(mass)
    spin = float(spin)
    if mass <= 0.0:
        return 0.0
    if spin > SPIN_FRACTION_MAX:
        return SPIN_FRACTION_MAX
    if spin < -SPIN_FRACTION_MAX:
        return -SPIN_FRACTION_MAX
    return spin


def telescope_radius(scene: Scene | dict) -> float:
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    return float(scene.telescope_radius_msun)


def source_position(scene: Scene | dict) -> np.ndarray:
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    return scene.hole + np.asarray(scene.source_msun, dtype=float)


def source_distance(scene: Scene | dict) -> float:
    """Torus inner distance from the hole, in solar geometric units.

    This is the closest distance from the black-hole center to the torus.
    The outer distance is this inner distance plus the torus diameter.
    """
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    return float(np.linalg.norm(np.asarray(scene.source_msun, dtype=float)))


def source_radius(scene: Scene | dict) -> float:
    """Torus tube radius in solar geometric units. source_size_msun is the tube diameter."""
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    return 0.5 * float(scene.source_size_msun)


def torus_inner_radius(scene: Scene | dict) -> float:
    """Closest distance from the hole to the torus, in solar geometric units."""
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    rel = np.asarray(scene.source_msun, dtype=float)
    rho = float(math.hypot(rel[0], rel[1]))
    if rho > 1e-12:
        return rho
    return float(np.linalg.norm(rel))


def torus_major_radius(scene: Scene | dict) -> float:
    """Distance from the hole to the torus tube center, in solar geometric units."""
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    return torus_inner_radius(scene) + torus_minor_radius(scene)


def torus_outer_radius(scene: Scene | dict) -> float:
    """Farthest distance from the hole to the torus: inner distance plus diameter."""
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    return torus_inner_radius(scene) + float(scene.source_size_msun)


def torus_minor_radius(scene: Scene | dict) -> float:
    """Torus tube radius, in solar geometric units."""
    return source_radius(scene)


def torus_surface_distance(scene: Scene | dict, xyz) -> np.ndarray:
    """Distance from each point to the torus tube centerline."""
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    pts = np.asarray(xyz, dtype=float).reshape(-1, 3)
    rel = pts - np.asarray(scene.hole, dtype=float)
    rho = np.hypot(rel[:, 0], rel[:, 1])
    major = torus_major_radius(scene)
    return np.sqrt((rho - major) ** 2 + rel[:, 2] ** 2)


def torus_tube_centers(scene: Scene | dict, xyz) -> np.ndarray:
    """Nearest point on the torus centerline for each hit, in the hole equatorial plane."""
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    pts = np.asarray(xyz, dtype=float).reshape(-1, 3)
    hole = np.asarray(scene.hole, dtype=float)
    rel = pts - hole
    rho = np.hypot(rel[:, 0], rel[:, 1])
    major = torus_major_radius(scene)
    centers = np.repeat(hole.reshape(1, 3), pts.shape[0], axis=0)
    ok = rho > 1e-15
    centers[ok, 0] = hole[0] + major * rel[ok, 0] / rho[ok]
    centers[ok, 1] = hole[1] + major * rel[ok, 1] / rho[ok]
    centers[ok, 2] = hole[2]
    centers[~ok, 0] = hole[0] + major
    centers[~ok, 2] = hole[2]
    return centers


def snap_to_torus(scene: Scene | dict, point) -> np.ndarray:
    """Move a point onto the torus surface."""
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    point = np.asarray(point, dtype=float).reshape(3)
    center = torus_tube_centers(scene, point)[0]
    minor = torus_minor_radius(scene)
    rel = point - center
    dist = float(np.linalg.norm(rel))
    if dist < 1e-15:
        outward = center - np.asarray(scene.hole, dtype=float)
        outward[2] = 0.0
        nrm = float(np.linalg.norm(outward))
        if nrm < 1e-15:
            outward = np.array([1.0, 0.0, 0.0])
        else:
            outward = outward / nrm
        return center + outward * minor
    return center + rel * (minor / dist)


def normalize_scene(params: dict | Scene | None = None) -> Scene:
    if isinstance(params, Scene):
        data = params.to_dict()
        scene = params
    else:
        data = dict(params or {})
        scene = Scene()
    mass = max(0.0, float(data.get("mass", scene.mass)))
    spin = clamp_spin(mass, float(data.get("spin", scene.spin)))
    telescope_radius_msun = _length_value(data, "telescope_radius_msun", scene.telescope_radius_msun)
    if telescope_radius_msun <= 0:
        telescope_radius_msun = default_distance(mass)
    inclination = float(data.get("inclination", scene.inclination))
    inclination = max(1.0, min(179.0, inclination))
    azimuth = float(data.get("azimuth", scene.azimuth))
    look_yaw = float(data.get("look_yaw_deg", scene.look_yaw_deg))
    look_yaw = max(-180.0, min(180.0, look_yaw))
    look_pitch = float(data.get("look_pitch_deg", scene.look_pitch_deg))
    look_pitch = max(-89.0, min(89.0, look_pitch))
    source_msun = _length_vec(data, "source_msun", scene.source_msun)
    if "source_distance_msun" in data:
        source_distance_msun = _length_value(
            data,
            "source_distance_msun",
            float(np.linalg.norm(source_msun)) or DEFAULT_SOURCE_DISTANCE,
        )
        if source_distance_msun > 0.0:
            source_msun = place_source_at_distance(
                source_msun, source_distance_msun, inclination, azimuth
            )
    source_size_msun = _length_value(data, "source_size_msun", scene.source_size_msun)
    if source_size_msun <= 0:
        source_size_msun = default_source_size(mass)
    temperature = float(data.get("source_temperature_k", scene.source_temperature_k))
    if temperature <= 0.0:
        temperature = DEFAULT_SOURCE_TEMPERATURE_K
    temperature = max(MIN_SOURCE_TEMPERATURE_K, min(MAX_SOURCE_TEMPERATURE_K, temperature))
    fov = float(data.get("fov", scene.fov))
    if fov <= 0.2:
        fov = 0.2
    if fov > 120.0:
        fov = 120.0
    resolution = int(data.get("resolution", scene.resolution))
    resolution = max(1, min(resolution, MAX_RESOLUTION))
    source_orbit = bool(data.get("source_orbit", scene.source_orbit))
    source_kind = str(data.get("source_kind", scene.source_kind) or SOURCE_TORUS).strip().lower()
    if source_kind in ("disk", "thindisk", "thin_disk", "thin-disk"):
        source_kind = SOURCE_DISK
    else:
        source_kind = SOURCE_TORUS
    disk_inner_msun = float(data.get("disk_inner_msun", scene.disk_inner_msun) or 0.0)
    try:
        disk_outer_msun = float(data.get("disk_outer_msun", scene.disk_outer_msun) or 0.0)
    except (TypeError, ValueError):
        disk_outer_msun = 0.0
    if not math.isfinite(disk_outer_msun):
        disk_outer_msun = 0.0
    try:
        disk_transmittance_value = float(data.get("disk_transmittance", scene.disk_transmittance))
    except (TypeError, ValueError):
        disk_transmittance_value = DISK_TRANSMITTANCE_DEFAULT
    if not math.isfinite(disk_transmittance_value):
        disk_transmittance_value = DISK_TRANSMITTANCE_DEFAULT
    disk_transmittance_value = max(0.0, min(1.0, disk_transmittance_value))
    if source_kind == SOURCE_DISK:
        source_orbit = False
    if mass > 1e-8:
        min_radius = horizon_radius(mass, spin) + 0.5 * gravitational_radius(mass)
        if telescope_radius_msun < min_radius:
            telescope_radius_msun = min_radius
        risco = isco_radius(mass, spin)
        if source_kind != SOURCE_DISK:
            # The torus inner distance starts on the ISCO and cannot sit inside it.
            src_r = float(np.linalg.norm(source_msun))
            if src_r < risco:
                if src_r < 1e-18:
                    source_msun = default_source(inclination, azimuth, risco)
                else:
                    source_msun = source_msun * (risco / src_r)
        else:
            if disk_inner_msun <= 0.0:
                disk_inner_msun = risco
            # Page-Thorne orbits are stable only outside the ISCO for this spin.
            disk_inner_msun = max(disk_inner_msun, risco)
            if disk_outer_msun <= disk_inner_msun:
                disk_outer_msun = DISK_OUTER_ISCO_FACTOR * risco
            if disk_outer_msun <= disk_inner_msun:
                disk_outer_msun = disk_inner_msun * 1.001
    observer_r = telescope_radius_msun
    source_r = float(np.linalg.norm(source_msun))
    radius = 0.5 * source_size_msun
    if source_kind == SOURCE_DISK:
        reach = observer_r + disk_trace_radius_for(mass, telescope_radius_msun)
    else:
        reach = observer_r + source_r + source_size_msun
    min_time = trace_time(mass, reach)
    max_time = float(data.get("max_time", min_time))
    if max_time <= 0.0 or max_time < min_time or max_time > 4.0 * min_time:
        max_time = min_time
    return Scene(
        hole=_hole_from_data(data, scene),
        mass=mass,
        spin=spin,
        telescope_radius_msun=telescope_radius_msun,
        source_msun=source_msun,
        source_size_msun=source_size_msun,
        source_temperature_k=temperature,
        inclination=inclination,
        azimuth=azimuth,
        look_yaw_deg=look_yaw,
        look_pitch_deg=look_pitch,
        fov=fov,
        max_time=max_time,
        resolution=resolution,
        source_orbit=False,
        source_kind=source_kind,
        disk_inner_msun=disk_inner_msun,
        disk_outer_msun=disk_outer_msun,
        disk_transmittance=disk_transmittance_value,
    )


def isco_radius(mass: float, spin: float) -> float:
    """ISCO radius in solar geometric units. Prograde when spin is positive."""
    mass = float(mass)
    rg = gravitational_radius(mass)
    if rg <= 0.0:
        return 0.0
    a = clamp_spin(mass, spin)
    z1 = 1.0 + (max(1.0 - a * a, 0.0) ** (1.0 / 3.0)) * (
        (1.0 + a) ** (1.0 / 3.0) + (1.0 - a) ** (1.0 / 3.0)
    )
    z2 = math.sqrt(max(3.0 * a * a + z1 * z1, 0.0))
    root = math.sqrt(max((3.0 - z1) * (3.0 + z1 + 2.0 * z2), 0.0))
    risco = 3.0 + z2 - root if a >= 0.0 else 3.0 + z2 + root
    return rg * risco


def figure2_source(mass: float = DEFAULT_MASS_MSUN) -> np.ndarray:
    """Torus inner edge on the ISCO at the Figure 2 observation phase."""
    radius = isco_radius(mass, FIGURE2_SPIN)
    return np.array(
        [radius * math.cos(FIGURE2_TORUS_PHI), radius * math.sin(FIGURE2_TORUS_PHI), 0.0],
        dtype=float,
    )


def figure2_scene(mass: float = DEFAULT_MASS_MSUN, resolution: int = 64) -> dict:
    """Torus case. The torus inner distance sits on the Figure 2 ISCO.

    Spin, ISCO radius, and observer radius follow the Figure 2 star setup.
    Inclination, tube radius, field of view, and phase are the values that
    best matched the published image. The emitting object is a torus.
    """
    mass = float(mass) if float(mass) > 1e-8 else DEFAULT_MASS_MSUN
    source = figure2_source(mass)
    scene = normalize_scene(
        {
            "hole": [0.0, 0.0, 0.0],
            "mass": mass,
            "spin": FIGURE2_SPIN,
            "telescope_radius_msun": FIGURE2_OBSERVER_RG * gravitational_radius(mass),
            "source_msun": source.tolist(),
            "source_size_msun": 2.0 * FIGURE2_TUBE_RADIUS_RG * gravitational_radius(mass),
            "source_temperature_k": DEFAULT_SOURCE_TEMPERATURE_K,
            "inclination": FIGURE2_INCLINATION,
            "azimuth": FIGURE2_AZIMUTH,
            "look_yaw_deg": 0.0,
            "look_pitch_deg": 0.0,
            "fov": FIGURE2_FOV,
            "resolution": int(resolution),
            "source_orbit": False,
            "source_kind": SOURCE_TORUS,
        }
    )
    return scene.to_dict()


def disk_transmittance(scene: "Scene" | dict) -> float:
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    value = float(scene.disk_transmittance)
    if not math.isfinite(value):
        return DISK_TRANSMITTANCE_DEFAULT
    return max(0.0, min(1.0, value))


def disk_hit_limit(transmittance: float) -> int:
    """Upper bound on disk hits kept while tracing backward.

    Real transmittance at a hit is at most the control value, because opacity
    only reduces it. Integration stops when the product of those real
    transmittances falls below 0.1. Transmittance 1 with zero opacity never
    meets that test, so the hit count is capped.
    """
    transmit = max(0.0, min(1.0, float(transmittance)))
    if transmit <= 0.0:
        return 1
    if transmit >= 1.0:
        return DISK_HIT_CAP
    hits = 0
    remain = 1.0
    while remain >= DISK_TRANSMIT_STOP and hits < DISK_HIT_CAP:
        hits += 1
        remain *= transmit
    return max(hits, 1)


def disk_inner_radius(scene: "Scene" | dict) -> float:
    """Inner disk radius in solar geometric units. Zero means the ISCO."""
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    if scene.disk_inner_msun > 0.0:
        return float(scene.disk_inner_msun)
    if scene.mass > 1e-8:
        return float(isco_radius(scene.mass, scene.spin))
    return 0.0


def disk_outer_radius(scene: "Scene" | dict) -> float:
    """Outer disk radius in solar geometric units. Zero means 20 times the ISCO."""
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    inner = disk_inner_radius(scene)
    stored = float(scene.disk_outer_msun)
    if stored > inner:
        return stored
    if scene.mass > 1e-8:
        default = DISK_OUTER_ISCO_FACTOR * float(isco_radius(scene.mass, scene.spin))
        if default > inner:
            return default
    return inner * 1.001 if inner > 0.0 else 0.0


def disk_trace_radius_for(mass: float, telescope_radius_msun: float) -> float:
    """Integration reach for disk rays, in solar geometric units."""
    mass_length = gravitational_radius(mass) if float(mass) > 1e-8 else 1.0
    return max(
        DISK_TRACE_REACH_FACTOR * max(float(telescope_radius_msun), 0.0),
        400.0 * mass_length,
    )


def disk_trace_radius(scene: "Scene" | dict) -> float:
    """How far disk rays are followed. The emitting disk ends at the outer radius."""
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    return disk_trace_radius_for(scene.mass, scene.telescope_radius_msun)


def figure3_scene(mass: float = DEFAULT_MASS_MSUN, resolution: int = 64) -> dict:
    """Figure 3 thin-disk case. Spin, inclination, and the ISCO edge are published.

    The observer sits at 100 gravitational radii, as in the paper's screen.
    Field of view 18° is the Gyoto disk-example value; the paper does not state it.
    """
    mass = float(mass) if float(mass) > 1e-8 else DEFAULT_MASS_MSUN
    scene = normalize_scene(
        {
            "hole": [0.0, 0.0, 0.0],
            "mass": mass,
            "spin": FIGURE3_SPIN,
            "telescope_radius_msun": FIGURE3_OBSERVER_RG * gravitational_radius(mass),
            "source_temperature_k": DEFAULT_SOURCE_TEMPERATURE_K,
            "inclination": FIGURE3_INCLINATION,
            "azimuth": FIGURE3_AZIMUTH,
            "look_yaw_deg": 0.0,
            "look_pitch_deg": 0.0,
            "fov": FIGURE3_FOV,
            "resolution": int(resolution),
            "source_kind": SOURCE_DISK,
            "disk_inner_msun": isco_radius(mass, FIGURE3_SPIN),
            "disk_outer_msun": DISK_OUTER_ISCO_FACTOR * isco_radius(mass, FIGURE3_SPIN),
            "disk_transmittance": DISK_TRANSMITTANCE_DEFAULT,
            "source_orbit": False,
        }
    )
    return scene.to_dict()


_GYOTO_DISK_CACHE: dict[tuple[float, float, float, float], object] = {}


def _gyoto_page_thorne_disk(mass: float, spin: float, inner_rg: float, outer_rg: float):
    """Gyoto Page-Thorne disk in hole units, cached for repeated intensity calls."""
    _, gyoto_std = _gyoto_modules()
    key = (round(float(mass), 9), round(float(spin), 9), round(float(inner_rg), 9), round(float(outer_rg), 9))
    cached = _GYOTO_DISK_CACHE.get(key)
    if cached is not None:
        return cached
    metric = gyoto_std.KerrBL()
    metric.spin(clamp_spin(mass, spin))
    disk = gyoto_std.PageThorneDisk()
    disk.metric(metric)
    if inner_rg > 0.0:
        disk.innerRadius(float(inner_rg))
    if outer_rg > 0.0 and math.isfinite(outer_rg):
        disk.outerRadius(float(outer_rg))
    # The disk keeps the +phi orbital sense. Negative spin is a retrograde disk.
    disk.corotating(True)
    _GYOTO_DISK_CACHE[key] = disk
    return disk


def _page_thorne_bolometric(r_rg: float, spin: float) -> float:
    """Page-Thorne bolometric intensity, matching Gyoto for a >= 0.

    Gyoto's PageThorneDisk places the zero-torque radius at the prograde ISCO
    even when the spin is negative, and the flux then becomes NaN. The thin
    disk keeps its +phi orbit, so negative spin uses the retrograde ISCO.
    """
    a = float(spin)
    risco = isco_radius(1.0, a)
    if r_rg <= risco or risco <= 0.0:
        return 0.0
    x0 = math.sqrt(risco)
    acosaao3 = math.acos(max(-1.0, min(1.0, a))) / 3.0
    x1 = 2.0 * math.cos(acosaao3 - math.pi / 3.0)
    x2 = 2.0 * math.cos(acosaao3 + math.pi / 3.0)
    x3 = -2.0 * math.cos(acosaao3)
    xx = math.sqrt(r_rg)
    denom = xx * xx * (xx * xx * xx - 3.0 * xx + 2.0 * a)
    if abs(denom) < 1e-18 or min(x0 - x1, x0 - x2, x0 - x3, xx - x1, xx - x2, xx - x3) <= 0.0:
        return 0.0
    ff = (
        1.5
        / denom
        * (
            xx
            - x0
            - 1.5 * a * math.log(xx / x0)
            - 3.0 * (x1 - a) * (x1 - a) / (x1 * (x1 - x2) * (x1 - x3)) * math.log((xx - x1) / (x0 - x1))
            - 3.0 * (x2 - a) * (x2 - a) / (x2 * (x2 - x1) * (x2 - x3)) * math.log((xx - x2) / (x0 - x2))
            - 3.0 * (x3 - a) * (x3 - a) / (x3 * (x3 - x1) * (x3 - x2)) * math.log((xx - x3) / (x0 - x3))
        )
    )
    intensity = ff / (4.0 * math.pi * math.pi * xx * xx)
    # Gyoto returns bolometricEmission in SI: natural units times 0.001.
    intensity *= 0.001
    if not math.isfinite(intensity) or intensity < 0.0:
        return 0.0
    return float(intensity)


def page_thorne_intensity(radius, mass: float, spin: float) -> np.ndarray:
    """Bolometric disk intensity from the Page-Thorne flux.

    Non-negative spin uses Gyoto PageThorneDisk. Negative spin uses the same
    Page-Thorne formula with the retrograde ISCO, because Gyoto returns NaN.
    """
    radius = np.asarray(radius, dtype=float)
    scalar = radius.ndim == 0
    radius = np.atleast_1d(radius)
    out = np.zeros(radius.shape, dtype=float)
    rg = gravitational_radius(mass)
    if rg <= 0.0:
        return float(out[0]) if scalar else out
    spin = clamp_spin(mass, spin)
    inner = isco_radius(mass, spin) / rg
    disk = None if spin < 0.0 else _gyoto_page_thorne_disk(mass, spin, inner, 0.0)
    for index, value in enumerate(radius.reshape(-1)):
        r_g = float(value) / rg
        if r_g <= inner:
            continue
        if disk is None:
            out.reshape(-1)[index] = _page_thorne_bolometric(r_g, spin)
            continue
        coord = np.array([0.0, r_g, 0.5 * math.pi, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        emitted = float(disk.bolometricEmission(1.0, 0.0, coord))
        out.reshape(-1)[index] = max(emitted, 0.0) if math.isfinite(emitted) else 0.0
    return float(out[0]) if scalar else out


def marck_intensity(radius, mass: float) -> np.ndarray:
    """Equation 24 intensity for a Schwarzschild thin disk.

    The arXiv text of equation 24 mistypes the logarithm. This is the Marck
    flux cited by that equation, with rho = sqrt(r / M). The intensity is
    zero at the ISCO, peaks near 9.55 M, and falls toward zero at large r.
    """
    radius = np.asarray(radius, dtype=float)
    scalar = radius.ndim == 0
    radius = np.atleast_1d(radius)
    out = np.zeros(radius.shape, dtype=float)
    rg = gravitational_radius(mass)
    if rg <= 0.0:
        return float(out[0]) if scalar else out
    risco = 6.0 * rg
    for index, value in enumerate(radius.reshape(-1)):
        r = float(value)
        if r <= risco:
            continue
        rho = math.sqrt(r / rg)
        arg = (3.0 - 2.0 * math.sqrt(2.0)) * (rho + math.sqrt(3.0)) / (rho - math.sqrt(3.0))
        if arg <= 0.0:
            continue
        brace = rho - math.sqrt(6.0) + 0.5 * math.sqrt(3.0) * math.log(arg)
        intensity = brace / ((rho * rho - 3.0) * rho ** 5)
        if math.isfinite(intensity) and intensity > 0.0:
            out.reshape(-1)[index] = intensity
    return float(out[0]) if scalar else out


def disk_emitted_intensity(radius, mass: float, spin: float) -> np.ndarray:
    """Disk intensity at the given radii. Spin 0 uses equation 24."""
    if abs(float(spin)) < 1e-12:
        return marck_intensity(radius, mass)
    return page_thorne_intensity(radius, mass, spin)


def disk_peak_intensity(scene: "Scene" | dict) -> float:
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    rin = disk_inner_radius(scene)
    if rin <= 0.0:
        return 1.0
    rout = max(disk_outer_radius(scene), rin * 1.001)
    radii = np.geomspace(rin * 1.001, min(rin * 40.0, rout), 256)
    peak = float(np.max(disk_emitted_intensity(radii, scene.mass, scene.spin)))
    return peak if peak > 0.0 else 1.0


def disk_hit_radius(scene: "Scene" | dict, hit_xyz) -> np.ndarray:
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    pts = np.asarray(hit_xyz, dtype=float).reshape(-1, 3)
    rel = pts - scene.hole
    return np.hypot(rel[:, 0], rel[:, 1])


def disk_temperature(scene: "Scene" | dict, hit_xyz) -> np.ndarray:
    """Disk spectrum temperature. The scene temperature sets the blackbody."""
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    radii = disk_hit_radius(scene, hit_xyz)
    return np.full(radii.shape, float(scene.source_temperature_k), dtype=float)


def disk_intensity_scale(scene: "Scene" | dict, hit_xyz) -> np.ndarray:
    """Equation-24 intensity relative to the disk peak, from 0 to 1."""
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    radii = disk_hit_radius(scene, hit_xyz)
    intensity = disk_emitted_intensity(radii, scene.mass, scene.spin)
    peak = disk_peak_intensity(scene)
    return np.clip(intensity / peak, 0.0, 1.0)


def disk_opacity(scene: "Scene" | dict, hit_xyz) -> np.ndarray:
    """Disk opacity from the normalized emitted intensity.

    This matches the thin-disk mesh alpha: the normalized intensity, set to 0
    below 1e-3 of the peak.
    """
    scale = disk_intensity_scale(scene, hit_xyz)
    opacity = np.where(scale >= DISK_OPACITY_FLOOR, scale, 0.0)
    return np.clip(opacity, 0.0, 1.0)


def disk_real_transmittance(scene: "Scene" | dict, hit_xyz) -> np.ndarray:
    """Transmittance after the local disk opacity.

    real transmittance = transmittance * (1 - opacity).
    """
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    opacity = disk_opacity(scene, hit_xyz)
    return disk_transmittance(scene) * (1.0 - opacity)


def disk_opacity_table(scene: "Scene" | dict) -> tuple[float, float, np.ndarray]:
    """Opacity samples on a log radius grid, in Kerr units where the mass is 1."""
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    unit = trace_unit(scene)
    rin = max(float(disk_inner_radius(scene)), 1e-12)
    rout = max(float(disk_outer_radius(scene)), rin * 1.001)
    radii = np.geomspace(rin, rout, DISK_OPACITY_SAMPLES)
    points = np.column_stack([radii, np.zeros_like(radii), np.zeros_like(radii)]) + np.asarray(scene.hole, dtype=float)
    opacity = np.ascontiguousarray(disk_opacity(scene, points), dtype=np.float64)
    return rin / unit, rout / unit, opacity


def horizon_radius(mass: float, spin: float) -> float:
    """Horizon radius in solar geometric units. Mass is in solar masses and spin is a/M."""
    mass = float(mass)
    spin = clamp_spin(mass, spin)
    rg = gravitational_radius(mass)
    if rg <= 0.0:
        return 0.0
    return rg * (1.0 + math.sqrt(max(1.0 - spin * spin, 0.0)))


def cartesian_to_bl(xyz: Iterable[float]) -> tuple[float, float, float]:
    x, y, z = [float(v) for v in xyz]
    r = math.sqrt(x * x + y * y + z * z)
    if r < 1e-15:
        return 0.0, 0.0, 0.0
    theta = math.acos(max(-1.0, min(1.0, z / r)))
    phi = math.atan2(y, x)
    return r, theta, phi


def bl_to_cartesian(r: float, theta: float, phi: float) -> np.ndarray:
    s = math.sin(theta)
    return np.array(
        [r * s * math.cos(phi), r * s * math.sin(phi), r * math.cos(theta)],
        dtype=float,
    )


def cartesian_velocity_to_bl(
    xyz: Iterable[float], velocity: Iterable[float]
) -> tuple[float, float, float]:
    r, theta, phi = cartesian_to_bl(xyz)
    vx, vy, vz = [float(v) for v in velocity]
    st, ct = math.sin(theta), math.cos(theta)
    sp, cp = math.sin(phi), math.cos(phi)
    rdot = st * cp * vx + st * sp * vy + ct * vz
    r_safe = max(r, 1e-14)
    thetadot = (ct * cp * vx + ct * sp * vy - st * vz) / r_safe
    if abs(st) < 1e-12:
        phidot = 0.0
    else:
        phidot = (-sp * vx + cp * vy) / (r_safe * st)
    return rdot, thetadot, phidot


def bl_velocity_to_cartesian(
    xyz: Iterable[float], rdot: float, thetadot: float, phidot: float
) -> np.ndarray:
    r, theta, phi = cartesian_to_bl(xyz)
    st, ct = math.sin(theta), math.cos(theta)
    sp, cp = math.sin(phi), math.cos(phi)
    vx = st * cp * rdot + r * ct * cp * thetadot - r * st * sp * phidot
    vy = st * sp * rdot + r * ct * sp * thetadot + r * st * cp * phidot
    vz = ct * rdot - r * st * thetadot
    return np.array([vx, vy, vz], dtype=float)


def world_to_hole(scene: Scene, xyz: Iterable[float]) -> np.ndarray:
    return np.asarray(xyz, dtype=float) - scene.hole


def observer_direction(scene: Scene) -> np.ndarray:
    """Unit vector from the hole to the telescope."""
    theta = math.radians(scene.inclination)
    phi = math.radians(scene.azimuth)
    return bl_to_cartesian(1.0, theta, phi)


def observer_position(scene: Scene) -> np.ndarray:
    return scene.hole + telescope_radius(scene) * observer_direction(scene)


def frequency_ratio_batch(scene: Scene, hit_xyz, look_direction) -> np.ndarray:
    """Gyoto redshift factor g = nu_obs / nu_em for each hit."""
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    hits = np.asarray(hit_xyz, dtype=float).reshape(-1, 3)
    looks = np.asarray(look_direction, dtype=float).reshape(-1, 3)
    if looks.shape[0] == 1 and hits.shape[0] > 1:
        looks = np.repeat(looks, hits.shape[0], axis=0)
    return np.array(
        [frequency_ratio(scene, hits[i], looks[i]) for i in range(hits.shape[0])],
        dtype=float,
    )


def frequency_ratio(scene: Scene, hit_xyz: Iterable[float], look_direction: Iterable[float]) -> float:
    """Gyoto redshift factor g = nu_obs / nu_em.

    The telescope measures the incoming photon. The emitter 4-velocity comes
    from the Gyoto torus or Page-Thorne disk. g < 1 is a redshift, g > 1 is a blueshift.
    """
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    if scene.mass <= 1e-8:
        return 1.0
    return _gyoto_frequency_ratio(scene, hit_xyz, look_direction)


def _camera_frame(look: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    look = np.asarray(look, dtype=float)
    look = look / max(float(np.linalg.norm(look)), 1e-15)
    up_ref = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(look, up_ref))) > 0.95:
        up_ref = np.array([0.0, 1.0, 0.0])
    right = np.cross(look, up_ref)
    right = right / max(float(np.linalg.norm(right)), 1e-15)
    up = np.cross(right, look)
    up = up / max(float(np.linalg.norm(up)), 1e-15)
    return look, right, up


def telescope_basis(scene: Scene) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Observer position, look direction, camera right, camera up.

    Zero yaw and pitch aim the telescope centre at the hole. Positive yaw turns
    the look direction toward camera right. Positive pitch turns it toward camera up.
    """
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    origin = observer_position(scene)
    to_hole = scene.hole - origin
    hole_norm = float(np.linalg.norm(to_hole))
    look0 = to_hole / hole_norm if hole_norm > 1e-15 else np.array([1.0, 0.0, 0.0])
    look0, right0, up0 = _camera_frame(look0)
    yaw = math.radians(float(scene.look_yaw_deg))
    pitch = math.radians(float(scene.look_pitch_deg))
    look = look0 * math.cos(yaw) + right0 * math.sin(yaw)
    look = look * math.cos(pitch) + up0 * math.sin(pitch)
    look, right, up = _camera_frame(look)
    return origin, look, right, up


def source_hit_mask(scene: Scene, xyz, times=None) -> np.ndarray:
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    pts = np.asarray(xyz, dtype=float).reshape(-1, 3)
    radius = source_radius(scene)
    tol = max(1e-4, 1e-6 * max(radius, 1.0))
    if scene.source_kind == SOURCE_DISK:
        rel = pts - scene.hole
        rho = np.hypot(rel[:, 0], rel[:, 1])
        rin = disk_inner_radius(scene)
        rout = disk_outer_radius(scene)
        plane = max(1e-4, 1e-5 * max(rin, 1.0))
        return (np.abs(rel[:, 2]) <= plane) & (rho >= rin - plane) & (rho <= rout + plane)
    # The torus is fixed. A hit depends on the ray position, not on the hitting time.
    dist = torus_surface_distance(scene, pts)
    minor = torus_minor_radius(scene)
    return np.abs(dist - minor) <= max(tol, 1e-4 * max(minor, 1.0))


def limb_factor(scene: Scene, hit_xyz, direction, center=None) -> float:
    """Linear limb darkening from the cosine between the surface normal and the ray."""
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    if scene.source_kind == SOURCE_DISK:
        return 1.0
    if scene.source_kind == SOURCE_TORUS or center is None:
        center = torus_tube_centers(scene, hit_xyz)[0]
    normal = np.asarray(hit_xyz, dtype=float) - np.asarray(center, dtype=float)
    nrm = float(np.linalg.norm(normal))
    direc = np.asarray(direction, dtype=float)
    dnm = float(np.linalg.norm(direc))
    if nrm < 1e-15 or dnm < 1e-15:
        return 1.0
    mu = abs(float(np.dot(normal / nrm, direc / dnm)))
    mu = min(1.0, max(0.0, mu))
    return float(1.0 - LIMB_DARKENING * (1.0 - mu))


def limb_factor_batch(scene: Scene, hit_xyz, direction, centers=None) -> np.ndarray:
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    hits = np.asarray(hit_xyz, dtype=float).reshape(-1, 3)
    dirs = np.asarray(direction, dtype=float).reshape(-1, 3)
    if scene.source_kind == SOURCE_DISK:
        return np.ones(hits.shape[0], dtype=float)
    if scene.source_kind == SOURCE_TORUS or centers is None:
        normal = hits - torus_tube_centers(scene, hits)
    else:
        normal = hits - np.asarray(centers, dtype=float).reshape(-1, 3)
    nrm = np.linalg.norm(normal, axis=1)
    dnm = np.linalg.norm(dirs, axis=1)
    mu = np.ones(hits.shape[0], dtype=float)
    ok = (nrm > 1e-15) & (dnm > 1e-15)
    if np.any(ok):
        mu[ok] = np.abs(np.sum((normal[ok] / nrm[ok, None]) * (dirs[ok] / dnm[ok, None]), axis=1))
    mu = np.clip(mu, 0.0, 1.0)
    return 1.0 - LIMB_DARKENING * (1.0 - mu)


# Gyoto Screen pixels are 1-based. Canvas row 0 is the top of the image, which
# is the Screen row with the largest j. Corner samples sit on the Screen pixel edges.
_SCREEN_CORNERS = {
    "center": (0.0, 0.0),
    "bl": (-0.5, -0.5),
    "br": (0.5, -0.5),
    "tl": (-0.5, 0.5),
    "tr": (0.5, 0.5),
}
_GYOTO_OBSKIND_ZAMO = 2
_SCREEN_LOCK = threading.Lock()
_SCREEN_CACHE: dict = {"key": None, "metric": None, "screen": None}


def _screen_key(scene: Scene, resolution: int) -> tuple:
    return (
        tuple(float(v) for v in np.asarray(scene.hole, dtype=float).reshape(3)),
        float(scene.mass),
        float(scene.spin),
        float(scene.telescope_radius_msun),
        float(scene.inclination),
        float(scene.azimuth),
        float(scene.look_yaw_deg),
        float(scene.look_pitch_deg),
        float(scene.fov),
        int(resolution),
    )


def _build_telescope_screen(scene: Scene, resolution: int):
    """Gyoto Screen aimed with the scene telescope, in hole units."""
    gyoto_core, gyoto_std = _gyoto_modules()
    scale = trace_unit(scene)
    rel = world_to_hole(scene, observer_position(scene)) / scale
    radius, theta, phi = cartesian_to_bl(rel)
    theta = min(max(theta, 1e-6), math.pi - 1e-6)
    metric = gyoto_std.KerrBL()
    metric.spin(0.0 if scene.mass <= 1e-8 else float(scene.spin))
    screen = gyoto_core.Screen()
    screen.metric(metric)
    screen.observerKind("ZAMO")
    screen.anglekind("EquatorialAngles")
    # Position after the observing date. A later time() call is not required.
    screen.time(0.0)
    screen.setObserverPos([0.0, float(radius), float(theta), float(phi)])
    screen.fieldOfView(math.radians(float(scene.fov)))
    screen.resolution(int(resolution))
    # Positive app yaw turns the look toward camera right. Screen dangle1 turns the other way.
    screen.dangle1(-math.radians(float(scene.look_yaw_deg)))
    screen.dangle2(-math.radians(float(scene.look_pitch_deg)))
    return screen, metric


def telescope_screen(scene: Scene | dict, resolution: int | None = None):
    """Gyoto Screen whose resolution is the telescope image pixel count."""
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    if resolution is None:
        resolution = int(scene.resolution)
    resolution = max(1, int(resolution))
    key = _screen_key(scene, resolution)
    with _SCREEN_LOCK:
        cached = _SCREEN_CACHE["screen"]
        if _SCREEN_CACHE["key"] == key and cached is not None:
            return cached
        screen, metric = _build_telescope_screen(scene, resolution)
        _SCREEN_CACHE["key"] = key
        _SCREEN_CACHE["metric"] = metric
        _SCREEN_CACHE["screen"] = screen
        return screen


def _screen_pixel(i: int, j: int, resolution: int, corner: str) -> tuple[float, float]:
    if corner not in _SCREEN_CORNERS:
        raise ValueError(f"unknown corner {corner}")
    di, dj = _SCREEN_CORNERS[corner]
    # Canvas i grows right, matching Screen i. Canvas j grows down; Screen j grows up.
    return float(i) + 1.0 + di, float(resolution - j) + dj


def _screen_pixel_angles(screen, i_pix: float, j_pix: float) -> tuple[float, float]:
    """Screen sky angles for a pixel index, including pixel-edge samples."""
    npix = int(screen.resolution())
    fov = float(screen.fieldOfView())
    kind = str(screen.anglekind())
    if kind == "Rectilinear":
        if fov >= math.pi:
            raise ValueError("Rectilinear Screen field of view must be below 180 degrees")
        delta = 2.0 * math.tan(0.5 * fov) / float(npix)
    elif kind == "EquatorialAngles":
        delta = fov / float(npix)
    else:
        raise ValueError(f"unsupported Screen angle kind {kind}")
    yscr = delta * (float(j_pix) - 0.5 * (npix + 1))
    xscr = -delta * (float(i_pix) - 0.5 * (npix + 1))
    return xscr, yscr


def screen_photon(
    scene: Scene | dict, i: int, j: int, resolution: int, corner: str = "center"
) -> np.ndarray:
    """Incoming photon 8-coordinate from Gyoto Screen.getRayTriad for one telescope pixel."""
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    screen = telescope_screen(scene, resolution)
    i_pix, j_pix = _screen_pixel(i, j, int(resolution), corner)
    coord = np.zeros(8, dtype=float)
    if corner == "center":
        screen.getRayTriad(int(i_pix), int(j_pix), coord)
    else:
        xscr, yscr = _screen_pixel_angles(screen, i_pix, j_pix)
        screen.getRayTriad(float(xscr), float(yscr), coord)
    return coord


def _photon_look_direction(coord: Iterable[float]) -> np.ndarray:
    """Look direction opposite the incoming Screen photon."""
    coord = np.asarray(coord, dtype=float).reshape(8)
    xyz = bl_to_cartesian(float(coord[1]), float(coord[2]), float(coord[3]))
    incoming = bl_velocity_to_cartesian(xyz, float(coord[5]), float(coord[6]), float(coord[7]))
    norm = float(np.linalg.norm(incoming))
    if norm < 1e-15:
        return np.array([1.0, 0.0, 0.0])
    return -incoming / norm


def pixel_look_direction(
    scene: Scene, i: int, j: int, resolution: int, corner: str = "center"
) -> np.ndarray:
    """Look direction for telescope pixel (i, j). j=0 is the top row.

    The pixel is a Gyoto Screen pixel. Resolution is the Screen pixel count.
    """
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    return _photon_look_direction(screen_photon(scene, i, j, resolution, corner))


def _screen_tetrad(screen):
    metric = screen.metric()
    pos = np.zeros(4, dtype=float)
    screen.getObserverPos(pos)
    fourvel = np.zeros(4, dtype=float)
    screen1 = np.zeros(4, dtype=float)
    screen2 = np.zeros(4, dtype=float)
    screen3 = np.zeros(4, dtype=float)
    metric.observerTetrad(_GYOTO_OBSKIND_ZAMO, pos, fourvel, screen1, screen2, screen3)
    return pos, fourvel, screen1, screen2, screen3


def _screen_photons(screen, i_pix: np.ndarray, j_pix: np.ndarray) -> np.ndarray:
    """Photon 8-coordinates for Screen pixel indices, matching getRayTriad."""
    i_pix = np.asarray(i_pix, dtype=float).reshape(-1)
    j_pix = np.asarray(j_pix, dtype=float).reshape(-1)
    npix = int(screen.resolution())
    fov = float(screen.fieldOfView())
    kind = str(screen.anglekind())
    if kind == "Rectilinear":
        delta = 2.0 * math.tan(0.5 * fov) / float(npix)
    else:
        delta = fov / float(npix)
    yscr = delta * (j_pix - 0.5 * (npix + 1))
    xscr = -delta * (i_pix - 0.5 * (npix + 1))
    if kind == "Rectilinear":
        angle_a = np.arctan(np.sqrt(xscr * xscr + yscr * yscr))
        angle_b = np.arctan2(yscr, xscr)
    else:
        angle_a = np.arccos(np.clip(np.cos(xscr) * np.cos(yscr), -1.0, 1.0))
        angle_b = np.arctan2(np.tan(yscr), np.sin(xscr))
    angle_a = np.mod(angle_a + math.pi, 2.0 * math.pi) - math.pi
    flip = angle_a < 0.0
    angle_a = np.where(flip, -angle_a, angle_a)
    angle_b = np.where(flip, angle_b + math.pi, angle_b)
    angle_b = np.mod(angle_b, 2.0 * math.pi)
    sa = np.sin(angle_a)
    vel0 = -sa * np.cos(angle_b)
    vel1 = -sa * np.sin(angle_b)
    vel2 = -np.cos(angle_a)
    d1 = float(screen.dangle1())
    d2 = float(screen.dangle2())
    c1, s1 = math.cos(d1), math.sin(d1)
    rot0 = c1 * vel0 + s1 * vel2
    rot1 = vel1
    rot2 = -s1 * vel0 + c1 * vel2
    c2, s2 = math.cos(d2), math.sin(d2)
    vel0 = rot0
    vel1 = c2 * rot1 - s2 * rot2
    vel2 = s2 * rot1 + c2 * rot2
    paln = float(screen.PALN())
    cp, sp = math.cos(math.pi - paln), math.sin(math.pi - paln)
    pal0 = cp * vel0 - sp * vel1
    pal1 = sp * vel0 + cp * vel1
    vel0, vel1 = pal0, pal1
    pos, fourvel, screen1, screen2, screen3 = _screen_tetrad(screen)
    photons = np.zeros((i_pix.shape[0], 8), dtype=float)
    photons[:, :4] = pos
    photons[:, 4:] = (
        vel0[:, None] * screen1
        + vel1[:, None] * screen2
        + vel2[:, None] * screen3
        + fourvel
    )
    return photons


def _photons_to_look(photons: np.ndarray) -> np.ndarray:
    photons = np.asarray(photons, dtype=float).reshape(-1, 8)
    radius = photons[:, 1]
    theta = photons[:, 2]
    phi = photons[:, 3]
    st, ct = np.sin(theta), np.cos(theta)
    sp, cp = np.sin(phi), np.cos(phi)
    rdot, thetadot, phidot = photons[:, 5], photons[:, 6], photons[:, 7]
    vx = st * cp * rdot + radius * ct * cp * thetadot - radius * st * sp * phidot
    vy = st * sp * rdot + radius * ct * sp * thetadot + radius * st * cp * phidot
    vz = ct * rdot - radius * st * thetadot
    incoming = np.column_stack([vx, vy, vz])
    norm = np.linalg.norm(incoming, axis=1, keepdims=True)
    norm = np.maximum(norm, 1e-15)
    return -incoming / norm


def screen_chunk_directions(
    scene: Scene | dict,
    resolution: int,
    j0: int,
    j1: int,
    corners: tuple[str, ...] = ("center", "bl", "br", "tl", "tr"),
) -> np.ndarray:
    """Look directions for canvas rows [j0, j1). Pixel-major, corners inside each pixel."""
    if not isinstance(scene, Scene):
        scene = normalize_scene(scene)
    resolution = int(resolution)
    screen = telescope_screen(scene, resolution)
    rows = np.arange(int(j0), int(j1), dtype=float)
    cols = np.arange(resolution, dtype=float)
    grid_i, grid_j = np.meshgrid(cols, rows)
    looks = []
    for corner in corners:
        di, dj = _SCREEN_CORNERS[corner]
        i_pix = grid_i + 1.0 + di
        j_pix = (resolution - grid_j) + dj
        photons = _screen_photons(screen, i_pix, j_pix)
        looks.append(_photons_to_look(photons))
    stacked = np.stack(looks, axis=1).reshape(-1, 3)
    return stacked


def sample_bundle_rays(scene: Scene, i: int, j: int) -> list[tuple[np.ndarray, np.ndarray]]:
    origin = observer_position(scene)
    res = scene.resolution
    rays = []
    for corner in ("center", "bl", "br", "tl", "tr"):
        rays.append((origin.copy(), pixel_look_direction(scene, i, j, res, corner)))
    return rays


@dataclass
class RayResult:
    status: str
    position: np.ndarray
    path: np.ndarray
    hit_uv: tuple[float, float] | None = None
    hit_dir: np.ndarray | None = None
    redshift: float | None = None
    hits: list | None = None
    hit_redshifts: list | None = None
    end_status: str | None = None

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "position": self.position.tolist(),
            "path": self.path.tolist(),
            "hit_uv": None if self.hit_uv is None else [self.hit_uv[0], self.hit_uv[1]],
            "hit_dir": None if self.hit_dir is None else np.asarray(self.hit_dir, dtype=float).tolist(),
            "redshift": None if self.redshift is None else float(self.redshift),
            "hits": None if self.hits is None else [np.asarray(hit, dtype=float).tolist() for hit in self.hits],
            "hit_redshifts": None if self.hit_redshifts is None else [float(g) for g in self.hit_redshifts],
            "end_status": self.status if self.end_status is None else self.end_status,
        }


def _segment_disk_hit(scene: Scene, prev: np.ndarray, cur: np.ndarray) -> np.ndarray | None:
    """First equatorial-disk hit on the segment from prev to cur."""
    hole = np.asarray(scene.hole, dtype=float)
    z0 = float(prev[2] - hole[2])
    z1 = float(cur[2] - hole[2])
    if z0 * z1 > 0.0:
        return None
    dz = z0 - z1
    if abs(dz) < 1e-15:
        if abs(z0) > 1e-9:
            return None
        t_hit = 0.0
    else:
        t_hit = z0 / dz
    if t_hit < -1e-9 or t_hit > 1.0 + 1e-9:
        return None
    t_hit = min(1.0, max(0.0, t_hit))
    hit = np.asarray(prev, dtype=float) + t_hit * (np.asarray(cur, dtype=float) - np.asarray(prev, dtype=float))
    hit[2] = hole[2]
    rho = float(math.hypot(hit[0] - hole[0], hit[1] - hole[1]))
    if rho < disk_inner_radius(scene) or rho > disk_outer_radius(scene):
        return None
    return hit


def _straight_disk(scene: Scene, origin: np.ndarray, direction: np.ndarray) -> RayResult:
    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    end = origin + direction * float(scene.max_time)
    hit = _segment_disk_hit(scene, origin, end)
    if hit is None:
        path = np.vstack([origin, end])
        return RayResult(STATUS_MISS, end, path)
    path = np.vstack([origin, hit])
    return RayResult(STATUS_SOURCE, hit, path, None, direction.copy(), 1.0)


def _straight_torus(scene: Scene, origin: np.ndarray, direction: np.ndarray) -> RayResult:
    """Straight-ray hit on the torus, used when there is no black hole."""
    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    minor = torus_minor_radius(scene)
    end_t = float(scene.max_time)
    steps = 240
    prev = origin.copy()
    prev_d = float(torus_surface_distance(scene, prev)[0])
    if prev_d <= minor:
        hit = snap_to_torus(scene, prev)
        return RayResult(STATUS_SOURCE, hit, np.vstack([origin, hit]), None, direction.copy(), 1.0)
    for k in range(1, steps + 1):
        cur = origin + direction * (end_t * k / steps)
        cur_d = float(torus_surface_distance(scene, cur)[0])
        if cur_d <= minor:
            lo, hi = 0.0, 1.0
            for _ in range(28):
                mid = 0.5 * (lo + hi)
                point = prev + mid * (cur - prev)
                if float(torus_surface_distance(scene, point)[0]) <= minor:
                    hi = mid
                else:
                    lo = mid
            hit = snap_to_torus(scene, prev + hi * (cur - prev))
            path = np.vstack([origin, hit])
            return RayResult(STATUS_SOURCE, hit, path, None, direction.copy(), 1.0)
        prev, prev_d = cur, cur_d
    path = np.vstack([origin, origin + direction * end_t])
    return RayResult(STATUS_MISS, path[-1], path)


def _straight_source(scene: Scene, origin: np.ndarray, direction: np.ndarray) -> RayResult:
    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    if scene.source_kind == SOURCE_DISK:
        return _straight_disk(scene, origin, direction)
    return _straight_torus(scene, origin, direction)


def _gyoto_modules():
    import gyoto.core
    import gyoto.std

    gyoto.core.verbose(0)
    return gyoto.core, gyoto.std


def _gyoto_observer_fourvel(metric, pos4) -> list[float]:
    """Static 4-velocity, or a ZAMO where no static observer exists."""
    gtt = float(metric.gmunu(pos4, 0, 0))
    if gtt < -1e-12:
        return [1.0 / math.sqrt(-gtt), 0.0, 0.0, 0.0]
    gtp = float(metric.gmunu(pos4, 0, 3))
    gpp = float(metric.gmunu(pos4, 3, 3))
    omega = -gtp / gpp if abs(gpp) > 1e-18 else 0.0
    aa = gtt + 2.0 * gtp * omega + gpp * omega * omega
    if aa >= -1e-18:
        return [1.0, 0.0, 0.0, 0.0]
    ut = 1.0 / math.sqrt(-aa)
    return [ut, 0.0, 0.0, omega * ut]


def _gyoto_rmax(scene: Scene) -> float:
    scale = trace_unit(scene)
    reach = float(scene.telescope_radius_msun) + float(np.linalg.norm(scene.source_msun)) + float(scene.source_size_msun)
    if scene.source_kind == SOURCE_DISK:
        reach = max(reach, disk_trace_radius(scene) + float(scene.telescope_radius_msun))
    return max(reach / scale, 10.0) * 1.5


def _gyoto_astrobj(scene: Scene, metric):
    """Gyoto torus or Page-Thorne disk for this scene, in hole units."""
    _, gyoto_std = _gyoto_modules()
    scale = trace_unit(scene)
    rmax = _gyoto_rmax(scene)
    if scene.source_kind == SOURCE_DISK:
        disk = gyoto_std.PageThorneDisk()
        disk.metric(metric)
        disk.innerRadius(disk_inner_radius(scene) / scale)
        disk.outerRadius(disk_outer_radius(scene) / scale)
        # Disk orbital sense stays +phi. Negative a/M is a retrograde hole spin.
        disk.corotating(True)
        disk.rMax(rmax)
        return disk
    spectrum = gyoto_std.BlackBody()
    spectrum.temperature(float(scene.source_temperature_k))
    torus = gyoto_std.Torus()
    torus.metric(metric)
    torus.largeRadius(torus_major_radius(scene) / scale)
    torus.smallRadius(torus_minor_radius(scene) / scale)
    torus.spectrum(spectrum)
    torus.opticallyThin(False)
    torus.rMax(rmax)
    return torus


def _gyoto_properties(scene: Scene):
    gyoto_core, _ = _gyoto_modules()
    buf = {
        "redshift": np.zeros(1, dtype=float),
        "time": np.full(1, np.finfo(float).max, dtype=float),
        "impact": np.full(16, np.finfo(float).max, dtype=float),
    }
    data = gyoto_core.AstrobjProperties()
    data.redshift = gyoto_core.array_double.fromnumpy1(buf["redshift"])
    data.time = gyoto_core.array_double.fromnumpy1(buf["time"])
    data.impactcoords = gyoto_core.array_double.fromnumpy1(buf["impact"])
    if scene.source_kind == SOURCE_DISK:
        buf["user4"] = np.zeros(1, dtype=float)
        data.user4 = gyoto_core.array_double.fromnumpy1(buf["user4"])
    else:
        buf["intensity"] = np.zeros(1, dtype=float)
        data.intensity = gyoto_core.array_double.fromnumpy1(buf["intensity"])
    data.init()
    return data, buf


def _bl_to_world(scene: Scene, coord) -> np.ndarray:
    scale = trace_unit(scene)
    xyz = bl_to_cartesian(float(coord[1]), float(coord[2]), float(coord[3])) * scale
    return xyz + scene.hole


def _gyoto_torus_distance2(scene: Scene, astrobj, xyz) -> float:
    """Gyoto torus function at a photon position, in hole units.

    The torus is fixed in space, so the hitting time is not used.
    """
    scale = trace_unit(scene)
    rel = world_to_hole(scene, xyz) / scale
    rr, theta, phi = cartesian_to_bl(rel)
    coord = [0.0, float(rr), float(theta), float(phi)]
    return float(astrobj(coord))


def _torus_surface_crossing(
    scene: Scene,
    astrobj,
    path: np.ndarray,
    times: np.ndarray,
) -> tuple[np.ndarray, float] | None:
    """First torus-surface crossing. The torus does not move, so only position matters."""
    if path.shape[0] == 0:
        return None
    scale = trace_unit(scene)
    minor2 = (torus_minor_radius(scene) / scale) ** 2
    prev = np.asarray(path[0], dtype=float)
    prev_t = float(times[0]) if len(times) else 0.0
    if _gyoto_torus_distance2(scene, astrobj, prev) <= minor2:
        return snap_to_torus(scene, prev), prev_t
    for i in range(1, len(path)):
        cur = np.asarray(path[i], dtype=float)
        cur_t = float(times[i]) if i < len(times) else prev_t
        if _gyoto_torus_distance2(scene, astrobj, cur) <= minor2:
            lo, hi = 0.0, 1.0
            for _ in range(28):
                mid = 0.5 * (lo + hi)
                point = prev + mid * (cur - prev)
                if _gyoto_torus_distance2(scene, astrobj, point) <= minor2:
                    hi = mid
                else:
                    lo = mid
            time = prev_t + hi * (cur_t - prev_t)
            point = prev + hi * (cur - prev)
            return snap_to_torus(scene, point), time
        prev, prev_t = cur, cur_t
    return None


def _disk_surface_point(scene: Scene, point: np.ndarray) -> np.ndarray:
    """Place a disk hit on the equatorial disk between the inner and outer edges."""
    hit = np.asarray(point, dtype=float).copy()
    hit[2] = scene.hole[2]
    rel = hit - scene.hole
    rho = float(math.hypot(rel[0], rel[1]))
    rin = disk_inner_radius(scene)
    rout = disk_outer_radius(scene)
    if rho < 1e-15:
        hit[0] = scene.hole[0] + rin
        hit[1] = scene.hole[1]
        return hit
    if rho < rin:
        hit[0] = scene.hole[0] + rel[0] * (rin / rho)
        hit[1] = scene.hole[1] + rel[1] * (rin / rho)
    elif rho > rout:
        hit[0] = scene.hole[0] + rel[0] * (rout / rho)
        hit[1] = scene.hole[1] + rel[1] * (rout / rho)
    return hit


def _photon_world_path(photon, scene: Scene) -> tuple[np.ndarray, np.ndarray]:
    n = int(photon.get_nelements())
    if n <= 0:
        origin = observer_position(scene)
        return origin.reshape(1, 3), np.zeros(1, dtype=float)
    scale = trace_unit(scene)
    x = np.zeros(n)
    y = np.zeros(n)
    z = np.zeros(n)
    times = np.zeros(n, dtype=float)
    photon.get_xyz(x, y, z)
    photon.get_t(times)
    path = np.column_stack([x, y, z]) * scale + scene.hole
    times = times * scale
    # Gyoto stores the backward integration from the far end to the observer.
    if n > 1 and times[0] < times[-1]:
        path = path[::-1]
        times = times[::-1]
    return path, times


def _normalize_observed_frequency(metric, coord: np.ndarray) -> np.ndarray:
    """Scale the photon so the telescope measures frequency 1, as Gyoto does."""
    coord = np.asarray(coord, dtype=float).copy()
    u_obs = _gyoto_observer_fourvel(metric, coord[:4])
    nu_obs = abs(float(metric.ScalarProd(coord[:4], u_obs, coord[4:])))
    if nu_obs > 1e-15:
        coord[4:] /= nu_obs
    return coord


def _gyoto_frequency_ratio(scene: Scene, hit_xyz, look_direction) -> float:
    """g = nu_obs / nu_em using the Gyoto metric and emitter 4-velocity."""
    gyoto_core, gyoto_std = _gyoto_modules()
    unit = trace_unit(scene)
    origin = observer_position(scene)
    incoming = -np.asarray(look_direction, dtype=float)
    norm = float(np.linalg.norm(incoming))
    if norm < 1e-15:
        return 1.0
    incoming = incoming / norm
    rel = world_to_hole(scene, origin) / unit
    r, theta, phi = cartesian_to_bl(rel)
    rdot, thetadot, phidot = cartesian_velocity_to_bl(rel, incoming)
    metric = gyoto_std.KerrBL()
    metric.spin(scene.spin)
    coord = np.array([0.0, r, theta, phi, 0.0, rdot, thetadot, phidot], dtype=float)
    metric.nullifyCoord(coord)
    coord = _normalize_observed_frequency(metric, coord)
    u_obs = _gyoto_observer_fourvel(metric, coord[:4])
    nu_obs = abs(float(metric.ScalarProd(coord[:4], u_obs, coord[4:])))
    astrobj = _gyoto_astrobj(scene, metric)
    hit_g = world_to_hole(scene, hit_xyz) / unit
    rr, th, ph = cartesian_to_bl(hit_g)
    emit_pos = np.array([0.0, rr, th, ph], dtype=float)
    emit_vel = np.zeros(4, dtype=float)
    try:
        astrobj.getVelocity(emit_pos, emit_vel)
    except Exception:
        return 1.0
    if not np.all(np.isfinite(emit_vel)) or float(emit_vel[0]) <= 0.0:
        return 1.0
    # Stationary Kerr: E = -p_t and L = p_phi are conserved.
    p_t = sum(float(metric.gmunu(coord[:4], 0, mu)) * float(coord[4 + mu]) for mu in range(4))
    p_phi = sum(float(metric.gmunu(coord[:4], 3, mu)) * float(coord[4 + mu]) for mu in range(4))
    nu_em = -(float(emit_vel[0]) * p_t + float(emit_vel[3]) * p_phi)
    if nu_em <= 1e-15 or nu_obs <= 0.0:
        return 1.0
    return float(nu_obs / nu_em)


def _gyoto_photon(gyoto_core, metric, astrobj, coord, scene: Scene, scale: float):
    photon = gyoto_core.Photon()
    photon.metric(metric)
    photon.astrobj(astrobj)
    photon.initCoord(np.asarray(coord, dtype=float))
    photon.adaptive(True)
    photon.deltaMax(0.4)
    photon.deltaMaxOverR(0.05)
    photon.tMin(-scene.max_time / scale)
    return photon


def _gyoto_coord_at(photon, index: int) -> np.ndarray:
    gyoto_core, _ = _gyoto_modules()
    dest = gyoto_core.vector_double(8)
    gyoto_core._core.Worldline_getCoord(photon, int(index), dest)
    return np.array([float(dest[i]) for i in range(8)], dtype=float)


def _gyoto_last_coord(photon) -> np.ndarray:
    """BL 8-coordinate at the end of the backward integration."""
    imin = int(photon.getImin())
    imax = int(photon.getImax())
    if imax < imin:
        raise RuntimeError("photon has no stored coordinates")
    first = _gyoto_coord_at(photon, imin)
    last = _gyoto_coord_at(photon, imax)
    # The observer starts at t = 0. The integrated end is the earlier coordinate time.
    return first if float(first[0]) <= float(last[0]) else last


def _nudge_past_equator(coord: np.ndarray) -> np.ndarray:
    """Leave the equatorial plane so the next hit is the following crossing."""
    nxt = np.asarray(coord, dtype=float).copy()
    half = 0.5 * math.pi
    eps = 2.0e-4
    theta = float(nxt[2])
    thetadot = float(nxt[6])
    if abs(theta - half) <= eps:
        # hit() integrates toward decreasing coordinate time, so dtheta = -thetadot * |dt|.
        if abs(thetadot) < 1e-14:
            nxt[2] = half + (eps if theta >= half else -eps)
        else:
            nxt[2] = half + (-eps if thetadot > 0.0 else eps)
    return nxt


def _append_path(path: np.ndarray, segment: np.ndarray) -> np.ndarray:
    if path.size == 0:
        return np.asarray(segment, dtype=float)
    segment = np.asarray(segment, dtype=float)
    if segment.shape[0] == 0:
        return path
    if float(np.linalg.norm(segment[0] - path[-1])) <= 1e-9 * max(float(np.linalg.norm(path[-1])), 1.0):
        segment = segment[1:]
    if segment.shape[0] == 0:
        return path
    return np.vstack([path, segment])


def _trace_disk_gyoto(scene: Scene, origin, direction, metric, astrobj, coord, scale: float, record_path: bool) -> RayResult:
    """Trace a thin-disk ray backward, continuing through the disk while transmittance allows."""
    gyoto_core, _ = _gyoto_modules()
    transmit = disk_transmittance(scene)
    limit = disk_hit_limit(transmit)
    r_stop = horizon_radius(scene.mass, scene.spin) + HORIZON_EPS_FACTOR * gravitational_radius(scene.mass)
    hits = []
    redshifts = []
    path = np.zeros((0, 3), dtype=float)
    photon = _gyoto_photon(gyoto_core, metric, astrobj, coord, scene, scale)
    status = STATUS_MISS
    last = np.asarray(origin, dtype=float)
    duplicate_skips = 0
    remain = 1.0

    while True:
        data, buf = _gyoto_properties(scene)
        hit = 0
        try:
            hit = int(photon.hit(data))
        except Exception:
            hit = 0
        segment, _times = _photon_world_path(photon, scene)
        path = _append_path(path, segment)
        last = path[-1].copy() if path.shape[0] else last
        if not hit:
            if scene.mass > 0.0 and float(np.linalg.norm(world_to_hole(scene, last))) <= r_stop:
                status = STATUS_CAPTURED
            else:
                status = STATUS_MISS
            break
        impact = buf["impact"]
        if np.isfinite(impact[9]) and impact[9] < 1e100:
            position = _disk_surface_point(scene, _bl_to_world(scene, impact[8:12]))
        else:
            position = _disk_surface_point(scene, last)
        if hits and float(np.linalg.norm(position - hits[-1])) <= 1e-4 * max(scale, 1.0):
            # Restart landed on the same crossing. Step farther across and continue.
            duplicate_skips += 1
            if duplicate_skips > 8:
                status = STATUS_SOURCE
                break
            try:
                nxt = _nudge_past_equator(_gyoto_last_coord(photon))
                nxt[2] = float(nxt[2]) + (2.0e-4 if float(nxt[2]) >= 0.5 * math.pi else -2.0e-4)
                metric.nullifyCoord(nxt)
            except Exception:
                status = STATUS_SOURCE
                break
            if float(nxt[0]) <= -scene.max_time / scale:
                status = STATUS_SOURCE
                break
            photon = _gyoto_photon(gyoto_core, metric, astrobj, nxt, scene, scale)
            continue
        duplicate_skips = 0
        hits.append(position)
        redshift = float(buf["redshift"][0])
        if not (np.isfinite(redshift) and redshift > 0.0):
            redshift = frequency_ratio(scene, position, direction)
        redshifts.append(float(redshift))
        if path.shape[0] == 0 or float(np.linalg.norm(path[-1] - position)) > 1e-8 * max(scale, 1.0):
            path = _append_path(path, position.reshape(1, 3))
        # Stop once the light still behind the disk, after opacity, is below 10 percent.
        remain *= float(disk_real_transmittance(scene, position)[0])
        if remain < DISK_TRANSMIT_STOP or len(hits) >= limit:
            status = STATUS_SOURCE
            break
        try:
            nxt = _nudge_past_equator(_gyoto_last_coord(photon))
            metric.nullifyCoord(nxt)
        except Exception:
            status = STATUS_SOURCE
            break
        if float(nxt[0]) <= -scene.max_time / scale:
            status = STATUS_SOURCE
            break
        photon = _gyoto_photon(gyoto_core, metric, astrobj, nxt, scene, scale)

    if hits:
        end_status = status
        status = STATUS_SOURCE
        position = hits[0]
        result = RayResult(status, position, path if record_path else position.reshape(1, 3), None, direction.copy(), redshifts[0])
        result.hits = hits
        result.hit_redshifts = redshifts
        result.hit_uv = (float(disk_hit_radius(scene, position)[0]), 0.0)
        result.end_status = end_status
        return result

    result = RayResult(status, last.copy(), path if record_path and path.shape[0] else last.reshape(1, 3))
    return result


def trace_ray_gyoto(
    scene: Scene | dict,
    origin: Iterable[float] | None = None,
    direction: Iterable[float] | None = None,
    record_path: bool = True,
) -> RayResult:
    scene = normalize_scene(scene)
    if origin is None:
        origin = observer_position(scene)
    origin = np.asarray(origin, dtype=float)
    if direction is None:
        _, direction, _, _ = telescope_basis(scene)
    direction = np.asarray(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)

    if scene.mass <= 1e-8:
        return _straight_source(scene, origin, direction)

    rel = world_to_hole(scene, origin)
    r0 = float(np.linalg.norm(rel))
    r_stop = horizon_radius(scene.mass, scene.spin) + HORIZON_EPS_FACTOR * gravitational_radius(scene.mass)
    if r0 <= r_stop:
        return RayResult(STATUS_CAPTURED, origin.copy(), origin.reshape(1, 3))

    # Incoming photon at the telescope. Gyoto integrates it backward onto the astrobj.
    scale = trace_unit(scene)
    rel_g = rel / scale
    r, theta, phi = cartesian_to_bl(rel_g)
    incoming = -direction
    rdot, thetadot, phidot = cartesian_velocity_to_bl(rel_g, incoming)

    gyoto_core, gyoto_std = _gyoto_modules()
    metric = gyoto_std.KerrBL()
    metric.spin(scene.spin)
    coord = np.array([0.0, r, theta, phi, 0.0, rdot, thetadot, phidot], dtype=float)
    metric.nullifyCoord(coord)
    coord = _normalize_observed_frequency(metric, coord)
    astrobj = _gyoto_astrobj(scene, metric)
    if scene.source_kind == SOURCE_DISK:
        return _trace_disk_gyoto(scene, origin, direction, metric, astrobj, coord, scale, record_path)

    photon = gyoto_core.Photon()
    photon.metric(metric)
    photon.astrobj(astrobj)
    photon.initCoord(coord)
    photon.adaptive(True)
    # Smaller steps near the hole, where the cap is r * deltaMaxOverR.
    photon.deltaMax(0.4)
    photon.deltaMaxOverR(0.05)
    photon.tMin(-scene.max_time / scale)
    data, buf = _gyoto_properties(scene)
    hit = 0
    try:
        hit = int(photon.hit(data))
    except Exception:
        # Horizon stop can surface as a Gyoto error; classify whatever was stored.
        hit = 0

    path, times = _photon_world_path(photon, scene)
    if hit:
        impact = buf["impact"]
        if np.isfinite(impact[9]) and impact[9] < 1e100:
            position = _bl_to_world(scene, impact[8:12])
        else:
            position = path[-1].copy()
        emit_time = float(buf["time"][0]) * scale if np.isfinite(buf["time"][0]) else float(times[-1])
        if scene.source_kind == SOURCE_DISK:
            position = _disk_surface_point(scene, position)
        else:
            crossing = _torus_surface_crossing(scene, astrobj, path, times)
            if crossing is not None:
                position, emit_time = crossing
            else:
                position = snap_to_torus(scene, position)
        clipped = path
        if path.shape[0] > 1:
            keep = times >= emit_time - 1e-9 * scale
            if np.any(keep):
                clipped = path[keep]
            if clipped.shape[0] > 1 and float(np.linalg.norm(clipped[-1] - position)) <= 1e-6 * max(scale, 1.0):
                clipped = clipped[:-1]
            clipped = np.vstack([clipped, position])
        hit_dir = position - clipped[-2] if clipped.shape[0] > 1 else direction.copy()
        if float(np.linalg.norm(hit_dir)) < 1e-15:
            hit_dir = direction.copy()
        result = RayResult(STATUS_SOURCE, position, clipped, None, hit_dir)
        redshift = float(buf["redshift"][0])
        result.redshift = redshift if np.isfinite(redshift) and redshift > 0.0 else frequency_ratio(scene, position, direction)
        if scene.source_kind == SOURCE_DISK:
            result.hit_uv = (float(disk_hit_radius(scene, position)[0]), 0.0)
        else:
            result.hit_uv = (float(torus_surface_distance(scene, position)[0]), 0.0)
        if not record_path:
            result.path = result.position.reshape(1, 3)
        return result

    last = path[-1]
    rel_last = world_to_hole(scene, last)
    status = STATUS_MISS
    if scene.mass > 0.0 and float(np.linalg.norm(rel_last)) <= r_stop:
        status = STATUS_CAPTURED
    result = RayResult(status, last.copy(), path)
    if not record_path:
        result.path = result.position.reshape(1, 3)
    return result


