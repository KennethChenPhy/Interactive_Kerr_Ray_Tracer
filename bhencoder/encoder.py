"""Trace the telescope image of a blackbody torus or thin disk."""

from __future__ import annotations

import os
import threading
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image

from .cancel import CalculationStopped, check_cancelled
from .gpu_trace import gpu_available, trace_arrays_gpu, trace_rays
from .physics import (
    GYOTO_MAX_RESOLUTION,
    MAX_SOURCE_TEMPERATURE_K,
    MIN_SOURCE_TEMPERATURE_K,
    SOURCE_DISK,
    STATUS_SOURCE,
    Scene,
    disk_hit_radius,
    disk_intensity_scale,
    disk_temperature,
    disk_real_transmittance,
    frequency_ratio,
    frequency_ratio_batch,
    limb_factor,
    limb_factor_batch,
    normalize_scene,
    observer_position,
    pixel_look_direction,
    sample_bundle_rays,
    screen_chunk_directions,
    source_hit_mask,
    torus_tube_centers,
    trace_ray_gyoto,
)


CORNERS = ("center", "bl", "br", "tl", "tr")

_C = 2.99792458e8

SPECTRUM_SAMPLES = 180
# Preview frames are GPU. The plotted telescope spectrum is a Gyoto sample.
GYOTO_SPECTRUM_RESOLUTION = 8
DEFAULT_BLACKBODY_K = 2000.0
_GYOTO_POOL = None
_GYOTO_POOL_LOCK = threading.Lock()


def spectrum_wavelengths(temperature_k: float) -> np.ndarray:
    """Wavelength grid that keeps the blackbody peak in view."""
    peak = 2.897771955e6 / max(float(temperature_k), 1.0)
    lo = max(10.0, 0.18 * peak)
    hi = min(8000.0, max(1600.0, 4.5 * peak))
    return np.linspace(lo, hi, SPECTRUM_SAMPLES)


def _cie_xyz_bar(wavelength_nm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytic fit to the CIE 1931 colour-matching functions."""
    w = np.asarray(wavelength_nm, dtype=float)

    def gauss(x, alpha, mu, sigma1, sigma2):
        sigma = np.where(x < mu, sigma1, sigma2)
        return alpha * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

    x = (
        gauss(w, 1.056, 599.8, 37.9, 31.0)
        + gauss(w, 0.362, 442.0, 16.0, 26.7)
        + gauss(w, -0.065, 501.1, 20.4, 26.2)
    )
    y = gauss(w, 0.821, 568.8, 46.9, 40.5) + gauss(w, 0.286, 530.9, 16.3, 31.1)
    z = gauss(w, 1.217, 437.0, 11.8, 36.0) + gauss(w, 0.681, 459.0, 26.0, 13.8)
    return x, y, z


def _xyz_to_linear_srgb(xyz: np.ndarray) -> np.ndarray:
    matrix = np.array(
        [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ]
    )
    return xyz @ matrix.T


def _linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(np.asarray(rgb, dtype=float), 0.0, None)
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.power(rgb, 1.0 / 2.4) - 0.055)


COLOR_WAVELENGTH_NM = np.linspace(380.0, 780.0, 121)
_SOURCE_ILAMBDA: dict[float, tuple[np.ndarray, np.ndarray]] = {}
_CIE_WEIGHTS = None


def _cie_weights() -> np.ndarray:
    global _CIE_WEIGHTS
    if _CIE_WEIGHTS is None:
        xbar, ybar, zbar = _cie_xyz_bar(COLOR_WAVELENGTH_NM)
        dw = float(COLOR_WAVELENGTH_NM[1] - COLOR_WAVELENGTH_NM[0])
        _CIE_WEIGHTS = np.stack([xbar, ybar, zbar], axis=1) * dw
    return _CIE_WEIGHTS


def _interp_rows(sample_x: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
    """Interpolate each row of sample_x onto grid_y. Outside the grid is zero."""
    sample_x = np.asarray(sample_x, dtype=float)
    index = np.searchsorted(grid_x, sample_x, side="right")
    index = np.clip(index, 1, grid_x.shape[0] - 1)
    x0 = grid_x[index - 1]
    x1 = grid_x[index]
    y0 = grid_y[index - 1]
    y1 = grid_y[index]
    weight = (sample_x - x0) / np.maximum(x1 - x0, 1e-30)
    values = y0 + weight * (y1 - y0)
    outside = (sample_x < grid_x[0]) | (sample_x > grid_x[-1])
    return np.where(outside, 0.0, values)


def source_ilambda_table(temperature_k: float) -> tuple[np.ndarray, np.ndarray]:
    """Gyoto source I_lambda on the emitted wavelengths needed for visible colour."""
    key = round(float(temperature_k), 3)
    cached = _SOURCE_ILAMBDA.get(key)
    if cached is None:
        spectrum = _gyoto_blackbody(temperature_k)
        wavelength = np.geomspace(COLOR_WAVELENGTH_NM[0] * 0.05, COLOR_WAVELENGTH_NM[-1] * 20.0, 1600)
        cached = (wavelength, source_ilambda(temperature_k, wavelength, spectrum=spectrum))
        _SOURCE_ILAMBDA[key] = cached
    return cached


def ilambda_to_linear_rgb(wavelength_nm, ilambda) -> np.ndarray:
    """Integrate I_lambda against the CIE 1931 matching functions."""
    wavelength = np.asarray(wavelength_nm, dtype=float)
    radiance = np.asarray(ilambda, dtype=float)
    squeeze = radiance.ndim == 1
    if squeeze:
        radiance = radiance.reshape(1, -1)
    if wavelength.shape == COLOR_WAVELENGTH_NM.shape and np.allclose(wavelength, COLOR_WAVELENGTH_NM):
        sampled = radiance
    else:
        sampled = np.vstack(
            [np.interp(COLOR_WAVELENGTH_NM, wavelength, row, left=0.0, right=0.0) for row in radiance]
        )
    xyz = sampled @ _cie_weights()
    rgb = np.clip(_xyz_to_linear_srgb(xyz), 0.0, None)
    return rgb[0] if squeeze else rgb


def _display_scale(reference_linear_rgb: np.ndarray) -> float:
    ref_y = float(np.dot(np.asarray(reference_linear_rgb, dtype=float), [0.2126, 0.7152, 0.0722]))
    return 0.92 / max(ref_y, 1e-30)


# The low-temperature CIE D polynomial is reddest near 2244 K. Below that
# join, x continues to this 1000 K point on the same daylight locus.
_D_LOW_A = 4.6070
_D_LOW_B = 2.9678
_D_LOW_C = 0.09911
_D_JOIN_INV = (
    2.0 * _D_LOW_B + ((2.0 * _D_LOW_B) ** 2 + 12.0 * _D_LOW_A * _D_LOW_C) ** 0.5
) / (6.0 * _D_LOW_A)
_D_JOIN_K = 1000.0 / _D_JOIN_INV
_D_COOL_X = 0.62


def _daylight_x(temperature_k):
    temperature = np.asarray(temperature_k, dtype=float)
    inv = 1000.0 / temperature
    inv2 = inv * inv
    inv3 = inv2 * inv
    cool = 0.244063 + 0.09911 * inv + 2.9678 * inv2 - 4.6070 * inv3
    hot = 0.237040 + 0.24748 * inv + 1.9018 * inv2 - 2.0064 * inv3
    return np.where(temperature <= 7000.0, cool, hot)


def illuminant_d_xy(temperature_k):
    """CIE 1931 chromaticity of illuminant D at correlated colour temperature T.

    The published polynomials cover 4000 K to 25000 K and are continued to
    50000 K. Below the reddest point of the continued daylight locus, near
    2244 K, x keeps moving redward along
    y = -3x^2 + 2.870x - 0.275 down to 1000 K.
    """
    temperature = np.clip(np.asarray(temperature_k, dtype=float), MIN_SOURCE_TEMPERATURE_K, MAX_SOURCE_TEMPERATURE_K)
    scalar = temperature.ndim == 0
    temperature = np.atleast_1d(temperature)
    x_join = float(_daylight_x(_D_JOIN_K))
    weight = (1000.0 / temperature - _D_JOIN_INV) / (1.0 - _D_JOIN_INV)
    x = np.where(temperature < _D_JOIN_K, x_join + weight * (_D_COOL_X - x_join), _daylight_x(temperature))
    y = -3.000 * x * x + 2.870 * x - 0.275
    x = np.clip(x, 1e-4, 0.8)
    y = np.clip(y, 1e-4, 0.9)
    y = np.where(x + y >= 0.999, 0.999 - x, y)
    if scalar:
        return float(x[0]), float(y[0])
    return x, y


def illuminant_d_linear_rgb(temperature_k) -> np.ndarray:
    """Linear sRGB of illuminant D, with luminance 1."""
    x, y = illuminant_d_xy(temperature_k)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    scalar = x.ndim == 0
    x = np.atleast_1d(x)
    y = np.atleast_1d(y)
    xyz = np.stack([x / y, np.ones_like(y), (1.0 - x - y) / y], axis=1)
    rgb = np.clip(_xyz_to_linear_srgb(xyz), 0.0, None)
    luminance = rgb @ np.array([0.2126, 0.7152, 0.0722])
    rgb = rgb / np.maximum(luminance, 1e-30)[:, None]
    return rgb[0] if scalar else rgb


def _spectrum_luminance(wavelength_nm, ilambda, reference_ilambda):
    linear = np.asarray(ilambda_to_linear_rgb(wavelength_nm, ilambda), dtype=float)
    reference = np.asarray(ilambda_to_linear_rgb(wavelength_nm, reference_ilambda), dtype=float)
    weights = np.array([0.2126, 0.7152, 0.0722])
    if linear.ndim == 1:
        scale = _display_scale(reference)
        return float(np.dot(linear * scale, weights))
    ref_y = reference @ weights
    scale = 0.92 / np.maximum(ref_y, 1e-30)
    return (linear * scale[:, None]) @ weights


def illuminant_d_srgb(temperature_k, luminance=0.92) -> np.ndarray:
    """Display sRGB of illuminant D at temperature T.

    If the requested luminance would drive a channel past 1, the colour is
    scaled down so the hue stays visible.
    """
    temperature = np.asarray(temperature_k, dtype=float)
    luminance = np.asarray(luminance, dtype=float)
    scalar = temperature.ndim == 0 and luminance.ndim == 0
    temperature = np.atleast_1d(temperature)
    luminance = np.broadcast_to(np.atleast_1d(luminance), temperature.shape)
    linear = illuminant_d_linear_rgb(temperature) * np.maximum(luminance, 0.0)[:, None]
    peak = np.max(linear, axis=1)
    linear = np.where(peak[:, None] > 1.0, linear / np.maximum(peak, 1e-30)[:, None], linear)
    rgb = np.clip(_linear_to_srgb(linear), 0.0, 1.0)
    return rgb[0] if scalar else rgb


def source_spectrum_rgb(temperature_k: float) -> np.ndarray:
    """sRGB of the source, mapped from temperature with CIE illuminant D."""
    return illuminant_d_srgb(temperature_k)


def received_ilambda_batch(temperature_k: float, g, limb) -> np.ndarray:
    """Received I_lambda on the visible grid, from the Gyoto source spectrum."""
    g = np.asarray(g, dtype=float).reshape(-1)
    limb = np.asarray(limb, dtype=float).reshape(-1)
    g = np.where(np.isfinite(g) & (g > 0.0), g, 1.0)
    g = np.clip(g, 0.05, 20.0)
    wavelength, radiance = source_ilambda_table(temperature_k)
    emitted = _interp_rows(g[:, None] * COLOR_WAVELENGTH_NM[None, :], wavelength, radiance)
    return limb[:, None] * (g[:, None] ** 5) * emitted


def observed_blackbody_rgb(temperature_k: float, g, limb) -> np.ndarray:
    """Display colour of received light for redshift g and limb darkening.

    Chromaticity comes from CIE illuminant D at the observed temperature g T.
    Brightness follows the received spectrum, including limb darkening.
    """
    g = np.asarray(g, dtype=float)
    limb = np.asarray(limb, dtype=float)
    scalar = g.ndim == 0
    g_arr = np.atleast_1d(g)
    limb_arr = np.atleast_1d(limb)
    spectra = received_ilambda_batch(temperature_k, g_arr, limb_arr)
    reference = received_ilambda_batch(temperature_k, [1.0], [1.0])[0]
    luminance = _spectrum_luminance(COLOR_WAVELENGTH_NM, spectra, np.broadcast_to(reference, spectra.shape))
    g_color = np.where(np.isfinite(g_arr) & (g_arr > 0.0), g_arr, 1.0)
    g_color = np.clip(g_color, 0.05, 20.0)
    observed_t = np.clip(g_color * float(temperature_k), MIN_SOURCE_TEMPERATURE_K, MAX_SOURCE_TEMPERATURE_K)
    stacked = illuminant_d_srgb(observed_t, luminance)
    return stacked[0] if scalar else stacked


def _disk_flux_scale(scene: Scene, hits) -> np.ndarray:
    return disk_intensity_scale(scene, hits)


def observed_disk_rgb(scene: Scene, hits, g) -> np.ndarray:
    """Display colour of a thin-disk hit from the Gyoto BlackBody spectrum.

    The scene temperature sets the blackbody. Equation 24 sets the intensity.
    Brightness follows the received spectrum, and a faint hit stays transparent.
    """
    scene = normalize_scene(scene)
    hits = np.asarray(hits, dtype=float).reshape(-1, 3)
    g = np.asarray(g, dtype=float).reshape(-1)
    temps = disk_temperature(scene, hits)
    flux = _disk_flux_scale(scene, hits)
    if temps.size == 0:
        return np.zeros((0, 3), dtype=float)
    g_color = np.where(np.isfinite(g) & (g > 0.0), g, 1.0)
    g_color = np.clip(g_color, 0.05, 20.0)
    spectra = _disk_received_ilambda_batch(temps, g_color, flux)
    reference = _disk_received_ilambda_batch(temps, np.ones_like(g_color), np.ones_like(flux))
    luminance = _spectrum_luminance(COLOR_WAVELENGTH_NM, spectra, reference)
    # Intensity falls with radius. Below this fraction the hit is fully transparent.
    luminance = np.where(flux < 1e-3, 0.0, luminance)
    observed_t = np.clip(g_color * temps, MIN_SOURCE_TEMPERATURE_K, MAX_SOURCE_TEMPERATURE_K)
    return illuminant_d_srgb(observed_t, luminance)


def _disk_linear_rgb(scene: Scene, hits, g) -> np.ndarray:
    """Linear display colour of each thin-disk hit, before the sRGB curve."""
    scene = normalize_scene(scene)
    hits = np.asarray(hits, dtype=float).reshape(-1, 3)
    g = np.asarray(g, dtype=float).reshape(-1)
    temps = disk_temperature(scene, hits)
    flux = _disk_flux_scale(scene, hits)
    if temps.size == 0:
        return np.zeros((0, 3), dtype=float)
    g_color = np.where(np.isfinite(g) & (g > 0.0), g, 1.0)
    g_color = np.clip(g_color, 0.05, 20.0)
    spectra = _disk_received_ilambda_batch(temps, g_color, flux)
    reference = _disk_received_ilambda_batch(temps, np.ones_like(g_color), np.ones_like(flux))
    luminance = _spectrum_luminance(COLOR_WAVELENGTH_NM, spectra, reference)
    luminance = np.where(flux < 1e-3, 0.0, luminance)
    observed_t = np.clip(g_color * temps, MIN_SOURCE_TEMPERATURE_K, MAX_SOURCE_TEMPERATURE_K)
    return illuminant_d_linear_rgb(observed_t) * np.maximum(luminance, 0.0)[:, None]


def _linear_rgb_to_display(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(np.asarray(linear, dtype=float), 0.0, None)
    squeeze = linear.ndim == 1
    if squeeze:
        linear = linear.reshape(1, 3)
    peak = np.max(linear, axis=1)
    linear = np.where(peak[:, None] > 1.0, linear / np.maximum(peak, 1e-30)[:, None], linear)
    rgb = np.clip(_linear_to_srgb(linear), 0.0, 1.0)
    return rgb[0] if squeeze else rgb


def _disk_ray_hits(ray) -> tuple[list, list]:
    if ray.hits:
        redshifts = list(ray.hit_redshifts or [])
        return list(ray.hits), redshifts
    return [ray.position], [ray.redshift]


def observed_disk_ray_rgb(scene: Scene, ray, direction) -> np.ndarray:
    """Display colour of one ray after adding every disk hit with transmittance weights."""
    scene = normalize_scene(scene)
    hits, redshifts = _disk_ray_hits(ray)
    linear = np.zeros(3, dtype=float)
    weight = 1.0
    for index, hit in enumerate(hits):
        g = redshifts[index] if index < len(redshifts) and redshifts[index] is not None else None
        if g is None:
            g = frequency_ratio(scene, hit, direction)
        linear += weight * _disk_linear_rgb(scene, hit, g)[0]
        weight *= float(disk_real_transmittance(scene, hit)[0])
    return _linear_rgb_to_display(linear)


def observed_disk_hits_rgb(scene: Scene, multi_hits, hit_counts, directions) -> np.ndarray:
    """Display colour of GPU rays, summing disk hits in backward order."""
    scene = normalize_scene(scene)
    multi_hits = np.asarray(multi_hits, dtype=float)
    hit_counts = np.asarray(hit_counts, dtype=int).reshape(-1)
    directions = np.asarray(directions, dtype=float).reshape(-1, 3)
    flat_hits = []
    flat_dirs = []
    owners = []
    weights = []
    ray_hits = []
    ray_slots = []
    for i, count in enumerate(hit_counts):
        start = len(flat_hits)
        for k in range(int(count)):
            flat_hits.append(multi_hits[i, k])
            flat_dirs.append(directions[i])
            owners.append(i)
            ray_hits.append(multi_hits[i, k])
        ray_slots.append((start, int(count)))
    if flat_hits:
        real = disk_real_transmittance(scene, np.asarray(ray_hits, dtype=float).reshape(-1, 3))
        for start, count in ray_slots:
            weight = 1.0
            for k in range(count):
                weights.append(weight)
                weight *= float(real[start + k])
    colors = np.zeros((hit_counts.shape[0], 3), dtype=float)
    if not flat_hits:
        return colors
    flat_hits = np.asarray(flat_hits, dtype=float).reshape(-1, 3)
    g = frequency_ratio_batch(scene, flat_hits, flat_dirs)
    linear = _disk_linear_rgb(scene, flat_hits, g)
    acc = np.zeros_like(colors)
    for j, owner in enumerate(owners):
        acc[owner] += weights[j] * linear[j]
    return _linear_rgb_to_display(acc)


def _disk_received_ilambda(scene: Scene, hit, g, wavelength) -> np.ndarray:
    temp = float(disk_temperature(scene, hit)[0])
    scale = float(_disk_flux_scale(scene, hit)[0])
    spectrum = _gyoto_blackbody(temp)
    return scale * received_ilambda(temp, float(g), 1.0, wavelength, spectrum=spectrum)


def _gyoto_blackbody(temperature_k: float):
    import gyoto.std

    spectrum = gyoto.std.BlackBody()
    spectrum.temperature(float(temperature_k))
    return spectrum


def gyoto_blackbody_inu(temperature_k: float, nu_hz, spectrum=None) -> np.ndarray:
    """Gyoto BlackBody specific intensity I_nu.

    The values come from the Gyoto BlackBody object: its temperature, scaling,
    and colour correction, with Gyoto's Planck constant.
    """
    if spectrum is None:
        spectrum = _gyoto_blackbody(temperature_k)
    import gyoto.core

    nu = np.atleast_1d(np.asarray(nu_hz, dtype=float))
    temperature = max(float(spectrum.temperature()), 1e-30)
    scaling = float(spectrum.scaling())
    color = max(float(spectrum.colorCorrection()), 1e-30)
    planck_over_boltzmann = float(gyoto.core.GYOTO_PLANCK_OVER_BOLTZMANN)
    nu_pos = np.maximum(nu, 0.0)
    out = (scaling / color ** 4) * nu_pos ** 3 / np.expm1(planck_over_boltzmann * nu_pos / temperature)
    return np.where(nu_pos > 0.0, out, 0.0)


def _gyoto_blackbody_constants(spectrum=None) -> tuple[float, float, float]:
    """Scaling, colour correction, and Planck factor from a Gyoto BlackBody."""
    import gyoto.core

    if spectrum is None:
        spectrum = _gyoto_blackbody(DEFAULT_BLACKBODY_K)
    return (
        float(spectrum.scaling()),
        max(float(spectrum.colorCorrection()), 1e-30),
        float(gyoto.core.GYOTO_PLANCK_OVER_BOLTZMANN),
    )


def _disk_received_ilambda_batch(temps, g, flux) -> np.ndarray:
    """Received disk I_lambda on the visible grid, from Gyoto BlackBody."""
    temps = np.maximum(np.asarray(temps, dtype=float).reshape(-1), 1e-30)
    g = np.asarray(g, dtype=float).reshape(-1)
    flux = np.asarray(flux, dtype=float).reshape(-1)
    wavelength = COLOR_WAVELENGTH_NM
    nu_em = wavelength_to_nu(g[:, None] * wavelength[None, :])
    scaling, color, planck_over_boltzmann = _gyoto_blackbody_constants()
    nu_pos = np.maximum(nu_em, 0.0)
    inu_em = (scaling / color ** 4) * nu_pos ** 3 / np.expm1(
        planck_over_boltzmann * nu_pos / temps[:, None]
    )
    inu_em = np.where(nu_pos > 0.0, inu_em, 0.0)
    inu_obs = flux[:, None] * (g[:, None] ** 3) * inu_em
    return inu_to_ilambda(inu_obs, wavelength)


def wavelength_to_nu(wavelength_nm) -> np.ndarray:
    return _C / (np.asarray(wavelength_nm, dtype=float) * 1e-9)


def inu_to_ilambda(inu, wavelength_nm) -> np.ndarray:
    wavelength_m = np.asarray(wavelength_nm, dtype=float) * 1e-9
    return np.asarray(inu, dtype=float) * _C / np.maximum(wavelength_m, 1e-30) ** 2


def source_ilambda(temperature_k: float, wavelength_nm, spectrum=None) -> np.ndarray:
    """Source blackbody I_lambda from the Gyoto BlackBody spectrum."""
    wavelength = np.asarray(wavelength_nm, dtype=float)
    return inu_to_ilambda(
        gyoto_blackbody_inu(temperature_k, wavelength_to_nu(wavelength), spectrum=spectrum),
        wavelength,
    )


def received_ilambda(temperature_k: float, g: float, limb: float, wavelength_nm, spectrum=None) -> np.ndarray:
    """Telescope I_lambda from Gyoto's redshift law.

    Gyoto evaluates the source spectrum at nu_em = nu_obs / g and sets
    I_nu,obs = g^3 I_nu,em. The plotted curve is that intensity converted
    to I_lambda at the observed wavelength.
    """
    wavelength = np.asarray(wavelength_nm, dtype=float)
    g = float(g)
    if not np.isfinite(g) or g <= 0.0:
        g = 1.0
    g = min(20.0, max(0.05, g))
    nu_obs = wavelength_to_nu(wavelength)
    inu_em = gyoto_blackbody_inu(temperature_k, nu_obs / g, spectrum=spectrum)
    inu_obs = (g ** 3) * inu_em * float(limb)
    return inu_to_ilambda(inu_obs, wavelength)


def _hit_center(scene: Scene, ray) -> np.ndarray:
    return torus_tube_centers(scene, ray.position)[0]


def _ray_received_ilambda(scene: Scene, ray, direction, wavelength, spectrum) -> np.ndarray | None:
    if ray.status != STATUS_SOURCE:
        return None
    if scene.source_kind == SOURCE_DISK:
        hits, redshifts = _disk_ray_hits(ray)
        total = np.zeros(np.asarray(wavelength).shape[0], dtype=float)
        weight = 1.0
        for index, hit in enumerate(hits):
            g = redshifts[index] if index < len(redshifts) and redshifts[index] is not None else None
            if g is None:
                g = frequency_ratio(scene, hit, direction)
            total += weight * _disk_received_ilambda(scene, hit, g, wavelength)
            weight *= float(disk_real_transmittance(scene, hit)[0])
        return total
    g = ray.redshift if ray.redshift is not None else frequency_ratio(scene, ray.position, direction)
    hit_dir = ray.hit_dir if ray.hit_dir is not None else direction
    limb = limb_factor(scene, ray.position, hit_dir, center=_hit_center(scene, ray))
    return received_ilambda(scene.source_temperature_k, float(g), limb, wavelength, spectrum=spectrum)


def cpu_worker_count() -> int:
    """CPU cores this process can use on the current machine."""
    counts = []
    process_count = getattr(os, "process_cpu_count", lambda: None)()
    if process_count:
        counts.append(int(process_count))
    if hasattr(os, "sched_getaffinity"):
        try:
            counts.append(len(os.sched_getaffinity(0)))
        except OSError:
            pass
    if not counts and os.cpu_count():
        counts.append(int(os.cpu_count()))
    return max(1, min(counts) if counts else 1)


def _gyoto_pool_ping(_unused) -> int:
    """Load Gyoto in the worker so the first spectrum ray is not an import."""
    from .physics import _gyoto_modules

    _gyoto_modules()
    return os.getpid()


def warm_gyoto_pool() -> None:
    """Start the Gyoto worker processes before the first spectrum pass."""
    workers = cpu_worker_count()
    if workers < 2:
        return
    pool = _gyoto_pool()
    list(pool.map(_gyoto_pool_ping, range(workers)))


def _gyoto_pool() -> ProcessPoolExecutor:
    global _GYOTO_POOL
    with _GYOTO_POOL_LOCK:
        if _GYOTO_POOL is None:
            _GYOTO_POOL = ProcessPoolExecutor(max_workers=cpu_worker_count())
        return _GYOTO_POOL


def _spectrum_ray_worker(payload):
    """Trace one Gyoto center ray and return its received I_lambda."""
    scene_data, i, j, resolution = payload
    scene = normalize_scene(scene_data)
    wavelength = spectrum_wavelengths(scene.source_temperature_k)
    spectrum = _gyoto_blackbody(scene.source_temperature_k)
    observer = observer_position(scene)
    direction = pixel_look_direction(scene, int(i), int(j), int(resolution), "center")
    ray = trace_ray_gyoto(scene, observer, direction, record_path=False)
    received = _ray_received_ilambda(scene, ray, direction, wavelength, spectrum)
    if received is None:
        return np.zeros(wavelength.shape[0], dtype=float)
    return np.asarray(received, dtype=float)


def gyoto_telescope_spectrum(scene: Scene, resolution: int, progress=None) -> np.ndarray:
    """Mean telescope I_lambda from Gyoto center rays."""
    scene = normalize_scene(scene)
    resolution = max(1, int(resolution))
    pixels = [(i, j) for j in range(resolution) for i in range(resolution)]
    return _gyoto_spectrum_pixels(scene, pixels, resolution, progress=progress)


def _gyoto_spectrum_pixels(scene: Scene, pixels, resolution: int, progress=None) -> np.ndarray:
    wavelength = spectrum_wavelengths(scene.source_temperature_k)
    pixels = list(pixels)
    if not pixels:
        return np.zeros(wavelength.shape[0], dtype=float)
    workers = min(cpu_worker_count(), len(pixels))
    if workers < 2:
        return _gyoto_spectrum_pixels_serial(scene, pixels, resolution, progress=progress)

    scene_data = scene.to_dict()
    total = np.zeros(wavelength.shape[0], dtype=float)
    done = 0
    try:
        pool = _gyoto_pool()
    except Exception:
        return _gyoto_spectrum_pixels_serial(scene, pixels, resolution, progress=progress)
    futures = [
        pool.submit(_spectrum_ray_worker, (scene_data, int(i), int(j), int(resolution)))
        for i, j in pixels
    ]
    try:
        for future in as_completed(futures):
            check_cancelled()
            total += future.result()
            done += 1
            if progress is not None and (done == len(pixels) or done % max(resolution, 1) == 0):
                _report(progress, done, len(pixels), "gyoto-spectrum")
    except CalculationStopped:
        for future in futures:
            future.cancel()
        raise
    return total / max(len(pixels), 1)


def _gyoto_spectrum_pixels_serial(scene: Scene, pixels, resolution: int, progress=None) -> np.ndarray:
    wavelength = spectrum_wavelengths(scene.source_temperature_k)
    spectrum = _gyoto_blackbody(scene.source_temperature_k)
    total = np.zeros(wavelength.shape[0], dtype=float)
    observer = observer_position(scene)
    ray_count = 0
    for index, (i, j) in enumerate(pixels):
        check_cancelled()
        direction = pixel_look_direction(scene, i, j, resolution, "center")
        ray = trace_ray_gyoto(scene, observer, direction, record_path=False)
        ray_count += 1
        received = _ray_received_ilambda(scene, ray, direction, wavelength, spectrum)
        if received is not None:
            total += received
        if progress is not None and (index + 1 == len(pixels) or (index + 1) % max(resolution, 1) == 0):
            _report(progress, index + 1, max(len(pixels), 1), "gyoto-spectrum")
    return total / max(ray_count, 1)


def spectrum_payload(scene: Scene, telescope_radiance: np.ndarray, pixel_radiance: np.ndarray | None = None) -> dict:
    scene = normalize_scene(scene)
    wavelength = spectrum_wavelengths(scene.source_temperature_k)
    source = source_ilambda(scene.source_temperature_k, wavelength)
    peak = float(np.max(source)) if source.size else 1.0
    peak = max(peak, 1e-30)
    telescope = np.asarray(telescope_radiance, dtype=float)
    payload = {
        "wavelength_nm": wavelength.tolist(),
        "source": source.tolist(),
        "telescope": telescope.tolist(),
        "source_norm": (source / peak).tolist(),
        "telescope_norm": (telescope / peak).tolist(),
        "temperature_k": float(scene.source_temperature_k),
        "peak": peak,
        "quantity": "I_lambda",
        "spectrum_backend": "gyoto",
        "source_rgb": source_spectrum_rgb(scene.source_temperature_k).tolist(),
        "telescope_rgb": illuminant_d_srgb(
            scene.source_temperature_k,
            _spectrum_luminance(wavelength, telescope, source),
        ).tolist(),
    }
    if pixel_radiance is not None:
        pixel = np.asarray(pixel_radiance, dtype=float)
        payload["pixel"] = pixel.tolist()
        payload["pixel_norm"] = (pixel / peak).tolist()
        payload["pixel_rgb"] = illuminant_d_srgb(
            scene.source_temperature_k,
            _spectrum_luminance(wavelength, pixel, source),
        ).tolist()
    return payload


def _display_image(image: np.ndarray) -> np.ndarray:
    """Keep hue, and lift a strongly redshifted frame so the torus stays visible."""
    image = np.clip(np.asarray(image, dtype=float), 0.0, 1.0)
    peak = float(image.max()) if image.size else 0.0
    if 0.0 < peak < 0.85:
        image = np.clip(image * (0.92 / peak), 0.0, 1.0)
    return image


def save_image(path, image: np.ndarray) -> None:
    arr = np.clip(np.asarray(image) * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


def _chunk_directions(scene: Scene, resolution: int, j0: int, j1: int) -> np.ndarray:
    """Gyoto Screen look directions for canvas rows [j0, j1)."""
    return screen_chunk_directions(scene, resolution, j0, j1, CORNERS)


def _report(progress, done: int, total: int, label: str) -> None:
    check_cancelled()
    if progress is not None:
        progress(int(done), int(total), label)


def _shade_hits(scene: Scene, status, hits, directions, times=None, hit_counts=None, multi_hits=None) -> tuple[np.ndarray, np.ndarray]:
    status = np.asarray(status)
    hits = np.asarray(hits, dtype=float).reshape(-1, 3)
    directions = np.asarray(directions, dtype=float).reshape(-1, 3)
    if status.dtype.kind in "iu":
        ok = status.astype(int) == 0
    else:
        ok = np.array([s == STATUS_SOURCE for s in status], dtype=bool)
    ok = ok & source_hit_mask(scene, hits, times=times)
    colors = np.zeros((hits.shape[0], 3), dtype=np.float64)
    if np.any(ok):
        if scene.source_kind == SOURCE_DISK and multi_hits is not None and hit_counts is not None:
            shaded = observed_disk_hits_rgb(scene, np.asarray(multi_hits)[ok], np.asarray(hit_counts)[ok], directions[ok])
            colors[ok] = shaded
        else:
            g = frequency_ratio_batch(scene, hits[ok], directions[ok])
            if scene.source_kind == SOURCE_DISK:
                colors[ok] = observed_disk_rgb(scene, hits[ok], g)
            else:
                limb = limb_factor_batch(scene, hits[ok], directions[ok])
                colors[ok] = observed_blackbody_rgb(scene.source_temperature_k, g, limb)
    return colors, ok


def _encode_gpu(scene: Scene, resolution: int, progress=None) -> dict:
    out = np.zeros((resolution, resolution, 3), dtype=np.float64)
    hit_map = np.zeros((resolution, resolution), dtype=np.int32)
    observer = observer_position(scene)
    rows = max(1, 262144 // max(resolution * 5, 1))
    for j0 in range(0, resolution, rows):
        check_cancelled()
        j1 = min(resolution, j0 + rows)
        directions = _chunk_directions(scene, resolution, j0, j1)
        origins = np.repeat(observer.reshape(1, 3), directions.shape[0], axis=0)
        status, hits, times, hit_counts, multi_hits = trace_arrays_gpu(scene, origins, directions)
        colors, ok = _shade_hits(
            scene, status, hits, directions, times=times, hit_counts=hit_counts, multi_hits=multi_hits
        )
        n_pix = (j1 - j0) * resolution
        colors = colors.reshape(n_pix, 5, 3)
        ok = ok.reshape(n_pix, 5)
        out[j0:j1] = colors.mean(axis=1).reshape(j1 - j0, resolution, 3)
        hit_map[j0:j1] = ok.sum(axis=1).reshape(j1 - j0, resolution)
        _report(progress, j1, resolution, "gpu")
    spectrum_res = min(resolution, GYOTO_SPECTRUM_RESOLUTION)

    def spectrum_progress(done, total, label):
        _report(progress, resolution + min(int(done), spectrum_res), resolution + spectrum_res, label)

    telescope = gyoto_telescope_spectrum(scene, spectrum_res, progress=spectrum_progress)
    if float(np.max(telescope)) <= 0.0 and np.any(hit_map > 0):
        # A thin torus can fall between the coarse spectrum samples.
        hits = np.argwhere(hit_map > 0)
        step = max(1, len(hits) // 12)
        pixels = [(int(col), int(row)) for row, col in hits[::step][:12]]
        telescope = _gyoto_spectrum_pixels(scene, pixels, resolution)
        _report(progress, resolution + spectrum_res, resolution + spectrum_res, "gyoto-spectrum")
    return {
        "image": _display_image(out),
        "hit_map": hit_map,
        "backend": "gpu",
        "scene": scene.to_dict(),
        "resolution": resolution,
        "output_size": [resolution, resolution],
        "spectrum": spectrum_payload(scene, telescope),
    }


def encode_image(
    scene: Scene | dict,
    mode: str = "preview",
    prefer_gpu: bool = True,
    progress=None,
) -> dict:
    scene = normalize_scene(scene)
    if mode == "preview":
        resolution = scene.resolution
        prefer_gpu = True
    elif mode == "reference":
        resolution = min(scene.resolution, GYOTO_MAX_RESOLUTION)
        prefer_gpu = False
    else:
        resolution = scene.resolution
    scene.resolution = resolution
    scene = normalize_scene(scene)
    _report(progress, 0, resolution, "starting")

    if prefer_gpu and gpu_available():
        try:
            result = _encode_gpu(scene, resolution, progress=progress)
            _report(progress, resolution, resolution, "finished")
            return result
        except CalculationStopped:
            raise
        except Exception:
            if resolution > GYOTO_MAX_RESOLUTION:
                raise

    out = np.zeros((resolution, resolution, 3), dtype=np.float64)
    hit_map = np.zeros((resolution, resolution), dtype=np.int32)
    spectrum_sum = np.zeros(SPECTRUM_SAMPLES, dtype=np.float64)
    ray_count = 0
    black = np.zeros(3, dtype=float)
    observer = observer_position(scene)
    backend = "gyoto"
    wavelength = spectrum_wavelengths(scene.source_temperature_k)
    spectrum = _gyoto_blackbody(scene.source_temperature_k)

    for j in range(resolution):
        check_cancelled()
        directions = screen_chunk_directions(scene, resolution, j, j + 1, CORNERS)
        origins = [observer] * len(directions)
        hits, backend = trace_rays(scene, origins, directions, prefer_gpu=False)
        if mode == "reference":
            backend = "gyoto"
        for i in range(resolution):
            base = i * 5
            bundle = hits[base : base + 5]
            colors = []
            n_hit = 0
            for k, ray in enumerate(bundle):
                direction = directions[base + k]
                ray_count += 1
                if ray.status != STATUS_SOURCE:
                    colors.append(black)
                    continue
                g = ray.redshift if ray.redshift is not None else frequency_ratio(scene, ray.position, direction)
                if scene.source_kind == SOURCE_DISK:
                    colors.append(observed_disk_ray_rgb(scene, ray, direction))
                    received = _ray_received_ilambda(scene, ray, direction, wavelength, spectrum)
                    if received is not None:
                        spectrum_sum += received
                else:
                    hit_dir = ray.hit_dir if ray.hit_dir is not None else direction
                    limb = limb_factor(scene, ray.position, hit_dir, center=_hit_center(scene, ray))
                    colors.append(observed_blackbody_rgb(scene.source_temperature_k, g, limb))
                    spectrum_sum += received_ilambda(
                        scene.source_temperature_k, g, limb, wavelength, spectrum=spectrum
                    )
                n_hit += 1
            out[j, i] = np.mean(np.vstack(colors), axis=0)
            hit_map[j, i] = n_hit
        _report(progress, j + 1, resolution, backend)
    _report(progress, resolution, resolution, "finished")

    telescope = spectrum_sum / max(ray_count, 1)
    return {
        "image": _display_image(out),
        "hit_map": hit_map,
        "backend": backend,
        "scene": scene.to_dict(),
        "resolution": resolution,
        "output_size": [resolution, resolution],
        "spectrum": spectrum_payload(scene, telescope),
    }


def trace_pixel_bundle(scene: Scene | dict, i: int, j: int, record_path: bool = True, progress=None) -> dict:
    """Trace one telescope pixel with Gyoto and return the paths plus received spectrum."""
    scene = normalize_scene(scene)
    wavelength = spectrum_wavelengths(scene.source_temperature_k)
    spectrum = _gyoto_blackbody(scene.source_temperature_k)
    total = np.zeros(wavelength.shape[0], dtype=float)
    rays = sample_bundle_rays(scene, i, j)
    paths = []
    redshifts = []
    hits = 0
    for index, (origin, direction) in enumerate(rays):
        check_cancelled()
        ray = trace_ray_gyoto(scene, origin, direction, record_path=record_path)
        paths.append(ray.to_dict())
        received = _ray_received_ilambda(scene, ray, direction, wavelength, spectrum)
        if received is not None:
            total += received
            hits += 1
            if ray.redshift is not None:
                redshifts.append(float(ray.redshift))
        _report(progress, index + 1, len(rays), "gyoto-pixel")
    total /= max(len(rays), 1)
    source = source_ilambda(scene.source_temperature_k, wavelength, spectrum=spectrum)
    peak = max(float(np.max(source)), 1e-30)
    mean_g = float(np.mean(redshifts)) if redshifts else None
    return {
        "paths": paths,
        "spectrum": {
            "wavelength_nm": wavelength.tolist(),
            "source": source.tolist(),
            "pixel": total.tolist(),
            "source_norm": (source / peak).tolist(),
            "pixel_norm": (total / peak).tolist(),
            "temperature_k": float(scene.source_temperature_k),
            "quantity": "I_lambda",
            "spectrum_backend": "gyoto",
            "i": int(i),
            "j": int(j),
            "hits": int(hits),
            "rays": int(len(rays)),
            "mean_g": mean_g,
            "source_rgb": source_spectrum_rgb(scene.source_temperature_k).tolist(),
            "pixel_rgb": illuminant_d_srgb(
                min(max((mean_g or 1.0) * scene.source_temperature_k, MIN_SOURCE_TEMPERATURE_K), MAX_SOURCE_TEMPERATURE_K),
                _spectrum_luminance(wavelength, total, source),
            ).tolist(),
        },
    }


