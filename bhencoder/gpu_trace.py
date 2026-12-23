"""CUDA Kerr tracer with Gyoto CPU fallback."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np

import math

from .cancel import CalculationStopped, check_cancelled
from .physics import (
    STATUS_CAPTURED,
    STATUS_MISS,
    STATUS_SOURCE,
    STATUS_TIMEOUT,
    RayResult,
    Scene,
    SOURCE_DISK,
    SOURCE_TORUS,
    disk_hit_limit,
    disk_inner_radius,
    disk_opacity_table,
    disk_trace_radius,
    disk_transmittance,
    normalize_scene,
    source_hit_mask,
    telescope_basis,
    torus_major_radius,
    torus_minor_radius,
    trace_ray_gyoto,
    trace_unit,
)

GPU_BATCH = 262144
# Bytes allocated on the device for one traced ray, excluding multi-hit storage.
_GPU_BYTES_PER_RAY = 8 * 3 + 8 * 3 + 8 * 3 + 8 + 4 + 4

_CUDA_DIR = Path(__file__).resolve().parent / "cuda"
_LIB_PATH = _CUDA_DIR / "libkerr_geodesic.so"
_ARCH_PATH = _CUDA_DIR / "libkerr_geodesic.arch"
_BUILD_SH = _CUDA_DIR / "build.sh"

_STATUS_FROM_INT = {
    0: STATUS_SOURCE,
    1: STATUS_MISS,
    2: STATUS_CAPTURED,
    3: STATUS_TIMEOUT,
}

_lib = None
_lib_error = None
_gpu_info = None


def build_cuda_library(force: bool = False) -> Path:
    src = _CUDA_DIR / "kerr_geodesic.cu"
    stale = (
        force
        or not _LIB_PATH.exists()
        or not _ARCH_PATH.exists()
        or (src.exists() and src.stat().st_mtime > _LIB_PATH.stat().st_mtime)
    )
    if not stale:
        return _LIB_PATH
    subprocess.check_call(["bash", str(_BUILD_SH)], cwd=str(_CUDA_DIR))
    if not _LIB_PATH.exists():
        raise RuntimeError("CUDA library was not built for this GPU and nvcc")
    return _LIB_PATH


def _load_lib():
    global _lib, _lib_error
    if _lib is not None:
        return _lib
    if _lib_error is not None:
        raise RuntimeError(_lib_error)
    try:
        build_cuda_library()
        lib = ctypes.CDLL(str(_LIB_PATH))
        lib.kerr_cuda_available.restype = ctypes.c_int
        lib.kerr_trace_batch.restype = ctypes.c_int
        lib.kerr_trace_batch.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.kerr_cuda_info.restype = ctypes.c_int
        lib.kerr_cuda_info.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_ulonglong),
            ctypes.POINTER(ctypes.c_ulonglong),
        ]
        if lib.kerr_cuda_available() != 1:
            raise RuntimeError("CUDA device is not available")
        _lib = lib
        return _lib
    except Exception as exc:
        _lib_error = str(exc)
        raise


def gpu_available() -> bool:
    try:
        _load_lib()
        return True
    except Exception:
        return False


def gpu_device_info() -> dict:
    """SM count, memory, and architecture of the GPU on this machine."""
    global _gpu_info
    if _gpu_info is not None:
        return dict(_gpu_info)
    lib = _load_lib()
    major = ctypes.c_int()
    minor = ctypes.c_int()
    sms = ctypes.c_int()
    max_threads = ctypes.c_int()
    warp = ctypes.c_int()
    free_bytes = ctypes.c_ulonglong()
    total_bytes = ctypes.c_ulonglong()
    rc = lib.kerr_cuda_info(
        ctypes.byref(major),
        ctypes.byref(minor),
        ctypes.byref(sms),
        ctypes.byref(max_threads),
        ctypes.byref(warp),
        ctypes.byref(free_bytes),
        ctypes.byref(total_bytes),
    )
    if rc != 0:
        raise RuntimeError("CUDA device information is unavailable")
    _gpu_info = {
        "arch": f"sm_{major.value}{minor.value}",
        "sms": max(1, int(sms.value)),
        "max_threads_per_block": max(1, int(max_threads.value)),
        "warp": max(1, int(warp.value)),
        "free_bytes": int(free_bytes.value),
        "total_bytes": int(total_bytes.value),
    }
    return dict(_gpu_info)


def _disk_trace_limits(scene: Scene) -> tuple[float, int]:
    if scene.source_kind != SOURCE_DISK:
        return 0.0, 1
    transmit = disk_transmittance(scene)
    return transmit, disk_hit_limit(transmit)


def gpu_batch_size(max_hits: int = 1) -> int:
    """Rays per CUDA launch, sized from this GPU's SM count and free memory."""
    info = gpu_device_info()
    # One block row per SM keeps Stop responsive, and scales with the device.
    target = info["sms"] * max(info["warp"] * 4, 32)
    free_bytes = info["free_bytes"]
    bytes_per_ray = _GPU_BYTES_PER_RAY + max(int(max_hits), 1) * 3 * 8
    if free_bytes > 0:
        memory_cap = max(info["warp"], free_bytes // (bytes_per_ray * 8))
    else:
        memory_cap = GPU_BATCH
    return int(max(info["warp"], min(GPU_BATCH, target, memory_cap)))


def _as_c_doubles(arr: np.ndarray):
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _prepare_rays(scene: Scene, origins, directions=None):
    origins = np.ascontiguousarray(np.asarray(origins, dtype=np.float64).reshape(-1, 3))
    n = origins.shape[0]
    if directions is None:
        _, look, _, _ = telescope_basis(scene)
        dirs = np.repeat(look.reshape(1, 3), n, axis=0)
    else:
        dirs = np.ascontiguousarray(np.asarray(directions, dtype=np.float64).reshape(-1, 3))
        if dirs.shape[0] == 1 and n > 1:
            dirs = np.repeat(dirs, n, axis=0)
    if dirs.shape[0] != n:
        raise ValueError("origins and directions length mismatch")
    return origins, dirs


def trace_arrays_gpu(
    scene: Scene | dict, origins, directions=None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Trace rays on the GPU and return status, first hits, times, hit counts, and disk hits."""
    scene = normalize_scene(scene)
    origins, dirs = _prepare_rays(scene, origins, directions)
    n = origins.shape[0]
    lib = _load_lib()
    transmit, max_hits = _disk_trace_limits(scene)
    status = np.zeros(n, dtype=np.int32)
    hits = np.zeros((n, 3), dtype=np.float64)
    times = np.zeros(n, dtype=np.float64)
    hit_counts = np.zeros(n, dtype=np.int32)
    multi_hits = np.zeros((n, max_hits, 3), dtype=np.float64)
    # CUDA integrates Kerr geodesics in units where the hole mass is 1.
    unit = trace_unit(scene)
    origins_g = origins / unit
    radius = torus_minor_radius(scene) / unit
    hole = np.asarray(scene.hole, dtype=float) / unit
    mass_g = 0.0 if scene.mass <= 1e-8 else 1.0
    spin_g = 0.0 if scene.mass <= 1e-8 else float(scene.spin)
    max_time_g = float(scene.max_time) / unit
    # Mode 3: radius is the torus tube radius, orbit_radius is the tube-center radius.
    orbit = 3
    orbit_radius = torus_major_radius(scene) / unit
    if scene.source_kind == SOURCE_DISK:
        # Mode 2: radius is the inner edge. orbit_radius is the trace reach.
        # The emitting outer edge is disk_rmax from the opacity table.
        orbit = 2
        radius = disk_inner_radius(scene) / unit
        orbit_radius = disk_trace_radius(scene) / unit
    hole_c, hole_p = _as_c_doubles(hole)
    disk_rmin = 0.0
    disk_rmax = 0.0
    opacity = np.zeros(0, dtype=np.float64)
    if scene.source_kind == SOURCE_DISK:
        disk_rmin, disk_rmax, opacity = disk_opacity_table(scene)
    opacity_c, opacity_p = _as_c_doubles(opacity if opacity.size else np.zeros(1, dtype=np.float64))
    n_opacity = int(opacity.size)

    batch = gpu_batch_size(max_hits)
    for start in range(0, n, batch):
        check_cancelled()
        stop = min(n, start + batch)
        origins_c, origins_p = _as_c_doubles(origins_g[start:stop])
        dirs_c, dirs_p = _as_c_doubles(dirs[start:stop])
        status_chunk = np.ascontiguousarray(status[start:stop])
        hits_chunk = np.ascontiguousarray(hits[start:stop])
        times_chunk = np.ascontiguousarray(times[start:stop])
        counts_chunk = np.ascontiguousarray(hit_counts[start:stop])
        multi_chunk = np.ascontiguousarray(multi_hits[start:stop])
        status_p = status_chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        hits_c, hits_p = _as_c_doubles(hits_chunk)
        times_c, times_p = _as_c_doubles(times_chunk)
        counts_p = counts_chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        multi_c, multi_p = _as_c_doubles(multi_chunk)
        rc = lib.kerr_trace_batch(
            stop - start,
            origins_p,
            dirs_p,
            float(mass_g),
            float(spin_g),
            hole_p,
            float(radius),
            float(max_time_g),
            int(orbit),
            float(orbit_radius),
            float(transmit),
            int(max_hits),
            float(disk_rmin),
            float(disk_rmax),
            int(n_opacity),
            opacity_p,
            status_p,
            hits_p,
            times_p,
            counts_p,
            multi_p,
        )
        _ = (origins_c, dirs_c, hits_c, times_c, hole_c, multi_c, opacity_c)
        if rc != 0:
            raise RuntimeError(f"CUDA trace failed with code {rc}")
        status[start:stop] = status_chunk
        hits[start:stop] = hits_chunk * unit
        times[start:stop] = times_chunk * unit
        hit_counts[start:stop] = counts_chunk
        multi_hits[start:stop] = multi_chunk * unit
    return status, hits, times, hit_counts, multi_hits


def trace_rays_gpu(
    scene: Scene | dict,
    origins,
    directions=None,
    record_path: bool = False,
) -> list[RayResult]:
    scene = normalize_scene(scene)
    origins, dirs = _prepare_rays(scene, origins, directions)
    status, hits, times, hit_counts, multi_hits = trace_arrays_gpu(scene, origins, dirs)
    inside = source_hit_mask(scene, hits, times=times)
    results = []
    for i in range(origins.shape[0]):
        st = _STATUS_FROM_INT.get(int(status[i]), STATUS_TIMEOUT)
        pos = hits[i].copy()
        if st == STATUS_SOURCE and not bool(inside[i]):
            st = STATUS_MISS
        path = np.vstack([origins[i], pos]) if record_path else pos.reshape(1, 3)
        hit_dir = dirs[i].copy() if st == STATUS_SOURCE else None
        hit_uv = None
        if st == STATUS_SOURCE and scene.source_kind == SOURCE_DISK:
            hit_uv = (float(np.hypot(pos[0] - scene.hole[0], pos[1] - scene.hole[1])), 0.0)
        elif st == STATUS_SOURCE and scene.source_kind == SOURCE_TORUS:
            hit_uv = None
        result = RayResult(st, pos, path, hit_uv, hit_dir)
        if st == STATUS_SOURCE and scene.source_kind == SOURCE_DISK:
            count = int(hit_counts[i])
            result.hits = [multi_hits[i, k].copy() for k in range(count)]
        results.append(result)
    return results


def trace_rays_cpu(scene: Scene | dict, origins, directions=None) -> list[RayResult]:
    scene = normalize_scene(scene)
    origins = np.asarray(origins, dtype=float).reshape(-1, 3)
    if directions is None:
        _, look, _, _ = telescope_basis(scene)
        dirs = [look] * len(origins)
    else:
        dirs = np.asarray(directions, dtype=float).reshape(-1, 3)
        if len(dirs) == 1 and len(origins) > 1:
            dirs = np.repeat(dirs, len(origins), axis=0)
    results = []
    for i in range(len(origins)):
        check_cancelled()
        results.append(trace_ray_gyoto(scene, origins[i], dirs[i], record_path=False))
    return results


def trace_rays(
    scene: Scene | dict,
    origins,
    directions=None,
    prefer_gpu: bool = True,
) -> tuple[list[RayResult], str]:
    if prefer_gpu:
        try:
            return trace_rays_gpu(scene, origins, directions), "gpu"
        except CalculationStopped:
            raise
        except Exception:
            pass
    return trace_rays_cpu(scene, origins, directions), "gyoto"
