import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { GLTFLoader } from "./vendor/loaders/GLTFLoader.js";
import { DRACOLoader } from "./vendor/loaders/DRACOLoader.js";

const DEFAULT_MASS_MSUN = 1e6;
const DEFAULT_DISTANCE = 1000 * DEFAULT_MASS_MSUN;
const DEFAULT_SOURCE_SIZE = 800 * DEFAULT_MASS_MSUN;
const FIGURE2_SPIN = 0.9;
const FIGURE2_OBSERVER = 100 * DEFAULT_MASS_MSUN;
const FIGURE2_TUBE_RADIUS = 0.58 * DEFAULT_MASS_MSUN;
const FIGURE2_TORUS_PHI = 1.57;
const MIN_TEMPERATURE_K = 1000;
const MAX_TEMPERATURE_K = 50000;
const DISK_TRACE_REACH_FACTOR = 40;
const DISK_OUTER_ISCO_FACTOR = 20;

function iscoRadius(mass, spin) {
  const rg = Math.max(0, Number(mass) || 0);
  if (rg <= 0) return 0;
  const a = Math.max(-0.999, Math.min(0.999, Number(spin) || 0));
  const z1 = 1 + Math.cbrt(Math.max(1 - a * a, 0)) * (Math.cbrt(1 + a) + Math.cbrt(1 - a));
  const z2 = Math.sqrt(Math.max(3 * a * a + z1 * z1, 0));
  const root = Math.sqrt(Math.max((3 - z1) * (3 + z1 + 2 * z2), 0));
  const risco = a >= 0 ? 3 + z2 - root : 3 + z2 + root;
  return rg * risco;
}

function figure2Source(mass = DEFAULT_MASS_MSUN) {
  const radius = iscoRadius(mass, FIGURE2_SPIN);
  return [radius * Math.cos(FIGURE2_TORUS_PHI), radius * Math.sin(FIGURE2_TORUS_PHI), 0];
}

const FIGURE2_SOURCE = figure2Source();

const state = {
  scene: {
    hole: [0, 0, 0],
    mass: DEFAULT_MASS_MSUN,
    spin: FIGURE2_SPIN,
    telescope_radius_msun: FIGURE2_OBSERVER,
    source_msun: FIGURE2_SOURCE.slice(),
    source_distance_msun: Math.hypot(...FIGURE2_SOURCE),
    source_size_msun: 2 * FIGURE2_TUBE_RADIUS,
    source_temperature_k: 2000,
    source_orbit: false,
    source_kind: "torus",
    disk_inner_msun: 0,
    disk_outer_msun: 0,
    disk_transmittance: 0.8,
    inclination: 66,
    azimuth: 0,
    look_yaw_deg: 0,
    look_pitch_deg: 0,
    fov: 8.2,
    resolution: 64,
    max_time: 8000 * DEFAULT_MASS_MSUN,
  },
  defaultSource: FIGURE2_SOURCE.slice(),
  busy: false,
  progressTimer: null,
  abort: null,
  stopRequested: false,
  job: 0,
  outputResolution: 0,
  outputDataUrl: null,
  selectedPixel: null,
  showCoords: false,
  spectrum: null,
  pixelSpectrum: null,
  encodedScene: null,
  pendingTrace: null,
  bundleEpoch: 0,
};

const els = {
  status: document.getElementById("status"),
  message: document.getElementById("message"),
  spectrumView: document.getElementById("spectrumView"),
  outputView: document.getElementById("outputView"),
};

function $(id) { return document.getElementById(id); }

function setMessage(text) { els.message.textContent = text; }

function setProgress(percent, text) {
  const pct = Math.max(0, Math.min(100, Number(percent) || 0));
  $("calcBar").value = pct;
  $("progressPct").textContent = `${Math.round(pct)}%`;
  $("progressText").textContent = text;
}

function formatQuantity(value, unit) {
  const n = Number(value);
  if (!Number.isFinite(n)) return `0 ${unit}`;
  const abs = Math.abs(n);
  const text = abs !== 0 && (abs < 0.01 || abs >= 1e5) ? n.toExponential(3) : n.toPrecision(4);
  return `${text} ${unit}`;
}

function defaultSource() {
  const theta = state.scene.inclination * Math.PI / 180;
  const phi = state.scene.azimuth * Math.PI / 180;
  const s = Math.sin(theta);
  const dist = DEFAULT_DISTANCE;
  const clean = (value) => (Math.abs(value) < 1e-12 ? 0 : value);
  return [
    clean(-dist * s * Math.cos(phi)),
    clean(-dist * s * Math.sin(phi)),
    clean(-dist * Math.cos(theta)),
  ];
}

function currentPresetId() {
  return isThinDisk() ? "figure3" : "figure2";
}

async function resetToDefault() {
  if (state.busy || state.pendingTrace) {
    await stopCalculation();
    const started = Date.now();
    while (state.busy && Date.now() - started < 20000) {
      await new Promise((resolve) => setTimeout(resolve, 40));
    }
  }
  const presets = await fetch("/api/presets").then((r) => r.json());
  applyPreset(presets.presets.find((p) => p.id === currentPresetId()));
  setCoordsVisible(false);
  setMessage("Press Start to calculate the telescope image.");
}

function clearTracedRays() {
  state.bundleEpoch += 1;
  state.selectedPixel = null;
  state.pixelSpectrum = null;
  state.pendingTrace = null;
  state.encodedScene = null;
  clearBundle();
  if (state.outputDataUrl) drawImage(els.outputView, state.outputDataUrl);
  drawSpectrum(state.spectrum, null);
}

function applyPreset(preset) {
  if (!preset) return;
  clearTracedRays();
  Object.assign(state.scene, preset);
  state.scene.source_orbit = Boolean(preset.source_orbit);
  state.scene.source_kind = preset.source_kind === "thin-disk" ? "thin-disk" : "torus";
  state.scene.disk_inner_msun = Number(preset.disk_inner_msun) || 0;
  state.scene.disk_outer_msun = Number(preset.disk_outer_msun) || 0;
  const presetTransmit = Number(preset.disk_transmittance);
  state.scene.disk_transmittance = Number.isFinite(presetTransmit) ? Math.max(0, Math.min(1, presetTransmit)) : 0.8;
  state.scene.hole = [...(preset.hole || [0, 0, 0])];
  state.scene.source_msun = [...(preset.source_msun || defaultSource())];
  state.defaultSource = state.scene.source_msun.slice();
  writeControls();
  frameScene();
  syncControlsToScene();
}

async function pollProgress() {
  try {
    const data = await fetch("/api/progress").then((r) => r.json());
    if (state.stopRequested || data.label === "stopped") {
      setProgress(data.percent, "Calculation stopped");
    } else if (data.finished && !data.running) {
      setProgress(100, data.label === "failed" ? "Calculation failed" : "Calculation finished");
    } else {
      setProgress(data.percent, "Calculating…");
    }
  } catch (err) {
    setProgress($("calcBar").value, "Calculating…");
  }
}

function startProgressWatch() {
  setProgress(0, "Calculating…");
  clearInterval(state.progressTimer);
  pollProgress();
  state.progressTimer = setInterval(pollProgress, 250);
}

function stopProgressWatch(ok) {
  clearInterval(state.progressTimer);
  state.progressTimer = null;
  if (state.stopRequested) {
    setProgress($("calcBar").value, "Calculation stopped");
    return;
  }
  setProgress(ok ? 100 : 0, ok ? "Calculation finished" : "Calculation failed");
}

function setCalcButtons() {
  $("startBtn").disabled = state.busy;
  $("stopBtn").disabled = !state.busy;
}

function syncControlsToScene() {
  readControls();
  syncSceneObjects();
}

function clampSpin() {
  if (state.scene.mass <= 0) {
    state.scene.spin = 0;
    return;
  }
  state.scene.spin = Math.max(-0.999, Math.min(0.999, state.scene.spin));
}

function telescopeRadius() {
  return state.scene.telescope_radius_msun;
}

function sunDistance() {
  return Math.hypot(...state.scene.source_msun);
}

function torusOuterDistance() {
  return sunDistance() + Math.max(Number(state.scene.source_size_msun) || 0, 0);
}

function setSunDistance(distance) {
  const dist = Number(distance);
  if (!Number.isFinite(dist) || dist <= 0) return;
  const src = state.scene.source_msun;
  const radius = Math.hypot(...src);
  const direction = radius < 1e-18 ? defaultSource() : src;
  const norm = Math.hypot(...direction) || 1;
  state.scene.source_msun = direction.map((value) => value * (dist / norm));
  state.scene.source_distance_msun = dist;
}

function placeTorusOnIsco() {
  const risco = iscoRadius(state.scene.mass, state.scene.spin);
  if (!(risco > 0)) return;
  if (!(Math.hypot(...state.scene.source_msun) > 0)) {
    state.scene.source_msun = figure2Source(state.scene.mass);
  }
  setSunDistance(risco);
}

function applyIscoRadii() {
  if (!(state.scene.mass > 0)) return;
  const risco = iscoRadius(state.scene.mass, state.scene.spin);
  if (isThinDisk()) {
    state.scene.disk_inner_msun = risco;
    state.scene.disk_outer_msun = DISK_OUTER_ISCO_FACTOR * risco;
    return;
  }
  placeTorusOnIsco();
}

function sourceWorld() {
  return [
    state.scene.hole[0] + state.scene.source_msun[0],
    state.scene.hole[1] + state.scene.source_msun[1],
    state.scene.hole[2] + state.scene.source_msun[2],
  ];
}

function gravitationalRadius(mass) {
  return Math.max(0, Number(mass) || 0);
}

function observerPosition() {
  const theta = state.scene.inclination * Math.PI / 180;
  const phi = state.scene.azimuth * Math.PI / 180;
  const r = telescopeRadius();
  const s = Math.sin(theta);
  return [
    state.scene.hole[0] + r * s * Math.cos(phi),
    state.scene.hole[1] + r * s * Math.sin(phi),
    state.scene.hole[2] + r * Math.cos(theta),
  ];
}

function cameraFrame(look) {
  const n = Math.hypot(...look) || 1;
  look = look.map((v) => v / n);
  let upRef = [0, 0, 1];
  if (Math.abs(look[0] * upRef[0] + look[1] * upRef[1] + look[2] * upRef[2]) > 0.95) upRef = [0, 1, 0];
  let right = [
    look[1] * upRef[2] - look[2] * upRef[1],
    look[2] * upRef[0] - look[0] * upRef[2],
    look[0] * upRef[1] - look[1] * upRef[0],
  ];
  const rightNorm = Math.hypot(...right) || 1;
  right = right.map((v) => v / rightNorm);
  const up = [
    right[1] * look[2] - right[2] * look[1],
    right[2] * look[0] - right[0] * look[2],
    right[0] * look[1] - right[1] * look[0],
  ];
  const upNorm = Math.hypot(...up) || 1;
  return { look, right, up: up.map((v) => v / upNorm) };
}

function telescopeLook() {
  const obs = observerPosition();
  const hole = state.scene.hole;
  const look0 = cameraFrame([hole[0] - obs[0], hole[1] - obs[1], hole[2] - obs[2]]);
  const yaw = (state.scene.look_yaw_deg || 0) * Math.PI / 180;
  const pitch = (state.scene.look_pitch_deg || 0) * Math.PI / 180;
  let look = look0.look.map((v, i) => v * Math.cos(yaw) + look0.right[i] * Math.sin(yaw));
  look = look.map((v, i) => v * Math.cos(pitch) + look0.up[i] * Math.sin(pitch));
  return cameraFrame(look).look;
}

function lookAtHole() {
  readControls();
  state.scene.look_yaw_deg = 0;
  state.scene.look_pitch_deg = 0;
  writeControls();
  syncControlsToScene();
}

function isThinDisk() {
  return state.scene.source_kind === "thin-disk";
}

function diskInnerRadius() {
  const stored = Number(state.scene.disk_inner_msun) || 0;
  if (stored > 0) return stored;
  return iscoRadius(state.scene.mass, state.scene.spin);
}

function defaultDiskOuterRadius() {
  const risco = iscoRadius(state.scene.mass, state.scene.spin);
  const inner = diskInnerRadius();
  const outer = DISK_OUTER_ISCO_FACTOR * risco;
  return outer > inner ? outer : inner * 1.001;
}

function diskOuterRadius() {
  const stored = Number(state.scene.disk_outer_msun) || 0;
  const inner = diskInnerRadius();
  if (stored > inner) return stored;
  return defaultDiskOuterRadius();
}

function diskTraceRadius() {
  const mass = Math.max(gravitationalRadius(state.scene.mass), 1);
  return Math.max(DISK_TRACE_REACH_FACTOR * telescopeRadius(), 400 * mass);
}

function diskIntensity(radius, mass, spin) {
  const rg = Math.max(Number(mass) || 0, 0);
  const r = Number(radius) || 0;
  if (!(rg > 0) || !(r > 0)) return 0;
  const a = Math.max(-0.999, Math.min(0.999, Number(spin) || 0));
  if (Math.abs(a) < 1e-12) {
    const risco = 6 * rg;
    if (!(r > risco)) return 0;
    const rho = Math.sqrt(r / rg);
    const arg = (3 - 2 * Math.SQRT2) * (rho + Math.sqrt(3)) / (rho - Math.sqrt(3));
    if (!(arg > 0)) return 0;
    const brace = rho - Math.sqrt(6) + 0.5 * Math.sqrt(3) * Math.log(arg);
    const intensity = brace / ((rho * rho - 3) * rho ** 5);
    return intensity > 0 && Number.isFinite(intensity) ? intensity : 0;
  }
  const risco = iscoRadius(rg, a) / rg;
  const rRg = r / rg;
  if (!(rRg > risco)) return 0;
  const x0 = Math.sqrt(risco);
  const acosaao3 = Math.acos(Math.max(-1, Math.min(1, a))) / 3;
  const x1 = 2 * Math.cos(acosaao3 - Math.PI / 3);
  const x2 = 2 * Math.cos(acosaao3 + Math.PI / 3);
  const x3 = -2 * Math.cos(acosaao3);
  const xx = Math.sqrt(rRg);
  const denom = xx * xx * (xx * xx * xx - 3 * xx + 2 * a);
  if (Math.abs(denom) < 1e-18) return 0;
  const ff = 1.5 / denom * (
    xx - x0 - 1.5 * a * Math.log(xx / x0)
    - 3 * (x1 - a) * (x1 - a) / (x1 * (x1 - x2) * (x1 - x3)) * Math.log((xx - x1) / (x0 - x1))
    - 3 * (x2 - a) * (x2 - a) / (x2 * (x2 - x1) * (x2 - x3)) * Math.log((xx - x2) / (x0 - x2))
    - 3 * (x3 - a) * (x3 - a) / (x3 * (x3 - x1) * (x3 - x2)) * Math.log((xx - x3) / (x0 - x3))
  );
  const intensity = ff / (4 * Math.PI * Math.PI * xx * xx);
  return intensity > 0 && Number.isFinite(intensity) ? intensity : 0;
}

function diskRingGeometry(inner, outer, rgb) {
  const radial = 96;
  const angular = 160;
  const positions = [];
  const colors = [];
  const indices = [];
  const peak = diskPeakIntensity();
  const color = new THREE.Color().setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace);
  for (let ir = 0; ir <= radial; ir++) {
    const radius = inner * Math.pow(outer / inner, ir / radial);
    for (let ia = 0; ia <= angular; ia++) {
      const phi = (ia / angular) * Math.PI * 2;
      positions.push(radius * Math.cos(phi), radius * Math.sin(phi), 0);
      let alpha = diskIntensity(radius, state.scene.mass, state.scene.spin) / peak;
      if (!(alpha >= 1e-3)) alpha = 0;
      colors.push(color.r, color.g, color.b, Math.min(1, Math.max(0, alpha)));
    }
  }
  const stride = angular + 1;
  for (let ir = 0; ir < radial; ir++) {
    for (let ia = 0; ia < angular; ia++) {
      const a = ir * stride + ia;
      const b = a + stride;
      indices.push(a, b, a + 1, b, b + 1, a + 1);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 4));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

function diskPeakIntensity() {
  const inner = diskInnerRadius();
  const outer = Math.max(diskOuterRadius(), inner * 1.001);
  const sampleOuter = Math.min(inner * 40, outer);
  let peak = 0;
  for (let i = 0; i < 256; i++) {
    const radius = inner * 1.001 * Math.pow(sampleOuter / (inner * 1.001), i / 255);
    peak = Math.max(peak, diskIntensity(radius, state.scene.mass, state.scene.spin));
  }
  return peak > 0 ? peak : 1;
}

function sourceReach() {
  if (isThinDisk()) return telescopeRadius() + diskTraceRadius();
  const src = state.scene.source_msun;
  const dist = Math.hypot(src[0], src[1], src[2]);
  return telescopeRadius() + dist + Math.max(Number(state.scene.source_size_msun) || 0, 0);
}

function keepOutsideHorizon() {
  if (!(state.scene.mass > 0)) return;
  const minRadius = horizonRadius(state.scene.mass, state.scene.spin) + 0.5 * gravitationalRadius(state.scene.mass);
  const risco = iscoRadius(state.scene.mass, state.scene.spin);
  if (!(state.scene.telescope_radius_msun >= minRadius)) state.scene.telescope_radius_msun = minRadius;
  if (isThinDisk()) {
    if (!(diskInnerRadius() >= risco)) state.scene.disk_inner_msun = risco;
    if (!(diskOuterRadius() > diskInnerRadius())) state.scene.disk_outer_msun = defaultDiskOuterRadius();
    return;
  }
  const src = state.scene.source_msun;
  const srcRadius = Math.hypot(src[0], src[1], src[2]);
  if (srcRadius < risco) {
    const direction = srcRadius < 1e-18 ? figure2Source(state.scene.mass) : src;
    const norm = Math.hypot(...direction) || 1;
    state.scene.source_msun = direction.map((value) => value * (risco / norm));
  }
}

function syncObjectControls() {
  const disk = isThinDisk();
  $("figure2Btn").setAttribute("aria-pressed", disk ? "false" : "true");
  $("figure3Btn").setAttribute("aria-pressed", disk ? "true" : "false");
  $("sourceSizeLabel").hidden = disk;
  $("sourceSizeOut").hidden = disk;
  $("sunDistanceLabel").hidden = disk;
  $("sunDistOut").hidden = disk;
  $("diskInnerLabel").hidden = !disk;
  $("diskInnerOut").hidden = !disk;
  $("diskOuterLabel").hidden = !disk;
  $("diskOuterOut").hidden = !disk;
  $("transmittanceLabel").hidden = !disk;
  $("transmittanceOut").hidden = !disk;
  $("torusPosition").hidden = disk;
}

function traceTime() {
  const reach = sourceReach();
  const rg = gravitationalRadius(state.scene.mass);
  if (rg > 0) return Math.max(4 * reach, 8000 * rg);
  return Math.max(4 * reach, 4 * DEFAULT_DISTANCE);
}

function fieldFocused(id) {
  return document.activeElement === $(id);
}

function typedNumber(id) {
  const raw = $(id).value.trim();
  if (raw === "" || raw === "-" || raw === "." || raw === "-." || raw.toLowerCase() === "e") return null;
  const value = Number(raw);
  return Number.isFinite(value) ? value : null;
}

function writeField(id, value) {
  if (fieldFocused(id)) return;
  $(id).value = value;
}

function readControls() {
  const previousMass = state.scene.mass;
  const previousSpin = state.scene.spin;
  const mass = typedNumber("mass");
  if (mass !== null && mass >= 0) state.scene.mass = mass;
  const typedSpin = typedNumber("spinValue");
  if (typedSpin !== null) state.scene.spin = typedSpin;
  else if (!fieldFocused("spinValue")) state.scene.spin = Number($("spin").value);
  clampSpin();
  const orbitChanged = state.scene.mass !== previousMass || state.scene.spin !== previousSpin;
  state.scene.source_kind = isThinDisk() ? "thin-disk" : "torus";
  if (isThinDisk()) state.scene.source_orbit = false;
  const typedResolution = Number($("resolutionValue").value || $("resolution").value);
  state.scene.resolution = Math.max(1, Math.min(2048, Math.round(typedResolution) || 1));
  if (!isThinDisk()) {
    const sourceSize = typedNumber("sourceSize");
    if (sourceSize !== null && sourceSize > 0) state.scene.source_size_msun = sourceSize;
  }
  if (isThinDisk()) {
    if (!orbitChanged) {
      const diskInner = typedNumber("diskInner");
      if (diskInner !== null && diskInner > 0) state.scene.disk_inner_msun = diskInner;
      const diskOuter = typedNumber("diskOuter");
      if (diskOuter !== null && diskOuter > 0) state.scene.disk_outer_msun = diskOuter;
    }
    const transmit = Number($("transmittance").value);
    state.scene.disk_transmittance = Number.isFinite(transmit) ? Math.max(0, Math.min(1, transmit)) : 0.8;
  }
  state.scene.source_temperature_k = Math.max(MIN_TEMPERATURE_K, Math.min(MAX_TEMPERATURE_K, Number($("temperature").value) || 2000));
  const telescope = typedNumber("telescope");
  if (telescope !== null && telescope > 0) state.scene.telescope_radius_msun = telescope;
  state.scene.inclination = Number($("inclination").value);
  state.scene.azimuth = Number($("azimuth").value);
  state.scene.look_yaw_deg = Number($("lookYaw").value);
  state.scene.look_pitch_deg = Number($("lookPitch").value);
  state.scene.fov = Number($("fov").value);
  const hole = ["holeX", "holeY", "holeZ"].map((id, index) => {
    const value = typedNumber(id);
    return value === null ? state.scene.hole[index] : value;
  });
  state.scene.hole = hole;
  if (!isThinDisk() && !orbitChanged) {
    if (fieldFocused("sunDistance")) {
      const distance = typedNumber("sunDistance");
      if (distance !== null && distance > 0) setSunDistance(distance);
    } else {
      state.scene.source_msun = ["sourceX", "sourceY", "sourceZ"].map((id, index) => {
        const value = typedNumber(id);
        return value === null ? state.scene.source_msun[index] : value;
      });
    }
  }
  if (orbitChanged) applyIscoRadii();
  state.scene.source_distance_msun = sunDistance();
  const telescopeBefore = state.scene.telescope_radius_msun;
  const sourceBefore = state.scene.source_msun.slice();
  clampSpin();
  keepOutsideHorizon();
  state.scene.source_distance_msun = sunDistance();
  state.scene.max_time = traceTime();
  $("spin").value = state.scene.spin;
  writeField("spinValue", state.scene.spin);
  if (state.scene.telescope_radius_msun !== telescopeBefore) writeField("telescope", state.scene.telescope_radius_msun);
  if (state.scene.source_msun.some((value, index) => value !== sourceBefore[index])) {
    writeField("sourceX", state.scene.source_msun[0]);
    writeField("sourceY", state.scene.source_msun[1]);
    writeField("sourceZ", state.scene.source_msun[2]);
  }
  $("resolution").value = state.scene.resolution;
  $("resolutionValue").value = state.scene.resolution;
  $("massOut").textContent = formatQuantity(state.scene.mass, "M_☉");
  writeField("spinValue", state.scene.spin);
  $("resOut").textContent = String(state.scene.resolution);
  $("sourceSizeOut").textContent = formatQuantity(state.scene.source_size_msun, "M_☉");
  writeField("sunDistance", sunDistance());
  if (!fieldFocused("sourceX") && !fieldFocused("sourceY") && !fieldFocused("sourceZ") && !fieldFocused("sunDistance")) {
    $("sourceX").value = state.scene.source_msun[0];
    $("sourceY").value = state.scene.source_msun[1];
    $("sourceZ").value = state.scene.source_msun[2];
  } else if (fieldFocused("sunDistance")) {
    $("sourceX").value = state.scene.source_msun[0];
    $("sourceY").value = state.scene.source_msun[1];
    $("sourceZ").value = state.scene.source_msun[2];
  }
  $("sunDistOut").textContent = formatQuantity(sunDistance(), "M_☉");
  $("tempOut").textContent = temperatureLabel(state.scene.source_temperature_k);
  $("teleOut").textContent = formatQuantity(state.scene.telescope_radius_msun, "M_☉");
  $("incOut").textContent = `${state.scene.inclination.toFixed(0)}°`;
  $("azOut").textContent = `${state.scene.azimuth.toFixed(0)}°`;
  $("yawOut").textContent = `${state.scene.look_yaw_deg.toFixed(1)}°`;
  $("pitchOut").textContent = `${state.scene.look_pitch_deg.toFixed(1)}°`;
  $("fovOut").textContent = `${state.scene.fov.toFixed(1)}°`;
  writeField("diskInner", diskInnerRadius());
  $("diskInnerOut").textContent = formatQuantity(diskInnerRadius(), "M_☉");
  writeField("diskOuter", diskOuterRadius());
  $("diskOuterOut").textContent = formatQuantity(diskOuterRadius(), "M_☉");
  $("transmittance").value = state.scene.disk_transmittance ?? 0.8;
  $("transmittanceOut").textContent = Number(state.scene.disk_transmittance ?? 0.8).toFixed(2);
  syncObjectControls();
}

function writeControls() {
  $("mass").value = state.scene.mass;
  $("spin").min = -0.999;
  $("spin").max = 0.999;
  $("spin").value = state.scene.spin;
  $("spinValue").value = state.scene.spin;
  $("resolution").value = state.scene.resolution;
  $("resolutionValue").value = state.scene.resolution;
  $("sourceSize").value = state.scene.source_size_msun ?? DEFAULT_SOURCE_SIZE;
  $("sunDistance").value = sunDistance() || state.scene.source_distance_msun || DEFAULT_DISTANCE;
  $("temperature").value = state.scene.source_temperature_k ?? 2000;
  $("telescope").value = state.scene.telescope_radius_msun ?? DEFAULT_DISTANCE;
  $("inclination").value = state.scene.inclination;
  $("azimuth").value = state.scene.azimuth;
  $("lookYaw").value = state.scene.look_yaw_deg ?? 0;
  $("lookPitch").value = state.scene.look_pitch_deg ?? 0;
  $("fov").value = state.scene.fov;
  $("holeX").value = state.scene.hole[0];
  $("holeY").value = state.scene.hole[1];
  $("holeZ").value = state.scene.hole[2];
  const src = state.scene.source_msun || [-DEFAULT_DISTANCE, 0, 0];
  $("sourceX").value = src[0];
  $("sourceY").value = src[1];
  $("sourceZ").value = src[2];
  $("massOut").textContent = formatQuantity(state.scene.mass, "M_☉");
  $("spinValue").value = state.scene.spin;
  $("resOut").textContent = String(state.scene.resolution);
  $("sourceSizeOut").textContent = formatQuantity(state.scene.source_size_msun ?? DEFAULT_SOURCE_SIZE, "M_☉");
  $("sunDistOut").textContent = formatQuantity(sunDistance() || DEFAULT_DISTANCE, "M_☉");
  $("tempOut").textContent = temperatureLabel(state.scene.source_temperature_k ?? 2000);
  $("teleOut").textContent = formatQuantity(state.scene.telescope_radius_msun ?? DEFAULT_DISTANCE, "M_☉");
  $("incOut").textContent = `${Number(state.scene.inclination).toFixed(0)}°`;
  $("azOut").textContent = `${Number(state.scene.azimuth).toFixed(0)}°`;
  $("yawOut").textContent = `${Number(state.scene.look_yaw_deg ?? 0).toFixed(1)}°`;
  $("pitchOut").textContent = `${Number(state.scene.look_pitch_deg ?? 0).toFixed(1)}°`;
  $("fovOut").textContent = `${Number(state.scene.fov).toFixed(1)}°`;
  $("diskInner").value = diskInnerRadius();
  $("diskInnerOut").textContent = formatQuantity(diskInnerRadius(), "M_☉");
  $("diskOuter").value = diskOuterRadius();
  $("diskOuterOut").textContent = formatQuantity(diskOuterRadius(), "M_☉");
  $("transmittance").value = state.scene.disk_transmittance ?? 0.8;
  $("transmittanceOut").textContent = Number(state.scene.disk_transmittance ?? 0.8).toFixed(2);
  syncObjectControls();
}

function drawImage(canvas, src) {
  return new Promise((resolve) => {
    const ctx = canvas.getContext("2d");
    const img = new Image();
    img.onload = () => {
      if (canvas === els.outputView) {
        canvas.width = img.naturalWidth || img.width;
        canvas.height = img.naturalHeight || img.height;
        state.outputDataUrl = src;
        state.outputResolution = canvas.width;
      }
      ctx.imageSmoothingEnabled = false;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      resolve();
    };
    img.src = src;
  });
}

function drawSpectrum(spectrum, pixelSpectrum) {
  const canvas = els.spectrumView;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#070b14";
  ctx.fillRect(0, 0, w, h);
  const frame = spectrum && spectrum.wavelength_nm ? spectrum : null;
  const pixelSpec = pixelSpectrum && pixelSpectrum.wavelength_nm ? pixelSpectrum : null;
  if (!frame && !pixelSpec) {
    ctx.fillStyle = "#93a0bd";
    ctx.font = "13px sans-serif";
    ctx.fillText("Spectrum appears after a trace", 16, 28);
    return;
  }
  const base = frame || pixelSpec;
  const wl = base.wavelength_nm;
  const source = (frame && (frame.source_norm || frame.source)) || (pixelSpec && (pixelSpec.source_norm || pixelSpec.source));
  const telescope = frame ? (frame.telescope_norm || frame.telescope) : null;
  const pixel = pixelSpec ? (pixelSpec.pixel_norm || pixelSpec.pixel) : null;
  const padL = 42;
  const padR = 12;
  const padT = 18;
  const padB = 42;
  const x0 = wl[0];
  const x1 = wl[wl.length - 1];
  let yMax = 0.05;
  for (const series of [source, telescope, pixel]) {
    if (!series) continue;
    for (const value of series) yMax = Math.max(yMax, value);
  }
  yMax *= 1.08;
  const xOf = (value) => padL + (value - x0) / Math.max(x1 - x0, 1e-9) * (w - padL - padR);
  const yOf = (value) => h - padB - (value / yMax) * (h - padT - padB);
  ctx.strokeStyle = "#2a3654";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT);
  ctx.lineTo(padL, h - padB);
  ctx.lineTo(w - padR, h - padB);
  ctx.stroke();
  ctx.fillStyle = "#93a0bd";
  ctx.font = "11px sans-serif";
  const barY = h - padB + 6;
  const barH = 8;
  for (let x = padL; x <= w - padR; x++) {
    const wavelength = x0 + (x - padL) / Math.max(w - padL - padR, 1) * (x1 - x0);
    const rgb = wavelength >= 380 && wavelength <= 780 ? wavelengthRgb(wavelength) : [0.08, 0.1, 0.16];
    ctx.fillStyle = `rgb(${Math.round(rgb[0] * 255)}, ${Math.round(rgb[1] * 255)}, ${Math.round(rgb[2] * 255)})`;
    ctx.fillRect(x, barY, 1, barH);
  }
  ctx.fillStyle = "#93a0bd";
  ctx.fillText(`${Math.round(x0)} nm`, padL, h - 8);
  ctx.fillText(`${Math.round(x1)} nm`, w - padR - 52, h - 8);
  ctx.fillText("Iλ", 8, padT + 8);

  function strokeSeries(series, color) {
    if (!series) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < series.length; i++) {
      const x = xOf(wl[i]);
      const y = yOf(series[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  strokeSeries(source, "#ffd27a");
  strokeSeries(telescope, "#7cc4ff");
  if (pixel) {
    ctx.strokeStyle = "#ff8a6a";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (let i = 0; i < pixel.length; i++) {
      const x = xOf(wl[i]);
      const y = yOf(pixel[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  ctx.fillStyle = "#ffd27a";
  ctx.fillText("Source", padL + 8, padT + 4);
  if (telescope) {
    ctx.fillStyle = "#7cc4ff";
    ctx.fillText("Telescope", padL + 62, padT + 4);
  }
  if (pixel) {
    ctx.fillStyle = "#ff8a6a";
    ctx.fillText("Pixel", padL + 132, padT + 4);
  }
  const note = $("spectrumNote");
  const temp = base.temperature_k ? `${Math.round(base.temperature_k)} K` : "";
  if (pixelSpec) {
    const pix = pixelSpec.i != null && pixelSpec.j != null ? `Pixel (${pixelSpec.i}, ${pixelSpec.j})` : "Clicked pixel";
    const gText = pixelSpec.mean_g != null ? `, Gyoto g = ${Number(pixelSpec.mean_g).toFixed(4)}` : "";
    const hitText = pixelSpec.hits != null ? `, ${pixelSpec.hits}/${pixelSpec.rays || 5} rays hit the ${isThinDisk() ? "disk" : "torus"}` : "";
    note.textContent = `Gyoto blackbody at ${temp}. ${pix}${gText}${hitText}. Gold is the source Iλ, blue is the telescope frame, coral is that pixel's received spectrum.`;
  } else {
    note.textContent = `Gyoto blackbody at ${temp}. Gold is the source Iλ, blue is the spectrum received by the telescope.`;
  }
}

function paintSelectedPixel() {
  if (!state.selectedPixel || !state.outputResolution) return;
  const canvas = els.outputView;
  const ctx = canvas.getContext("2d");
  const res = state.outputResolution;
  const cellW = canvas.width / res;
  const cellH = canvas.height / res;
  const { i, j } = state.selectedPixel;
  ctx.save();
  ctx.strokeStyle = "#ffe08a";
  ctx.lineWidth = Math.max(1, Math.min(cellW, cellH) * 0.18);
  ctx.strokeRect(i * cellW + 0.5, j * cellH + 0.5, Math.max(cellW - 1, 1), Math.max(cellH - 1, 1));
  ctx.restore();
}

function pixelFromClick(ev) {
  const res = state.outputResolution;
  if (!res) return null;
  const rect = els.outputView.getBoundingClientRect();
  const x = (ev.clientX - rect.left) / Math.max(rect.width, 1);
  const y = (ev.clientY - rect.top) / Math.max(rect.height, 1);
  if (x < 0 || y < 0 || x >= 1 || y >= 1) return null;
  return {
    i: Math.min(res - 1, Math.max(0, Math.floor(x * res))),
    j: Math.min(res - 1, Math.max(0, Math.floor(y * res))),
  };
}

async function post(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...body, job: state.job }),
    signal: state.abort ? state.abort.signal : undefined,
  });
  const data = await res.json();
  if (data && data.stopped) {
    const err = new Error("stopped");
    err.stopped = true;
    throw err;
  }
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

function calculationStopped(err) {
  return state.stopRequested || (err && (err.stopped || err.name === "AbortError"));
}

async function encode(mode, live) {
  if (state.busy) return;
  state.busy = true;
  state.stopRequested = false;
  state.job += 1;
  state.abort = new AbortController();
  setCalcButtons();
  startProgressWatch();
  readControls();
  const scene = { ...state.scene };
  const high = scene.resolution > 64;
  setMessage(
    mode === "preview"
      ? `GPU tracing ${scene.resolution}×${scene.resolution}…`
      : high
        ? "Gyoto reference is limited to 64×64…"
        : "Gyoto reference tracing…"
  );
  try {
    const data = await post(mode === "preview" ? "/api/preview" : "/api/encode", { scene });
    const url = "data:image/png;base64," + data.image;
    state.selectedPixel = null;
    state.pixelSpectrum = null;
    clearBundle();
    await drawImage(els.outputView, url);
    if (data.resolution) state.outputResolution = data.resolution;
    state.encodedScene = snapshotScene(scene, data.resolution || scene.resolution);
    state.spectrum = data.spectrum || null;
    drawSpectrum(state.spectrum, null);
    const out = data.output_size ? `${data.output_size[0]}×${data.output_size[1]}` : `${data.resolution}×${data.resolution}`;
    const temp = scene.source_temperature_k ? `${Number(scene.source_temperature_k).toFixed(0)} K` : "";
    const objectName = scene.source_kind === "thin-disk" ? "thin disk" : "torus";
    setMessage(`${mode} via ${data.backend}, ${objectName} ${temp}, telescope ${out}`);
    syncSceneObjects();
    stopProgressWatch(true);
  } catch (err) {
    if (calculationStopped(err)) {
      setMessage("Calculation stopped.");
      stopProgressWatch(false);
    } else {
      setMessage(String(err));
      stopProgressWatch(false);
    }
  } finally {
    releaseBusy();
  }
}

function snapshotScene(scene, resolution) {
  return {
    ...scene,
    hole: [...(scene.hole || [0, 0, 0])],
    source_msun: [...(scene.source_msun || [-DEFAULT_DISTANCE, 0, 0])],
    source_distance_msun: Math.hypot(...(scene.source_msun || [-DEFAULT_DISTANCE, 0, 0])),
    resolution: resolution || scene.resolution,
    source_orbit: Boolean(scene.source_orbit),
    source_kind: scene.source_kind === "thin-disk" ? "thin-disk" : "torus",
    disk_inner_msun: Number(scene.disk_inner_msun) || 0,
    disk_outer_msun: Number(scene.disk_outer_msun) || 0,
    disk_transmittance: Number.isFinite(Number(scene.disk_transmittance)) ? Math.max(0, Math.min(1, Number(scene.disk_transmittance))) : 0.8,
  };
}

function releaseBusy() {
  state.busy = false;
  state.abort = null;
  setCalcButtons();
  if (state.stopRequested) {
    state.pendingTrace = null;
    state.stopRequested = false;
    return;
  }
  if (state.pendingTrace) {
    const next = state.pendingTrace;
    state.pendingTrace = null;
    tracePixel(next.i, next.j);
  }
}

async function startCalculation() {
  if (state.busy) return;
  syncControlsToScene();
  await encode("preview", true);
}

async function stopCalculation() {
  if (!state.busy && !state.pendingTrace) return;
  state.stopRequested = true;
  state.pendingTrace = null;
  if (state.abort) state.abort.abort();
  setMessage("Stopping calculation…");
  setProgress($("calcBar").value, "Stopping…");
  try {
    await fetch("/api/stop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job: state.job }),
    });
  } catch (err) {
    setMessage("Calculation stopped.");
  }
}

const viewport = document.getElementById("viewport");
let renderer = null;
try {
  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  viewport.appendChild(renderer.domElement);
} catch (err) {
  const fallback = document.createElement("p");
  fallback.textContent = "3D view needs WebGL. Encode controls still work.";
  fallback.style.padding = "16px";
  viewport.appendChild(fallback);
}

const scene3 = new THREE.Scene();
scene3.background = new THREE.Color(0x061e42);
const camera = new THREE.PerspectiveCamera(50, 1, 0.01, 20000);
camera.up.set(0, 0, 1);
camera.position.set(1.85 * FIGURE2_OBSERVER, -1.30 * FIGURE2_OBSERVER, 1.15 * FIGURE2_OBSERVER);
const orbit = renderer ? new OrbitControls(camera, renderer.domElement) : null;
if (orbit) orbit.enableDamping = true;

scene3.add(new THREE.AmbientLight(0xffffff, 0.85));
const key = new THREE.DirectionalLight(0xffffff, 1.05);
key.position.set(40, 80, 30);
scene3.add(key);
const fill = new THREE.DirectionalLight(0xdde7ff, 0.45);
fill.position.set(-50, -20, 35);
scene3.add(fill);

const diskMat = new THREE.MeshBasicMaterial({
  color: 0xffffff,
  side: THREE.DoubleSide,
  vertexColors: true,
  transparent: true,
  depthWrite: false,
});
const diskMesh = new THREE.Mesh(new THREE.RingGeometry(0.35, 1, 96), diskMat);
scene3.add(diskMesh);
diskMesh.visible = false;

const holeMark = new THREE.Group();
const holeXMat = new THREE.LineBasicMaterial({ color: 0xf4f7ff });
function makeHoleX() {
  const arm = 1;
  const geom = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(-arm, 0, 0), new THREE.Vector3(arm, 0, 0),
    new THREE.Vector3(0, -arm, 0), new THREE.Vector3(0, arm, 0),
    new THREE.Vector3(0, 0, -arm), new THREE.Vector3(0, 0, arm),
  ]);
  return new THREE.LineSegments(geom, holeXMat);
}
holeMark.add(makeHoleX());
scene3.add(holeMark);

// Kerr spin axis is +z. Positive a/M points the arrow along +z.
const spinArrow = new THREE.ArrowHelper(
  new THREE.Vector3(0, 0, 1),
  new THREE.Vector3(0, 0, 0),
  2.4,
  0x8fdcff,
  0.48,
  0.24
);
spinArrow.name = "spinArrow";
scene3.add(spinArrow);

function syncSpinMark() {
  const s = state.scene;
  const spin = Number(s.spin) || 0;
  const span = sceneSpan();
  const rh = horizonRadius(s.mass, s.spin);
  const scale = Math.max(2.2 * rh, 0.035 * span) * 1.7;
  spinArrow.position.set(s.hole[0], s.hole[1], s.hole[2]);
  spinArrow.scale.setScalar(scale);
  spinArrow.visible = s.mass > 0 && Math.abs(spin) >= 5e-4;
  spinArrow.setDirection(new THREE.Vector3(0, 0, spin < 0 ? -1 : 1));
}

const LAPSE_N = 64;
const lapseGeom = new THREE.PlaneGeometry(1, 1, LAPSE_N, LAPSE_N);
const lapseBase = Float32Array.from(lapseGeom.attributes.position.array);
const lapseIndex = Uint32Array.from(lapseGeom.index.array);
const lapseColors = new Float32Array((LAPSE_N + 1) * (LAPSE_N + 1) * 3);
lapseGeom.setAttribute("color", new THREE.BufferAttribute(lapseColors, 3));
const lapseMesh = new THREE.Mesh(
  lapseGeom,
  new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.72, side: THREE.DoubleSide, depthWrite: false })
);
scene3.add(lapseMesh);

const orbitRingMat = new THREE.MeshBasicMaterial({ color: 0xff9f45 });
const orbitRing = new THREE.Mesh(new THREE.TorusGeometry(1, 0.2, 28, 192), orbitRingMat);
scene3.add(orbitRing);

const gizmoHole = new THREE.Mesh(
  new THREE.SphereGeometry(1.2, 16, 12),
  new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false })
);
scene3.add(gizmoHole);

// NASA Hubble Space Telescope (A). Loaded scene is Y-up: the aperture door
// faces +Y and the aft bulkhead faces -Y. Solar panels span X.
const HUBBLE_FRONT = new THREE.Vector3(0, 1, 0);
const HUBBLE_UP = new THREE.Vector3(0, 0, 1);
const hubble = new THREE.Group();
hubble.name = "hubble";
scene3.add(hubble);
let hubbleLength = 525.4886287550491;

function orientHubble(look, up) {
  const front = HUBBLE_FRONT.clone().normalize();
  let localUp = HUBBLE_UP.clone().normalize();
  // Right-handed basis: right × up = front, so the aperture stays the +Z column.
  const localRight = new THREE.Vector3().crossVectors(localUp, front).normalize();
  localUp = new THREE.Vector3().crossVectors(front, localRight).normalize();

  const worldFront = look.clone().normalize();
  let worldUp = up.clone().normalize();
  if (Math.abs(worldUp.dot(worldFront)) > 0.98) worldUp.set(0, 1, 0);
  const worldRight = new THREE.Vector3().crossVectors(worldUp, worldFront).normalize();
  worldUp = new THREE.Vector3().crossVectors(worldFront, worldRight).normalize();

  const localQ = new THREE.Quaternion().setFromRotationMatrix(
    new THREE.Matrix4().makeBasis(localRight, localUp, front)
  );
  const worldQ = new THREE.Quaternion().setFromRotationMatrix(
    new THREE.Matrix4().makeBasis(worldRight, worldUp, worldFront)
  );
  hubble.quaternion.copy(worldQ).multiply(localQ.invert());
}

async function loadHubble() {
  const draco = new DRACOLoader();
  draco.setDecoderPath("./vendor/draco/");
  const loader = new GLTFLoader();
  loader.setDRACOLoader(draco);
  const gltf = await loader.loadAsync("./models/hubble.glb");
  const model = gltf.scene;
  model.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(model);
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  model.position.sub(center);
  hubbleLength = Math.max(size.x, size.y, size.z, 1);
  hubble.add(model);
  syncSceneObjects();
}

const COLOR_WAVELENGTH_NM = Array.from({ length: 121 }, (_, i) => 380 + (400 * i) / 120);

function cieGauss(x, alpha, mu, sigma1, sigma2) {
  const sigma = x < mu ? sigma1 : sigma2;
  return alpha * Math.exp(-0.5 * ((x - mu) / sigma) ** 2);
}

function cieXyzBar(wavelengthNm) {
  const w = wavelengthNm;
  return [
    cieGauss(w, 1.056, 599.8, 37.9, 31.0) + cieGauss(w, 0.362, 442.0, 16.0, 26.7) + cieGauss(w, -0.065, 501.1, 20.4, 26.2),
    cieGauss(w, 0.821, 568.8, 46.9, 40.5) + cieGauss(w, 0.286, 530.9, 16.3, 31.1),
    cieGauss(w, 1.217, 437.0, 11.8, 36.0) + cieGauss(w, 0.681, 459.0, 26.0, 13.8),
  ];
}

function linearToSrgb(value) {
  const x = Math.max(0, value);
  return x <= 0.0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - 0.055;
}

function spectrumToSrgb(wavelengthNm, radiance, referenceRadiance) {
  const sample = (values) => COLOR_WAVELENGTH_NM.map((wavelength) => radianceAt(wavelengthNm, values, wavelength));
  const visible = sample(radiance);
  const reference = sample(referenceRadiance || radiance);
  const xyzOf = (values) => {
    const xyz = [0, 0, 0];
    const dw = COLOR_WAVELENGTH_NM[1] - COLOR_WAVELENGTH_NM[0];
    for (let i = 0; i < COLOR_WAVELENGTH_NM.length; i++) {
      const bar = cieXyzBar(COLOR_WAVELENGTH_NM[i]);
      xyz[0] += values[i] * bar[0] * dw;
      xyz[1] += values[i] * bar[1] * dw;
      xyz[2] += values[i] * bar[2] * dw;
    }
    return xyz;
  };
  const toLinear = (xyz) => [
    Math.max(0, 3.2404542 * xyz[0] - 1.5371385 * xyz[1] - 0.4985314 * xyz[2]),
    Math.max(0, -0.9692660 * xyz[0] + 1.8760108 * xyz[1] + 0.0415560 * xyz[2]),
    Math.max(0, 0.0556434 * xyz[0] - 0.2040259 * xyz[1] + 1.0572252 * xyz[2]),
  ];
  const linear = toLinear(xyzOf(visible));
  const ref = toLinear(xyzOf(reference));
  const refY = 0.2126 * ref[0] + 0.7152 * ref[1] + 0.0722 * ref[2];
  const scale = 0.92 / Math.max(refY, 1e-30);
  return linear.map((value) => Math.max(0, Math.min(1, linearToSrgb(value * scale))));
}

function radianceAt(wavelengthNm, radiance, wavelength) {
  if (!wavelengthNm || !radiance || wavelengthNm.length === 0) return 0;
  if (wavelength <= wavelengthNm[0]) return wavelength < wavelengthNm[0] ? 0 : radiance[0];
  if (wavelength >= wavelengthNm[wavelengthNm.length - 1]) {
    return wavelength > wavelengthNm[wavelengthNm.length - 1] ? 0 : radiance[radiance.length - 1];
  }
  let hi = 1;
  while (hi < wavelengthNm.length && wavelengthNm[hi] < wavelength) hi += 1;
  const lo = hi - 1;
  const span = wavelengthNm[hi] - wavelengthNm[lo] || 1;
  const t = (wavelength - wavelengthNm[lo]) / span;
  return radiance[lo] + t * (radiance[hi] - radiance[lo]);
}

function spectralClass(temperatureK) {
  const t = Number(temperatureK);
  if (t >= 30000) return "O";
  if (t >= 10000) return "B";
  if (t >= 7500) return "A";
  if (t >= 6000) return "F";
  if (t >= 5200) return "G";
  if (t >= 3700) return "K";
  if (t >= 2400) return "M";
  return "cool";
}

function temperatureLabel(temperatureK) {
  const t = Number(temperatureK) || 2000;
  return `${t.toFixed(0)} K · ${spectralClass(t)}`;
}

const D_LOW_A = 4.6070;
const D_LOW_B = 2.9678;
const D_LOW_C = 0.09911;
const D_JOIN_INV = (2 * D_LOW_B + Math.sqrt((2 * D_LOW_B) ** 2 + 12 * D_LOW_A * D_LOW_C)) / (6 * D_LOW_A);
const D_JOIN_K = 1000 / D_JOIN_INV;
const D_COOL_X = 0.62;

function daylightX(temperatureK) {
  const inv = 1000 / temperatureK;
  const inv2 = inv * inv;
  const inv3 = inv2 * inv;
  if (temperatureK <= 7000) {
    return 0.244063 + 0.09911 * inv + 2.9678 * inv2 - 4.6070 * inv3;
  }
  return 0.237040 + 0.24748 * inv + 1.9018 * inv2 - 2.0064 * inv3;
}

function illuminantDxy(temperatureK) {
  const temperature = Math.max(MIN_TEMPERATURE_K, Math.min(MAX_TEMPERATURE_K, Number(temperatureK) || 2000));
  let x;
  if (temperature < D_JOIN_K) {
    const xJoin = daylightX(D_JOIN_K);
    const weight = (1000 / temperature - D_JOIN_INV) / (1 - D_JOIN_INV);
    x = xJoin + weight * (D_COOL_X - xJoin);
  } else {
    x = daylightX(temperature);
  }
  let y = -3.000 * x * x + 2.870 * x - 0.275;
  x = Math.min(Math.max(x, 1e-4), 0.8);
  y = Math.min(Math.max(y, 1e-4), 0.9);
  if (x + y >= 0.999) y = 0.999 - x;
  return [x, y];
}

function illuminantDsrgb(temperatureK, luminance = 0.92) {
  const [x, y] = illuminantDxy(temperatureK);
  const xyz = [x / y, 1, (1 - x - y) / y];
  const linear = [
    Math.max(0, 3.2404542 * xyz[0] - 1.5371385 * xyz[1] - 0.4985314 * xyz[2]),
    Math.max(0, -0.9692660 * xyz[0] + 1.8760108 * xyz[1] + 0.0415560 * xyz[2]),
    Math.max(0, 0.0556434 * xyz[0] - 0.2040259 * xyz[1] + 1.0572252 * xyz[2]),
  ];
  const yLin = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2];
  const scale = Math.max(luminance, 0) / Math.max(yLin, 1e-30);
  const scaled = linear.map((value) => value * scale);
  const peak = Math.max(...scaled, 0);
  const fitted = peak > 1 ? scaled.map((value) => value / peak) : scaled;
  return fitted.map((value) => Math.max(0, Math.min(1, linearToSrgb(value))));
}

function sourceSpectrumRgb(temperature) {
  return illuminantDsrgb(Number(temperature) || 2000);
}

function wavelengthRgb(wavelengthNm) {
  const radiance = COLOR_WAVELENGTH_NM.map((sample) => Math.exp(-0.5 * ((sample - wavelengthNm) / 4) ** 2));
  const rgb = spectrumToSrgb(COLOR_WAVELENGTH_NM, radiance, radiance);
  const peak = Math.max(...rgb, 1e-6);
  return rgb.map((value) => value / peak);
}

function applySrgb(material, rgb) {
  material.color.setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace);
}

function currentSourceRgb() {
  const spectrum = state.spectrum;
  if (spectrum && spectrum.source_rgb && Math.abs(Number(spectrum.temperature_k) - Number(state.scene.source_temperature_k)) < 0.5) {
    return spectrum.source_rgb;
  }
  return sourceSpectrumRgb(state.scene.source_temperature_k);
}

const bundleGroup = new THREE.Group();
scene3.add(bundleGroup);

const COORD_SIZE = 4 * DEFAULT_DISTANCE;
const coordGroup = new THREE.Group();
const axisLength = 1.1 * DEFAULT_DISTANCE;
const axesHelper = new THREE.Group();
axesHelper.add(
  new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, 0), axisLength, 0xff5555, 0.08 * DEFAULT_DISTANCE, 0.04 * DEFAULT_DISTANCE),
  new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 0), axisLength, 0x55dd77, 0.08 * DEFAULT_DISTANCE, 0.04 * DEFAULT_DISTANCE),
  new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, 0, 0), axisLength, 0x55aaff, 0.08 * DEFAULT_DISTANCE, 0.04 * DEFAULT_DISTANCE)
);
coordGroup.add(axesHelper);

function makeGrid(colorCenter, colorLine, opacity) {
  const grid = new THREE.GridHelper(COORD_SIZE, 20, colorCenter, colorLine);
  grid.material.transparent = true;
  grid.material.opacity = opacity;
  grid.material.depthWrite = false;
  return grid;
}

const gridXY = makeGrid(0x8ea0c8, 0x31405f, 0.9);
gridXY.rotation.x = Math.PI / 2;
const gridXZ = makeGrid(0x6f82ad, 0x2a3654, 0.45);
const gridYZ = makeGrid(0x6f82ad, 0x2a3654, 0.45);
gridYZ.rotation.z = Math.PI / 2;
coordGroup.add(gridXY, gridXZ, gridYZ);

function axisLabel(text, color) {
  const canvas = document.createElement("canvas");
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, 128, 128);
  ctx.font = "bold 84px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.lineWidth = 10;
  ctx.strokeStyle = "#070b14";
  ctx.strokeText(text, 64, 68);
  ctx.fillStyle = color;
  ctx.fillText(text, 64, 68);
  const texture = new THREE.CanvasTexture(canvas);
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, depthTest: false, transparent: true }));
  sprite.userData.axisLabel = true;
  return sprite;
}

const labelX = axisLabel("X", "#ff6b6b");
const labelY = axisLabel("Y", "#7dff9a");
const labelZ = axisLabel("Z", "#7cc4ff");
coordGroup.add(labelX, labelY, labelZ);
scene3.add(coordGroup);

function setCoordsVisible(on) {
  state.showCoords = Boolean(on);
  coordGroup.visible = state.showCoords;
  const btn = $("coordsBtn");
  btn.setAttribute("aria-pressed", state.showCoords ? "true" : "false");
  btn.textContent = state.showCoords ? "Hide coordinates and grids" : "Show coordinates and grids";
}

function sceneSpan() {
  const mass = gravitationalRadius(state.scene.mass);
  const reach = isThinDisk() ? Math.max(24 * (mass || 1), telescopeRadius()) : torusOuterDistance();
  return Math.max(telescopeRadius(), reach, 12 * (mass || 1), 1);
}

function frameScene() {
  const span = sceneSpan();
  const hole = state.scene.hole;
  camera.up.set(0, 0, 1);
  camera.position.set(hole[0] + 1.85 * span, hole[1] - 1.30 * span, hole[2] + 1.15 * span);
  if (orbit) orbit.target.set(hole[0], hole[1], hole[2]);
  camera.near = Math.max(1e-6, span * 1e-4);
  camera.far = Math.max(20 * span, span * 8);
  camera.updateProjectionMatrix();
}

function equatorialBlRadius(x, y, spinLength) {
  return Math.sqrt(Math.max(x * x + y * y - spinLength * spinLength, 0));
}

function kerrLapse(x, y, mass, spin) {
  if (mass <= 0) return 1;
  const a = spin * mass;
  const r = equatorialBlRadius(x, y, a);
  const horizon = mass + Math.sqrt(Math.max(mass * mass - a * a, 0));
  if (r <= horizon) return 0;
  const sigma = r * r;
  const delta = r * r - 2 * mass * r + a * a;
  const bigA = (r * r + a * a) ** 2 - a * a * delta;
  if (delta <= 0 || bigA <= 0 || sigma <= 0) return 0;
  return Math.sqrt(Math.max(sigma * delta / bigA, 0));
}

function updateLapseSurface() {
  const s = state.scene;
  const mass = gravitationalRadius(s.mass);
  const extent = Math.max(24 * (mass || 1), 0.18 * sceneSpan());
  const pos = lapseGeom.attributes.position;
  const col = lapseGeom.attributes.color;
  // Equatorial lapse α(x, y). One axis, two coordinates: x and y stay in
  // the equatorial plane, and the negative z axis carries 1 − α, so the sheet
  // lies in z ≤ 0. Far away α → 1 and the sheet approaches the z = 0 plane.
  // At the horizon α → 0 and the sheet drops to z = -depth. Inside the
  // horizon the lapse is left unplotted.
  const depth = 0.55 * extent;
  const horizon = horizonRadius(s.mass, s.spin);
  const spinLength = s.spin * mass;
  const inside = new Uint8Array(pos.count);
  for (let i = 0; i < pos.count; i++) {
    const lx = lapseBase[3 * i] * extent;
    const ly = lapseBase[3 * i + 1] * extent;
    const r = equatorialBlRadius(lx, ly, spinLength);
    if (mass <= 0 || r <= horizon) {
      inside[i] = 1;
      pos.setXYZ(i, lx, ly, -depth);
      col.setXYZ(i, 0.18, 0.32, 0.48);
      continue;
    }
    const lapse = kerrLapse(lx, ly, mass, s.spin);
    pos.setXYZ(i, lx, ly, -(1 - lapse) * depth);
    const shade = Math.max(0.08, Math.min(1, lapse));
    col.setXYZ(i, 0.18 + 0.62 * shade, 0.32 + 0.52 * shade, 0.48 + 0.46 * shade);
  }
  const kept = [];
  for (let t = 0; t < lapseIndex.length; t += 3) {
    const a = lapseIndex[t];
    const b = lapseIndex[t + 1];
    const c = lapseIndex[t + 2];
    if (inside[a] || inside[b] || inside[c]) continue;
    kept.push(a, b, c);
  }
  lapseGeom.setIndex(kept);
  pos.needsUpdate = true;
  col.needsUpdate = true;
  lapseGeom.computeVertexNormals();
  lapseMesh.position.set(s.hole[0], s.hole[1], s.hole[2]);
  lapseMesh.visible = s.mass > 0;
}

function syncCoordHelpers(span) {
  const size = Math.max(COORD_SIZE, span * 2.4);
  const scale = size / COORD_SIZE;
  coordGroup.scale.setScalar(scale);
  const label = Math.max(0.12 * DEFAULT_DISTANCE, size * 0.05);
  const tip = axisLength + 0.09 * DEFAULT_DISTANCE;
  labelX.position.set(tip, 0, 0);
  labelY.position.set(0, tip, 0);
  labelZ.position.set(0, 0, tip);
  labelX.scale.set(label / scale, label / scale, 1);
  labelY.scale.set(label / scale, label / scale, 1);
  labelZ.scale.set(label / scale, label / scale, 1);
}

function horizonRadius(mass, spin) {
  const rg = gravitationalRadius(mass);
  if (rg <= 0) return 0.02 * DEFAULT_DISTANCE;
  const a = Math.max(-0.999, Math.min(0.999, spin));
  return rg * (1 + Math.sqrt(Math.max(1 - a * a, 0)));
}

function syncSceneObjects() {
  const s = state.scene;
  const span = sceneSpan();
  const obs = observerPosition();
  const look = new THREE.Vector3(...telescopeLook());
  const frame = cameraFrame([look.x, look.y, look.z]);
  const hubbleSize = Math.max(0.08 * span, 4 * horizonRadius(s.mass, s.spin), 1);
  hubble.position.set(...obs);
  hubble.scale.setScalar(hubbleSize / hubbleLength);
  orientHubble(look, new THREE.Vector3(...frame.up));

  const radius = 0.5 * s.source_size_msun;
  const disk = isThinDisk();
  diskMesh.visible = disk;
  const sunRgb = currentSourceRgb();
  if (disk) {
    const inner = Math.max(diskInnerRadius(), 1e-6);
    const outer = Math.max(diskOuterRadius(), inner * 1.05);
    diskMesh.geometry.dispose();
    diskMesh.geometry = diskRingGeometry(inner, outer, sunRgb);
    diskMesh.position.set(...s.hole);
    diskMat.vertexColors = true;
    diskMat.transparent = true;
    diskMat.needsUpdate = true;
    diskMat.color.setRGB(1, 1, 1);
  }
  applySrgb(orbitRingMat, sunRgb);

  const mark = Math.max(0.008 * span, span * 0.012);
  gizmoHole.scale.setScalar(mark / 1.2);
  gizmoHole.position.set(...s.hole);
  holeMark.position.set(...s.hole);
  const rh = horizonRadius(s.mass, s.spin);
  holeMark.scale.setScalar(Math.max(2.2 * rh, 0.035 * span));
  holeMark.visible = true;
  syncSpinMark();
  const innerR = Math.hypot(s.source_msun[0], s.source_msun[1]) || Math.hypot(...s.source_msun);
  const tube = Math.max(radius, 1e-6);
  const major = innerR + tube;
  orbitRing.position.set(s.hole[0], s.hole[1], s.hole[2]);
  if (orbitRing.userData.major !== major || orbitRing.userData.tube !== tube) {
    orbitRing.geometry.dispose();
    orbitRing.geometry = new THREE.TorusGeometry(major, Math.min(tube, major * 0.98), 28, 192);
    orbitRing.userData.major = major;
    orbitRing.userData.tube = tube;
  }
  orbitRing.scale.setScalar(1);
  orbitRing.visible = !disk && innerR > 0;
  updateLapseSurface();
  camera.near = Math.max(1e-6, span * 1e-4);
  camera.far = Math.max(20 * span, span * 8);
  camera.updateProjectionMatrix();
  syncCoordHelpers(span);
}

function clearBundle() {
  while (bundleGroup.children.length) {
    const child = bundleGroup.children[0];
    bundleGroup.remove(child);
    if (child.geometry) child.geometry.dispose();
    if (child.material) child.material.dispose();
  }
}

function rayColor(status) {
  if (status === "captured") return 0x000000;
  if (status === "miss" || status === "timeout") return 0xffffff;
  const color = new THREE.Color();
  applySrgb({ color }, currentSourceRgb());
  return color;
}

function addBundleLine(points, status) {
  if (points.length < 2) return;
  const geom = new THREE.BufferGeometry().setFromPoints(points);
  const line = new THREE.Line(geom, new THREE.LineBasicMaterial({ color: rayColor(status) }));
  bundleGroup.add(line);
}

function hitIndexAfter(points, hit, start) {
  const target = new THREE.Vector3(...hit);
  let best = Math.max(0, start);
  let bestDist = Infinity;
  for (let i = best; i < points.length; i++) {
    const dist = points[i].distanceToSquared(target);
    if (dist < bestDist) {
      bestDist = dist;
      best = i;
    }
    if (dist <= 1e-12) return i;
  }
  return best;
}

function drawBundlePaths(paths) {
  clearBundle();
  const ordered = [...paths].sort((a, b) => Number(a.status === "source") - Number(b.status === "source"));
  for (const path of ordered) {
    const pts = (path.path || []).map((p) => new THREE.Vector3(...p));
    if (pts.length < 2) continue;
    const hits = path.hits || [];
    const endStatus = path.end_status || path.status;
    // Up to the first disk hit the ray keeps the disk color.
    // After each crossing, the stretch until the next disk hit, the hole, or infinity
    // is recolored by the earlier destiny colors.
    if (path.status === "source" && hits.length) {
      const cuts = [];
      let start = 0;
      for (const hit of hits) {
        const index = hitIndexAfter(pts, hit, start);
        if (index > start) cuts.push(index);
        start = Math.max(start, index);
      }
      if (cuts.length) {
        addBundleLine(pts.slice(0, cuts[0] + 1), "source");
        const afterColor = endStatus === "source" ? "source" : endStatus;
        for (let i = 0; i < cuts.length; i++) {
          const from = cuts[i];
          const to = i + 1 < cuts.length ? cuts[i + 1] : pts.length - 1;
          if (to > from) addBundleLine(pts.slice(from, to + 1), afterColor);
        }
        continue;
      }
    }
    addBundleLine(pts, path.status);
  }
}

function traceScene() {
  const res = state.outputResolution || state.scene.resolution;
  if (state.encodedScene) {
    return snapshotScene(state.encodedScene, res);
  }
  readControls();
  return snapshotScene(state.scene, res);
}

function syncTracedScene(scene) {
  const live = state.scene;
  state.scene = {
    ...live,
    ...scene,
    hole: [...(scene.hole || live.hole)],
    source_msun: [...(scene.source_msun || live.source_msun)],
  };
  syncSceneObjects();
  state.scene = live;
}

async function showBundle(i, j) {
  const epoch = state.bundleEpoch;
  const scene = traceScene();
  const res = scene.resolution;
  const pi = i == null ? Math.floor(res / 2) : Math.max(0, Math.min(res - 1, i));
  const pj = j == null ? Math.floor(res / 2) : Math.max(0, Math.min(res - 1, j));
  state.selectedPixel = { i: pi, j: pj };
  syncTracedScene(scene);
  if (state.outputDataUrl) await drawImage(els.outputView, state.outputDataUrl);
  paintSelectedPixel();
  setMessage(`Tracing telescope pixel (${pi}, ${pj}) with Gyoto and computing its spectrum…`);
  const data = await post("/api/bundles", { scene, i: pi, j: pj });
  if (epoch !== state.bundleEpoch) return;
  if (state.stopRequested) {
    const err = new Error("stopped");
    err.stopped = true;
    throw err;
  }
  state.pixelSpectrum = data.spectrum || null;
  drawBundlePaths(data.paths);
  drawSpectrum(state.spectrum, state.pixelSpectrum);
  const hits = data.paths.filter((path) => path.status === "source");
  const gText = data.spectrum && data.spectrum.mean_g != null ? `, g = ${Number(data.spectrum.mean_g).toFixed(4)}` : "";
  const target = isThinDisk() ? "disk" : "torus";
  setMessage(`Pixel (${pi}, ${pj}): ${data.paths.length} Gyoto rays traced back, ${hits.length} hit the ${target}${gText}. Spectrum plotted.`);
}

function requestTrace(i, j) {
  if (!state.encodedScene) {
    setMessage("Press Start to calculate the telescope image.");
    return;
  }
  if (state.busy) {
    state.pendingTrace = { i, j };
    setMessage(`Queued trace of telescope pixel (${i}, ${j})…`);
    return;
  }
  tracePixel(i, j);
}

async function tracePixel(i, j) {
  if (state.busy) {
    state.pendingTrace = { i, j };
    return;
  }
  state.busy = true;
  state.stopRequested = false;
  state.job += 1;
  state.abort = new AbortController();
  setCalcButtons();
  startProgressWatch();
  try {
    await showBundle(i, j);
    stopProgressWatch(true);
  } catch (err) {
    if (calculationStopped(err)) {
      setMessage("Calculation stopped.");
      stopProgressWatch(false);
    } else {
      setMessage(String(err));
      stopProgressWatch(false);
    }
  } finally {
    releaseBusy();
  }
}

function resize() {
  if (!renderer) return;
  const w = viewport.clientWidth;
  const h = viewport.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(h, 1);
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);

function animate() {
  requestAnimationFrame(animate);
  if (!renderer || !orbit) return;
  orbit.update();
  renderer.render(scene3, camera);
}

async function boot() {
  const status = await fetch("/api/status").then((r) => r.json());
  els.status.textContent = status.gpu ? "GPU ready" : "Gyoto CPU fallback";
  const presets = await fetch("/api/presets").then((r) => r.json());
  const figure2 = presets.presets.find((p) => p.id === "figure2") || presets.presets[0];
  applyPreset(figure2);
  setCalcButtons();
  setMessage("Press Start to calculate the telescope image.");
  drawSpectrum(null, null);
  resize();
  animate();
  loadHubble().catch((err) => setMessage(`Hubble model failed to load: ${err}`));
}

for (const id of ["mass", "spin", "spinValue", "resolution", "resolutionValue", "sourceSize", "diskInner", "diskOuter", "transmittance", "temperature", "telescope", "inclination", "azimuth", "lookYaw", "lookPitch", "fov", "holeX", "holeY", "holeZ", "sourceX", "sourceY", "sourceZ"]) {
  $(id).addEventListener("input", () => {
    if (id === "spin") $("spinValue").value = $("spin").value;
    if (id === "spinValue") {
      const typed = typedNumber("spinValue");
      if (typed !== null) $("spin").value = String(Math.max(-0.999, Math.min(0.999, typed)));
    }
    if (id === "resolution") $("resolutionValue").value = $("resolution").value;
    if (id === "resolutionValue") $("resolution").value = $("resolutionValue").value;
    syncControlsToScene();
  });
}
$("sunDistance").addEventListener("input", () => {
  syncControlsToScene();
});
for (const id of ["mass", "spinValue", "resolutionValue", "sourceSize", "diskInner", "diskOuter", "telescope", "sunDistance", "holeX", "holeY", "holeZ", "sourceX", "sourceY", "sourceZ"]) {
  $(id).addEventListener("blur", () => {
    readControls();
    writeControls();
    syncControlsToScene();
  });
}
$("resetBtn").addEventListener("click", () => resetToDefault());
async function switchCase(id) {
  if (state.busy || state.pendingTrace) {
    await stopCalculation();
    const started = Date.now();
    while (state.busy && Date.now() - started < 20000) {
      await new Promise((resolve) => setTimeout(resolve, 40));
    }
  }
  const presets = await fetch("/api/presets").then((r) => r.json());
  applyPreset(presets.presets.find((p) => p.id === id));
  setMessage("Press Start to calculate the telescope image.");
}
$("figure2Btn").addEventListener("click", () => switchCase("figure2"));
$("figure3Btn").addEventListener("click", () => switchCase("figure3"));
$("lookHoleBtn").addEventListener("click", () => lookAtHole());
$("coordsBtn").addEventListener("click", () => setCoordsVisible(!state.showCoords));
$("startBtn").addEventListener("click", () => startCalculation());
$("stopBtn").addEventListener("click", () => stopCalculation());
setCoordsVisible(false);
els.outputView.addEventListener("click", (ev) => {
  const pixel = pixelFromClick(ev);
  if (!pixel) return;
  requestTrace(pixel.i, pixel.j);
});

boot().catch((err) => setMessage(String(err)));
