# Kerr Light Tracer

![Kerr Light Tracer thin disk case at spin 0 and 64 screen pixels, with the telescope image, received spectrum, and traced rays](sample_image.png)

The default case is the torus case: a torus whose inner edge sits on the ISCO of a Kerr hole with `a/M = 0.9`, seen from `100` gravitational radii. Torus case is a torus. Thin disk case is a thin disk like Figure 3. Mass and length both use solar masses, in geometric units with G = c = 1, so one solar mass of length is GM_☉/c². The black-hole mass is an independent input and can be arbitrarily large. The torus tube diameter is free. The torus distance is the inner distance, the closest distance from the black-hole center to the torus. The outer distance is the inner distance plus the torus diameter. The inner distance starts on the ISCO for the current mass and spin, and it cannot sit inside the ISCO. The torus and the thin disk emit at temperature `T`, from `1000 K` to `50000 K`. Display colour of the torus and the thin disk follows the CIE illuminant D daylight locus for that temperature. The default temperature is `2000 K`, which is orange-red. Each telescope pixel is a Gyoto `Screen` pixel. The resolution is the Screen pixel count on each side of the square camera. Those pixels are traced backward along null geodesics until the ray meets the chosen object, falls into the hole, or misses. The telescope image and the received spectrum are the result.

Gyoto is the reference tracer. A CUDA Kerr tracer computes preview frames when an NVIDIA GPU and `nvcc` are available.

## Install

The machine needs `gcc`, `g++`, and either micromamba or conda. GPU preview also needs the CUDA toolkit and `nvcc`. Without CUDA, preview tracing falls back to Gyoto.

```bash
cd Game-BHEncoder
make env
make build
make run
```

`make env` creates or updates the environment `Game-BHEncoder` from `environment.yml`. `make build` compiles the local Gyoto tree into that environment and builds the CUDA tracer for the GPU on that machine. `make run` starts the server. `make check` traces one torus ray. `make clean` removes local build products.

The same environment file works with conda:

```bash
conda env create -f environment.yml
conda activate Game-BHEncoder
make build
make run
```

Gyoto source is in `Gyoto/`, from Gyoto 2.0.2 at commit `6ae21da`. The optional Gyoto Python plug-in is not required. `import gyoto` is enough for KerrBL photon tracing.

`bhencoder/cuda/build.sh` uses `nvidia-smi` to select the GPU architecture. Set `CUDA_ARCH` only to override that choice. The CUDA launch size follows that GPU's SM count and free memory.

## Trace

- Preview trace: GPU
- Reference trace: Gyoto CPU
- Telescope output: a square Gyoto Screen image. Resolution is the Screen pixel count on each side, from 1×1 up to 2048×2048 on the GPU
- Gyoto reference tracing stays at 64×64 or below. Higher resolutions use the CUDA tracer, with the same Screen pixels.
- Saved files: telescope PNG, hit map, and the parameter JSON

Editable parameters: telescope inclination, azimuth, and distance from the hole in solar masses, look yaw and look pitch, field of view, Screen pixel count, torus diameter in solar masses, torus distance from the hole in solar masses, torus position in solar masses, disk inner radius, temperature `T` from `1000 K` to `50000 K`, hole position in solar masses, black-hole mass in solar masses, and spin `a/M`, typed or slid within `-0.999` to `0.999`. The default hole mass is `10^6 M_☉`. The default telescope is the Figure 2 observer at `100` gravitational radii, which is `10^8 M_☉` of length. Zero yaw and pitch aim the telescope centre at the hole. The default torus inner distance sits on the ISCO, with tube diameter `1.16×10^6 M_☉` and temperature `2000 K`. Torus diameter is the tube diameter, and torus distance is the inner distance from the hole to the nearest point of the torus. The outer distance is the inner distance plus the torus diameter. For each mass and spin, the ISCO is calculated and used as the innermost radius of the torus and of the thin disk. Changing the mass or the spin sets the torus inner distance to that ISCO. A later torus-distance edit keeps the torus direction from the hole and cannot move the inner edge inside the ISCO. Telescope distance stays independent.

Rays that fall into the hole, or that miss the torus or the disk, leave dark pixels.

The source spectrum is Gyoto's blackbody, `I_ν = 2 (h / c²) ν³ / (exp(hν / kT) − 1)`. Each reference telescope ray is a Gyoto photon aimed at a Gyoto `Torus` or `PageThorneDisk`. A hit is the first meeting with the torus surface, or with the disk. The hit and the redshift factor `g = ν_obs / ν_em` come from that Gyoto object. Disk intensity uses equation 24 of arXiv:1109.4769, the Marck flux for the Schwarzschild thin disk, scaled by the Gyoto blackbody at temperature `T`. A nonzero spin uses the Kerr Page-Thorne intensity with the same temperature. Gyoto forms the received intensity as `I_ν,obs = g³ I_ν,em(ν_obs / g)`, including limb darkening on the torus. The spectrum panel plots that intensity as `I_λ` for the source and for the telescope. The 3D torus and the 3D thin disk are coloured from CIE illuminant D at temperature `T`, and each telescope pixel uses illuminant D at the observed temperature `g T`, with brightness from the received spectrum. Preview frames stay on the GPU; the plotted telescope curve is a Gyoto sample of center rays, traced on the CPU cores available to the process on that machine. Disk and torus shading evaluate the Gyoto blackbody for the hit rays together. A pixel click traces that pixel's Gyoto bundle and plots the spectrum those rays receive, together with the pixel's mean redshift `g`. A ray that hits the torus or the disk is drawn in that object's colour. A ray that goes to infinity is white. A ray that falls into the black hole is black.

## Run the client

```bash
make run
```

The server listens on all interfaces, port 8765. Open `http://<machine-ip>:8765` from the local network. SSH forwarding is not required. On the machine itself, [http://127.0.0.1:8765](http://127.0.0.1:8765) also works.

The page opens on the torus case. **Torus case** restores that setting, and the object is a torus. **Thin disk case** switches to a Schwarzschild thin disk at inclination `70°`, with the inner edge at the ISCO and the telescope at `100` gravitational radii. The disk keeps its orbital sense when the spin changes sign: positive `a/M` is prograde and negative `a/M` is retrograde. Changing the mass or the spin sets the disk inner radius to the ISCO for that mass and spin. Switching between those cases clears the traced rays. The thin disk is infinite in the `z = 0` plane and has no outer radius. A ray that crosses that plane outside the ISCO hits the disk. The hit colour follows the equation 24 intensity at temperature `T`. The intensity is zero at the ISCO, reaches the original colour at its peak, and then falls until the disk is fully transparent. The thin disk panel shows the disk inner radius and hides the torus diameter, torus distance, and torus position. The page shows the torus, the disk, the Hubble telescope, and an x at the hole. A ray that meets the torus surface ends on that surface. A single arrow at the hole shows the spin `a/M` direction: positive spin points along `+z`, and negative spin points along `−z`. Spin `0` hides the arrow. The equatorial lapse is drawn in the lower half, z ≤ 0: the two coordinates are x and y. The lapse approaches 1 far away and falls to 0 at the horizon, so the sheet approaches the z = 0 plane at large distance and drops toward the horizon. The lapse is left unplotted inside the horizon. Coordinate axes and grids start hidden and can be turned on. Edit the torus diameter, torus distance, torus position, disk inner radius, temperature, telescope position, look yaw, look pitch, field of view, mass, and spin. Hole and torus positions are set with the position fields. **Look at hole** sets yaw and pitch back to zero. The telescope image is calculated only after **Start**. **Stop** cancels the calculation that is running. Changing a control updates the 3D view and does not start a calculation. Click a pixel on the telescope image to trace that pixel's rays backward and plot that pixel's Gyoto received spectrum. A click made while a calculation is running is traced when that calculation finishes, unless **Stop** is pressed.

## Presets

1. Torus case, the default: spin `a/M = 0.9`, torus inner distance on the ISCO, telescope at `100 GM/c²`. The Figure 2 paper fixes spin, the ISCO orbit, and the observer radius for its star. Inclination `66°`, tube radius `0.58 M`, field of view `8.2°`, and phase `1.57` are estimated matches to that published image. The emitting object here is a torus.
2. Figure 3 thin disk: spin `0`, inclination `70°`, inner edge at the ISCO `6 M`, telescope at `100 GM/c²`. The disk is infinite. Field of view `18°` is the Gyoto disk-example value; the paper does not state it.

Preset files live in `levels/`.
