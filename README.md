# Kerr Light Tracer

![Kerr Light Tracer thin disk case at spin 0 and 64 screen pixels, with the telescope image, received spectrum, and traced rays](sample_image.png)

Kerr Light Tracer follows telescope rays backward around a Kerr black hole and shows the received image and spectrum. Gyoto is the reference tracer. A CUDA tracer draws preview frames when an NVIDIA GPU is available.

The default view is a torus. **Thin disk case** switches to an infinite thin disk. Press **Start** to calculate the telescope image. Press **Stop** to cancel. Click a pixel in the telescope image to draw that pixel's rays back to the source.

## Install

The machine needs `gcc`, `g++`, and micromamba or conda. GPU preview also needs `nvcc`.

```bash
git clone https://github.com/KennethChenPhy/Interactive_Kerr_Ray_Tracer.git
cd Interactive_Kerr_Ray_Tracer
make env
make build
make run
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). From the local network, use `http://<machine-ip>:8765`.

`make env` creates the `Game-BHEncoder` environment from `environment.yml`, including Boost. `make build` installs that environment if Boost is missing, then builds Gyoto and the CUDA tracer. `make check` traces one torus ray. `make clean` removes local build products.

## Reference

F. H. Vincent, T. Paumard, E. Gourgoulhon, and G. Perrin, “GYOTO: a new general relativistic ray-tracing code,” [arXiv:1109.4769](https://arxiv.org/abs/1109.4769).

## Example

![Reproducing the Interstellar black-hole picture as an example](bh.png)

Reproducing the Interstellar black-hole picture, shown here as an example.
