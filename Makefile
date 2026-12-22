# Kerr Light Tracer
#   make env     create or update the conda/micromamba environment
#   make build   build Gyoto and the CUDA tracer
#   make run     start the server
#   make clean   remove local build products

ENV_NAME ?= Game-BHEncoder
ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
JOBS ?= $(shell nproc 2>/dev/null || echo 2)

MICROMAMBA := $(shell command -v micromamba 2>/dev/null)
CONDA := $(shell command -v conda 2>/dev/null)

ifeq ($(MICROMAMBA),)
  ifeq ($(CONDA),)
    CONDA_TOOL :=
  else
    CONDA_TOOL := conda
  endif
else
  CONDA_TOOL := micromamba
endif

RUN = $(CONDA_TOOL) run -n $(ENV_NAME)

.PHONY: help env ensure-env build gyoto cuda run check clean

help:
	@echo "Kerr Light Tracer"
	@echo "  make env     create or update the $(ENV_NAME) environment"
	@echo "  make build   build Gyoto and the CUDA tracer"
	@echo "  make run     start the server on port 8765"
	@echo "  make check   import Gyoto and trace one torus ray"
	@echo "  make clean   remove local build products"

env:
ifeq ($(CONDA_TOOL),)
	$(error Install micromamba or conda, then run make env)
endif
	@if $(CONDA_TOOL) env list | awk '{print $$1}' | grep -qx '$(ENV_NAME)'; then \
	  $(CONDA_TOOL) env update -n $(ENV_NAME) -f $(ROOT)/environment.yml -y; \
	else \
	  $(CONDA_TOOL) env create -f $(ROOT)/environment.yml -y; \
	fi

ensure-env:
ifeq ($(CONDA_TOOL),)
	$(error Install micromamba or conda, then run make env)
endif
	@prefix="$$($(RUN) python -c 'import sys; print(sys.prefix)' 2>/dev/null || true)"; \
	if [ -z "$$prefix" ] || [ ! -f "$$prefix/include/boost/version.hpp" ]; then \
	  echo "Boost headers are missing from the $(ENV_NAME) environment. Creating or updating it."; \
	  $(MAKE) env; \
	fi; \
	prefix="$$($(RUN) python -c 'import sys; print(sys.prefix)')"; \
	if [ ! -f "$$prefix/include/boost/version.hpp" ]; then \
	  echo "Boost headers are still missing at $$prefix/include/boost/version.hpp." >&2; \
	  echo "Run make env, then make build." >&2; \
	  exit 1; \
	fi

build: ensure-env gyoto cuda

gyoto:
	$(RUN) bash $(ROOT)/scripts/build_gyoto.sh

cuda:
	@if command -v nvcc >/dev/null 2>&1 || [ -x /usr/local/cuda/bin/nvcc ]; then \
	  $(RUN) bash $(ROOT)/bhencoder/cuda/build.sh; \
	else \
	  echo "nvcc was not found. Preview tracing will fall back to Gyoto."; \
	fi
	@if [ ! -f $(ROOT)/bhencoder/cuda/libkerr_geodesic.so ]; then \
	  echo "CUDA tracer was not built. Preview tracing will fall back to Gyoto."; \
	fi

run:
	cd $(ROOT) && \
	LD_LIBRARY_PATH="$$($(RUN) python -c 'import sys; print(sys.prefix)')/lib$${LD_LIBRARY_PATH:+:$$LD_LIBRARY_PATH}" \
	PYTHONUNBUFFERED=1 \
	$(RUN) python -m bhencoder

check:
	cd $(ROOT) && \
	LD_LIBRARY_PATH="$$($(RUN) python -c 'import sys; print(sys.prefix)')/lib$${LD_LIBRARY_PATH:+:$$LD_LIBRARY_PATH}" \
	$(RUN) python -c "from bhencoder.physics import figure2_scene, normalize_scene, observer_position, pixel_look_direction, trace_ray_gyoto; s=normalize_scene(figure2_scene(resolution=8)); r=trace_ray_gyoto(s, observer_position(s), pixel_look_direction(s, 4, 4, 8, 'center'), record_path=False); print(r.status)"

clean:
	rm -rf $(ROOT)/bhencoder/__pycache__ $(ROOT)/bhencoder/cuda/libkerr_geodesic.so $(ROOT)/bhencoder/cuda/libkerr_geodesic.arch
	rm -rf $(ROOT)/output
	@if [ -f $(ROOT)/Gyoto/Makefile ]; then $(MAKE) -C $(ROOT)/Gyoto clean || true; fi
