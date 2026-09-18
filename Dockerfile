# syntax=docker/dockerfile:1.7
# docker build --network host --progress=plain -t zirui3/evox:v0.1 .
# docker push zirui3/evox:v0.1

ARG BASE_IMAGE=zirui3/primus-v26.3-flux-mxfp4:v0.2
ARG MLIR_SOURCE_IMAGE=zirui3/nemo-mlperf-rocm:v0.2-flydsl-v0.2.3
FROM ${MLIR_SOURCE_IMAGE} AS mlir_source
FROM ${BASE_IMAGE}

ARG FLYDSL_REPO=https://github.com/ROCm/FlyDSL.git
ARG FLYDSL_REF=v0.2.4
ARG FLYDSL_TAG_OBJECT=0a7961475f1225a5816f550a802be79a3db780d8
ARG FLYDSL_SOURCE_COMMIT=145a87651be9b278ea05a701c14b049eecae7db3
ARG FLYDSL_VERSION=0.2.4
ARG LLVM_COMMIT=7f77ca0dbda4abbf9af06537b2c475f20ccd6007
ARG BUILD_JOBS=24
ARG GPU_TARGETS=gfx950

LABEL org.opencontainers.image.title="evox"
LABEL org.opencontainers.image.description="Primus Flux MXFP4 training runtime with FlyDSL/MLIR mutation tools"
LABEL flydsl.version=${FLYDSL_VERSION}
LABEL flydsl.commit=${FLYDSL_TAG_OBJECT}
LABEL flydsl.source_commit=${FLYDSL_SOURCE_COMMIT}
LABEL llvm.commit=${LLVM_COMMIT}

SHELL ["/bin/bash", "-lc"]

# FlyDSL v0.2.3 and v0.2.4 pin the same LLVM revision. Reuse the verified
# MLIR toolchain while rebuilding FlyDSL against the real Flux training image.
COPY --from=mlir_source /opt/llvm-project/mlir_install /opt/llvm-project/mlir_install

RUN set -euxo pipefail; \
    apt-get update; \
    apt-get install -y --no-install-recommends git ca-certificates patchelf; \
    rm -rf /var/lib/apt/lists/*; \
    python3 -m pip install --no-cache-dir nanobind numpy pybind11 cmake ninja

RUN set -euxo pipefail; \
    rm -rf /opt/FlyDSL; \
    git clone --recursive "${FLYDSL_REPO}" /opt/FlyDSL; \
    cd /opt/FlyDSL; \
    git fetch --tags origin "${FLYDSL_REF}"; \
    git checkout "${FLYDSL_REF}"; \
    test "$(git rev-parse HEAD)" = "${FLYDSL_SOURCE_COMMIT}"; \
    test "$(git rev-parse 'v0.2.4^{tag}')" = "${FLYDSL_TAG_OBJECT}"; \
    test "$(tr -d '[:space:]' < thirdparty/llvm-hash.txt)" = "${LLVM_COMMIT}"; \
    git submodule update --init --recursive

WORKDIR /opt/FlyDSL

RUN set -euxo pipefail; \
    export MLIR_PATH=/opt/llvm-project/mlir_install; \
    export HIP_PLATFORM=amd; \
    export GPU_TARGETS="${GPU_TARGETS}"; \
    export PYTHONPATH=/opt/FlyDSL/build-fly/python_packages:/opt/FlyDSL; \
    export LD_LIBRARY_PATH=/opt/FlyDSL/build-fly/python_packages/flydsl/_mlir/_mlir_libs:/opt/llvm-project/mlir_install/lib:/opt/rocm/lib; \
    bash scripts/build.sh -j"${BUILD_JOBS}"; \
    python3 -m pip install --no-build-isolation -e .

ENV FLYDSL_ROOT=/opt/FlyDSL
ENV FLY_BUILD_DIR=/opt/FlyDSL/build-fly
ENV MLIR_PATH=/opt/llvm-project/mlir_install
ENV PATH=/opt/FlyDSL/build-fly/bin:/opt/llvm-project/mlir_install/bin:/opt/rocm/bin:${PATH}
ENV LD_LIBRARY_PATH=/opt/FlyDSL/build-fly/python_packages/flydsl/_mlir/_mlir_libs:/opt/llvm-project/mlir_install/lib:/opt/rocm/lib:${LD_LIBRARY_PATH}
ENV PYTHONPATH=/opt/FlyDSL/build-fly/python_packages:/opt/FlyDSL:${PYTHONPATH}

RUN set -euxo pipefail; \
    fly-opt --help >/dev/null; \
    mlir-opt --version; \
    mlir-translate --version; \
    llvm-objdump --version; \
    hipcc --version; \
    rocprofv3 --version || true; \
    PYTHONPATH= python3 -c 'import flydsl; print(flydsl.__version__, flydsl.__file__)'

# Preserve the Flux training image's default working directory and command.
WORKDIR /workspace/
