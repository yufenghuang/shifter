# syntax=docker/dockerfile:1
FROM nvidia/cuda:13.2.0-devel-ubuntu22.04@sha256:46a7128f65491ae6ed6e3a4ef31fc140a4ca77d5dddb68a4350fea9d53a95c5f AS build
# auditwheel copies the Ubuntu libraries from this stage. Fetch their exact
# sources while the same signed package indexes are still available.
RUN printf '%s\n' 'deb-src http://archive.ubuntu.com/ubuntu jammy main' \
    'deb-src http://archive.ubuntu.com/ubuntu jammy-updates main' \
    'deb-src http://security.ubuntu.com/ubuntu jammy-security main' > /etc/apt/sources.list.d/shifter-src.list \
    && apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    gcc-12 g++-12 ninja-build libdeflate0 python3-pip ca-certificates \
    libelf1 libdrm2 libdrm-amdgpu1 libnuma1 libzstd1 \
    && mkdir /opt/shifter-system-sources && cd /opt/shifter-system-sources \
    && dpkg-query -W -f='${source:Package}=${source:Version}\n' libelf1 libnuma1 > packages.txt \
    && apt-get source --download-only --only-source $(cat packages.txt) \
    && rm -rf /var/lib/apt/lists/*
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    PATH=/opt/python/cpython-3.12-linux-x86_64-gnu/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin \
    PYTHONUNBUFFERED=1
RUN /usr/bin/python3 -m pip install --no-cache-dir uv==0.13.10 \
    && set -- 3.12.16 \
    && uv python install --no-bin "$@" \
    && for version in "$@"; do \
        ln -sfn "cpython-$version-linux-x86_64-gnu" "/opt/python/cpython-${version%.*}-linux-x86_64-gnu"; \
    done \
    && mkdir -p /opt/shifter-runtime \
    && cp -a /opt/python/cpython-3.12.16-linux-x86_64-gnu /opt/shifter-runtime/python \
    # Python 3.11 before 3.11.4 refuses an archive with links that go up a folder: the launcher unpacks this one, so those become files.
    && find /opt/shifter-runtime/python -type l -lname '*../*' -exec sh -c 'for l; do t=$(readlink -f "$l") && rm "$l" && cp -a "$t" "$l"; done' sh {} + \
    && /opt/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12 -m pip install --no-cache-dir --break-system-packages \
        scikit-build-core==1.1.2 cmake==4.4.4 pybind11==3.1.0 \
        auditwheel==6.8.2 patchelf==0.19.3.0 twine==7.0.0

# The AMD and Intel backends: `docker build --target rocm`, `--target oneapi`, each for tools/release/build_backend.py.
FROM ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb AS compilers
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    gcc-12 g++-12 ninja-build ca-certificates curl gpg binutils \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/python /opt/python
ENV PATH=/opt/python/cpython-3.12-linux-x86_64-gnu/bin:/usr/local/bin:/usr/bin:/bin PYTHONUNBUFFERED=1

FROM compilers AS rocm
RUN mkdir -p /etc/apt/keyrings \
    && curl -fsSL https://repo.radeon.com/rocm/rocm.gpg.key | gpg --dearmor -o /etc/apt/keyrings/rocm.gpg \
    && echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/7.2.1 jammy main" > /etc/apt/sources.list.d/rocm.list \
    && printf 'Package: *\nPin: release o=repo.radeon.com\nPin-Priority: 600\n' > /etc/apt/preferences.d/rocm \
    && apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    hip-dev hip-runtime-amd hipcc rocm-llvm rocm-device-libs rocm-cmake comgr hsa-rocr-dev hipblas-dev hipblaslt-dev hipcub-dev \
    rocprim-dev rocprofiler-sdk-roctx libnuma1 libdrm2 libdrm-amdgpu1 libelf1 \
    && rm -rf /var/lib/apt/lists/*

# Intel builds its device compiler for Ubuntu 24.04 only. It writes GPU code, so it may run with that system's libraries.
FROM ubuntu:24.04 AS ocloc
ADD https://github.com/intel/compute-runtime/releases/download/26.44.40734.8/intel-ocloc_26.44.40734.8-0_amd64.deb /debs/ocloc.deb
ADD https://github.com/intel/intel-graphics-compiler/releases/download/v2.43.9/intel-igc-core-2_2.43.9+23453_amd64.deb /debs/igc-core.deb
ADD https://github.com/intel/intel-graphics-compiler/releases/download/v2.43.9/intel-igc-opencl-2_2.43.9+23453_amd64.deb /debs/igc-opencl.deb
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends /debs/*.deb \
    && mkdir -p /opt/ocloc/lib && cp -L /usr/lib/x86_64-linux-gnu/*.so* /usr/local/lib/*.so* /opt/ocloc/lib/ && cp -L "$(command -v ocloc)" /opt/ocloc/ocloc.bin \
    && printf '#!/bin/sh\nexec env -u LD_LIBRARY_PATH /opt/ocloc/lib/ld-linux-x86-64.so.2 --library-path /opt/ocloc/lib /opt/ocloc/ocloc.bin "$@"\n' > /opt/ocloc/ocloc \
    && chmod +x /opt/ocloc/ocloc && /opt/ocloc/ocloc query OCL_DRIVER_VERSION

FROM compilers AS oneapi
RUN curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB | gpg --dearmor -o /usr/share/keyrings/oneapi.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/oneapi.gpg] https://apt.repos.intel.com/oneapi all main" > /etc/apt/sources.list.d/oneapi.list \
    && curl -fsSL -o /tmp/ze1.deb "https://github.com/oneapi-src/level-zero/releases/download/v1.34.0/libze1_1.34.0%2Bu22.04_amd64.deb" \
    && curl -fsSL -o /tmp/ze-dev.deb "https://github.com/oneapi-src/level-zero/releases/download/v1.34.0/libze-dev_1.34.0%2Bu22.04_amd64.deb" \
    && apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    intel-oneapi-dpcpp-cpp-2026.3 /tmp/ze1.deb /tmp/ze-dev.deb && rm -rf /var/lib/apt/lists/* /tmp/*.deb
COPY --from=ocloc /opt/ocloc /opt/ocloc
ENV PATH=/opt/ocloc:/opt/intel/oneapi/compiler/2026.3/bin:/opt/intel/oneapi/compiler/2026.3/bin/compiler:/opt/python/cpython-3.12-linux-x86_64-gnu/bin:/usr/local/bin:/usr/bin:/bin
ENV LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/2026.3/lib

FROM ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb AS runtime
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates libstdc++6 binutils \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/python /opt/python
ENV UV_PYTHON_INSTALL_DIR=/opt/python PYTHONUNBUFFERED=1

# Intel's GPU driver needs glibc 2.38: machines with an Intel GPU run Ubuntu 24.04 or newer.
FROM ubuntu:24.04 AS runtime-intel
ADD https://github.com/oneapi-src/level-zero/releases/download/v1.34.0/libze1_1.34.0%2Bu24.04_amd64.deb /debs/libze1.deb
ADD https://github.com/intel/compute-runtime/releases/download/26.44.40734.8/libze-intel-gpu1_26.44.40734.8-0_amd64.deb /debs/driver.deb
ADD https://github.com/intel/compute-runtime/releases/download/26.44.40734.8/libigdgmm12_22.10.2_amd64.deb /debs/gmm.deb
ADD https://github.com/intel/intel-graphics-compiler/releases/download/v2.43.9/intel-igc-core-2_2.43.9+23453_amd64.deb /debs/igc-core.deb
ADD https://github.com/intel/intel-graphics-compiler/releases/download/v2.43.9/intel-igc-opencl-2_2.43.9+23453_amd64.deb /debs/igc-opencl.deb
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates /debs/*.deb \
    && rm -rf /var/lib/apt/lists/* /debs
COPY --from=build /opt/python /opt/python
ENV UV_PYTHON_INSTALL_DIR=/opt/python PYTHONUNBUFFERED=1
