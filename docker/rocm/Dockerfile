FROM rocm/dev-ubuntu-24.04:7.0.2
LABEL maintainer="CuPy Team"

RUN apt-get update -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates curl hipblas hipsparse rocsparse hiprand rocrand rocthrust rocsolver rocfft hipfft hipcub rocprim rccl && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3.12 && \
    rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*

# Ubuntu's python3-pip (24.0) trusts the compromised eMudhra/emSign CAs, so
# pip comes from a hash-checked wheel run as its own installer. The base
# image's python3-pip stays because rocm-dev and amd-smi-lib depend on it;
# it has no RECORD file, so --ignore-installed puts the new pip in
# /usr/local, ahead of it on PATH and sys.path. Keep the URL in sync with
# docker/python3/Dockerfile, .github/workflows/scripts/pretest-rocm-test.sh
# and .pfnci/windows/test.ps1.
RUN curl -fsSLo /tmp/pip-26.2.2-py3-none-any.whl https://files.pythonhosted.org/packages/3f/06/3e4420302363fbb71be3c7f35ce042f54bfca330e3e66b3a2e3c4cca579f/pip-26.2.2-py3-none-any.whl && \
    echo 'fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70  /tmp/pip-26.2.2-py3-none-any.whl' | sha256sum -c - && \
    python3 /tmp/pip-26.2.2-py3-none-any.whl/pip install --no-cache-dir --break-system-packages --disable-pip-version-check --ignore-installed /tmp/pip-26.2.2-py3-none-any.whl && \
    rm /tmp/pip-26.2.2-py3-none-any.whl && \
    python3 -m pip install --no-cache-dir --break-system-packages --disable-pip-version-check --upgrade pip

# docker.yml sets this to the release being published; the latest release
# is installed when it is unset.
ARG CUPY_VERSION
RUN python3 -m pip install --no-cache-dir --break-system-packages -f https://pip.cupy.dev/pre/ "cupy-rocm-7-0[all]${CUPY_VERSION:+==${CUPY_VERSION}}"

ENV LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH
RUN python3 -c "import cupy; cupy.show_config()"
