# Base image from FEniCS Legacy Project
ARG FENICS_VERSION=2024-05-30
FROM ghcr.io/scientificcomputing/fenics-gmsh:${FENICS_VERSION}

ARG FENICS_VERSION=2024-05-30
ARG REPO_URL

LABEL name="FEniCS legacy 2019.2.0.dev0" \
      description="Ubuntu environment containing FEniCS legacy python API" \
      version=$FENICS_VERSION

# --- Environment Configuration ---
ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PIP_ROOT_USER_ACTION=ignore \
    # Stability fix for Xeon/MPI
    OPENBLAS_CORETYPE=Haswell

# --- System Dependencies ---
RUN apt-get update && apt-get install -y --no-install-recommends \
    nano xvfb libgl1-mesa-dri libglx-mesa0 libglu1-mesa mesa-utils \
    libspatialindex-dev libnlopt-dev python3-pip git && \
    python3 -m pip install --upgrade pip && \
    rm -rf /var/lib/apt/lists/*

# --- Global Python Tools ---
RUN pip3 install --no-cache-dir \
    "numpy>=1.21.0,<1.23.0" \
    pandas imageio pyvista meshio h5py \
    statsmodels trimesh rtree "nlopt<2.10" \
    pytz scikit-optimize

# --- User Setup ---
ARG USER_ID=1000
ARG GROUP_ID=1000

# Create user with a clear home directory
RUN groupadd -g ${GROUP_ID} fenics && \
    useradd -l -u ${USER_ID} -g fenics -m -d /home/fenics_user fenics_user

# Set the working directory to the user's home
WORKDIR /home/fenics_user

# --- Ownership & Path Configuration ---
# Redirect all tool caches to the user's home directory
ENV HOME=/home/fenics_user
ENV PATH="/home/fenics_user/.local/bin:${PATH}" \
    MPLCONFIGDIR="/home/fenics_user/.cache/matplotlib" \
    DIJITSO_CACHE_DIR="/home/fenics_user/.cache/dolfin"

# Final permission sweep to ensure the user owns their entire domain
RUN mkdir -p $MPLCONFIGDIR $DIJITSO_CACHE_DIR && \
    chown -R fenics_user:fenics /home/fenics_user

# Switch to non-root user for all future operations
USER fenics_user

# Default command
CMD ["/bin/bash"]


# Install and check
# docker build  --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g)  -t dolfin:latest   -f docker/dolfin/Dockerfile  .
# docker run -d --rm -u $(id -u):$(id -g) --name "test_job" --mount type=bind,src=$(pwd),dst=/app -w /app "dolfin:latest" sh -c "make install && mkdir -p /app/logs && make test > /app/logs/stdout.log 2> /app/logs/stderr.log"