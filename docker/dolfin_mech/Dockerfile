# Base image from FEniCS Legacy Project
ARG FENICS_VERSION=2024-05-30
FROM ghcr.io/scientificcomputing/fenics-gmsh:${FENICS_VERSION}

ARG FENICS_VERSION=2024-05-30
ARG REPO_URL


LABEL name="dolfin_mech dev restructure version" \
      description="Ubuntu environment containing dolfin_mech restructured and FEniCS legacy python API" \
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

# Dolfin_mech 
RUN pip3 install dolfin_mech 

# --- User Setup ---
ARG USER_ID=1000
ARG GROUP_ID=1000

# Create user with a clear home directory
RUN groupadd -g ${GROUP_ID} dolfin_mech && \
    useradd -l -u ${USER_ID} -g dolfin_mech -m -d /home/dolfin_mech_user dolfin_mech_user

# Set the working directory to the user's home
WORKDIR /home/dolfin_mech_user

# --- Ownership & Path Configuration ---
# Redirect all tool caches to the user's home directory
ENV HOME=/home/dolfin_mech_user
ENV PATH="/home/dolfin_mech_user/.local/bin:${PATH}" \
    MPLCONFIGDIR="/home/dolfin_mech_user/.cache/matplotlib" \
    DIJITSO_CACHE_DIR="/home/dolfin_mech_user/.cache/dolfin"

# Final permission sweep to ensure the user owns their entire domain
RUN mkdir -p $MPLCONFIGDIR $DIJITSO_CACHE_DIR && \
    chown -R dolfin_mech_user:dolfin_mech /home/dolfin_mech_user

# Switch to non-root user for all future operations
USER dolfin_mech_user

# Default command
CMD ["/bin/bash"]

# Install and check
# docker build  --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g)  -t dolfin_mech:latest   -f docker/dolfin_mech/Dockerfile  .
# docker run -d --rm -u $(id -u):$(id -g) --name "test_job" --mount type=bind,src=$(pwd),dst=/app -w /app "dolfin_mech:latest" sh -c "make install && mkdir -p /app/logs && make test > /app/logs/stdout.log 2> /app/logs/stderr.log"