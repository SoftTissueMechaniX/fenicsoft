# Base image from FEniCS Legacy Project
ARG FENICS_VERSION=2024-05-30
FROM ghcr.io/scientificcomputing/fenics-gmsh:${FENICS_VERSION}

ARG FENICS_VERSION=2024-05-30
ARG REPO_URL

LABEL name="rosaly env" \
      description="Ubuntu environment containing rosaly_hydrogels dolfin_mech restructured and FEniCS legacy python API" \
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
RUN pip3 install "git+https://github.com/th0maslavigne/dolfin_mech_devel_lavigne.git@master" 

# --- User Setup ---
ARG USER_ID=1000
ARG GROUP_ID=1000

# Create user with a clear home directory
RUN groupadd -g ${GROUP_ID} rosaly && \
    useradd -l -u ${USER_ID} -g rosaly -m -d /home/rosaly_user rosaly_user

COPY . /tmp/rosaly_install
RUN pip3 install /tmp/rosaly_install[dev,docs] && \
    rm -rf /tmp/rosaly_install

# Set the working directory to the user's home
WORKDIR /home/rosaly_user

# --- Ownership & Path Configuration ---
# Redirect all tool caches to the user's home directory
ENV HOME=/home/rosaly_user
ENV PATH="/home/rosaly_user/.local/bin:${PATH}" \
    MPLCONFIGDIR="/home/rosaly_user/.cache/matplotlib" \
    DIJITSO_CACHE_DIR="/home/rosaly_user/.cache/dolfin"

# Final permission sweep to ensure the user owns their entire domain
RUN mkdir -p $MPLCONFIGDIR $DIJITSO_CACHE_DIR && \
    chown -R rosaly_user:rosaly /home/rosaly_user

# Switch to non-root user for all future operations
USER rosaly_user

# Default command
CMD ["/bin/bash"]

# Install and check
# docker build  --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g)  -t rosaly_hydrogels:latest   -f docker/rosaly_hydrogels/Dockerfile  .
# docker run -d --rm -u $(id -u):$(id -g) --name "test_job" --mount type=bind,src=$(pwd),dst=/app -w /app "rosaly_hydrogels:latest" sh -c "mkdir -p /app/logs && make test > /app/logs/stdout.log 2> /app/logs/stderr.log"

