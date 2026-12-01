# Base image from FEniCS Legacy Project
ARG FENICS_VERSION=2024-05-30
FROM ghcr.io/scientificcomputing/fenics-gmsh:${FENICS_VERSION} AS env

ARG FENICS_VERSION=2024-05-30
ARG REPO_URL

LABEL name="fenicsoft env" \
      description="Ubuntu environment containing fenicsoft dolfin_mech restructured and FEniCS legacy python API" \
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
    libspatialindex-dev libnlopt-dev python3-nlopt python3-pip git \
    python3-dev swig && \
    python3 -m pip install --upgrade pip && \
    rm -rf /var/lib/apt/lists/*

# --- Global Python Tools ---
RUN pip3 install --no-cache-dir "numpy>=1.21.0,<1.23.0" wheel

RUN pip3 install --no-cache-dir --no-build-isolation "nlopt<2.10"

RUN pip3 install --no-cache-dir \
    pandas imageio pyvista meshio h5py \
    statsmodels trimesh rtree \
    pytz scikit-optimize

# --- dolfin_mech (restructured): release of https://github.com/SoftTissueMechaniX/dolfin_mech ---
# A tag is fixed: the layer is rebuilt only when DOLFIN_MECH_REF changes (same default as in the Makefile)
ARG DOLFIN_MECH_REF=v2026.12.1
RUN pip3 install --no-cache-dir "git+https://github.com/SoftTissueMechaniX/dolfin_mech.git@${DOLFIN_MECH_REF}"

# --- User Setup ---
ARG USER_ID=1000
ARG GROUP_ID=1000

# Create user with a clear home directory
RUN groupadd -g ${GROUP_ID} -o fenicsoft && \
    useradd -l -u ${USER_ID} -g fenicsoft -m -d /home/fenicsoft_user fenicsoft_user

# --- Add user to sudo ---
RUN apt-get update && apt-get install -y sudo \
    && echo fenicsoft_user ALL=\(root\) NOPASSWD:ALL > /etc/sudoers.d/fenicsoft_user \
    && chmod 0440 /etc/sudoers.d/fenicsoft_user

# --- Ownership & Path Configuration ---
# Redirect all tool caches to the user's home directory
ENV HOME=/home/fenicsoft_user
ENV PATH="/home/fenicsoft_user/.local/bin:${PATH}" \
    MPLCONFIGDIR="/home/fenicsoft_user/.cache/matplotlib" \
    DIJITSO_CACHE_DIR="/home/fenicsoft_user/.cache/dolfin"

# Final permission sweep to ensure the user owns their entire domain
RUN mkdir -p $MPLCONFIGDIR $DIJITSO_CACHE_DIR && \
    chown -R fenicsoft_user:fenicsoft /home/fenicsoft_user

# The "env" stage stops here, as root: the CI image (`--target env`), into which the jobs install fenicsoft
# from the checkout
FROM env AS fenicsoft

RUN mkdir -p /tmp/fenicsoft_install

COPY pyproject.toml README.md LICENSE /tmp/fenicsoft_install/
COPY src/ /tmp/fenicsoft_install/src/
COPY docs/ /tmp/fenicsoft_install/docs/
COPY asimov/ /tmp/fenicsoft_install/asimov/
COPY .git/ /tmp/fenicsoft_install/.git/

RUN pip3 install --no-cache-dir /tmp/fenicsoft_install[dev,docs] && \
    rm -rf /tmp/fenicsoft_install

# Set the working directory to the user's home
WORKDIR /home/fenicsoft_user

# Switch to non-root user for all future operations
USER fenicsoft_user

# Default command
CMD ["/bin/bash"]