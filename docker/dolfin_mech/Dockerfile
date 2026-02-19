# Base image from FEniCS Legacy Project
ARG FENICS_VERSION=2024-05-30
FROM ghcr.io/scientificcomputing/fenics-gmsh:${FENICS_VERSION}
#
ARG FENICS_VERSION=2024-05-30
ARG REPO_URL
#
LABEL name="FEniCS legacy 2019.2.0.dev0"
LABEL description="Ubuntu environment containing FEniCS legacy python API"
LABEL version=$FENICS_VERSION
LABEL vsc-url="$REPO_URL"
LABEL usage="$REPO_URL/-/wikis/home"
#
ENV PIP_ROOT_USER_ACTION=ignore
# to build doc
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8
# --- FIX POUR LA STABILITÉ NUMÉRIQUE SUR XEON & COMPATIBILITÉ MPI Notamment sur ASIMOV---
# Force OpenBLAS à utiliser un noyau stable (Haswell est le meilleur compromis)
ENV OPENBLAS_CORETYPE=Haswell

# Redirect for non root environment
ENV MPLCONFIGDIR=/tmp/matplotlib_cache
ENV DIJITSO_CACHE_DIR=/tmp/dolfin_cache

#
# Install system dependencies (for plotting/GUI/utility)
RUN apt-get update && \
    apt-get install -y \
    nano xvfb libgl1-mesa-dri libglx-mesa0 libglu1-mesa mesa-utils \
    libspatialindex-dev libnlopt-dev && \
    python3 -m pip install --upgrade pip && \
    rm -rf /var/lib/apt/lists/*
#
# Other standard Python packages used by common demos/post-processing
RUN pip3 install --no-cache-dir \
    "numpy>=1.21.0,<1.23.0" \
    pandas \
    imageio \
    pyvista \
    meshio \
    h5py \
    statsmodels \
    trimesh \
    rtree \
    "nlopt<2.10" \
    pytz \
    scikit-optimize
#
# Dolfin_mech 
RUN pip3 install dolfin_mech 

# Création d'un utilisateur non-root
ARG USER_ID=1000
ARG GROUP_ID=1000

RUN groupadd -g ${GROUP_ID} dolfin_mech && \
    useradd -l -u ${USER_ID} -g dolfin_mech -m dolfin_mech_user

WORKDIR /home/dolfin_mech
RUN chown -R dolfin_mech_user:dolfin_mech /home/dolfin_mech
