# Base image from FEniCS Legacy Project
ARG FENICS_VERSION=2024-05-30
FROM ghcr.io/scientificcomputing/fenics-gmsh:${FENICS_VERSION}
#
ARG REPO_URL
#
LABEL name="rosaly_hydrogels"
LABEL description="Ubuntu environment containing rosaly_hydrogels, doflin_mech and FEniCS legacy python API"
LABEL version="devel"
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
# Rosaly package needs to build from root of git repo
WORKDIR /app
COPY . /app

RUN pip3 install .[dev,docs] 
# Dolfin_mech corrected : TO BE REMOVED ONCE UPDATE STRUCTURE 
# And Other standard Python packages used by common demos/post-processing
RUN pip3 install "git+https://github.com/th0maslavigne/dolfin_mech_devel_lavigne.git@master" 

WORKDIR /home/rosaly_hydrogels
