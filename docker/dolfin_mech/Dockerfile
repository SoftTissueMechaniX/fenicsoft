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
#
# Install system dependencies (for plotting/GUI/utility)
RUN apt-get update && \
    apt-get install -y xvfb libgl1-mesa-dri libglx-mesa0 libglu1-mesa mesa-utils && \
    python3 -m pip install --upgrade pip
#
# Other standard Python packages used by common demos/post-processing
#Install also sphinx
RUN pip3 install pandas imageio pyvista meshio h5py && \
    rm -rf /var/lib/apt/lists/*

#Install dolfin_mech
RUN pip install dolfin_mech

WORKDIR /home/fenics
