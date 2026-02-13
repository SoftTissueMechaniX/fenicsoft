ARG FENICSX_VERSION=0.10.0
FROM dolfinx/dolfinx:v${FENICSX_VERSION}

ARG FENICSX_VERSION=0.10.0
ARG REPO_URL

LABEL name="fenicsx"
LABEL description="Ubuntu environment containing fenicsx python API"
LABEL version=$FENICSX_VERSION
LABEL vsc-url="$REPO_URL"
LABEL usage="$REPO_URL/-/wikis/home"

# Install system dependencies
RUN apt-get update && \
	apt-get install -y xvfb libxrender1 libgl1-mesa-dev libgl1-mesa-dri libglx-mesa0 libglu1-mesa mesa-utils gzip && \
	python3 -m pip install --upgrade pip

# Other standard Python packages used by common demos/post-processing
RUN pip3 install pandas imageio pyvista meshio h5py ipykernel matplotlib scipy && \
	rm -rf /var/lib/apt/lists/*

# Final image configuration
WORKDIR /home/fenicsx
