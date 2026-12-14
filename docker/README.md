# Docker images

FEniCS 2019 cannot be installed with `pip`: these images are the supported environments. Build them from the root of
the repository, which is the build context:

```bash
docker build --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) \
    -t <tag> -f docker/<folder>/Dockerfile .
```

| Folder | Tag | Content | Used for | User |
| --- | --- | --- | --- | --- |
| `fenicsoft` | `fenicsoft:latest` | FEniCS 2019 + `dolfin_mech` + `fenicsoft` (installed from the source tree) | running the code, `make demos-asimov` | `fenicsoft_user` |
| `dolfin_mech` | `dolfin_mech:latest` | FEniCS 2019 + `dolfin_mech` | `dolfin_mech` alone | `dolfin_mech_user` |
| `dolfin` | `dolfin:v2019.2.0.dev0` | FEniCS 2019 only | VS Code dev container (`make install` adds the rest) | `fenics_user` |


Build options:

- `USER_ID`, `GROUP_ID`: the container user gets your ids, so the files written through a bind mount belong to you.
- `DOLFIN_MECH_REF`: `dolfin_mech` release (default `v2026.12.1`, same default as in the `Makefile`).
- Apple silicon (ARM64): add `--platform linux/amd64` (x86_64 emulation).
- `--target env` on `docker/fenicsoft/Dockerfile`: environment without `fenicsoft`, the CI image (`make ci-image`).

Run a container with the repository mounted (replace `<user>` by the user of the table):

```bash
docker run -ti --rm -v "$(pwd)":/home/<user>/fenicsoft -w /home/<user>/fenicsoft <tag>
```

In `fenicsoft:latest`, the package is the one of the source tree at build time: rebuild the image after changing
`src/`, or put the mounted sources first with `-e PYTHONPATH=/home/fenicsoft_user/fenicsoft/src` (as
`make demos-asimov` does).

Versions: the package dependencies are in `pyproject.toml`; the environment pins (`numpy<1.23` for FEniCS 2019,
`nlopt<2.10`, ...) are in the Dockerfiles.
