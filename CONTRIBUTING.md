# Contributing to `fenicsoft`

## Process

1. **Contact the authors first.** Open an [issue][issues] describing the problem or the feature before writing code: we check that it fits
   the package and that nobody is already working on it.
2. **Fork and open a merge request.** Fork the repository, work on a branch, and open a merge request on the
   [Koda GitLab][koda] (canonical repository). The GitHub repository is a mirror overwritten from GitLab: pull
   requests opened there are ported by the maintainers.
3. **Keep it small.** One topic per merge request and at most **500 changed lines** (`git diff --stat`, tests
   included; generated files such as SVG figures or reference data excluded). Above this, the merge request is closed
   without review: split it into reviewable steps.
4. **Run the checks before asking for a review** (in the development container, see the [README][readme]):

   ```bash
   make format linter   # ruff, also run at each commit by the pre-commit hooks
   make test-fast       # tests without the slow integration ones
   make demos           # smoke run of the light demos (demos/README.md)
   ```

   Before a release: `make cov` (all tests, coverage of `src/` at least 90 %). `make help` lists every task.

`make install` installs the pre-commit hooks. Outside the container: `pipx install pre-commit && pre-commit install`.

## Conventions

- **Tests:** every new module of `src/` comes with its tests (`tests/unit/<sub-package>/`, `tests/integration/` for
  full solves). Every float comparison states its tolerance (`pytest.approx(rel=, abs=)`,
  `math.isclose(rel_tol=, abs_tol=)`, `np.allclose(rtol=, atol=)`): the defaults are hidden and scale dependent.
  Exact arithmetic: `rel=1e-12, abs=0.0`; zero target: `rel=0.0, abs=...`. Guard:
  `tests/conventions/test_explicit_tolerances.py`.
- **Docstrings:** Sphinx autodoc, Google style, short. First line: the objective; then the equation (`.. math::`);
  `Args`/`Returns` without types (the type hints carry them); no history. Tests: one line stating what is verified.
- **Formatting:** `ruff` (`pyproject.toml`): 120 columns, tabs for indentation.
- **Demos:** elementary cases on simple geometries in `demos/`, real geometries and experiments in
  `demos/applications/`. The module docstring gives the problem, the unknowns, the weak form, the boundary conditions
  (TikZ figure) and the outputs. A new demo is listed in `demos/README.md` and added to `ENTRIES` in
  `demos/run_demos.sh`.
- **Schematics:** TikZ sources in `docs/src/_static/resources/<name>.tex`, committed with their `.svg` (build
  command in the header of each `.tex`).
- **Load steps:** described as `fenicsoft.integration.Step` (or `ActivatedStep` when an activation $\alpha(t)$ goes
  with each step) and registered with `integration.add_steps(problem, steps)`, never `problem.add_step(Deltat=...)`,
  which drops `min_simu_seconds`. Guard: `tests/conventions/test_load_steps.py`.
- **UFL guards:** floors, caps and positive/negative parts go through `fenicsoft.ufl_functions` (`floored`,
  `capped`, `macaulay`, `macaulay_negative`), not an inline `dolfin.conditional`.
- **Archives:** superseded code goes to `archives/` (see `archives/README.md`): not installed, tested nor linted, but
  kept in the documentation.

[issues]: https://github.com/SoftTissueMechaniX/fenicsoft/issues
[koda]: https://src.koda.cnrs.fr/lms1/jean-marc-allain/fenicsoft
[readme]: https://github.com/SoftTissueMechaniX/fenicsoft#for-developers
