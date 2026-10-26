# Archives

Code kept for reference only: not installed, not tested, not linted, not maintained. Listed in the documentation under "Archives (not maintained)".

- `src/`: the anisotropic active law (`materials/cell/active/aniso`), replaced by the Hill chain law.
- `tests/`: its unit test.
- `demos/`: the demos that used it.

Archived scripts import the law from the repository root:
`from archives.src.fenicsoft.materials.cell.active.aniso.law import Constitutive, Parameters`.
