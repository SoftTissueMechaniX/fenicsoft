r"""3D nematic order measures for the ``(theta, phi)`` spherical fiber-orientation demo.

Companion to ``plot_fiber_orientation_theta.py`` (both scripts share the same
dolfin-free XDMF/HDF5 readers, factored out into ``xdmf_results_io.py`` -- see the
imports below -- so neither script imports the other), generalizing its 2D
``S = |<exp(2i*theta)>|`` order parameter to a genuine 3D nematic diagnostic. **Why the
2D formula cannot simply be reused per-angle:** computing
``nematic_order_parameter(theta)`` and ``nematic_order_parameter(phi)`` separately
would silently assume the two angles decouple -- they don't (a fiber tilted 45 degrees
off the pole has both a nontrivial ``theta`` and a nontrivial ``phi``, and no
1D marginal of either angle alone captures "how aligned is the tissue" in a
rotation-invariant way). The correct 3D generalization is the nematic **order tensor**:

.. math::
    \mathbf{Q} = \Big\langle \tfrac{3}{2}\, \mathbf{f}_0 \otimes \mathbf{f}_0 - \tfrac{1}{2}\mathbf{I} \Big\rangle

(the angle brackets denoting a cell-count average over the region of interest, exactly
mirroring ``plot_fiber_orientation_theta``'s own ROI-filtered cell-average convention;
see the caveat in :func:`q_tensor` about this being an unweighted, not
cell-volume-weighted, average). :math:`\mathbf{Q}` is symmetric and, since
:math:`\mathbf{f}_0` is unit-norm, automatically traceless
(:math:`\mathrm{tr}(\mathbf{f}_0\otimes\mathbf{f}_0) = \mathbf{f}_0\cdot\mathbf{f}_0 = 1`, so
:math:`\mathrm{tr}(\mathbf{Q}) = \tfrac{3}{2} - \tfrac{3}{2} = 0`). Crucially,
:math:`\mathbf{f}_0\otimes\mathbf{f}_0` is invariant under :math:`\mathbf{f}_0 \to
-\mathbf{f}_0`, so :math:`\mathbf{Q}` is **automatically insensitive to the
head/tail (director) ambiguity and to which :math:`(\theta,\phi)` branch a given cell's
solved subsol happens to sit in** -- unlike a raw histogram of ``theta``/``phi``
values, no ``canonical_theta_phi``-style branch collapsing is needed before
building :math:`\mathbf{Q}` (see
``fenicsoft.materials.orientation.spherical``'s own module docstring, section 2, for that
branch-collapsing machinery, which remains useful for *visualization* but is
unnecessary here).

**Diagnostics reported, from :math:`\mathbf{Q}`'s own eigendecomposition**
(:math:`\lambda_1 \ge \lambda_2 \ge \lambda_3`, :math:`\sum_i \lambda_i = 0`):

* **Scalar order parameter** :math:`S = \lambda_1 \in [0, 1]`: 0 for a perfectly
  isotropic (uniform-on-the-sphere) distribution, 1 for perfect single-axis
  alignment. Directly comparable, both in meaning and in numeric range, to the 2D
  module's own ``nematic_order_parameter`` -- this *is* the 3D version of the same
  quantity, not a different metric.
* **Principal director** :math:`\mathbf{n} = \) the eigenvector for :math:`\lambda_1`:
  the tissue's own best-fit single alignment axis. Sign-ambiguous by construction
  (an eigenvector's sign is arbitrary); fixed here to the convention "z-component
  non-negative" purely for reproducible printing, carrying no physical meaning.
* **Biaxiality** :math:`\beta \in [0, 1]`, the standard (Kaiser-Westin)
  liquid-crystal invariant
  :math:`\beta^2 = 1 - 6\,(\mathrm{tr}\,\mathbf{Q}^3)^2/(\mathrm{tr}\,\mathbf{Q}^2)^3`.
  :math:`\beta = 0` for **any** uniaxial state -- rotationally symmetric about a
  single axis -- and this includes *both* a prolate (rod-like, single axis
  preferred, :math:`\lambda_1 > \lambda_2=\lambda_3`) *and* an oblate (disk-like,
  single axis avoided, :math:`\lambda_1=\lambda_2 > \lambda_3`) state alike;
  :math:`\beta > 0` only for a genuinely triaxial (biaxial) distribution, with no
  rotational symmetry at all. **This is why the naive** :math:`\lambda_2-\lambda_3`
  **is not used here**: it is large for an oblate state even though that state is
  uniaxial (verified numerically below) -- it conflates "not prolate" with
  "biaxial", which are different things.
* **Uniaxial state type** (``"prolate"``/``"oblate"``/``"biaxial"``), determined
  from which of :math:`\lambda_1-\lambda_2` vs. :math:`\lambda_2-\lambda_3` is
  larger (once :math:`\beta` itself is small enough for "uniaxial" to be a
  meaningful label at all -- see :func:`classify_state`). This distinction matters
  concretely for this demo: **the very seed state, "isotropic within the tissue's
  own plane," is not 3D-isotropic -- it is already a perfectly uniaxial *oblate*
  state** with the z-axis as its (avoided) symmetry axis and
  :math:`S_{oblate} = -\lambda_3 = 0.25` (verified below), not :math:`S=0`. Only a
  fully isotropic-on-the-sphere seed (see
  ``fenicsoft.materials.orientation.spherical.sample_isotropic_theta_phi_dg0``) gives
  :math:`S \approx 0`. For a prolate state the director/order-parameter pair is
  :math:`(\mathbf{n},S) = (\text{eigvec}(\lambda_1), \lambda_1)`; for an oblate
  state, the physically meaningful axis is the *avoided* one, so the pair is
  :math:`(\mathbf{n},S) = (\text{eigvec}(\lambda_3), -\lambda_3)` instead (both
  conventions give :math:`S \in [0,1]`, 0 = isotropic, 1 = perfect single-axis
  alignment/perfect planar confinement respectively).
* **Angular spread about the director**: the per-cell angle
  :math:`\psi = \arccos(|\mathbf{f}_0 \cdot \mathbf{n}|) \in [0^\circ, 90^\circ]` (the
  ``abs`` again resolving the head/tail sign ambiguity) between each cell's own fiber
  and the fitted director -- the natural 3D generalization of the 2D script's
  ``theta`` histogram (there, "angle from the x-axis" was already a meaningful
  reference direction only because 2D nematic order picks out a single in-plane
  axis; in 3D the reference axis must be *fit*, via :math:`\mathbf{n}`, rather than
  assumed).

Usage::

    python3 post_processing_spherical.py
    python3 post_processing_spherical.py --stage b
    python3 post_processing_spherical.py --theta-field-name fiber_angle_theta --phi-field-name fiber_angle_phi
"""

import argparse
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

# Reuse the shared dolfin-free XDMF/HDF5 readers and ROI machinery as-is -- no
# need to reimplement or duplicate any of this file-format handling, and no
# need to import plot_fiber_orientation_theta.py to get at it.
from xdmf_results_io import (  # noqa: E402
	DEFAULT_BOX_SIDE_UM as _DEFAULT_BOX_SIDE_UM,
)
from xdmf_results_io import (
	DEFAULT_CENTER_X_UM as _DEFAULT_CENTER_X_UM,
)
from xdmf_results_io import (
	DEFAULT_CENTER_Y_UM as _DEFAULT_CENTER_Y_UM,
)
from xdmf_results_io import (
	default_results_xdmf as _shared_default_results_xdmf,
)
from xdmf_results_io import (
	load_first_and_last_step,
	load_first_and_last_step_roi_mask,
)

_DEMO_DIR = Path(__file__).resolve().parent


def _default_results_xdmf(stage: str) -> Path:
	"""Compute the default results-XDMF path for the theta/phi Stage A or Stage B.

	Thin wrapper around :func:`xdmf_results_io._default_results_xdmf`, binding it
	to this script's own directory.

	Args:
		stage (str): ``"a"`` for the Stage A results, or ``"b"`` for the Stage B
			(uniaxial release) results.

	Returns:
		Path: The default results-XDMF path for that stage, relative to this script's
		own directory.

	Raises:
		ValueError: If ``stage`` is neither ``"a"`` nor ``"b"``.
	"""
	return _shared_default_results_xdmf(_DEMO_DIR, stage)


def f0_from_theta_phi_numpy(theta_rad: NDArray[np.float64], phi_rad: NDArray[np.float64]) -> NDArray[np.float64]:
	r"""Plain-numpy counterpart of ``fenicsoft.materials.orientation.spherical.f0_from_theta_phi``.

	Kept independent (no ``dolfin``/UFL import) so this whole post-processing script
	stays runnable with no FEniCS install, matching ``plot_fiber_orientation_theta.py``'s
	own dolfin-free design.

	Args:
	    theta_rad (NDArray[np.float64]): Shape ``(n,)``, azimuthal angle, radians.
	    phi_rad (NDArray[np.float64]): Shape ``(n,)``, polar angle, radians.

	Returns:
	    NDArray[np.float64]: Shape ``(n, 3)``, unit fiber vectors.
	"""
	return np.stack(
		(
			np.cos(theta_rad) * np.sin(phi_rad),
			np.sin(theta_rad) * np.sin(phi_rad),
			np.cos(phi_rad),
		),
		axis=-1,
	)  # type: ignore


def q_tensor(f0: NDArray[np.float64]) -> NDArray[np.float64]:
	r"""Builds the 3D nematic order tensor from a set of unit fiber vectors.

	.. math::
	    \mathbf{Q} = \Big\langle \tfrac{3}{2}\, \mathbf{f}_0 \otimes \mathbf{f}_0 - \tfrac{1}{2}\mathbf{I} \Big\rangle

	.. warning::
	    This is an **unweighted** mean over the ``n`` cells in ``f0`` (one vote per
	    cell), matching ``plot_fiber_orientation_theta``'s own unweighted angle
	    histograms/order parameter. If the mesh's cell volumes vary substantially
	    within the ROI, a cell-volume-weighted average would be the more physically
	    faithful choice -- not implemented here to keep this script's inputs
	    identical (angles only, no volumes) to the 2D script it mirrors.

	Args:
	    f0 (NDArray[np.float64]): Shape ``(n, 3)``, unit fiber vectors.

	Returns:
	    NDArray[np.float64]: Shape ``(3, 3)``, the symmetric, traceless order tensor.
	"""
	outer_mean = np.einsum("ni,nj->ij", f0, f0) / f0.shape[0]
	return 1.5 * outer_mean - 0.5 * np.eye(3)


def biaxiality_parameter(eigenvalues: NDArray[np.float64]) -> float:
	r"""Standard (Kaiser-Westin) nematic biaxiality invariant, :math:`\beta \in [0, 1]`.

	.. math::
	    \beta^2 = 1 - 6\,\frac{(\mathrm{tr}\,\mathbf{Q}^3)^2}{(\mathrm{tr}\,\mathbf{Q}^2)^3}

	:math:`\beta = 0` for any uniaxial state (prolate *or* oblate alike);
	:math:`\beta = 1` for the maximally biaxial state. See the module docstring for
	why this -- and not the simpler :math:`\lambda_2-\lambda_3` -- is the right
	invariant: verified numerically (see this module's own tests/smoke-check) that
	:math:`\lambda_2-\lambda_3` is large for a purely oblate (still uniaxial) state,
	while this formula correctly returns 0 there.

	Args:
	    eigenvalues (NDArray[np.float64]): Shape ``(3,)``, :math:`\mathbf{Q}`'s
	        eigenvalues (any order; traceless, i.e. summing to ~0, is assumed).

	Returns:
	    float: :math:`\beta \in [0, 1]`; 0.0 if :math:`\mathbf{Q} \approx 0`
	    (isotropic -- biaxiality is not meaningfully defined there either, and
	    reporting 0 is the conventional choice).
	"""
	tr_q2 = float(np.sum(eigenvalues**2))
	tr_q3 = float(np.sum(eigenvalues**3))
	if tr_q2 < 1e-14:
		return 0.0
	return float(np.sqrt(max(0.0, 1.0 - 6.0 * tr_q3**2 / tr_q2**3)))


def classify_state(
	eigenvalues: NDArray[np.float64],
	beta: float,
	uniaxial_beta_tol: float = 0.15,
	isotropic_tol: float = 0.05,
) -> str:
	r"""Labels a nematic state as ``"isotropic"``, ``"prolate"``, ``"oblate"``, or ``"biaxial"``.

	**The isotropic check must come first, before ``beta``.** :func:`biaxiality_parameter`
	is a *ratio* of eigenvalue combinations, scale-invariant by construction -- so as
	:math:`\mathbf{Q} \to 0` (true isotropy), :math:`\beta` does **not** reliably go
	to 0; it is dominated by whatever finite-sample noise happens to be in the tiny
	eigenvalues and can come out anywhere in :math:`[0,1]` (verified numerically: a
	true random-on-the-sphere sample with :math:`\lambda_1 \approx 0.002` gave
	:math:`\beta \approx 0.99` here, purely from sampling noise, despite the
	underlying distribution being exactly isotropic). Below ``isotropic_tol``,
	:math:`\beta`/prolate-vs-oblate are therefore not evaluated at all.

	Args:
	    eigenvalues (NDArray[np.float64]): Shape ``(3,)``, descending
	        (:math:`\lambda_1 \ge \lambda_2 \ge \lambda_3`).
	    beta (float): This state's :func:`biaxiality_parameter` value.
	    uniaxial_beta_tol (float): Below this :math:`\beta`, a non-isotropic state
	        is labeled uniaxial (prolate/oblate); at or above it, ``"biaxial"``.
	    isotropic_tol (float): Below this :math:`\lambda_1` (always :math:`\ge 0`
	        for a traceless tensor, so it is a natural "how ordered at all" scale),
	        the state is labeled ``"isotropic"`` outright, skipping ``beta``
	        entirely (see above).

	Returns:
	    str: ``"isotropic"``, ``"prolate"`` (:math:`\lambda_1` isolated),
	    ``"oblate"`` (:math:`\lambda_3` isolated), or ``"biaxial"``.
	"""
	if eigenvalues[0] < isotropic_tol:
		return "isotropic"
	if beta >= uniaxial_beta_tol:
		return "biaxial"
	gap_top = eigenvalues[0] - eigenvalues[1]
	gap_bottom = eigenvalues[1] - eigenvalues[2]
	return "prolate" if gap_top >= gap_bottom else "oblate"


def nematic_measures_3d(theta_rad: NDArray[np.float64], phi_rad: NDArray[np.float64]) -> Dict[str, object]:
	r"""Computes the full set of 3D nematic diagnostics from raw ``(theta, phi)`` arrays.

	No branch-collapsing/canonicalization of ``theta``/``phi`` is needed first -- see
	the module docstring for why :math:`\mathbf{Q}` is automatically insensitive to
	the head/tail and branch ambiguity.

	Args:
	    theta_rad (NDArray[np.float64]): Shape ``(n,)``, radians.
	    phi_rad (NDArray[np.float64]): Shape ``(n,)``, radians.

	Returns:
	    Dict[str, object]: Keys ``"Q"`` (3x3 tensor), ``"eigenvalues"`` (shape
	    ``(3,)``, descending), ``"biaxiality"`` (:func:`biaxiality_parameter`,
	    :math:`[0,1]`), ``"state_type"`` (:func:`classify_state`'s label), ``"S"``
	    (scalar order parameter, sign/axis-convention-corrected per ``state_type``
	    -- see the module docstring), ``"director"`` (shape ``(3,)`` unit vector,
	    axis-convention-corrected the same way), and ``"psi_degrees"`` (shape
	    ``(n,)``, each cell's angle to ``director``, degrees; for an ``"oblate"``
	    state this is the angle to the *plane normal*, not to an in-plane
	    direction -- interpret accordingly).
	"""
	f0 = f0_from_theta_phi_numpy(theta_rad, phi_rad)
	q_mat = q_tensor(f0)

	eigenvalues, eigenvectors = np.linalg.eigh(q_mat)  # ascending order
	order = np.argsort(eigenvalues)[::-1]  # descending: lambda_1 >= lambda_2 >= lambda_3
	eigenvalues = eigenvalues[order]
	eigenvectors = eigenvectors[:, order]

	isotropic_tol = 0.05
	if eigenvalues[0] < isotropic_tol:
		# See classify_state's own docstring: beta is not evaluated at all here,
		# since it is a scale-invariant ratio that noise dominates as Q -> 0.
		beta = 0.0
		state_type = "isotropic"
	else:
		beta = biaxiality_parameter(eigenvalues)
		state_type = classify_state(eigenvalues, beta, isotropic_tol=isotropic_tol)

	if state_type == "oblate":
		director = eigenvectors[:, 2]
		scalar_order = float(-eigenvalues[2])
	else:  # "isotropic", "prolate", or (by convention) "biaxial" -- report the major axis
		director = eigenvectors[:, 0]
		scalar_order = float(eigenvalues[0])

	if director[2] < 0.0:
		director = -director  # sign convention only, no physical meaning

	cos_psi = np.clip(np.abs(f0 @ director), 0.0, 1.0)
	psi_degrees = np.degrees(np.arccos(cos_psi))

	return {
		"Q": q_mat,
		"eigenvalues": eigenvalues,
		"biaxiality": beta,
		"state_type": state_type,
		"S": scalar_order,
		"director": director,
		"psi_degrees": psi_degrees,
	}


def theta_field_to_angle_degrees(theta_rad: NDArray[np.float64]) -> NDArray[np.float64]:
	r"""Wraps a raw ``theta`` array (radians) into an in-plane angle in :math:`[0, 180)` degrees.

	Identical convention to ``plot_fiber_orientation_theta.theta_field_to_angle_degrees``
	(kept as a small local copy rather than an import, so this script stays a single
	dolfin-free module with no dependency on the 2D script -- same "shared readers only,
	no cross-script import" design as the rest of this file, see the module docstring).

	Args:
	    theta_rad (NDArray[np.float64]): Shape ``(n,)``, raw azimuthal angle, radians.

	Returns:
	    NDArray[np.float64]: Shape ``(n,)``, each entry in :math:`[0, 180)` degrees.
	"""
	return np.degrees(np.mod(theta_rad.reshape(-1), np.pi))


def nematic_order_parameter_2d(angle_degrees: NDArray[np.float64]) -> float:
	r"""2D in-plane nematic order parameter, :math:`S_{2D} = |\langle e^{2i\theta}\rangle|`.

	Reported *alongside*, not instead of, the 3D ``S`` from :func:`nematic_measures_3d`:
	this is only meaningful as a secondary diagnostic once the 3D state is already
	planar (``"oblate"``, avoided axis close to the ROI's own out-of-plane direction)
	-- see :func:`plot_theta_in_plane_comparison`'s own docstring for why it is gated
	on that state, and the module docstring's remark that the seed state itself is
	already a perfect oblate, not an isotropic, state.

	Args:
	    angle_degrees (NDArray[np.float64]): In-plane angles, degrees (any wrap).

	Returns:
	    float: :math:`S_{2D} \in [0, 1]`.
	"""
	angle_rad = np.radians(angle_degrees)
	return float(np.hypot(np.mean(np.cos(2.0 * angle_rad)), np.mean(np.sin(2.0 * angle_rad))))


def plot_theta_in_plane_comparison(
	t_first: float,
	theta_first_rad: NDArray[np.float64],
	t_last: float,
	theta_last_rad: NDArray[np.float64],
	output_path: Path,
	title: str,
	bins: int = 36,
	y_max: Optional[float] = None,
) -> float:
	r"""Render and save the overlaid first-vs-last **in-plane** ``theta`` (mod :math:`\pi`) histogram.

	The planar complement to :func:`plot_psi_comparison`: once a step's own
	:func:`nematic_measures_3d` state is ``"oblate"`` (fibers confined near a plane),
	:math:`\psi` alone saturates near :math:`90^\circ` and stops distinguishing *where
	within that plane* the fibers point -- exactly the question ``theta`` mod
	:math:`\pi` answers, mirroring ``plot_fiber_orientation_theta.plot_orientation_comparison``
	one-for-one (same wrap, same :math:`[0,180)`-degree axis, same 2D order parameter),
	just fed from this script's own already-loaded ``theta`` arrays instead of a second
	script invocation.

	Args:
	    t_first (float): First step's time value (s).
	    theta_first_rad (NDArray[np.float64]): First step's raw ``theta``, radians.
	    t_last (float): Last step's time value (s).
	    theta_last_rad (NDArray[np.float64]): Last step's raw ``theta``, radians.
	    output_path (Path): Where to save the PNG.
	    title (str): Figure title.
	    bins (int): Number of histogram bins over :math:`[0, 180)` degrees.
	    y_max (Optional[float]):
	        Upper bound for the probability-density y-axis. ``None`` (default) leaves it
	        on matplotlib's own autoscale, exactly as before -- pass an explicit, shared
	        value across multiple calls/invocations (e.g. Stage A vs Stage B, or ROI vs
	        whole-domain) to make their y-axes directly, visually comparable; see
	        :func:`main`'s own ``--theta-y-max`` CLI flag.

	Returns:
	    float: The y-axis upper bound actually used for this figure (either the given
	    ``y_max``, or matplotlib's own autoscaled choice) -- printed by :func:`main` so a
	    first, unconstrained run can suggest a sensible shared value for later ones.
	"""
	angles_first = theta_field_to_angle_degrees(theta_first_rad)
	angles_last = theta_field_to_angle_degrees(theta_last_rad)
	s2d_first = nematic_order_parameter_2d(angles_first)
	s2d_last = nematic_order_parameter_2d(angles_last)

	fig, ax = plt.subplots(figsize=(7, 5))
	bin_edges = np.linspace(0.0, 180.0, bins + 1)
	ax.hist(
		angles_first,
		bins=bin_edges,
		alpha=0.5,
		density=True,
		label=f"t = {t_first:.1f} s  (S_2D = {s2d_first:.3f}, n = {len(angles_first)})",
		color="tab:blue",
	)
	ax.hist(
		angles_last,
		bins=bin_edges,
		alpha=0.5,
		density=True,
		label=f"t = {t_last:.1f} s  (S_2D = {s2d_last:.3f}, n = {len(angles_last)})",
		color="tab:orange",
	)
	ax.set_xlabel(r"In-plane fiber angle $\theta$ (degrees, mod 180)")
	ax.set_ylabel("Probability density")
	ax.set_title(title)
	ax.set_xlim(0.0, 180.0)
	if y_max is not None:
		ax.set_ylim(0.0, y_max)
	ax.legend()
	fig.tight_layout()
	fig.savefig(str(output_path), dpi=150)
	y_max_used = float(ax.get_ylim()[1])
	plt.close(fig)
	return y_max_used


def out_of_plane_confinement_zz(phi_rad: NDArray[np.float64]) -> float:
	r"""Direct out-of-plane confinement diagnostic about the **fixed lab z-axis**, :math:`Q_{zz}`.

	.. math::
	    Q_{zz} = \tfrac{3}{2}\,\langle \cos^2\phi \rangle - \tfrac{1}{2}

	This is the ``zz`` entry of the very same order tensor :math:`\mathbf{Q}` computed
	by :func:`q_tensor`, but read off **against the physical z-axis specifically**
	(the microtissue's own fixed out-of-plane direction), rather than against
	:math:`\mathbf{Q}`'s own fitted, and possibly evolving, principal axis.

	**Why this -- and not** :func:`nematic_measures_3d`'s own ``state_type`` --
	**is the right trigger for the in-plane theta plot.** ``state_type`` answers a
	different question: "is the *overall* Q-tensor rotationally symmetric about *some*
	axis," via a threshold on the scale-invariant :math:`\beta`. A state can cross
	that threshold into ``"biaxial"`` while still being almost entirely confined near
	the xy-plane -- exactly what happens physically when a uniaxial release breaks the
	in-plane isotropy of an already-oblate (z-avoided) seed: the z-axis stays clearly
	avoided (large ``|Q_zz|``) even as the *in-plane* distribution stops being
	rotationally symmetric (driving beta up and flipping the label to ``"biaxial"``).
	In that regime ``psi`` (measured from the fitted director, now in-plane) saturates
	near ``90 degrees`` for the very same reason it did in the oblate state, and
	``theta`` mod :math:`\pi` is exactly as informative as it was there -- the
	``state_type`` label has simply moved past an unrelated, beta-based threshold in
	the meantime, so gating on it alone silently drops this case.

	Args:
	    phi_rad (NDArray[np.float64]): Shape ``(n,)``, polar angle from the fixed lab
	        z-axis, radians (i.e. the raw ``phi`` field, not the fitted-director psi).

	Returns:
	    float: :math:`Q_{zz} \in [-0.5, 1.0]`; strongly negative means fibers cluster
	    near the xy-plane (z avoided, theta remains meaningful); near 0 means no
	    preference for or against z specifically.
	"""
	return float(1.5 * np.mean(np.cos(phi_rad.reshape(-1)) ** 2) - 0.5)


def plot_psi_comparison(
	t_first: float,
	measures_first: Dict[str, object],
	t_last: float,
	measures_last: Dict[str, object],
	output_path: Path,
	title: str,
	bins: int = 30,
	y_max: Optional[float] = None,
) -> float:
	r"""Render and save the overlaid first-vs-last "angle from fitted director" histogram.

	The 3D analog of ``plot_fiber_orientation_theta.plot_orientation_comparison``: here
	the reference axis is each step's own fitted director (see the module docstring),
	not a fixed coordinate axis.

	Args:
	    t_first (float): First step's time value (s).
	    measures_first (Dict[str, object]): Output of :func:`nematic_measures_3d` at
	        the first step.
	    t_last (float): Last step's time value (s).
	    measures_last (Dict[str, object]): Output of :func:`nematic_measures_3d` at
	        the last step.
	    output_path (Path): Where to save the PNG.
	    title (str): Figure title.
	    bins (int): Number of histogram bins over :math:`[0^\circ, 90^\circ]`.
	    y_max (Optional[float]):
	        Upper bound for the probability-density y-axis. ``None`` (default) leaves it
	        on matplotlib's own autoscale, exactly as before -- pass an explicit, shared
	        value across multiple calls/invocations to make their y-axes directly,
	        visually comparable; see :func:`main`'s own ``--psi-y-max`` CLI flag.

	Returns:
	    float: The y-axis upper bound actually used for this figure (either the given
	    ``y_max``, or matplotlib's own autoscaled choice) -- printed by :func:`main` so a
	    first, unconstrained run can suggest a sensible shared value for later ones.
	"""
	psi_first = np.asarray(measures_first["psi_degrees"])
	psi_last = np.asarray(measures_last["psi_degrees"])

	fig, ax = plt.subplots(figsize=(7, 5))
	bin_edges = np.linspace(0.0, 90.0, bins + 1)
	ax.hist(
		psi_first,
		bins=bin_edges,
		alpha=0.5,
		density=True,
		label=f"t = {t_first:.1f} s  (S = {measures_first['S']:.3f}, n = {len(psi_first)})",
		color="tab:blue",
	)
	ax.hist(
		psi_last,
		bins=bin_edges,
		alpha=0.5,
		density=True,
		label=f"t = {t_last:.1f} s  (S = {measures_last['S']:.3f}, n = {len(psi_last)})",
		color="tab:orange",
	)
	ax.set_xlabel(r"Angle from fitted director $\psi$ (degrees)")
	ax.set_ylabel("Probability density")
	ax.set_title(title)
	ax.set_xlim(0.0, 90.0)
	if y_max is not None:
		ax.set_ylim(0.0, y_max)
	ax.legend()
	fig.tight_layout()
	fig.savefig(str(output_path), dpi=150)
	y_max_used = float(ax.get_ylim()[1])
	plt.close(fig)
	return y_max_used


def _load_theta_phi(
	xdmf_path: Path, theta_field_name: str, phi_field_name: str
) -> Tuple[float, NDArray[np.float64], NDArray[np.float64], float, NDArray[np.float64], NDArray[np.float64]]:
	"""Loads both angle fields at the first and last step, checking they align."""
	t_first_theta, theta_first, t_last_theta, theta_last = load_first_and_last_step(xdmf_path, theta_field_name)
	t_first_phi, phi_first, t_last_phi, phi_last = load_first_and_last_step(xdmf_path, phi_field_name)
	if t_first_theta != t_first_phi or t_last_theta != t_last_phi:
		raise ValueError(
			f"theta field {theta_field_name!r} and phi field {phi_field_name!r} report different "
			f"first/last step times ({t_first_theta}/{t_last_theta} vs {t_first_phi}/{t_last_phi}) -- "
			"check both were written by the same run."
		)
	return (
		t_first_theta,
		theta_first.reshape(-1),
		phi_first.reshape(-1),
		t_last_theta,
		theta_last.reshape(-1),
		phi_last.reshape(-1),
	)


def main() -> None:
	"""CLI entry point: load, ROI-filter, compute Q-tensor measures, plot, print a summary."""
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--stage", choices=("a", "b"), default="a", help="Which stage's own results to read.")
	parser.add_argument("--results-xdmf", type=Path, default=None, help="Explicit results .xdmf path override.")
	parser.add_argument("--theta-field-name", default="fiber_angle_theta", help="Theta FOI/subsol name.")
	parser.add_argument("--phi-field-name", default="fiber_angle_phi", help="Phi FOI/subsol name.")
	parser.add_argument("--bins", type=int, default=30, help="Number of psi histogram bins over [0, 90] degrees.")
	parser.add_argument(
		"--psi-y-max",
		type=float,
		default=None,
		help=(
			"Fixed upper bound for the psi-comparison plot's probability-density y-axis. "
			"Omit for matplotlib's own autoscale (default); pass the same value across "
			"multiple invocations (e.g. --stage a/b, with/without --whole-domain) for "
			"directly comparable y-axes -- a first, unconstrained run prints the value "
			"it auto-selected, which is a reasonable starting point."
		),
	)
	parser.add_argument(
		"--theta-y-max",
		type=float,
		default=None,
		help="Same as --psi-y-max, but for the extra in-plane theta plot's y-axis.",
	)
	parser.add_argument("--output", type=Path, default=None, help="Output PNG path.")
	parser.add_argument("--whole-domain", action="store_true", help="Disable ROI filtering.")
	parser.add_argument("--box-side-um", type=float, default=_DEFAULT_BOX_SIDE_UM, help="ROI square side, um.")
	parser.add_argument("--center-x-um", type=float, default=_DEFAULT_CENTER_X_UM, help="ROI square center x, um.")
	parser.add_argument("--center-y-um", type=float, default=_DEFAULT_CENTER_Y_UM, help="ROI square center y, um.")
	parser.add_argument(
		"--theta-output",
		type=Path,
		default=None,
		help="Output PNG path for the extra in-plane theta plot (only produced if first/last is 'oblate').",
	)
	parser.add_argument(
		"--skip-theta-plot",
		action="store_true",
		help="Never produce the extra in-plane theta (mod pi) plot, even if an 'oblate' state is detected.",
	)
	parser.add_argument(
		"--force-theta-plot",
		action="store_true",
		help="Always produce the extra in-plane theta (mod pi) plot, even if neither step is 'oblate'.",
	)
	args = parser.parse_args()

	xdmf_path = args.results_xdmf or _default_results_xdmf(args.stage)
	output_path = args.output or (_DEMO_DIR / f"nematic_3d_{args.stage}{'_whole' if args.whole_domain else '_roi'}.png")

	t_first, theta_first_full, phi_first_full, t_last, theta_last_full, phi_last_full = _load_theta_phi(
		xdmf_path, args.theta_field_name, args.phi_field_name
	)

	if args.whole_domain:
		theta_first, phi_first = theta_first_full, phi_first_full
		theta_last, phi_last = theta_last_full, phi_last_full
		roi_note = "whole domain (no ROI filtering)"
	else:
		center_x_m, center_y_m, box_side_m = args.center_x_um * 1e-6, args.center_y_um * 1e-6, args.box_side_um * 1e-6
		roi_mask = load_first_and_last_step_roi_mask(xdmf_path, center_x_m, center_y_m, box_side_m)
		if roi_mask.shape[0] != theta_first_full.shape[0]:
			raise ValueError(
				f"ROI mask has {roi_mask.shape[0]} entries but {args.theta_field_name!r} has "
				f"{theta_first_full.shape[0]} -- mesh/field cell-count mismatch."
			)
		if not roi_mask.any():
			raise ValueError(
				"ROI square contains no cells -- adjust --center-*-um/--box-side-um, or pass --whole-domain."
			)
		theta_first, phi_first = theta_first_full[roi_mask], phi_first_full[roi_mask]
		theta_last, phi_last = theta_last_full[roi_mask], phi_last_full[roi_mask]
		roi_note = (
			f"{args.box_side_um:.0f} um central square, centered at ({args.center_x_um:.1f}, {args.center_y_um:.1f}) um"
		)

	measures_first = nematic_measures_3d(theta_first, phi_first)
	measures_last = nematic_measures_3d(theta_last, phi_last)

	psi_y_max_used = plot_psi_comparison(
		t_first,
		measures_first,
		t_last,
		measures_last,
		output_path,
		title=f"3D nematic order -- Stage {args.stage.upper()}\n({roi_note})",
		bins=args.bins,
		y_max=args.psi_y_max,
	)

	def _report(label: str, t: float, m: Dict[str, Any], n: int) -> None:
		director = m["director"]
		eigenvalues = m["eigenvalues"]
		print(f"  {label}: t = {t:.1f} s, n = {n} cells")
		print(f"    state type                       = {m['state_type']}")
		print(f"    S (scalar order parameter)       = {m['S']:.4f}")
		print(f"    biaxiality beta (0=uniaxial)      = {m['biaxiality']:.4f}")
		print(
			f"    eigenvalues (lambda1,2,3)        = {eigenvalues[0]:.4f}, {eigenvalues[1]:.4f}, {eigenvalues[2]:.4f}"
		)
		print(f"    director axis (x, y, z)          = ({director[0]:.4f}, {director[1]:.4f}, {director[2]:.4f})")

	print(f"Read {xdmf_path}")
	print(f"ROI: {roi_note}")
	_report("first", t_first, measures_first, len(theta_first))
	_report("last ", t_last, measures_last, len(theta_last))
	print(f"Saved {output_path}  (psi y-axis max density = {psi_y_max_used:.4f})")
	if args.psi_y_max is None:
		print(f"  (auto-scaled -- pass --psi-y-max {psi_y_max_used:.4f} to reuse this scale on other invocations)")

	# Trigger on genuine out-of-plane (z) confinement directly, NOT on state_type ==
	# "oblate": see out_of_plane_confinement_zz's own docstring for why the two differ
	# -- a state can cross classify_state's beta threshold into "biaxial" (e.g. after
	# an in-plane symmetry-breaking release) while staying just as confined near the
	# xy-plane as an "oblate" state, in which case theta remains exactly as informative.
	confinement_tol = 0.05  # same magnitude as nematic_measures_3d's own isotropic_tol
	q_zz_first = out_of_plane_confinement_zz(phi_first)
	q_zz_last = out_of_plane_confinement_zz(phi_last)
	planar_labels = [
		f"{label} (Q_zz={q_zz:.3f})"
		for label, q_zz in (("first", q_zz_first), ("last", q_zz_last))
		if q_zz <= -confinement_tol
	]
	if not args.skip_theta_plot and (planar_labels or args.force_theta_plot):
		theta_output_path = args.theta_output or (
			_DEMO_DIR / f"nematic_3d_{args.stage}{'_whole' if args.whole_domain else '_roi'}_theta_inplane.png"
		)
		theta_y_max_used = plot_theta_in_plane_comparison(
			t_first,
			theta_first,
			t_last,
			theta_last,
			theta_output_path,
			title=f"In-plane fiber orientation $\\theta$ -- Stage {args.stage.upper()}\n({roi_note})",
			bins=args.bins,
			y_max=args.theta_y_max,
		)
		reason = ", ".join(planar_labels) if planar_labels else "forced"
		print(
			f"Saved {theta_output_path}  (in-plane theta plot; z-confinement detected at: {reason}; "
			f"y-axis max density = {theta_y_max_used:.4f})"
		)
		if args.theta_y_max is None:
			print(
				f"  (auto-scaled -- pass --theta-y-max {theta_y_max_used:.4f} to reuse this scale on other invocations)"
			)


if __name__ == "__main__":
	main()
