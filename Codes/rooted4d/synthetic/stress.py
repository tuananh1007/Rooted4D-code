r"""Stress variants of stored benchmark samples (E123).

Pre-registered in ``Docs/E123_STRESS_TEST_PROTOCOL_2026-12-23.md``. A stored
sample's true motion is a truncated Fourier series of the order the solver
fits, and its point noise is independent between points. A variant keeps the
sample's anatomy, spatial motion patterns, session field, pose, timing, missing
points and held-out masks, and changes one or both of:

``motion="spline"``
    Each spatial motion pattern keeps its amplitude but follows a periodic
    cubic B-spline time course (``families.periodic_bspline_basis``) with
    random control values instead of a cosine or sine. Part of that time
    course lies outside every Fourier order the solver fits.

``noise="correlated"``
    Spatially correlated point noise (``families.correlated_vertex_noise``)
    with the stored noise's standard deviation, instead of independent noise.

``motion="fourier", noise="independent"`` returns the stored observations
unchanged, bit for bit. With ``heldout="truth"`` the held-out observations are
replaced by their noise-free values, so held-out error measures distance to
the true surface; the visible evidence, and therefore every fit, is the same.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rooted4d.geometry.rigid import RigidTransform
from rooted4d.motion import periodic_basis
from rooted4d.synthetic.benchmark import session_residual
from rooted4d.synthetic.families import correlated_vertex_noise, periodic_bspline_basis

MOTIONS = ("fourier", "spline")
NOISES = ("independent", "correlated")
HELDOUT = ("noisy", "truth")
#: Phases at which a time course's mean, size and Fourier content are measured.
DENSE = np.linspace(0.0, 1.0, 512, endpoint=False)
#: Seed streams, so that a cell's motion and noise do not depend on the other factor.
_STREAMS = {"controls": 1, "cmr_noise": 2, "tee_noise": 3}
_IMAGE_ARRAYS = ("cmr_surface_likelihood", "tee_surface_likelihood")


def _rng(data: dict[str, Any], stream: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(data["seed__sample"]), 123, _STREAMS[stream]]))


def spline_controls(data: dict[str, Any], n_control: int) -> np.ndarray:
    """Control values of one time course per stored motion pattern, shape (patterns, n_control)."""

    patterns = len(np.asarray(data["motion_coefficients"]))
    return _rng(data, "controls").normal(size=(patterns, n_control))


def evaluate_loadings(controls: np.ndarray, phases: np.ndarray) -> np.ndarray:
    r"""The spline time courses at ``phases``, shape (..., patterns).

    Each is centered over the cycle and scaled to the root-mean-square size of
    a cosine, :math:`1/\sqrt2`, so a pattern moves as far as it does in the
    stored sample.
    """

    controls = np.asarray(controls, dtype=np.float64)
    n_control = controls.shape[1]
    dense = periodic_bspline_basis(DENSE, n_control) @ controls.T
    mean = dense.mean(axis=0)
    size = np.sqrt(((dense - mean) ** 2).mean(axis=0))
    values = periodic_bspline_basis(np.asarray(phases, dtype=np.float64), n_control) @ controls.T
    return (values - mean) / (size * np.sqrt(2.0))


def displacement(data: dict[str, Any], phases: np.ndarray, motion: str, controls: np.ndarray | None = None) -> np.ndarray:
    """Session-free displacement of every physical vertex at ``phases``, shape (..., vertices, 3)."""

    patterns = np.asarray(data["motion_coefficients"], dtype=np.float64)
    if motion == "fourier":
        loadings = periodic_basis(np.asarray(phases, dtype=np.float64), len(patterns) // 2)
    elif motion == "spline":
        if controls is None:
            raise ValueError("spline motion needs its control values")
        loadings = evaluate_loadings(controls, phases)
    else:
        raise ValueError(f"unknown motion: {motion}")
    return np.einsum("...j,jvc->...vc", loadings, patterns)


def clean_observations(data: dict[str, Any], motion: str, controls: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Noise-free CMR and TEE points at the stored vertices, by the generator's own formula."""

    base = np.asarray(data["template_vertices"], dtype=np.float64)
    static = np.asarray(data["session_static"], dtype=np.float64)
    dynamic = np.asarray(data["session_dynamic"], dtype=np.float64)
    cmr_phases = np.asarray(data["cmr_times"], dtype=np.float64)
    tee_phases = np.asarray(data["tee_true_phases"], dtype=np.float64)
    cmr = base + displacement(data, cmr_phases, motion, controls) - 0.5 * session_residual(cmr_phases, static, dynamic)
    tee = base + displacement(data, tee_phases, motion, controls) + 0.5 * session_residual(tee_phases, static, dynamic)
    pose = RigidTransform(np.asarray(data["pose_rotation"]), np.asarray(data["pose_translation"]))
    return (cmr[:, np.asarray(data["cmr_indices"])],
            pose.apply(tee[:, np.asarray(data["tee_indices"])]))


def outside_order(data: dict[str, Any], motion: str, controls: np.ndarray | None, order: int) -> dict[str, float]:
    """How much of the true motion no Fourier series of ``order`` represents.

    ``rms_mm`` is the root-mean-square displacement over the cycle and the
    vertices, ``outside_rms_mm`` that of its part outside the order, and
    ``outside_energy_share`` the ratio of their squares.
    """

    field = displacement(data, DENSE, motion, controls)
    field = field - field.mean(axis=0)
    design = np.concatenate([np.ones((len(DENSE), 1)), periodic_basis(DENSE, order)], axis=1)
    flat = field.reshape(len(DENSE), -1)
    residual = flat - design @ np.linalg.lstsq(design, flat, rcond=None)[0]
    total = float((flat ** 2).sum())
    outside = float((residual ** 2).sum())
    per_point = len(DENSE) * field.shape[1]
    return {"rms_mm": float(np.sqrt(total / per_point)),
            "outside_rms_mm": float(np.sqrt(outside / per_point)),
            "outside_energy_share": outside / total if total > 0 else 0.0}


def stress_variant(
    data: dict[str, Any],
    *,
    motion: str,
    noise: str,
    heldout: str = "noisy",
    n_control: int = 12,
    correlation_mm: float = 12.0,
    cmr_noise_mm: float = 0.35,
    tee_noise_mm: float = 0.45,
    fitted_order: int = 3,
) -> tuple[dict[str, Any], dict[str, float]]:
    """One variant of a stored sample, and what was done to it."""

    if motion not in MOTIONS or noise not in NOISES or heldout not in HELDOUT:
        raise ValueError(f"unknown variant: {motion}, {noise}, {heldout}")
    from rooted4d.experiments.benchmark_eval import heldout_partition

    stored_cmr = np.asarray(data["cmr_points"], dtype=np.float64)
    stored_tee = np.asarray(data["tee_points"], dtype=np.float64)
    fourier_cmr, fourier_tee = clean_observations(data, "fourier")
    stored_noise = (stored_cmr - fourier_cmr, stored_tee - fourier_tee)

    controls = spline_controls(data, n_control) if motion == "spline" else None
    clean_cmr, clean_tee = (fourier_cmr, fourier_tee) if motion == "fourier" else clean_observations(data, motion, controls)

    if noise == "independent":
        cmr_noise, tee_noise = stored_noise
    else:
        base = np.asarray(data["template_vertices"], dtype=np.float64)
        cmr_noise = correlated_vertex_noise(
            base, (len(stored_cmr), len(base), 3), cmr_noise_mm, correlation_mm,
            _rng(data, "cmr_noise"))[:, np.asarray(data["cmr_indices"])]
        tee_noise = correlated_vertex_noise(
            base, (len(stored_tee), len(base), 3), tee_noise_mm, correlation_mm,
            _rng(data, "tee_noise"))[:, np.asarray(data["tee_indices"])]

    if motion == "fourier" and noise == "independent":
        cmr_points, tee_points = stored_cmr.copy(), stored_tee.copy()
    else:
        cmr_points, tee_points = clean_cmr + cmr_noise, clean_tee + tee_noise

    if heldout == "truth":
        hidden_frames, _, hidden_tee, _ = heldout_partition(data)
        cmr_points[hidden_frames] = clean_cmr[hidden_frames]
        columns = np.isin(np.asarray(data["tee_indices"]), hidden_tee)
        tee_points[:, columns] = clean_tee[:, columns]

    out = {name: np.array(value) for name, value in data.items() if name not in _IMAGE_ARRAYS}
    out["cmr_points"], out["tee_points"] = cmr_points, tee_points
    out["stress__motion"] = np.array(motion)
    out["stress__noise"] = np.array(noise)
    out["stress__heldout"] = np.array(heldout)
    if controls is not None:
        out["stress__spline_controls"] = controls

    record = outside_order(data, motion, controls, fitted_order)
    record.update({
        "stored_cmr_noise_ratio": float(stored_noise[0].std() / cmr_noise_mm),
        "stored_tee_noise_ratio": float(stored_noise[1].std() / tee_noise_mm),
        "cmr_noise_std_mm": float(cmr_noise.std()),
        "tee_noise_std_mm": float(tee_noise.std()),
    })
    return out, record
