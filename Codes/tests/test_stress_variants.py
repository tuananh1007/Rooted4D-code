"""E123: stress variants keep a stored sample and change only motion form or noise."""

import unittest

import numpy as np

from rooted4d.experiments.benchmark_eval import heldout_partition
from rooted4d.synthetic import stress
from rooted4d.synthetic.benchmark import generate_case


def _sample(seed=3):
    case = generate_case(seed=seed, n_annulus=24, cmr_dropout_fraction=0.1)
    return {"template_vertices": case.template_vertices, "motion_coefficients": case.motion_coefficients,
            "session_static": case.session_static, "session_dynamic": case.session_dynamic,
            "cmr_times": case.cmr_times, "cmr_indices": case.cmr_indices, "cmr_points": case.cmr_points,
            "tee_times": case.tee_times, "tee_true_phases": case.tee_true_phases,
            "tee_indices": case.tee_indices, "tee_points": case.tee_points,
            "pose_rotation": case.pose_rotation, "pose_translation": case.pose_translation,
            "seed__sample": np.uint64(5646221795122144777),
            "cmr_surface_likelihood": np.zeros((2, 2), dtype=np.float32)}


class StressVariantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _sample()

    def test_the_baseline_cell_is_the_stored_sample(self):
        variant, record = stress.stress_variant(self.data, motion="fourier", noise="independent")
        self.assertTrue(np.array_equal(variant["cmr_points"], self.data["cmr_points"]))
        self.assertTrue(np.array_equal(variant["tee_points"], self.data["tee_points"]))
        self.assertLess(record["outside_energy_share"], 1e-20)
        # The generator's formula is reproduced: what is left is the stored noise.
        self.assertAlmostEqual(record["stored_cmr_noise_ratio"], 1.0, delta=0.05)
        self.assertAlmostEqual(record["stored_tee_noise_ratio"], 1.0, delta=0.05)
        self.assertNotIn("cmr_surface_likelihood", variant)

    def test_spline_time_courses_are_periodic_centered_and_as_large_as_a_cosine(self):
        controls = stress.spline_controls(self.data, 12)
        dense = stress.evaluate_loadings(controls, stress.DENSE)
        np.testing.assert_allclose(dense.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose((dense ** 2).mean(axis=0), 0.5, rtol=1e-12)
        np.testing.assert_allclose(stress.evaluate_loadings(controls, np.array([0.0])),
                                   stress.evaluate_loadings(controls, np.array([1.0])), atol=1e-12)

    def test_spline_motion_leaves_the_fitted_order_and_keeps_its_size(self):
        _, fourier = stress.stress_variant(self.data, motion="fourier", noise="independent")
        _, spline = stress.stress_variant(self.data, motion="spline", noise="independent")
        self.assertGreater(spline["outside_energy_share"], 0.01)
        self.assertAlmostEqual(spline["rms_mm"], fourier["rms_mm"], delta=0.25 * fourier["rms_mm"])

    def test_spline_motion_keeps_the_stored_noise(self):
        variant, _ = stress.stress_variant(self.data, motion="spline", noise="independent")
        controls = stress.spline_controls(self.data, 12)
        clean_cmr, clean_tee = stress.clean_observations(self.data, "spline", controls)
        stored_cmr, stored_tee = stress.clean_observations(self.data, "fourier")
        np.testing.assert_allclose(variant["cmr_points"] - clean_cmr, self.data["cmr_points"] - stored_cmr, atol=1e-10)
        np.testing.assert_allclose(variant["tee_points"] - clean_tee, self.data["tee_points"] - stored_tee, atol=1e-10)

    def test_correlated_noise_has_the_stored_size_and_is_shared_by_both_motions(self):
        fourier, record = stress.stress_variant(self.data, motion="fourier", noise="correlated")
        spline, _ = stress.stress_variant(self.data, motion="spline", noise="correlated")
        self.assertAlmostEqual(record["cmr_noise_std_mm"], 0.35, delta=0.07)
        self.assertAlmostEqual(record["tee_noise_std_mm"], 0.45, delta=0.09)
        clean = stress.clean_observations(self.data, "fourier")
        controls = stress.spline_controls(self.data, 12)
        clean_spline = stress.clean_observations(self.data, "spline", controls)
        np.testing.assert_allclose(fourier["cmr_points"] - clean[0], spline["cmr_points"] - clean_spline[0], atol=1e-10)
        # Neighbouring vertices move together, unlike under independent noise.
        noise = fourier["cmr_points"] - clean[0]
        base = self.data["template_vertices"][self.data["cmr_indices"]]
        distance = np.linalg.norm(base[:, None] - base[None], axis=-1)
        near = (distance > 0) & (distance < 6.0)
        products = np.einsum("fic,fjc->ij", noise, noise) / (noise.shape[0] * 3 * 0.35 ** 2)
        self.assertGreater(products[near].mean(), 0.5)

    def test_truth_scoring_changes_only_the_held_out_observations(self):
        noisy, _ = stress.stress_variant(self.data, motion="spline", noise="correlated")
        truth, _ = stress.stress_variant(self.data, motion="spline", noise="correlated", heldout="truth")
        hidden_frames, visible_frames, hidden_tee, _ = heldout_partition(self.data)
        columns = np.isin(self.data["tee_indices"], hidden_tee)
        self.assertTrue(np.array_equal(noisy["cmr_points"][visible_frames], truth["cmr_points"][visible_frames]))
        self.assertTrue(np.array_equal(noisy["tee_points"][:, ~columns], truth["tee_points"][:, ~columns]))
        controls = stress.spline_controls(self.data, 12)
        clean_cmr, clean_tee = stress.clean_observations(self.data, "spline", controls)
        np.testing.assert_allclose(truth["cmr_points"][hidden_frames], clean_cmr[hidden_frames])
        np.testing.assert_allclose(truth["tee_points"][:, columns], clean_tee[:, columns])
        self.assertGreater(np.abs(noisy["cmr_points"][hidden_frames] - clean_cmr[hidden_frames]).max(), 0.1)


if __name__ == "__main__":
    unittest.main()
