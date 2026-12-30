"""Unit tests for PetroCalc solvers, dataset generation, and scoring (stdlib unittest)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from petrocalc import solvers
from petrocalc.generator import build_benchmark
from petrocalc.report import score_run_dir
from petrocalc.scoring import extract_final_answer, grade_response


class TestSolvers(unittest.TestCase):
    def test_hydrostatic_pressure(self) -> None:
        self.assertAlmostEqual(solvers.hydrostatic_pressure(10.0, 10000.0), 5200.0, places=3)

    def test_ecd_and_kill_mw(self) -> None:
        self.assertAlmostEqual(solvers.ecd_ppg(10.0, 260.0, 10000.0), 10.5, places=3)
        self.assertAlmostEqual(solvers.kill_mud_weight(10.0, 520.0, 10000.0), 11.0, places=3)

    def test_ooip_volumetric(self) -> None:
        # 640 ac * 30 ft * 0.20 * (1 - 0.25) / 1.25 * 7758 = 17,874,432 STB
        res = solvers.ooip_volumetric(640, 30, 0.20, 0.25, 1.25)
        self.assertAlmostEqual(res, 17_874_432.0, places=0)

    def test_archie_water_saturation(self) -> None:
        sw = solvers.archie_water_saturation(1.0, 0.05, 0.20, 20.0, m=2.0, n=2.0)
        self.assertAlmostEqual(sw, 0.25, places=4)

    def test_vogel_endpoints(self) -> None:
        self.assertAlmostEqual(solvers.vogel_oil_rate(1500.0, 2500.0, 0.0), 1500.0, places=4)
        self.assertAlmostEqual(solvers.vogel_oil_rate(1500.0, 2500.0, 2500.0), 0.0, places=4)

    def test_real_gas_density(self) -> None:
        rho = solvers.real_gas_density(2000.0, 20.0, 0.9, 140.33)
        self.assertAlmostEqual(rho, 40000.0 / (0.9 * 10.7316 * 600.0), places=4)

    def test_standing_bubble_point_positive(self) -> None:
        pb = solvers.standing_bubble_point(550.0, 0.72, 180.0, 36.0)
        self.assertTrue(1500.0 < pb < 3500.0)

    def test_annular_velocity(self) -> None:
        v = solvers.annular_velocity_fpm(400.0, 8.5, 5.0)
        self.assertAlmostEqual(v, 24.51 * 400.0 / (72.25 - 25.0), places=3)

    def test_mdh_permeability(self) -> None:
        k = solvers.mdh_permeability(500.0, 1.2, 1.0, -50.0, 40.0)
        self.assertAlmostEqual(k, 48.78, places=2)

    def test_erosional_velocity(self) -> None:
        self.assertAlmostEqual(solvers.erosional_velocity_fps(100.0, 25.0), 20.0, places=4)

    def test_radius_of_investigation(self) -> None:
        ri = solvers.radius_of_investigation_ft(50.0, 24.0, 0.2, 1.0, 1.5e-5)
        self.assertAlmostEqual(ri, math.sqrt(1200.0 / (948.0 * 0.2 * 1.5e-5)), places=3)


class TestDatasetAndScoring(unittest.TestCase):
    def test_benchmark_size_and_determinism(self) -> None:
        ds1 = build_benchmark(seed=12345, per_domain=20)
        ds2 = build_benchmark(seed=12345, per_domain=20)
        self.assertEqual(len(ds1), 120)
        self.assertEqual(ds1, ds2)
        domains = {row["domain"] for row in ds1}
        self.assertEqual(domains, {"reservoir", "petrophysics", "drilling", "production", "well_testing", "pvt"})

    def test_all_reference_answers_grade_correct(self) -> None:
        ds = build_benchmark()
        for problem in ds:
            reply = f"Working through steps...\nFinal answer: {problem['answer']} {problem['unit']}"
            res = grade_response(problem, reply)
            self.assertTrue(res.correct, msg=f"Failed self-grade on {problem['id']}: {res}")

    def test_extract_and_trap_detection(self) -> None:
        parsed = extract_final_answer("Step 1...\nFinal answer: 5,197.92 psi")
        self.assertAlmostEqual(parsed.value or 0.0, 5197.92, places=2)
        self.assertEqual(parsed.unit, "psi")

        problem = {
            "id": "DRL-TEST",
            "answer": 5200.0,
            "unit": "psi",
            "rel_tol": 0.02,
            "abs_tol": 1.0,
            "traps": [{"label": "used_md_instead_of_tvd", "value": 6240.0}],
        }
        res_trap = grade_response(problem, "Final answer: 6240 psi")
        self.assertEqual(res_trap.error_label, "known_trap")
        self.assertEqual(res_trap.trap_label, "used_md_instead_of_tvd")

        res_scale = grade_response(problem, "Final answer: 520 psi")
        self.assertEqual(res_scale.error_label, "scale_error")

        res_missing = grade_response(problem, "I am not sure about this calculation.")
        self.assertEqual(res_missing.error_label, "no_answer")

    def test_report_pipeline(self) -> None:
        import json

        ds = build_benchmark(per_domain=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_path = root / "bench.jsonl"
            raw_dir = root / "raw"
            out_dir = root / "report"
            raw_dir.mkdir()
            with ds_path.open("w", encoding="utf-8") as fh:
                for row in ds:
                    fh.write(json.dumps(row) + "\n")
            with (raw_dir / "mock_model.jsonl").open("w", encoding="utf-8") as fh:
                for row in ds:
                    fh.write(json.dumps({
                        "id": row["id"],
                        "model": "mock-model",
                        "response": f"Final answer: {row['answer']} {row['unit']}",
                    }) + "\n")
            summary = score_run_dir(ds_path, raw_dir, out_dir)
            self.assertEqual(summary["models"]["mock-model"]["accuracy"], 1.0)
            self.assertTrue((out_dir / "metrics.json").exists())
            self.assertTrue((out_dir / "graded.csv").exists())
            self.assertTrue((out_dir / "report.md").exists())


if __name__ == "__main__":
    unittest.main()
