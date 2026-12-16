"""Pure-logic tests that run on the Pi without the harness, CUDA or model weights."""
import unittest

from smallagent.report import pass_at_k, replay_results, task_pass_at_k


class PassAtKTest(unittest.TestCase):
    def test_pass_k(self):
        o = [1, 0, 1, 0]
        self.assertAlmostEqual(pass_at_k(o, 1), 0.5)
        self.assertAlmostEqual(pass_at_k(o, 2), 1 / 6)
        self.assertEqual(pass_at_k(o, 3), 0.0)
        self.assertEqual(pass_at_k(o, 4), 0.0)

    def test_missing_trial(self):
        with self.assertRaises(ValueError):
            task_pass_at_k({"t1": [1, 0, 1]}, k=1, n=4)


class ReplayTest(unittest.TestCase):
    def test_replay_counts(self):
        sims = [{"task_id": t, "trial": i, "reward_info": {"reward": r}}
                for t, rs in (("a", [1.0, 1.0]), ("b", [0.0, 1.0])) for i, r in enumerate(rs)]
        out = replay_results({"simulations": sims}, n=2)
        self.assertEqual(out["tasks"], 2)
        self.assertEqual(out["episodes"], 4)
        self.assertAlmostEqual(out["pass"]["1"], 0.75)
        self.assertAlmostEqual(out["pass"]["2"], 0.5)

    def test_replay_missing_reward_counts_as_failure(self):
        sims = [{"task_id": "a", "trial": 0, "reward_info": None},
                {"task_id": "a", "trial": 1, "reward_info": {"reward": 1.0}}]
        self.assertAlmostEqual(replay_results({"simulations": sims}, n=2)["pass"]["1"], 0.5)


class StudyConfigTest(unittest.TestCase):
    def test_study_config_pins(self):
        from smallagent.cli import load_study
        st = load_study()
        self.assertEqual(st["arms"], ["base", "teacher-only", "mixed", "teacher", "hosted"])
        self.assertEqual(st["caps"], {"train_tokens": 4096, "inference_tokens": 16384,
                                      "gen_tokens": 384, "harness_steps": 50,
                                      "consecutive_tool_errors": 10, "batch_wall_hours": 9})
        self.assertEqual(st["eval"]["seeds"], [17, 29, 43])
        self.assertEqual(st["eval"]["panel_per_domain"], 6)
        self.assertEqual(st["revisions"]["tau2"], "f8de30c298689cbe0117d76a378e7315a17e5bd8")


class CliTest(unittest.TestCase):
    def test_selftest_stage_parses(self):
        from smallagent.cli import build_parser
        self.assertEqual(build_parser().parse_args(["selftest"]).stage, "selftest")

    def test_doctor_copies_locks(self):
        import tempfile
        from pathlib import Path
        from smallagent.remote import copy_locks
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
            Path(src, "gpu.lock").write_text("a")
            Path(src, "export.lock").write_text("b")
            Path(src, "gpu.in").write_text("c")
            self.assertEqual(copy_locks(Path(src), Path(dst)), ["export.lock", "gpu.lock"])
            self.assertEqual(Path(dst, "locks", "gpu.lock").read_text(), "a")


if __name__ == "__main__":
    unittest.main()
