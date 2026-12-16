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


class QwenOutputTest(unittest.TestCase):
    def test_qwen_tool_roundtrip(self):
        from smallagent.models import parse_qwen_output, to_template_messages
        out = parse_qwen_output('<tool_call>\n{"name": "get_order", "arguments": {"n": 2}}\n</tool_call>')
        self.assertIsNone(out["error"])
        self.assertEqual(len(out["tool_calls"]), 1)
        call = out["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "get_order")
        self.assertTrue(call["id"])
        history = [{"role": "assistant", "content": out["content"], "tool_calls": [call]},
                   {"role": "tool", "tool_call_id": call["id"], "content": "{\"status\": \"ok\"}"}]
        rendered = to_template_messages(history)
        args = rendered[0]["tool_calls"][0]["function"]["arguments"]
        self.assertEqual(args, {"n": 2})
        self.assertIsInstance(args["n"], int)
        self.assertEqual(rendered[0]["tool_calls"][0]["id"], call["id"])
        self.assertEqual(rendered[1]["tool_call_id"], call["id"])

    def test_malformed_batch(self):
        from smallagent.models import parse_qwen_output
        text = ('<tool_call>\n{"name": "a", "arguments": {"x": 1}}\n</tool_call>\n'
                '<tool_call>\n{"name": "b", "arguments": {"x": }\n</tool_call>')
        out = parse_qwen_output(text)
        self.assertEqual(out["error"], "bad_arguments")
        self.assertEqual(out["tool_calls"], [])

    def test_text_plus_call_parsed(self):
        from smallagent.models import parse_qwen_output
        out = parse_qwen_output('Sure.\n<think></think><tool_call>\n{"name": "find", "arguments": {}}\n</tool_call>')
        self.assertEqual(out["content"], "Sure.")
        self.assertEqual(len(out["tool_calls"]), 1)
        self.assertIsNone(out["error"])


class QuotaTest(unittest.TestCase):
    def test_quota_projection(self):
        from smallagent.report import project_quota
        q = project_quota(sim_calls=6, agent_calls=5, episodes=900, hosted_episodes=180, rpd=100)
        self.assertEqual((q["sim_requests"], q["agent_requests"]), (5400, 900))
        self.assertEqual(q["days_hosted_sim"], 76)
        self.assertEqual(q["days_local_sim"], 11)
