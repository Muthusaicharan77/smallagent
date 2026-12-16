"""Tests that need tau2-bench (and for some, CUDA). They run on Kaggle/Colab and are skipped on
the Pi, where the harness is not installed."""
import importlib.util
import unittest

HAS_TAU2 = importlib.util.find_spec("tau2") is not None


@unittest.skipUnless(HAS_TAU2, "tau2-bench is installed only on Kaggle/Colab")
class TaskLoadingTest(unittest.TestCase):
    def test_task_counts(self):
        from smallagent.bench import load_tasks

        self.assertEqual([len(load_tasks(d)) for d in ("airline", "retail", "telecom")], [50, 114, 114])

    def test_default_reward_basis(self):
        from smallagent.bench import load_tasks

        t = {x.id: x for x in load_tasks("airline")}["0"]
        self.assertEqual({b.value for b in t.evaluation_criteria.reward_basis}, {"DB", "COMMUNICATE"})


if __name__ == "__main__":
    unittest.main()
