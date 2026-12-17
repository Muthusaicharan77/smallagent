"""Synthetic task generation and trace acceptance against the real tau2 environments."""
import importlib.util
import json
import unittest

HAS_TAU2 = importlib.util.find_spec("tau2") is not None
DOMAINS = ("airline", "retail", "telecom")
READ = {"airline": ("get_reservation_details", "reservation_id"), "retail": ("get_order_details", "order_id"),
        "telecom": ("get_customer_by_id", "customer_id")}


def scripted(task, domain, *, args=None, confirm="Yes, please go ahead.", read_args=None, writes=1, name=None, authenticate=True):
    """A finished conversation: greet, ask, look up, propose, confirm, write, close."""
    from smallagent.synth import new_environment
    from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage

    env = new_environment(domain, task)
    gold = task.evaluation_criteria.actions[0]
    tool, key = READ[domain]
    msgs = [AssistantMessage(role="assistant", content="Hi! How can I help you today?"),
            UserMessage(role="user", content="I need help with my account.")]

    def call(i, fn, arguments):
        tc = ToolCall(id=f"c{i}", name=fn, arguments=arguments, requestor="assistant")
        msgs.append(AssistantMessage(role="assistant", content=None, tool_calls=[tc]))
        msgs.append(env.get_response(tc))

    if domain == "retail" and authenticate:
        user = next(iter(task.initial_state.initialization_data.agent_data["users"].values()))
        call("auth", "find_user_id_by_email", {"email": user["email"]})
    call(0, tool, read_args or {key: gold.arguments[key]})
    msgs.append(AssistantMessage(role="assistant", content="I will make this change. Do you confirm (yes/no)?"))
    msgs.append(UserMessage(role="user", content=confirm))
    for i in range(writes):
        call(i + 1, name or gold.name, args or gold.arguments)
    msgs.append(AssistantMessage(role="assistant", content="It is done. Anything else?"))
    msgs.append(UserMessage(role="user", content="No, thanks. ###STOP###"))
    return msgs


@unittest.skipUnless(HAS_TAU2, "tau2-bench is installed only on Kaggle/Colab")
class SyntheticTaskTest(unittest.TestCase):
    def test_oracle_and_noop(self):
        from smallagent.synth import check_task, make_tasks
        for d in DOMAINS:
            for split, seed in (("train", 31), ("holdout", 47)):
                for t in make_tasks(d, seed, 6, split):
                    with self.subTest(d, task=t.id):
                        self.assertEqual(check_task(d, t), {"oracle": 1.0, "noop": 0.0})

    def test_deterministic_prefix_stable_and_split_disjoint(self):
        from smallagent.synth import check_split_overlap, make_tasks, scenario_hash
        for d in DOMAINS:
            a, b = make_tasks(d, 31, 40, "train"), make_tasks(d, 47, 40, "holdout")
            self.assertEqual([t.model_dump() for t in a[:15]], [t.model_dump() for t in make_tasks(d, 31, 15, "train")])
            self.assertEqual(len({scenario_hash(t) for t in a + b}), 80)
            check_split_overlap(a, b)

    def test_split_overlap(self):
        from smallagent.synth import check_split_overlap, make_tasks
        a, b = make_tasks("retail", 31, 4, "train"), make_tasks("retail", 47, 4, "holdout")
        with self.assertRaises(ValueError):
            check_split_overlap(a, b + [a[2]])

    def test_synthetic_isolation(self):
        """Fresh IDs never collide with benchmark records or official task IDs; all data is linked."""
        from smallagent.bench import benchmark_fingerprints
        from smallagent.synth import fixture_ids, make_tasks, new_environment
        official = benchmark_fingerprints()
        for d in DOMAINS:
            base = json.dumps(new_environment(d).tools.db.model_dump(mode="json"))
            for t in make_tasks(d, 31, 10, "train"):
                own = fixture_ids(d, t)
                self.assertTrue(own)
                for i in own:
                    self.assertNotIn(f'"{i}"', base)
                    self.assertNotIn(i, official)

    def test_request_styles_alternate(self):
        from smallagent.synth import make_tasks
        for d in DOMAINS:
            tasks = make_tasks(d, 31, 4, "train")
            hidden = ["only when the agent asks" in t.user_scenario.instructions.task_instructions for t in tasks]
            self.assertEqual(hidden, [False, True, False, True])


@unittest.skipUnless(HAS_TAU2, "tau2-bench is installed only on Kaggle/Colab")
class AcceptanceTest(unittest.TestCase):
    def judge(self, d, msgs, task, reward=1.0, other=None):
        from smallagent.synth import judge_trace
        return judge_trace(d, task, msgs, reward)

    def task(self, d, i=0):
        from smallagent.synth import make_tasks
        return make_tasks(d, 31, i + 1, "train")[i]

    def test_good_trace_accepted(self):
        from smallagent.synth import new_environment
        for d in DOMAINS:
            t = self.task(d)
            row, reason = self.judge(d, scripted(t, d), t)
            self.assertIsNone(reason)
            self.assertEqual((row["source"], row["domain"], row["id"]), ("teacher", d, t.id))
            self.assertNotEqual(row["initial_hash"], row["final_hash"])
            self.assertEqual(row["messages"][0]["role"], "system")
            self.assertIn(new_environment(d).get_policy()[:200], row["messages"][0]["content"])
            self.assertEqual(row["messages"][-1]["content"], "It is done. Anything else?")
            self.assertNotIn("###STOP###", json.dumps(row["messages"]))
            self.assertEqual(len(row["tools"]), len(new_environment(d).get_tools()))

    def test_execution_rejection(self):
        for d in DOMAINS:
            t, stranger = self.task(d), self.task(d, 1)
            key = READ[d][1]
            foreign = {key: stranger.evaluation_criteria.actions[0].arguments[key]}
            gold = t.evaluation_criteria.actions[0].arguments
            wrong = {**gold, key: "__import__('os').getcwd()"}
            cases = {
                "cross_customer_lookup": scripted(t, d, read_args=foreign),
                "no_confirmation": scripted(t, d, confirm="What does that cost?"),
                "write_mismatch": scripted(t, d, args=wrong),
                "repeated_write": scripted(t, d, writes=2),
            }
            for expected, msgs in cases.items():
                with self.subTest(d, case=expected):
                    row, reason = self.judge(d, msgs, t)
                    self.assertIsNone(row)
                    self.assertEqual(reason, "write_mismatch" if expected == "repeated_write" else expected)
            self.assertEqual(self.judge(d, scripted(t, d), t, reward=0.0)[1], "reward")
            self.assertEqual(self.judge(d, scripted(t, d)[:5], t)[1], "write_mismatch")

    def test_retail_needs_authentication(self):
        t = self.task("retail")
        self.assertEqual(self.judge("retail", scripted(t, "retail", authenticate=False), t)[1], "not_authenticated")

    def test_negated_confirmation_rejected(self):
        t = self.task("retail")
        for text in ("No, do not cancel it yet.", "Yes, but wait, don't do it."):
            self.assertEqual(self.judge("retail", scripted(t, "retail", confirm=text), t)[1], "no_confirmation")


@unittest.skipUnless(HAS_TAU2, "tau2-bench is installed only on Kaggle/Colab")
class RunnerTest(unittest.TestCase):
    def test_saved_simulation_becomes_training_row(self):
        import sys
        import types
        from unittest import mock

        from smallagent import bench, synth, teacher
        from smallagent.cli import load_study
        from tau2.data_model.simulation import SimulationRun
        from tests.test_data import CharTokenizer

        study = load_study()
        study["data"]["teacher_max_tokens"] = 10**6  # the stub tokenizer counts characters
        fake = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: CharTokenizer()))
        real_make = synth.make_tasks
        confirm, hints = {"text": "Yes, please."}, []

        def rollout(domain, task, arm, lang, seed, simulator, guidance=None):
            hints.append(guidance)
            self.assertEqual((arm, lang, simulator), ("teacher", "en", "qwen3-4b-trace-nf4"))
            sim = SimulationRun(id="s", task_id=task.id, start_time="0", end_time="1", duration=1.0,
                                termination_reason="user_stop", messages=scripted(task, domain, confirm=confirm["text"]))
            return {"status": "ok", "reward": 1.0, "termination": "user_stop", "wall_s": 2.0, "agent_calls": 4,
                    "user_calls": 3, "simulation": json.loads(json.dumps(sim.model_dump(mode="json")))}

        with mock.patch.dict(sys.modules, {"transformers": fake}), mock.patch.object(bench, "rollout", rollout), \
                mock.patch.object(synth, "make_tasks", lambda d, seed, n, split: real_make(d, seed, 2, split)):
            run_one = teacher.make_runner(study)
            good = run_one("retail", "train", 0, 37)
            confirm["text"] = "How much is it?"
            bad = run_one("airline", "holdout", 1, 41)
            confirm["text"] = "Yes, please."
            guided = teacher.make_runner(study, guided=True)("retail", "train", 1, 37)
        self.assertTrue(good["accepted"], good["reason"])
        self.assertEqual((good["row"]["split"], good["row"]["checks"]["trace_seed"]), ("train", 37))
        self.assertGreater(good["row"]["checks"]["tokens"], 0)
        self.assertEqual((bad["accepted"], bad["reason"], bad["row"]), (False, "no_confirmation", None))
        self.assertEqual(bad["dialogue"][1]["role"], "user")
        json.dumps([good, bad])
        self.assertEqual(hints, [None, None, teacher.GUIDANCE])
        self.assertTrue(guided["accepted"] and guided["row"]["checks"]["guided"])
        self.assertNotIn("Never build an ID", json.dumps(guided["row"]))


if __name__ == "__main__":
    unittest.main()
