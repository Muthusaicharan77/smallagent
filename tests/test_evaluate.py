"""The evaluation matrix (resume, retries, protocol check) and the report built from saved episodes."""
import json
import tempfile
import unittest
from pathlib import Path

PANEL = {"tasks": {"airline": ["1", "2"], "retail": ["3"]}, "seeds": [17, 29, 43], "languages": ["en", "de"],
         "simulator": "sim-a", "arms": ["base", "teacher-only"], "protocol": {"en": "pe", "de": "pd"}}


def episode(arm, lang, domain, task, seed, reward=0.0, **kw):
    return {"arm": arm, "lang": lang, "domain": domain, "task_id": task, "seed": seed, "simulator": "sim-a",
            "protocol_hash": {"en": "pe", "de": "pd"}[lang], "status": "ok", "reward": reward,
            "termination": "user_stop", "wall_s": 10.0, "agent_calls": 2, "user_calls": 2,
            "simulation": {"reward_info": {"reward": reward, "reward_breakdown": {"DB": reward}}}, **kw}


class MatrixTest(unittest.TestCase):
    def run_it(self, out, fn, **kw):
        from smallagent.evaluate import run_matrix
        return run_matrix("base", PANEL, Path(out), fn, **kw)

    def test_resume_skips_saved_and_runs_whole_seeds_first(self):
        seen = []

        def fn(domain, task, lang, seed):
            seen.append((seed, lang, domain, task))
            return episode("base", lang, domain, task, seed)
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.run_it(d, fn, limit=7), {"planned": 18, "saved": 7, "errors": 0})
            self.assertEqual([s[0] for s in seen], [17] * 6 + [29])
            (Path(d) / "runs/sim-a/base/en/airline").joinpath("x.tmp").write_text("{")  # cut-off write
            self.assertEqual(self.run_it(d, fn)["saved"], 18)
            self.assertEqual(len(seen), 18)
            self.assertEqual(len(set(seen)), 18)

    def test_transport_error_retried_once_cap_is_a_scored_failure(self):
        calls = []

        def fn(domain, task, lang, seed):
            calls.append((domain, task, lang, seed))
            if task == "1" and len([c for c in calls if c == calls[-1]]) == 1:
                return episode("base", lang, domain, task, seed, status="error", termination="error", error="boom")
            if task == "2":
                return episode("base", lang, domain, task, seed, status="error", termination="context_cap")
            return episode("base", lang, domain, task, seed, 1.0)
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.run_it(d, fn), {"planned": 18, "saved": 18, "errors": 0})
            self.assertEqual(len(calls), 18 + 6)  # only task 1 ran twice

    def test_stops_when_servers_keep_failing(self):
        fn = lambda domain, task, lang, seed: episode("base", lang, domain, task, seed, status="error",
                                                      termination="error", error="down")
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                self.run_it(d, fn)
            self.assertEqual(list(Path(d).rglob("*.json")), [])

    def test_protocol_mismatch_names_the_field(self):
        with tempfile.TemporaryDirectory() as d:
            fn = lambda domain, task, lang, seed: episode("base", lang, domain, task, seed, simulator="sim-b")
            with self.assertRaisesRegex(ValueError, "simulator"):
                self.run_it(d, fn)


class ReportTest(unittest.TestCase):
    def episodes(self):
        eps = []
        for arm in PANEL["arms"]:
            for lang in PANEL["languages"]:
                for domain, tasks in PANEL["tasks"].items():
                    for task in tasks:
                        for seed in PANEL["seeds"]:
                            win = arm == "teacher-only" and (task == "1" or (task == "3" and seed == 17))
                            eps.append(episode(arm, lang, domain, task, seed, 1.0 if win else 0.0))
        return eps

    def test_pass_rates_and_macro(self):
        from smallagent.report import summarize
        rows = {(r["arm"], r["lang"]): r for r in summarize(self.episodes(), PANEL)}
        r = rows["teacher-only", "en"]
        self.assertEqual((r["episodes"], r["complete"], r["simulator"]), (9, True, "sim-a"))
        self.assertAlmostEqual(r["pass1_airline"], 0.5)
        self.assertAlmostEqual(r["pass1_retail"], 1 / 3)
        self.assertAlmostEqual(r["pass1"], (0.5 + 1 / 3) / 2)  # domains weigh the same
        self.assertAlmostEqual(r["pass3"], 0.25)
        self.assertLessEqual(r["pass1_low"], r["pass1"])
        self.assertGreaterEqual(r["pass1_high"], r["pass1"])
        self.assertEqual(rows["base", "de"]["pass1"], 0.0)

    def test_caps_count_as_failures_and_literal_misses_are_listed(self):
        from smallagent.report import summarize
        eps = self.episodes()
        eps[0].update(termination="max_steps")
        eps[1].update(status="error", termination="context_cap", simulation=None)
        eps[2]["simulation"]["reward_info"]["reward_breakdown"] = {"DB": 1.0, "COMMUNICATE": 0.0}
        r = summarize(eps, PANEL)[0]
        self.assertEqual((r["episodes"], r["max_steps"], r["context_cap"], r["communication_only"]), (9, 1, 1, 1))

    def test_incomplete_cells_are_flagged_and_not_compared(self):
        from smallagent.report import compare, summarize
        eps = self.episodes()[1:]  # one base/en episode is missing
        rows = {(r["arm"], r["lang"]): r for r in summarize(eps, PANEL)}
        self.assertFalse(rows["base", "en"]["complete"])
        self.assertIsNone(rows["base", "en"]["pass1"])
        names = [c["name"] for c in compare(eps, PANEL)]
        self.assertNotIn("teacher-only - base (en)", names)
        self.assertIn("teacher-only - base (de)", names)

    def test_comparisons(self):
        from smallagent.report import compare
        found = {c["name"]: c for c in compare(self.episodes(), PANEL)}
        c = found["teacher-only - base (en)"]
        self.assertAlmostEqual(c["pass1_points"], 100 * (0.5 + 1 / 3) / 2)
        self.assertLess(c["low"], c["high"])
        self.assertEqual((found["teacher-only: de - en"]["pass1_points"], found["teacher-only: de - en"]["low"]), (0, 0))

    def test_mixed_simulators_and_duplicates_rejected(self):
        from smallagent.report import summarize
        eps = self.episodes()
        with self.assertRaisesRegex(ValueError, "simulator"):
            summarize(eps[:-1] + [{**eps[-1], "simulator": "sim-b"}], PANEL)
        with self.assertRaisesRegex(ValueError, "twice"):
            summarize(eps + eps[:1], PANEL)


if __name__ == "__main__":
    unittest.main()
