"""Pure data tests: ToolACE normalisation, selection and assistant-only labels (no downloads)."""
import json
import unittest

from smallagent.data import normalize_toolace, parse_toolace, select_toolace
from smallagent.train import encode_trace, pad_batch

TOOLS = [{"name": "Market Trends API", "description": "Trends", "required": None,
          "parameters": {"type": "dict", "required": ["kind"], "properties": {
              "kind": {"type": "string"}, "n": {"type": "int"}}}}]


def row(call='[Market Trends API(kind="INDEX", n=2)]', tools=TOOLS, user="Can you show the market trends?",
        result=None, answer="Here are the trends you asked for.", extra=()):
    result = result or json.dumps([{"name": "Market Trends API", "results": {"up": 1}}])
    return {"system": "Here is a list of functions in JSON format that you can invoke:\n"
                      + json.dumps(tools) + ". \nShould you decide to return the function call(s).",
            "conversations": [{"from": "user", "value": user}, {"from": "assistant", "value": call},
                              {"from": "tool", "value": result}, {"from": "assistant", "value": answer}, *extra]}


class ToolAceTest(unittest.TestCase):
    def test_valid_row(self):
        r = normalize_toolace(row(extra=[{"from": "user", "value": "And tomorrow?"}]))
        self.assertEqual([m["role"] for m in r["messages"]], ["system", "user", "assistant", "tool", "assistant"])
        fn = r["messages"][2]["tool_calls"][0]["function"]
        self.assertEqual((fn["name"], json.loads(fn["arguments"])), ("Market_Trends_API", {"kind": "INDEX", "n": 2}))
        self.assertEqual(r["messages"][3]["tool_call_id"], r["messages"][2]["tool_calls"][0]["id"])
        params = r["tools"][0]["function"]["parameters"]
        self.assertEqual((params["type"], params["properties"]["n"]["type"]), ("object", "integer"))
        self.assertEqual(r["source"], "toolace")

    def test_toolace_no_eval(self):
        cases = {
            "expression": '[Market Trends API(kind=__import__("os").getcwd())]',
            "name": "[Market Trends API(kind=INDEX)]",
            "duplicate": '[Market Trends API(kind="a", kind="b")]',
            "positional": '[Market Trends API("a")]',
            "two_calls": '[Market Trends API(kind="a"), Market Trends API(kind="b")]',
            "missing_required": "[Market Trends API(n=2)]",
            "unknown_argument": '[Market Trends API(kind="a", z=1)]',
            "wrong_type": "[Market Trends API(kind=3)]",
            "unknown_tool": '[Other(kind="a")]',
        }
        for label, call in cases.items():
            with self.subTest(label):
                parsed, reason = parse_toolace(row(call))
                self.assertIsNone(parsed)
                self.assertTrue(reason)

    def test_other_rejections(self):
        bad = {
            "result_for_other_tool": row(result=json.dumps([{"name": "X", "results": {}}])),
            "truncated_result": row(result='[{"name": "Market Trends API", "results": {"up"'),
            "media": row(result=json.dumps([{"name": "Market Trends API", "results": "data:image/png;base64,AAAA"}])),
            "not_english": row(user="Muestra las tendencias"),
            "followup_call_as_text": row(answer='[Market Trends API(kind="the")]'),
            "name_collision": row(tools=TOOLS + [{**TOOLS[0], "name": "Market-Trends API"}]),
        }
        for label, r in bad.items():
            with self.subTest(label):
                self.assertIsNone(normalize_toolace(r))

    def test_odd_schemas_are_rejected_not_raised(self):
        for params in ({"type": "dict", "properties": {"kind": {"type": ["string", "null"]}}},
                       {"type": "dict", "properties": {"kind": {"type": "string"}}, "required": [{"a": 1}]},
                       {"type": "dict", "properties": ["kind"]}, {"type": "string"}, ["kind"]):
            with self.subTest(params):
                parsed, reason = parse_toolace(row(tools=[{**TOOLS[0], "parameters": params}]))
                self.assertEqual((parsed, reason), (None, "bad_schema"))

    def test_selection_is_ranked_disjoint_and_deduplicated(self):
        rows = [row(user=f"Can you show trend {i}?") for i in range(12)] + [row(user="Can you show trend 3?")]
        picked, counts = select_toolace(rows, holdout=2, train=5)
        self.assertEqual([r["split"] for r in picked], ["holdout"] * 2 + ["train"] * 5)
        self.assertEqual(len({r["id"] for r in picked}), 7)
        self.assertEqual((counts["eligible"], counts["reasons"]["duplicate"]), (12, 1))
        self.assertEqual(picked, select_toolace(rows, holdout=2, train=5)[0])
        with self.assertRaises(ValueError):
            select_toolace(rows, holdout=2, train=11)

    def _call_only(self, i):
        r = row(user=f"Can you show sector {i}?")
        r["conversations"] = r["conversations"][:2]
        return r

    def test_call_only_row_ends_at_the_call(self):
        r, reason = parse_toolace(self._call_only(1))
        self.assertIsNone(reason)
        self.assertEqual(r["checks"]["kind"], "call_only")
        self.assertEqual([m["role"] for m in r["messages"]], ["system", "user", "assistant"])
        self.assertTrue(r["messages"][-1]["tool_calls"])
        self.assertEqual(parse_toolace(row())[0]["checks"]["kind"], "complete")

    def test_call_only_fills_after_complete_rows(self):
        rows = [self._call_only(i) for i in range(8)] + [row(user=f"Can you show trend {i}?") for i in range(5)]
        picked, counts = select_toolace(rows, holdout=2, train=6)
        kinds = [(r["split"], r["checks"]["kind"]) for r in picked]
        self.assertEqual(kinds, [("holdout", "complete")] * 2 + [("train", "complete")] * 3
                         + [("train", "call_only")] * 3)
        self.assertEqual(counts["eligible_by_kind"], {"complete": 5, "call_only": 8})
        self.assertEqual(counts["train_by_kind"], {"complete": 3, "call_only": 3})
        with self.assertRaises(ValueError):  # the holdout never uses call-only rows
            select_toolace(rows, holdout=6, train=1)

    def test_benchmark_match_rejected(self):
        rows = [row(user="Can you show order #W2378156?"), row()]
        picked, counts = select_toolace(rows, holdout=0, train=1, benchmark_ids={"#W2378156"})
        self.assertEqual((len(picked), counts["reasons"]["benchmark_match"]), (1, 1))


class CharTokenizer:
    """One token per character, with Qwen's ChatML layout."""
    pad_token_id = 0

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, tokenize=False, **_):
        out = ""
        for m in messages:
            body = m["content"]
            for c in m.get("tool_calls") or []:
                f = c["function"]
                body += f'<tool_call>\n{{"name": "{f["name"]}", "arguments": {json.dumps(f["arguments"])}}}\n</tool_call>'
            role = "user" if m["role"] == "tool" else m["role"]
            out += f"<|im_start|>{role}\n{body}<|im_end|>\n"
        return out + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


class MergingTokenizer(CharTokenizer):
    """Joins each pair of newlines-plus-text so that a token straddles a payload boundary."""

    def __call__(self, text, **_):
        spans, i = [], 0
        while i < len(text):
            n = 2 if text[i] == "\n" and i + 1 < len(text) else 1
            spans.append((i, i + n))
            i += n
        return {"input_ids": list(range(1, len(spans) + 1)), "offset_mapping": spans}


class EncodeTest(unittest.TestCase):
    def test_assistant_only_labels(self):
        r = normalize_toolace(row())
        e = encode_trace(r, CharTokenizer(), max_tokens=10_000)
        self.assertEqual(len(e["input_ids"]), len(e["labels"]))
        seen = "".join(chr(t) for t in e["labels"] if t != -100)
        self.assertEqual(seen, '<tool_call>\n{"name": "Market_Trends_API", "arguments": {"kind": "INDEX", "n": 2}}\n'
                               "</tool_call><|im_end|>Here are the trends you asked for.<|im_end|>")

    def test_overlength(self):
        r = normalize_toolace(row())
        n = len(encode_trace(r, CharTokenizer(), max_tokens=10_000)["input_ids"])
        self.assertIsNotNone(encode_trace(r, CharTokenizer(), max_tokens=n))
        self.assertIsNone(encode_trace(r, CharTokenizer(), max_tokens=n - 1))

    def test_ambiguous_boundary_dropped(self):
        self.assertIsNone(encode_trace(normalize_toolace(row()), MergingTokenizer(), max_tokens=10_000))

    def test_padding(self):
        b = pad_batch([{"input_ids": [5, 6], "attention_mask": [1, 1], "labels": [-100, 6]},
                       {"input_ids": [7], "attention_mask": [1], "labels": [7]}], pad_id=0)
        self.assertEqual(b, {"input_ids": [[5, 6], [7, 0]], "attention_mask": [[1, 1], [1, 0]],
                             "labels": [[-100, 6], [7, -100]]})


def attempt(domain, split, i, seed, ok, wall=60.0, reason="reward"):
    return {"task_id": f"synth-{domain}-{split}-0-{i:03d}", "domain": domain, "split": split, "index": i,
            "trace_seed": seed, "accepted": ok, "reason": None if ok else reason, "wall_s": wall}


class TeacherLedgerTest(unittest.TestCase):
    SEEDS = (37, 41)

    def plan(self, target=None, ceiling=2):
        return {d: {s: {"target": target, "ceiling": ceiling} for s in ("train", "holdout")} for d in ("a", "b")}

    def test_round_robin_and_second_seed_only_after_rejection(self):
        from smallagent.data import next_attempt
        done, order = [], []
        while (n := next_attempt(done, self.plan(ceiling=1), self.SEEDS)):
            order.append(n)
            done.append(attempt(*n, ok=n[0] == "a"))
        self.assertEqual(order[:4], [("a", "train", 0, 37), ("a", "holdout", 0, 37), ("b", "train", 0, 37),
                                     ("b", "holdout", 0, 37)])
        self.assertEqual(sorted(order[4:]), [("b", "holdout", 0, 41), ("b", "train", 0, 41)])

    def test_stops_at_target_and_skips_running(self):
        from smallagent.data import next_attempt
        plan = {"a": {"train": {"target": 1, "ceiling": 5}}}
        self.assertIsNone(next_attempt([attempt("a", "train", 0, 37, True)], plan, self.SEEDS))
        plan["a"]["train"]["target"] = 3
        self.assertEqual(next_attempt([], plan, self.SEEDS, running={("a", "train", 0)}), ("a", "train", 1, 37))
        self.assertIsNone(next_attempt([attempt("a", "train", 0, 37, True)], plan, self.SEEDS,
                                       running={("a", "train", 1), ("a", "train", 2)}))

    def test_summary(self):
        from smallagent.data import summarize_attempts
        s = summarize_attempts([attempt("a", "train", 0, 37, False), attempt("a", "train", 0, 41, True),
                                attempt("a", "train", 1, 37, True), attempt("a", "train", 2, 37, False)], self.SEEDS)
        t = s["a"]["train"]
        self.assertEqual((t["attempts"], t["finished"], t["accepted"], t["reasons"]), (4, 2, 2, {"reward": 2}))
        self.assertEqual((t["yield"], t["wall_s_per_candidate"]), (1.0, 90.0))

    def test_sizing(self):
        from smallagent.data import size_plan
        def summary(y, wall):
            n = round(30 * y)
            return {"a": {"train": {"finished": 30, "accepted": n, "yield": y, "wall_s_per_candidate": wall},
                          "holdout": {"finished": 10, "accepted": 5, "yield": 0.5, "wall_s_per_candidate": wall}}}
        r = size_plan(summary(0.6, 120.0), spent_hours=2.0, budget_hours=20.0, parallel=1.0)
        self.assertEqual(r["plan"]["a"], {"train": {"target": 90, "ceiling": 150}, "holdout": {"target": 8, "ceiling": 20}})
        # to the minimum: (70-18)/0.6 = 87 train, (8-5)/pooled 0.575 = 6 holdout
        self.assertAlmostEqual(r["projected_hours_minimum"], 2.0 + 93 * 120 * 1.2 / 3600, places=3)
        self.assertEqual(r["stop"], [])
        self.assertIn("yield", r["stop"][0] if (r := size_plan(summary(0.3, 60.0), 1, 20, 1.0))["stop"] else "")
        one, two = (size_plan(summary(0.6, 120.0), 2.0, 20.0, 1.0, gpus=n)["projected_hours_minimum"] for n in (1, 2))
        self.assertAlmostEqual(two - 2.0, 2 * (one - 2.0), places=2)  # every reserved GPU counts
        self.assertIn("budget", size_plan(summary(0.5, 2000.0), 1, 20, 1.0)["stop"][0])


class CollectTest(unittest.TestCase):
    PLAN = {"a": {"train": {"target": None, "ceiling": 3}}}

    def run_collect(self, path, **kw):
        from smallagent.teacher import collect
        calls = []

        def run_one(domain, split, index, seed):
            calls.append((index, seed))
            ok = index != 1
            return {"status": "ok", "accepted": ok, "reason": None if ok else "reward", "wall_s": 1.0, "row": {"id": index} if ok else None}

        collect(self.PLAN, path, run_one, seeds=(37, 41), **kw)
        return calls

    def test_collect_records_and_resumes(self):
        import tempfile
        from pathlib import Path
        from smallagent.teacher import read_ledger
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ledger.jsonl"
            self.assertEqual(sorted(self.run_collect(path, concurrency=2)), [(0, 37), (1, 37), (1, 41), (2, 37)])
            self.assertEqual(self.run_collect(path), [])
            lines = path.read_text().splitlines()
            path.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:20])  # killed while writing
            self.assertEqual(len(read_ledger(path)), 3)
            self.assertEqual(len(self.run_collect(path)), 1)
            self.assertEqual(len(read_ledger(path)), 4)

    def test_deadline_starts_nothing_new(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.run_collect(Path(d) / "l.jsonl", hours=0.0), [])


class ScheduleTest(unittest.TestCase):
    def test_epoch_exposure(self):
        from smallagent.train import exposure, schedule
        steps = schedule(5, epochs=2, accumulation=4, seed=101)
        self.assertEqual([len(s) for s in steps], [4, 1, 4, 1])  # the short last group is kept
        for epoch in (steps[:2], steps[2:]):
            self.assertEqual(sorted(i for s in epoch for i in s), [0, 1, 2, 3, 4])
        self.assertNotEqual(steps[:2], steps[2:])
        self.assertEqual(steps, schedule(5, epochs=2, accumulation=4, seed=101))
        rows = [{"input_ids": [1] * (n + 1), "labels": [-100] * n + [1]} for n in range(5)]
        e = exposure(rows, steps)
        self.assertEqual(e, {"unique_rows": 5, "optimizer_steps": 4, "examples_seen": 10,
                             "nonpadding_tokens_seen": 30, "supervised_tokens_seen": 10})

    def test_resume_complete_only(self):
        import tempfile
        from pathlib import Path
        from smallagent.train import latest_checkpoint, schedule
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertIsNone(latest_checkpoint(root, "h"))
            for step, done in ((4, True), (12, True), (24, False)):
                (root / f"step-{step:05d}").mkdir()
                if done:
                    (root / f"step-{step:05d}" / "complete.json").write_text(json.dumps({"step": step, "input_hash": "h"}))
            (root / "step-00036.tmp").mkdir()
            path, step = latest_checkpoint(root, "h")
            self.assertEqual((path.name, step), ("step-00012", 12))
            with self.assertRaises(ValueError):  # data or schedule changed since the checkpoint
                latest_checkpoint(root, "other")
            full = schedule(50, epochs=1, accumulation=4, seed=101)
            self.assertEqual(sorted(i for s in full[:step] + full[step:] for i in s), list(range(50)))

    def test_learning_rate(self):
        from smallagent.train import lr_scale
        self.assertEqual([lr_scale(s, 4, 104) for s in (0, 1, 3)], [0.25, 0.5, 1.0])
        self.assertAlmostEqual(lr_scale(54, 4, 104), 0.5)
        self.assertAlmostEqual(lr_scale(104, 4, 104), 0.0)


class GuidedPlanTest(unittest.TestCase):
    def test_guided_session_continues_with_unused_tasks(self):
        from smallagent.data import next_attempt
        from smallagent.teacher import guided_plan
        cfg = {"target_train_per_domain": 40, "holdout_per_domain": 8}
        plan = guided_plan(cfg)
        self.assertEqual(plan["airline"], {"train": {"target": 40, "ceiling": 180}, "holdout": {"target": 8, "ceiling": 40}})
        tried = [{"domain": d, "split": s, "index": i, "trace_seed": t, "accepted": False, "reason": "reward", "wall_s": 1.0}
                 for d in plan for s, n in (("train", 30), ("holdout", 10)) for i in range(n) for t in (37, 41)]
        domain, split, index, seed = next_attempt(tried, plan, (37, 41))
        self.assertEqual(index, {"train": 30, "holdout": 10}[split])

    def test_guidance_reaches_the_model_but_is_not_in_the_messages(self):
        from smallagent.serve import with_guidance
        messages = [{"role": "system", "content": "Policy."}, {"role": "user", "content": "Hi"}]
        seen = with_guidance(messages, "Confirm first.")
        self.assertEqual(seen[0]["content"], "Policy.\n\nConfirm first.")
        self.assertEqual(messages[0]["content"], "Policy.")  # the caller's history is untouched
        self.assertIs(with_guidance(messages, None), messages)


class CheckpointTest(unittest.TestCase):
    def test_atomic_save_keeps_two_newest(self):
        import tempfile
        from pathlib import Path
        from smallagent.train import latest_checkpoint, save_checkpoint
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "step-00012.tmp").mkdir()  # left by an interrupted save
            for step in (12, 24, 36):
                save_checkpoint(root, step, "h", lambda p, n=step: (p / "state.pt").write_text(str(n)))
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["step-00024", "step-00036"])
            path, step = latest_checkpoint(root, "h")
            self.assertEqual((step, (path / "state.pt").read_text()), (36, "36"))

            def broken(p):
                raise OSError("disk full")
            with self.assertRaises(OSError):
                save_checkpoint(root, 48, "h", broken)
            self.assertEqual(latest_checkpoint(root, "h")[1], 36)


class TrainingRowsTest(unittest.TestCase):
    def test_mixed_is_teacher_train_plus_toolace_train(self):
        from smallagent.data import mix_rows
        row = lambda source, split, i: {"id": f"{source}-{i}", "source": source, "split": split}
        teacher = [row("teacher", "train", 0), row("teacher", "holdout", 1), row("teacher", "train", 2)]
        toolace = [row("toolace", "holdout", 0), row("toolace", "train", 1)]
        self.assertEqual([r["id"] for r in mix_rows(teacher, toolace)], ["teacher-0", "teacher-2", "toolace-1"])
        with self.assertRaises(ValueError):
            mix_rows(teacher + teacher, toolace)

    def test_input_hash_changes_with_rows_schedule_and_settings(self):
        from smallagent.train import input_hash
        ex = [{"input_ids": [1, 2], "labels": [-100, 2]}]
        h = input_hash(ex, [[0]], {"lr": 1})
        self.assertEqual(h, input_hash(ex, [[0]], {"lr": 1}))
        self.assertEqual(len({h, input_hash(ex, [[0], [0]], {"lr": 1}), input_hash(ex, [[0]], {"lr": 2}),
                              input_hash([{"input_ids": [1, 3], "labels": [-100, 3]}], [[0]], {"lr": 1})}), 4)

    def test_epoch_choice_follows_the_budget(self):
        from smallagent.train import choose_epochs
        # 240 teacher rows: 60 steps per epoch; mixed (240 + 2000) / 4 = 560 steps
        r = choose_epochs(240, 2000, p90_teacher=50.0, p90_toolace=15.0, accumulation=4, budget_hours=12)
        self.assertEqual(r["epochs"], 3)
        self.assertEqual(r["steps"], {"teacher-only": 180, "mixed": 560})
        self.assertAlmostEqual(r["hours"], (180 * 50 + 60 * 50 + 500 * 15) * 1.2 / 3600, places=3)
        self.assertEqual(choose_epochs(240, 2000, 120.0, 18.0, 4, 12)["epochs"], 2)
        self.assertIsNone(choose_epochs(240, 2000, 100.0, 40.0, 4, 12)["epochs"])


if __name__ == "__main__":
    unittest.main()
