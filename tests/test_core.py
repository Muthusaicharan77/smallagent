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


class ServeLogicTest(unittest.TestCase):
    def test_batcher_groups_within_window(self):
        import threading
        from smallagent.serve import Batcher
        seen = []
        def fake_generate(batch):
            seen.append(len(batch))
            return [f"out-{ids[0]}" for ids, _ in batch]
        b = Batcher(fake_generate, window_ms=200)
        results = {}
        def client(i):
            results[i] = b.submit([i], {"temperature": 0.0})
        threads = [threading.Thread(target=client, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        b.close()
        self.assertEqual(results, {i: f"out-{i}" for i in range(4)})
        self.assertEqual(seen, [4])

    def test_batcher_runs_sampled_requests_alone(self):
        import threading
        from smallagent.serve import Batcher
        seen = []
        def fake_generate(batch):
            seen.append(len(batch))
            return ["x" for _ in batch]
        b = Batcher(fake_generate, window_ms=200)
        threads = [threading.Thread(target=b.submit, args=([i], {"temperature": 0.6, "seed": i})) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        b.close()
        self.assertEqual(seen, [1, 1, 1])

    def test_chat_response_shape(self):
        from smallagent.models import chat_response, parse_qwen_output
        parsed = parse_qwen_output('<tool_call>\n{"name": "f", "arguments": {"a": 1}}\n</tool_call>')
        r = chat_response("base", parsed, prompt_tokens=10, completion_tokens=5, hit_length=False)
        choice = r["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["tool_calls"][0]["function"]["arguments"], '{"a": 1}')
        self.assertEqual(r["usage"], {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})

    def test_bad_arguments_answer_is_text_not_retry(self):
        from smallagent.models import chat_response, parse_qwen_output
        raw = 'Let me check.<tool_call>\n{"name": "f", "arguments": {"a": }\n</tool_call>'
        r = chat_response("base", parse_qwen_output(raw), 10, 5, False, raw_text=raw)
        msg = r["choices"][0]["message"]
        self.assertIsNone(msg["tool_calls"])
        self.assertEqual(msg["content"], "Let me check.")
        self.assertEqual(r["smallagent"]["error"], "bad_arguments")

    def test_context_cap(self):
        from smallagent.models import fits_context
        self.assertTrue(fits_context(16000, 384, 16384))
        self.assertFalse(fits_context(16001, 384, 16384))


class VllmClientTest(unittest.TestCase):
    """Our server hands prompt token IDs to vLLM and turns its answer into our result fields."""

    def _upstream(self, choice, usage):
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        seen = []

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                data = json.dumps({"choices": [choice], "usage": usage}).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass
        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return f"http://127.0.0.1:{srv.server_port}", seen

    def test_request_and_result(self):
        from smallagent.vllm_engine import complete
        url, seen = self._upstream({"text": "Done.<|im_end|>", "finish_reason": "stop"},
                                   {"prompt_tokens": 3, "completion_tokens": 3,
                                    "prompt_tokens_details": {"cached_tokens": 2}})
        r = complete(url, [5, 6, 7], {"max_tokens": 384, "temperature": 0.6, "top_p": 0.95, "seed": 17}, [151645])
        path, body = seen[0]
        self.assertEqual(path, "/v1/completions")
        self.assertEqual({k: body[k] for k in ("prompt", "max_tokens", "temperature", "top_p", "seed", "top_k",
                                               "stop_token_ids", "skip_special_tokens")},
                         {"prompt": [5, 6, 7], "max_tokens": 384, "temperature": 0.6, "top_p": 0.95, "seed": 17,
                          "top_k": -1, "stop_token_ids": [151645], "skip_special_tokens": False})
        self.assertEqual((r["text"], r["prompt_tokens"], r["completion_tokens"], r["hit_length"], r["reused_tokens"]),
                         ("Done.", 3, 2, False, 2))

    def test_stopping_the_server_stops_vllm_and_its_workers(self):
        import signal
        import subprocess
        import sys
        import time
        code = ("import subprocess, sys, uvicorn\n"
                "from smallagent.vllm_engine import spawn, stop, exit_on_sigterm\n"
                "exit_on_sigterm()\n"
                "p = spawn(['bash', '-c', 'sleep 300 & echo $!; wait'], stdout=subprocess.PIPE, text=True)\n"
                "print(p.stdout.readline().strip(), flush=True)\n"
                "async def app(scope, receive, send): pass\n"
                "try:\n    uvicorn.run(app, host='127.0.0.1', port=0, lifespan='off', log_level='critical')\n"
                "finally:\n    stop(p)\n")
        srv = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        worker = int(srv.stdout.readline())
        time.sleep(1.5)
        srv.send_signal(signal.SIGTERM)
        srv.wait(20)
        srv.stdout.close()
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(worker)], capture_output=True, text=True).stdout.strip()
        self.assertTrue(state == "" or state.startswith("Z"), state)

    def test_greedy_and_length_cap(self):
        from smallagent.vllm_engine import complete
        url, seen = self._upstream({"text": "Long", "finish_reason": "length"},
                                   {"prompt_tokens": 1, "completion_tokens": 4})
        r = complete(url, [5], {"max_tokens": 4, "temperature": 0.0, "top_p": None, "seed": None}, [1])
        self.assertEqual((seen[0][1]["temperature"], seen[0][1]["top_p"]), (0.0, 1.0))
        self.assertEqual((r["completion_tokens"], r["hit_length"], r["reused_tokens"]), (4, True, 0))

    def test_pilot_engine_flags(self):
        import tempfile
        from pathlib import Path

        from smallagent.cli import build_parser
        from smallagent.pilot import Server, mode_name
        a = build_parser().parse_args(["pilot", "--engine", "vllm", "--concurrency", "6", "--repeats", "2"])
        self.assertEqual((a.engine, a.repeats), ("vllm", 2))
        self.assertEqual(mode_name(6, 0, "vllm"), "c6-vllm")
        with tempfile.TemporaryDirectory() as d:
            cmd = Server({"repo": "r", "rev": "v"}, 1, 8002, "n", 0, Path(d), engine="vllm").cmd
        self.assertEqual(cmd[cmd.index("--engine") + 1], "vllm")


class PanelTest(unittest.TestCase):
    def test_panel_skips_pilot_task_and_ranks_by_hash(self):
        import hashlib
        from types import SimpleNamespace as T

        from smallagent.report import make_panel
        tasks = {"airline": [T(id=str(i)) for i in range(20)], "retail": [T(id=str(i)) for i in range(20)]}
        panel = make_panel(tasks, 6)
        self.assertEqual(panel, make_panel({d: t[:1] + t[:0:-1] for d, t in tasks.items()}, 6))
        for d in tasks:
            rank = lambda i: hashlib.sha256(f"31:{d}:{i}".encode()).hexdigest()
            self.assertEqual(panel[d], sorted((str(i) for i in range(1, 20)), key=rank)[:6])  # "0" was the pilot task
        with self.assertRaises(ValueError):
            make_panel({"airline": tasks["airline"][:6]}, 6)

    def test_paired_bootstrap(self):
        from smallagent.report import paired_bootstrap
        a = {"airline": {"1": 1.0, "2": 0.0}, "retail": {"3": 1 / 3, "4": 2 / 3}}
        self.assertEqual(paired_bootstrap(a, a), (0.0, 0.0))
        up = {d: {t: v + 0.1 for t, v in x.items()} for d, x in a.items()}
        lo, hi = paired_bootstrap(up, a)
        self.assertAlmostEqual(lo, 0.1)
        self.assertAlmostEqual(hi, 0.1)
        b = {"airline": {"1": 0.0, "2": 0.0}, "retail": {"3": 1 / 3, "4": 0.0}}
        lo, hi = paired_bootstrap(a, b)
        self.assertEqual((lo, hi), paired_bootstrap(a, b))  # seeded
        self.assertLess(lo, 5 / 12)
        self.assertGreater(hi, 5 / 12)
        with self.assertRaises(ValueError):
            paired_bootstrap(a, {"airline": a["airline"]})


class PrefixSlotTest(unittest.TestCase):
    def test_stage_flags_reach_the_server_command(self):
        import tempfile
        from pathlib import Path

        from smallagent.cli import build_parser
        from smallagent.pilot import Server, mode_name
        self.assertEqual(mode_name(1, 0), "c1")
        self.assertEqual(mode_name(4, 0), "c4")
        self.assertEqual(mode_name(1, 1), "c1-cache")
        for argv in (["pilot"], ["data", "--source", "teacher"]):
            self.assertEqual(build_parser().parse_args(argv).prefix_slots, 0)
            self.assertEqual(build_parser().parse_args(argv + ["--prefix-slots", "1"]).prefix_slots, 1)
        with tempfile.TemporaryDirectory() as d:
            cmd = Server({"repo": "r", "rev": "v"}, 0, 1, "n", 0, Path(d), prefix_slots=2).cmd
        self.assertEqual(cmd[cmd.index("--prefix-slots") + 1], "2")

    def test_longest_prefix_wins_and_last_token_is_recomputed(self):
        from smallagent.serve import pick_slot
        a, b = list(range(200)), list(range(100)) + [999] * 50
        self.assertEqual(pick_slot([a, b], a + [5, 6], minimum=64), (0, 200))
        self.assertEqual(pick_slot([a, b], b + [1], minimum=64), (1, 150))
        self.assertEqual(pick_slot([a, b], a[:120] + [7] * 9, minimum=64), (0, 120))
        self.assertEqual(pick_slot([a], a, minimum=64), (0, 199))  # at least one token must be run
        self.assertEqual(pick_slot([a, b], [42] * 300, minimum=64), (None, 0))
        self.assertEqual(pick_slot([], a, minimum=64), (None, 0))


class EpisodeCountTest(unittest.TestCase):
    def test_counts_by_role(self):
        from smallagent.bench import count_calls
        msgs = [
            {"role": "assistant", "content": "Hi! How can I help you today?", "usage": None},
            {"role": "user", "content": "x", "usage": {"prompt_tokens": 100, "completion_tokens": 10}},
            {"role": "assistant", "tool_calls": [{"id": "1"}], "usage": {"prompt_tokens": 200, "completion_tokens": 20}},
            {"role": "tool", "content": "{}"},
            {"role": "assistant", "content": "done", "usage": {"prompt_tokens": 300, "completion_tokens": 30}},
            {"role": "user", "tool_calls": [{"id": "2"}], "usage": {"prompt_tokens": 50, "completion_tokens": 5}},
        ]
        c = count_calls(msgs)
        self.assertEqual((c["agent_calls"], c["user_calls"]), (2, 2))
        self.assertEqual(c["usage"]["agent"], {"prompt_tokens": 500, "completion_tokens": 50})
        self.assertEqual(c["usage"]["user"], {"prompt_tokens": 150, "completion_tokens": 15})

    def test_protocol_hash_depends_on_simulator_and_lang(self):
        from smallagent.bench import protocol_hash
        from smallagent.cli import load_study
        s = load_study()
        a = protocol_hash(s, "qwen3-14b-nf4", "en")
        self.assertEqual(a, protocol_hash(s, "qwen3-14b-nf4", "en"))
        self.assertNotEqual(a, protocol_hash(s, "qwen3-14b-nf4", "de"))
        self.assertNotEqual(a, protocol_hash(s, "gemini-3-flash-preview", "en"))


class PilotLogicTest(unittest.TestCase):
    def _ep(self, arm, wall, status="ok"):
        return {"arm": arm, "status": status, "wall_s": wall, "agent_calls": 4, "user_calls": 3,
                "usage": {"agent": {"prompt_tokens": 10, "completion_tokens": 2},
                          "user": {"prompt_tokens": 5, "completion_tokens": 1}}}

    def test_summarize_mode(self):
        from smallagent.pilot import summarize_mode
        eps = [self._ep("base", 10.0), self._ep("base", 30.0), self._ep("teacher", 50.0, "error")]
        s = summarize_mode(eps, wall_total_s=60.0, concurrency=1)
        self.assertEqual((s["episodes"], s["completed"], s["errors"]), (3, 2, 1))
        self.assertEqual(s["slowest_episode_s"], {"base": 30.0, "teacher": 50.0})
        self.assertEqual(s["wall_per_episode_s"], 20.0)

    def test_fail_fast_when_nothing_works(self):
        from smallagent.pilot import all_failing
        bad, ok = self._ep("base", 1.0, "error"), self._ep("base", 1.0)
        self.assertFalse(all_failing([bad], limit=2))
        self.assertTrue(all_failing([bad, bad], limit=2))
        self.assertFalse(all_failing([ok, bad, bad], limit=3))
        self.assertTrue(all_failing([ok, bad, bad, bad], limit=3))
        self.assertFalse(all_failing([{**bad, "termination": "context_cap"}] * 3, limit=2))

    def test_batching_needs_identical_and_1_5x(self):
        from smallagent.pilot import batching_decision
        c1 = {"wall_per_episode_s": 300.0}
        self.assertTrue(batching_decision({"identical": True}, c1, {"wall_per_episode_s": 200.0})["adopt"])
        self.assertFalse(batching_decision({"identical": True}, c1, {"wall_per_episode_s": 201.0})["adopt"])
        self.assertFalse(batching_decision({"identical": False}, c1, {"wall_per_episode_s": 100.0})["adopt"])
        self.assertFalse(batching_decision(None, c1, {"wall_per_episode_s": 100.0})["adopt"])
