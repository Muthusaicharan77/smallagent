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


@unittest.skipUnless(HAS_TAU2, "tau2-bench is installed only on Kaggle/Colab")
class GermanUserTest(unittest.TestCase):
    def test_german_instruction_appended_exactly(self):
        from smallagent.bench import german_user_class, load_tasks
        from smallagent.cli import load_study
        cls = german_user_class()
        task = load_tasks("airline")[0]
        de = cls(tools=None, instructions=str(task.user_scenario), llm="x", llm_args={})
        from tau2.user.user_simulator import UserSimulator
        en = UserSimulator(tools=None, instructions=str(task.user_scenario), llm="x", llm_args={})
        self.assertEqual(de.system_prompt, en.system_prompt + "\n\n" + load_study()["german_instruction"])
        from tau2.registry import registry
        self.assertIs(registry.get_user_constructor("smallagent_de"), cls)


def _have_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


@unittest.skipUnless(_have_cuda(), "needs CUDA")
class AttentionMemoryTest(unittest.TestCase):
    def test_long_prompt_uses_linear_memory_attention(self):
        """Qwen's grouped heads must not fall back to the quadratic math kernel on a T4."""
        import torch
        from transformers import Qwen3Config, Qwen3Model
        from smallagent.serve import use_efficient_attention
        use_efficient_attention()
        cfg = Qwen3Config(vocab_size=1000, hidden_size=2560, intermediate_size=2560, num_hidden_layers=1,
                          num_attention_heads=32, num_key_value_heads=8, head_dim=128, attn_implementation="sdpa")
        model = Qwen3Model(cfg).half().to("cuda:0").eval()
        ids = torch.randint(0, 1000, (1, 12000), device="cuda:0")
        torch.cuda.reset_peak_memory_stats(0)
        before = torch.cuda.memory_allocated(0)
        with torch.inference_mode():
            model(input_ids=ids)
        used = (torch.cuda.max_memory_allocated(0) - before) / 2**30
        self.assertLess(used, 2.5)  # the attention matrix alone would need 17 GiB
        del model
        torch.cuda.empty_cache()


@unittest.skipUnless(_have_cuda(), "needs CUDA")
class BatchingTest(unittest.TestCase):
    def test_batched_equals_single(self):
        from smallagent.serve import check_batched_equals_single
        r = check_batched_equals_single(device=0)
        self.assertTrue(r["identical"], r)


class _FakeGen:
    """Stands in for a Qwen model: the agent calls one tool, then answers; the user stops."""

    def __init__(self):
        self.texts = []

    def render(self, messages, tools):
        system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
        if "<scenario>" in system:
            done = any("found your profile" in (m.get("content") or "") for m in messages)
            text = "Thanks, that is all. ###STOP###" if done else "Hi, I am Mia Li. Please check my profile."
        elif not any(m["role"] == "tool" for m in messages):
            text = ('Let me look.<tool_call>\n{"name": "get_user_details", '
                    '"arguments": {"user_id": "mia_li_3668"}}\n</tool_call>')
        else:
            text = "I found your profile."
        self.texts.append(text)
        return [len(self.texts) - 1]

    def generate(self, batch):
        return [{"tokens": [1, 2, 3], "text": self.texts[ids[0]], "prompt_tokens": 7,
                 "hit_length": False, "gen_s": 0.0, "batch": len(batch)} for ids, _ in batch]

    def stats(self):
        return {}


@unittest.skipUnless(HAS_TAU2, "tau2-bench is installed only on Kaggle/Colab")
class RolloutFakeServerTest(unittest.TestCase):
    def test_rollout_through_loopback_route(self):
        import json
        import socket
        import tempfile
        import threading
        import time

        import uvicorn

        from smallagent import bench
        from smallagent.serve import Batcher, make_app

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        calls = tempfile.mktemp(suffix=".jsonl")
        gen = _FakeGen()
        app = make_app(gen, Batcher(gen.generate), "fake", calls)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        threading.Thread(target=server.run, daemon=True).start()
        while not server.started:
            time.sleep(0.05)
        try:
            base = f"http://127.0.0.1:{port}/v1"
            bench.configure_routes(agent=base, user=base)
            task = bench.load_tasks("airline")[0]
            for lang in ("en", "de"):
                ep = bench.rollout("airline", task, "base", lang, 17, "qwen3-14b-nf4")
                self.assertEqual(ep["status"], "ok", ep.get("error"))
                self.assertEqual(ep["termination"], "user_stop")
                self.assertGreaterEqual(ep["agent_calls"], 2)
                self.assertGreaterEqual(ep["user_calls"], 1)
                tool_msgs = [m for m in ep["simulation"]["messages"] if m["role"] == "tool"]
                self.assertEqual(len(tool_msgs), 1)
                self.assertNotIn("error", (tool_msgs[0]["content"] or "").lower()[:20])
            rows = [json.loads(l) for l in open(calls)]
            self.assertTrue(all(r["tag"] for r in rows), "tag did not reach the server")
            self.assertEqual({r["role"] for r in rows}, {"agent", "user"})
            self.assertTrue(all(r["sampling"]["temperature"] == 0.6 for r in rows if r["role"] == "user"))
            self.assertTrue(all(r["sampling"]["seed"] == 17 for r in rows if r["role"] == "user"))
        finally:
            server.should_exit = True


@unittest.skipUnless(HAS_TAU2, "tau2-bench is installed only on Kaggle/Colab")
class BenchmarkFingerprintTest(unittest.TestCase):
    def test_fingerprints_cover_entity_ids_and_scenarios(self):
        from smallagent.bench import DOMAINS, benchmark_fingerprints, load_tasks
        fp = benchmark_fingerprints()
        self.assertIn("mia_li_3668", fp)
        self.assertTrue(any(f.startswith("#W") for f in fp))
        self.assertTrue(all(len(f) >= 6 for f in fp))
        for d in DOMAINS:
            reason = load_tasks(d)[0].user_scenario.instructions.reason_for_call
            self.assertIn(" ".join(reason.split()), fp)


@unittest.skipUnless(_have_cuda() or importlib.util.find_spec("transformers"), "needs transformers")
class RealTokenizerTest(unittest.TestCase):
    def test_assistant_only_labels_with_qwen_template(self):
        from transformers import AutoTokenizer
        from smallagent.cli import load_study
        from smallagent.train import encode_trace
        rev = load_study()["revisions"]["student"]
        tok = AutoTokenizer.from_pretrained(rev["repo"], revision=rev["rev"])
        fn = {"name": "get_order", "arguments": '{"n": 2}'}
        row = {"tools": [{"type": "function", "function": {"name": "get_order", "description": "", "parameters": {
                   "type": "object", "properties": {"n": {"type": "integer"}}}}}],
               "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Order 2?"},
                            {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": fn}]},
                            {"role": "tool", "tool_call_id": "a", "content": "shipped"},
                            {"role": "assistant", "content": "It shipped."}]}
        e = encode_trace(row, tok)
        seen = tok.decode([t for t in e["labels"] if t != -100])
        self.assertEqual(seen, '<tool_call>\n{"name": "get_order", "arguments": {"n": 2}}\n</tool_call><|im_end|>'
                               "It shipped.<|im_end|>")


@unittest.skipUnless(_have_cuda(), "needs CUDA")
class PrefixCacheTest(unittest.TestCase):
    def test_cached_dialogue_reuses_prefix_and_is_faster(self):
        from smallagent.serve import check_prefix_cache
        r = check_prefix_cache(device=0)
        print(r)
        self.assertEqual(r["reused_tokens"][0], 0)
        self.assertTrue(all(n > 4000 for n in r["reused_tokens"][1:]), r)
        self.assertLess(r["cached_s"], r["uncached_s"])
        self.assertTrue(r["identical"], r)


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("peft"), "needs torch and peft")
class TrainLoopTest(unittest.TestCase):
    def _model(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(0)
        model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, max_position_embeddings=256))
        return get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, target_modules="all-linear"))

    def test_resume_matches_uninterrupted_run(self):
        import tempfile
        from pathlib import Path

        import torch

        from smallagent.train import run_steps, schedule
        rows = [{"input_ids": [(i + k) % 64 for k in range(12)], "labels": [-100] * 6 + [(i + k) % 64 for k in range(6, 12)]}
                for i in range(30)]
        steps = schedule(30, 1, 4, 101)
        cfg = {"lr": 2e-3, "warmup_steps": 4, "max_grad_norm": 1.0, "seed": 101, "checkpoint_every": 4}
        with tempfile.TemporaryDirectory() as d:
            run = lambda name, **kw: run_steps(self._model(), rows, steps, cfg, Path(d) / name, "h",
                                               torch.device("cpu"), **kw)
            whole = run("a")
            run("b", stop_after=6)  # checkpoint at 4; steps 5 and 6 are lost and must be redone
            resumed = run("b", resume=True)
        self.assertEqual([r["step"] for r in resumed], list(range(1, 9)))
        self.assertEqual([r["rows"] for r in resumed], steps)
        for a, b in zip(whole, resumed):
            self.assertAlmostEqual(a["loss"], b["loss"], places=5)
            self.assertEqual(a["lr"], b["lr"])
        self.assertLess(whole[-1]["loss"], whole[0]["loss"])

    def test_loss_equals_the_full_logits_loss(self):
        import torch

        from smallagent.train import example_loss
        model = self._model().eval()
        ex = {"input_ids": list(range(1, 11)), "labels": [-100, -100, 3, 4, -100, -100, 7, 8, 9, -100]}
        ids = torch.tensor([ex["input_ids"]])
        full = model(input_ids=ids, labels=torch.tensor([ex["labels"]])).loss
        total, n = example_loss(model, ex, torch.device("cpu"))
        self.assertEqual(n, 5)
        self.assertAlmostEqual(float(total) / n, float(full), places=5)


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"), "needs torch")
class FastDecodeTest(unittest.TestCase):
    def _model(self, device="cpu"):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(0)
        return Qwen3ForCausalLM(Qwen3Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, max_position_embeddings=4096, attn_implementation="sdpa")).to(device).eval()

    def test_one_token_attention_equals_sdpa(self):
        from types import SimpleNamespace

        import torch
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        from smallagent.attention import one_token_attention
        torch.manual_seed(1)
        q, k, v = torch.randn(3, 4, 1, 8), torch.randn(3, 2, 20, 8), torch.randn(3, 2, 20, 8)
        module = SimpleNamespace(num_key_value_groups=2, is_causal=True)
        padded = torch.ones(3, 1, 1, 20, dtype=torch.bool)
        padded[1, ..., :7] = False
        for mask in (None, padded):
            want = sdpa_attention_forward(module, q, k, v, mask, scaling=8 ** -0.5)[0]
            got = one_token_attention(module, q, k, v, mask, scaling=8 ** -0.5)[0]
            self.assertEqual(got.shape, want.shape)
            self.assertTrue(torch.allclose(got, want, atol=1e-5), (got - want).abs().max())

    def test_buffer_cache_equals_dynamic_cache(self):
        import torch
        from transformers import DynamicCache

        from smallagent.attention import buffer_cache
        model = self._model()
        ids = torch.randint(0, 64, (1, 40))
        for slack in (1, 8, 1024):  # forces many, some and no reallocations
            a, b = DynamicCache(), buffer_cache(slack)
            with torch.inference_mode():
                for cache in (a, b):
                    model(input_ids=ids[:, :30], past_key_values=cache)
                    for t in range(30, 35):
                        model(input_ids=ids[:, t:t + 1], past_key_values=cache)
                    cache.crop(12)  # a new turn shares only 12 tokens
                    self.assertEqual(cache.get_seq_length(), 12)
                x = model(input_ids=ids[:, 20:33], past_key_values=a).logits
                y = model(input_ids=ids[:, 20:33], past_key_values=b).logits
            self.assertTrue(torch.allclose(x, y, atol=1e-5))
            self.assertEqual(b.get_seq_length(), 25)
            for la, lb in zip(a.layers, b.layers):
                self.assertTrue(torch.allclose(la.keys, lb.keys, atol=1e-5))

    def test_generation_is_unchanged(self):
        import torch

        from smallagent.attention import buffer_cache
        from smallagent.serve import use_efficient_attention
        model = self._model()
        ids = torch.randint(0, 64, (2, 50))
        mask = torch.ones_like(ids)
        mask[0, :9] = 0  # left padding
        kw = dict(input_ids=ids, attention_mask=mask, max_new_tokens=30, do_sample=False, pad_token_id=0)
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        from transformers.modeling_utils import AttentionInterface
        AttentionInterface.register("sdpa", sdpa_attention_forward)
        before = model.generate(**kw)
        use_efficient_attention()
        self.assertEqual(before.tolist(), model.generate(past_key_values=buffer_cache(), **kw).tolist())


@unittest.skipUnless(_have_cuda(), "needs CUDA")
class DecodeSpeedTest(unittest.TestCase):
    def test_decoding_at_long_context(self):
        from smallagent.serve import check_decode_speed
        r = check_decode_speed(device=0)
        print(r)
        self.assertTrue(r["identical"], r)
        self.assertGreater(r["speedup"], 1.5, r)
