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


if __name__ == "__main__":
    unittest.main()
