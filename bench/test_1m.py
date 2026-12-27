"""CPU-only regression tests for paired request selection, rates and comparison tables."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bench_1m_vs_basalt as bench
import report_1m


class PairedTest(unittest.TestCase):
    def test_inputs(self):
        cases = {name: (messages, limit) for name, messages, limit, _ in bench.serial_cases()}
        for tag in ("7.5k", "29.3k", "32k"):
            cold = cases[tag + "_cold"]
            self.assertEqual(cold, cases[tag + "_repeat"])
            self.assertEqual(cold[0], cases[tag + "_follow"][0][:1])
            before = cold[0][0]["content"]
            after = cases[tag + "_changed"][0][0]["content"]
            self.assertNotEqual(before, after)
            self.assertEqual(before.removesuffix(bench.PROMPTS["question"]),
                             after.removesuffix(bench.PROMPTS["changed"]))

    def test_repeats(self):
        def fixture(i):
            return dict(request_sha256="repeat", ttft_ms=i, prompt_tokens=58, cached_tokens=58)
        with patch.object(bench, "request", side_effect=[fixture(i) for i in range(21)] * 2), \
                contextlib.redirect_stdout(io.StringIO()):
            result = bench.repeat_latency("test", {"name": "superfast"})
            for label in ("story", "29.3k"):
                row = result["cases"][label]
                self.assertEqual(row["median_ms"], 10.5)
                self.assertEqual(row["p95_ms"], 19)
                self.assertEqual(row["max_ms"], 20)
        with patch.object(bench, "request", return_value={**fixture(1), "cached_tokens": 0}):
            with self.assertRaisesRegex(RuntimeError, "Missing full-prompt"):
                bench.repeat_latency("test", {"name": "superfast"})

    @staticmethod
    def completion(base, model, messages, *, extra_body, **options):
        if extra_body["messages"] != messages or not extra_body["stream"] or extra_body["temperature"]:
            raise AssertionError("Request body differs from measured input")
        if extra_body["reasoning_effort"] != "high" and extra_body["chat_template_kwargs"] != {"enable_thinking": False}:
            raise AssertionError("Expected disabled thinking")
        scale = 1 if base == "superfast" else 2
        return bench.http_bench.StreamResult(ok=True, prompt_tokens=51, completion_tokens=8,
            ttft_ms=100 * scale, total_ms=400 * scale, decode_ms=200 * scale,
            prefill_tok_s=510 / scale, e2e_tok_s=20 / scale, decode_tok_s=35 / scale)

    @patch.object(bench.http_bench, "stream_chat_completion", side_effect=completion)
    @patch.object(bench.http_bench, "run_accuracy_suite", return_value=[
        dict(check=str(i), passed=True, prompt_tokens=40, completion_tokens=8) for i in range(5)])
    def test_report(self, accuracy, completion):
        names = [name for name, *_ in bench.serial_cases()]
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            out = Path(work)
            for mode in bench.MODES:
                run = dict(name=mode, model="example", slots=1 if mode == "basalt_default" else 64,
                           health=dict(loaded=True, max_context=bench.CONTEXT, kv_capacity_tokens=bench.CONTEXT,
                                       kv_pages_total=16384), peak_gib=50, ready_s=10)
                path = out / (mode + ".json")
                bench.measure(mode, run, path)
                bench.write_json(path, run)
            args = (out, bench.MODES, bench.COLD, bench.CLIENTS, names, bench.CONTEXT)
            report_1m.render(*args)
            results = json.loads((out / "comparison.json").read_text())
            self.assertEqual(results["summary"]["matched"]["requests"], len(names) + sum(bench.CLIENTS))
            self.assertAlmostEqual(results["summary"]["geomean_speedup"], 2)
            self.assertAlmostEqual(results["runs"]["superfast"]["batch"]["64"]["sum_e2e_tps"], 1280)
            self.assertAlmostEqual(results["runs"]["superfast"]["batch"]["64"]["sum_tps"], 2240)
            for name in ("table.md", "table.zh-CN.md"):
                table = (out / name).read_text()
                self.assertIn("1,280.00", table)
                for row in table.splitlines():
                    self.assertEqual(row.count("|"), 5)
            sf = results["runs"]["superfast"]
            baseline = results["runs"]["basalt_multi"]
            close = {**sf, "peak_gib": baseline["peak_gib"] / 0.996,
                     "ready_s": baseline["ready_s"] / 1.004}
            for zh in (False, True):
                table = report_1m.comparison_table(close, baseline, bench.CLIENTS, zh)
                self.assertIn("| 0.996× |", table)
                self.assertIn("| **1.004×** |", table)
            for mode in bench.MODES:
                (out / (mode + ".json")).unlink()
            report_1m.render(*args)
            self.assertEqual(results, json.loads((out / "comparison.json").read_text()))
            results["runs"]["superfast"]["single"]["short_chat"]["request_sha256"] = "invalid"
            bench.write_json(out / "comparison.json", results)
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                report_1m.render(*args)


if __name__ == "__main__":
    unittest.main()
