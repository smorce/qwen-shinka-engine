"""report.py の CPU テスト（疑似データ）。

python3 -B -m unittest discover -s task/final_bench -p test_report.py -v
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report as R  # noqa: E402

C = R.C
DAY = "2026-12-10"


def prompt_ids(n):
    return [(7 * i + 3) % 1000 for i in range(n)]


def out_ids(seed=0):
    return [(11 * i + seed) % 5000 for i in range(128)]


def trial(n, ttft, total, path, ids):
    return {**C.trial_metrics(n, 128, ttft, total), "path": path, "output_ids": list(ids)}


def ok_cell(engine, n, *, ttfts=(10.0, 11.0, 12.0, 13.0, 14.0), path=None, ids=None, others=0):
    if path is None:
        path = "hf_transformers" if engine == "hf" else ("eager_context_limit" if n + 128 > 8192 else "static_graph")
    ids = ids or [out_ids()] * 5
    trials = [trial(n, t, t + 500.0 + i, path, ids[i]) for i, t in enumerate(ttfts)]
    return {
        "status": "ok", "prompt_tokens": n, "prompt_ids": prompt_ids(n), "warmups": 2,
        "warmup_records": None, "trials": trials, "aggregate": C.aggregate(trials),
        "vram_peak_allocated_mib": 1000.0 + n / 100, "vram_peak_reserved_mib": 1200.0 + n / 100,
        "gpu_poll_summary": {"own_pid": 1, "polls": 3, "polls_unavailable": 0, "polls_listing_own_pid": 0,
                             "polls_with_other_compute_apps": others,
                             "other_compute_apps": [{"time": "t", "rows": ["99, python, 100 MiB"]}] if others else []},
        "paths": [path],
    }


def child(engine, cells):
    cfg = {"dtype": "bfloat16", "batch_size": 1, "do_sample": False, "max_new_tokens": 128, "warmup": 2,
           "trials": 5}
    if engine != "hf":
        cfg.update({"module_path": f"task/qwen_{engine}/x.py", "module_sha256": "ab" * 32,
                    "static_context_limit": 8192})
    else:
        cfg["bench_hf_sha256"] = "cd" * 32
    return {"engine": engine, "model": C.MODEL_ID, "model_revision": C.MODEL_REVISION, "config": cfg,
            "env": {"python": "3.12.3", "torch": "2.9.0", "torch_cuda": "12.8", "transformers": "5.0",
                    "gpu": "NVIDIA GeForce RTX 4090", "git_commit": "deadbeef",
                    "nvidia_smi_driver": "name, driver_version, memory.total [MiB], memory.used [MiB]\n"
                                         "NVIDIA GeForce RTX 4090, 580.10, 24564 MiB, 100 MiB\n"},
            "cells": {str(n): c for n, c in cells.items()},
            "sessions": [{"started_at": f"{DAY}T10:00:00+0900", "finished_at": f"{DAY}T10:10:00+0900"}]}


class Fixture:
    def __init__(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "task" / "final_bench"
        self.raw = self.root / "raw"
        self.raw.mkdir(parents=True)
        v = self.tmp / R.VLLM_REF
        v.parent.mkdir(parents=True)
        v.write_text(json.dumps({"engine": "vllm", "results": {"512": {"ttft_ms": {"median": 5.0}}},
                                 "time": "2026-12-04T17:09:26+0900"}))
        self.children = {e: {n: ok_cell(e, n) for n in R.CONTEXTS} for e in R.ENGINES}
        hours = {"hf": 10, "backbone": 11, "final": 12}
        self.session = {
            "session_id": "s-1", "started_at": f"{DAY}T09:59:00+0900", "finished_at": f"{DAY}T13:00:00+0900",
            "hardware": {"gpu_name": "NVIDIA GeForce RTX 4090", "gpu_uuid": "GPU-1234",
                         "gpu_memory_total_mib": 24564, "driver_version": "580.10", "cuda_version": None,
                         "unavailable_reasons": {"cuda_version": "nvidia-smi did not print CUDA Version"}},
            "engines": {e: {"started_at": f"{DAY}T{h}:00:00+0900", "finished_at": f"{DAY}T{h}:30:00+0900",
                            "returncode": 0, "status": "ok", "reason": None,
                            "json": f"raw/{e}.json", "log": f"raw/{e}.log", "smi_log": f"raw/{e}.smi.log"}
                        for e, h in hours.items()},
        }
        self.skip_child = set()

    def write(self):
        (self.raw / "session.json").write_text(json.dumps(self.session))
        for e in R.ENGINES:
            p = self.raw / f"{e}.json"
            if e in self.skip_child:
                p.unlink(missing_ok=True)
            else:
                p.write_text(json.dumps(child(e, self.children[e])))
            (self.raw / f"{e}.log").write_text(f"[measure] {e} log\n")
            (self.raw / f"{e}.smi.log").write_text("=== smi ===\n")
        return self

    def build(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = R.main(["build", "--root", str(self.root)])
        return rc, json.loads((self.root / R.JSON_NAME).read_text())

    def check(self):
        return R.run_check(self.root)

    def cell(self, doc, e, n):
        return next(c for c in doc["cells"] if c["engine"] == e and c["context"] == n)

    def close(self):
        shutil.rmtree(self.tmp)


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.f = Fixture()

    def tearDown(self):
        self.f.close()

    def test_normal(self):
        rc, doc = self.f.write().build()
        self.assertEqual(rc, 0, doc["checks"]["problems"])
        self.assertEqual(self.f.check(), [])
        self.assertEqual([(c["engine"], c["context"]) for c in doc["cells"]],
                         [(e, n) for e in R.ENGINES for n in R.CONTEXTS])
        self.assertTrue(all(c["status"] == "ok" for c in doc["cells"]))
        for c in doc["cells"]:
            self.assertEqual(c["hf_match"]["rate"], 1.0)
            self.assertTrue(c["output_identity"]["identical_across_trials"])
        self.assertEqual(doc["session"]["hardware"]["cuda_version"]["reason"], "nvidia-smi did not print CUDA Version")
        md = (self.f.root / R.MD_NAME).read_text()
        rows = [l for l in md.splitlines() if l.startswith("| ") and not l.startswith("| 対象")]
        self.assertEqual(len(rows), 9)
        self.assertIn(R.VLLM_REF, md)
        self.assertIn("2026-12-04", md)
        self.assertIn("eagerフォールバック時の実測", self.f.cell(doc, "final", 32768)["path_label"])
        self.assertIn("eagerフォールバック時の実測", rows[-1])
        self.assertTrue(any(R.VLLM_REF in n and "2026-12-04" in n for n in doc["notes"]))
        self.assertEqual(doc["engines"][1]["env"]["triton"]["value"], None)
        self.assertIn("reason", doc["engines"][1]["env"]["triton"])
        self.assertEqual(self.f.cell(doc, "hf", 512)["smi_visibility"]["status"], "own_pid_not_listed")

    def test_summary_matches_common_and_keeps_outlier(self):
        self.f.children["backbone"][4096] = ok_cell("backbone", 4096, ttfts=(10.0, 11.0, 12.0, 13.0, 900.0))
        rc, doc = self.f.write().build()
        self.assertEqual(rc, 0)
        c = self.f.cell(doc, "backbone", 4096)
        s = c["summary"]
        ttfts = [t["ttft_ms"] for t in c["trials"]]
        self.assertEqual(s["ttft_ms"]["samples"], ttfts)
        self.assertIn(900.0, ttfts)
        ref = C.summarize(ttfts)
        self.assertEqual(s["ttft_ms"]["median"], ref["median"])
        self.assertEqual(s["ttft_ms"]["iqr"], ref["iqr"])
        self.assertEqual(s["ttft_ms"]["max"], 900.0)
        dec = [127 / ((t["total_ms"] - t["ttft_ms"]) / 1000) for t in c["trials"]]
        self.assertEqual(s["decode_tok_s"]["median"], C.summarize(dec)["median"])
        self.assertEqual(s["prefill_tok_s"]["median"], C.summarize([4096 / (x / 1000) for x in ttfts])["median"])
        self.assertEqual(self.f.check(), [])

    def test_generation_diff(self):
        ids = [out_ids()] * 4 + [out_ids()[:100] + [1] * 28]
        self.f.children["final"][512] = ok_cell("final", 512, ids=ids)
        rc, doc = self.f.write().build()
        self.assertEqual(rc, 0)
        m = self.f.cell(doc, "final", 512)["hf_match"]
        self.assertEqual(m["per_trial"][4]["matches"], 100 + sum(1 for i in range(100, 128) if out_ids()[i] == 1))
        self.assertEqual(m["per_trial"][0]["rate"], 1.0)
        self.assertAlmostEqual(m["rate"], (4 * 128 + m["per_trial"][4]["matches"]) / 640)
        oi = self.f.cell(doc, "final", 512)["output_identity"]
        self.assertFalse(oi["identical_across_trials"])
        self.assertEqual(oi["trial_groups"], [[0, 1, 2, 3], [4]])
        self.assertEqual(self.f.check(), [])

    def test_hf_incomparable(self):
        # 異なる入力 ID → 比較不能。HF の 4096 が失敗 → 参照なし。どちらも速度は残る。
        cell = ok_cell("backbone", 512)
        cell["prompt_ids"] = list(reversed(cell["prompt_ids"]))
        self.f.children["backbone"][512] = cell
        self.f.children["hf"][4096] = {"status": "failed", "reason": "CUDA OOM", "trials": []}
        rc, doc = self.f.write().build()
        self.assertEqual(rc, 0)
        b = self.f.cell(doc, "backbone", 512)
        self.assertEqual(b["status"], "ok")
        self.assertIsNone(b["hf_match"]["rate"])
        self.assertIn("input token ids differ", b["hf_match"]["reason"])
        f = self.f.cell(doc, "final", 4096)
        self.assertEqual(f["status"], "ok")
        self.assertIsNotNone(f["summary"])
        self.assertIsNone(f["hf_match"]["rate"])
        self.assertIn("no valid HF reference", f["hf_match"]["reason"])
        h = self.f.cell(doc, "hf", 4096)
        self.assertEqual(h["status"], "failed")
        self.assertEqual(h["log"], "task/final_bench/raw/hf.log")
        self.assertIsNone(h["summary"])
        md = (self.f.root / R.MD_NAME).read_text()
        self.assertIn("[生ログ](raw/hf.log)", md)
        self.assertEqual(self.f.check(), [])

    def test_unlaunchable_child_from_session(self):
        self.f.skip_child.add("final")
        self.f.session["engines"]["final"].update(
            {"returncode": 1, "status": "failed", "reason": "ImportError: no module",
             "context_reasons": {"32768": "deadline expired before 32768"}})
        rc, doc = self.f.write().build()
        self.assertEqual(rc, 0, doc["checks"]["problems"])
        self.assertEqual(self.f.cell(doc, "final", 512)["reason"], "ImportError: no module")
        self.assertEqual(self.f.cell(doc, "final", 32768)["reason"], "deadline expired before 32768")
        for n in R.CONTEXTS:
            c = self.f.cell(doc, "final", n)
            self.assertEqual(c["status"], "failed")
            self.assertIsNone(c["vram_peak_allocated_mib"])
            self.assertEqual(c["source"], "session.json")
        self.assertEqual(self.f.check(), [])

    def test_missing_failure_log(self):
        self.f.children["backbone"][32768] = {"status": "failed", "reason": "OOM", "trials": []}
        self.f.write()
        (self.f.raw / "backbone.log").write_text("")
        rc, doc = self.f.build()
        self.assertEqual(rc, 1)
        self.assertIsNone(self.f.cell(doc, "backbone", 32768)["log"])
        errs = self.f.check()
        self.assertTrue(any("raw log" in e for e in errs), errs)

    def test_interference(self):
        self.f.children["final"][4096] = ok_cell("final", 4096, others=2)
        rc, doc = self.f.write().build()
        self.assertEqual(rc, 0)
        c = self.f.cell(doc, "final", 4096)
        self.assertEqual(c["status"], "failed")
        self.assertIn("interference", c["reason"])
        self.assertEqual(c["evidence"]["trials"][0]["ttft_ms"], 10.0)  # 数値は証跡に残る
        self.assertIsNone(c["summary"])
        self.assertEqual(self.f.check(), [])

    def test_overlapping_engine_runs(self):
        self.f.session["engines"]["backbone"]["started_at"] = f"{DAY}T10:15:00+0900"
        rc, doc = self.f.write().build()
        self.assertEqual(rc, 1)
        self.assertEqual(self.f.cell(doc, "hf", 512)["status"], "failed")
        self.assertTrue(any("overlap" in e for e in self.f.check()))

    def test_not_same_day_or_gpu(self):
        self.f.session["engines"]["final"]["started_at"] = "2026-12-11T00:00:00+0900"
        self.f.session["engines"]["final"]["finished_at"] = "2026-12-11T00:30:00+0900"
        self.f.session["hardware"]["gpu_name"] = "Other GPU"
        rc, doc = self.f.write().build()
        self.assertEqual(rc, 1)
        errs = self.f.check()
        self.assertTrue(any("same day" in e for e in errs), errs)
        self.assertTrue(any("session GPU" in e for e in errs), errs)

    def test_tampering(self):
        rc, _ = self.f.write().build()
        self.assertEqual(rc, 0)
        jp = self.f.root / R.JSON_NAME
        good = jp.read_text()
        doc = json.loads(good)
        doc["cells"][3]["summary"]["ttft_ms"]["median"] = 1.0
        jp.write_text(json.dumps(doc))
        self.assertTrue(any("summary" in e for e in self.f.check()))
        doc = json.loads(good)
        doc["cells"][4]["hf_match"]["rate"] = 0.5
        jp.write_text(json.dumps(doc))
        self.assertTrue(any("HF match" in e for e in self.f.check()))
        jp.write_text(good)
        md = self.f.root / R.MD_NAME
        md.write_text(md.read_text().replace("| 土台 (backbone) | 512 |", "| 土台 (backbone) | 513 |"))
        self.assertTrue(any("does not match" in e for e in self.f.check()))
        # 原データ側の改ざん（成果物と再計算の不一致）
        rc, _ = self.f.build()
        ch = json.loads((self.f.raw / "hf.json").read_text())
        ch["cells"]["512"]["trials"][0]["ttft_ms"] = 10.5
        ch["cells"]["512"]["trials"][0].update(C.trial_metrics(512, 128, 10.5, ch["cells"]["512"]["trials"][0]["total_ms"]))
        (self.f.raw / "hf.json").write_text(json.dumps(ch))
        self.assertTrue(any("recomputation" in e for e in self.f.check()))

    def test_inconsistent_trial_metrics_rejected(self):
        cell = ok_cell("backbone", 512)
        cell["trials"][2]["decode_tok_s"] *= 2
        self.f.children["backbone"][512] = cell
        rc, doc = self.f.write().build()
        c = self.f.cell(doc, "backbone", 512)
        self.assertEqual(c["status"], "failed")
        self.assertIn("inconsistent", c["reason"])
        self.assertEqual(self.f.check(), [])

    def test_wrong_32768_path(self):
        self.f.children["final"][32768] = ok_cell("final", 32768, path="static_graph")
        rc, doc = self.f.write().build()
        c = self.f.cell(doc, "final", 32768)
        self.assertEqual(c["status"], "failed")
        self.assertIn("not valid for final@32768", c["reason"])
        self.assertEqual(self.f.check(), [])
        # 成果物側で経路を書き換えても check が検出する
        jp = self.f.root / R.JSON_NAME
        rc, _ = self.f.build()
        self.f.children["final"][32768] = ok_cell("final", 32768)
        self.f.write()
        rc, doc = self.f.build()
        self.assertEqual(rc, 0)
        for t in doc["cells"][8]["trials"]:
            t["path"] = "static_graph"
        doc["cells"][8]["path"] = "static_graph"
        jp.write_text(json.dumps(doc))
        self.assertTrue(any("final@32768" in e and "not valid" in e for e in self.f.check()))

    def test_wrong_lengths_rejected(self):
        cell = ok_cell("hf", 4096)
        cell["trials"][1]["output_ids"] = cell["trials"][1]["output_ids"][:127]
        self.f.children["hf"][4096] = cell
        short = ok_cell("final", 512)
        short["trials"] = short["trials"][:4]
        self.f.children["final"][512] = short
        rc, doc = self.f.write().build()
        self.assertEqual(self.f.cell(doc, "hf", 4096)["status"], "failed")
        self.assertIn("output_ids", self.f.cell(doc, "hf", 4096)["reason"])
        self.assertIn("exactly 5", self.f.cell(doc, "final", 512)["reason"])
        self.assertEqual(self.f.check(), [])

    def test_missing_vllm_reference(self):
        self.f.write()
        (self.f.tmp / R.VLLM_REF).unlink()
        rc, _ = self.f.build()
        self.assertEqual(rc, 1)
        self.assertTrue(any("vLLM" in e for e in self.f.check()))

    def test_check_cli_readonly(self):
        self.f.write().build()
        before = {p: p.read_bytes() for p in self.f.root.rglob("*") if p.is_file()}
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(R.main(["check", "--root", str(self.f.root)]), 0)
        after = {p: p.read_bytes() for p in self.f.root.rglob("*") if p.is_file()}
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
