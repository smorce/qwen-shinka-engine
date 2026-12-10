"""measure.py の単体テスト（GPU・torch 不要。偽の child / モジュール / torch で計測境界と保存を確かめる）。"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure as M  # noqa: E402

C = M.C


# --- HF: 偽の common と bench_hf.child --------------------------------------------------------

def make_fake_common():
    fc = types.ModuleType("fake_common")
    fc.build_prompt = lambda tokenizer, target_tokens, prompts=None: ("text", list(range(target_tokens)))
    fc.trial_metrics = C.trial_metrics
    fc.aggregate = C.aggregate
    fc.WARMUP, fc.TRIALS, fc.MAX_NEW_TOKENS = 2, 5, 128
    fc.CONTEXT_LENGTHS = [512, 4096, 32768]
    return fc


FC = make_fake_common()
FAIL_AT = {"value": None}
BAD_GEN_AT = {"value": None}


def fake_child(results_path, smi_log):
    """bench_hf.child と同じ形: C.CONTEXT_LENGTHS を回し、計測後に C.trial_metrics(n, len(gen), ...) を呼ぶ。"""
    results = {}
    for n in FC.CONTEXT_LENGTHS:
        text, ids = FC.build_prompt(None, n)
        trials = []
        for i in range(FC.TRIALS):
            gen = [n + i + k for k in range(128)]
            if BAD_GEN_AT["value"] == (n, i):
                gen = gen[:-1] + [1.5]
            if FAIL_AT["value"] == (n, i):
                raise RuntimeError("boom")
            m = FC.trial_metrics(n, len(gen), 10.0 + i, 1000.0 + i)
            trials.append(m)
        r = FC.aggregate(trials)
        r.update({"prompt_tokens": n, "trials": trials, "vram_peak_allocated_mib": 1.0,
                  "vram_peak_reserved_mib": 2.0, "outputs_identical_across_trials": False,
                  "nvidia_smi_compute_apps_during_summary": {"polls": 3}})
        results[str(n)] = r
    Path(results_path).write_text(json.dumps({"results": results}), encoding="utf-8")


class HFCaptureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "hf.json"
        FAIL_AT["value"] = None
        BAD_GEN_AT["value"] = None

    def tearDown(self):
        self.tmp.cleanup()

    def run_child(self, contexts):
        store = M.ResultStore(self.out, "hf", contexts)
        cap = M.HFCapture(FC, fake_child, store, contexts)
        orig = (FC.build_prompt, FC.trial_metrics, FC.CONTEXT_LENGTHS)
        res = Path(self.tmp.name) / "r.json"
        try:
            with cap.installed():
                fake_child(res, None)
        except RuntimeError as e:
            self.assertEqual((FC.build_prompt, FC.trial_metrics, FC.CONTEXT_LENGTHS), orig)
            cap.recover_after_exception(e)
            return store, cap, e
        self.assertEqual((FC.build_prompt, FC.trial_metrics, FC.CONTEXT_LENGTHS), orig)
        cap.finalize_completed(json.loads(res.read_text())["results"])
        return store, cap, None

    def test_ids_captured_and_cells_saved(self):
        store, cap, err = self.run_child([512, 4096])
        self.assertIsNone(err)
        self.assertEqual(cap.problems, [])
        doc = json.loads(self.out.read_text())
        self.assertEqual(list(doc["cells"]), ["512", "4096"])
        cell = doc["cells"]["4096"]
        self.assertEqual(cell["status"], "ok")
        self.assertEqual(cell["prompt_ids"], list(range(4096)))
        self.assertEqual(len(cell["trials"]), 5)
        for i, t in enumerate(cell["trials"]):
            self.assertEqual(t["path"], "hf_transformers")
            self.assertEqual(t["output_ids"], [4096 + i + k for k in range(128)])
            self.assertEqual(t["ttft_ms"], 10.0 + i)
            for k in ("ttft_ms", "total_ms", "prefill_tok_s", "decode_tok_s", "prompt_tokens", "generated_tokens"):
                self.assertIn(k, t)
        self.assertEqual(cell["aggregate"]["ttft_ms"]["median"], 12.0)
        self.assertEqual(cell["gpu_poll_summary"], {"polls": 3})
        self.assertEqual(cell["vram_peak_allocated_mib"], 1.0)

    def test_exception_recovers_confirmed_and_partial_cells(self):
        FAIL_AT["value"] = (4096, 2)
        store, cap, err = self.run_child([512, 4096, 32768])
        self.assertIsNotNone(err)
        doc = json.loads(self.out.read_text())
        self.assertEqual(list(doc["cells"]), ["512", "4096"])
        self.assertEqual(doc["cells"]["512"]["status"], "ok")
        failed = doc["cells"]["4096"]
        self.assertEqual(failed["status"], "failed")
        self.assertIn("boom", failed["reason"])
        self.assertEqual(len(failed["trials"]), 2)
        self.assertEqual(failed["trials"][1]["output_ids"][0], 4097)

    def test_bad_gen_is_reported(self):
        BAD_GEN_AT["value"] = (512, 3)
        store, cap, err = self.run_child([512])
        self.assertIsNone(err)
        self.assertTrue(cap.problems)
        self.assertTrue(all("non-int" in p for p in cap.problems))
        cell = json.loads(self.out.read_text())["cells"]["512"]
        self.assertEqual(cell["output_ids_capture"]["status"], "incomplete")
        self.assertIsNone(cell["trials"][3]["output_ids"])
        self.assertIn("non-int", cell["trials"][3]["output_ids_error"])

    def test_wrong_caller_is_reported(self):
        store = M.ResultStore(self.out, "hf", [512])
        cap = M.HFCapture(FC, fake_child, store, [512])
        with cap.installed():
            gen = list(range(128))  # noqa: F841
            n = 512  # noqa: F841
            FC.trial_metrics(512, 128, 1.0, 2.0)
        self.assertEqual(len(cap.problems), 1)
        self.assertIn("unexpected caller", cap.problems[0])


# --- backbone / final: 偽モジュールで計測境界を確かめる -----------------------------------------

class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, ms):
        self.t += ms / 1000.0


class FakeHandle:
    def __init__(self, hooks, key):
        self.hooks, self.key = hooks, key

    def remove(self):
        self.hooks.pop(self.key, None)


class FakeBackbone:
    def __init__(self, clock):
        self.clock = clock
        self.hooks = {}
        self.calls = 0

    def register_forward_pre_hook(self, fn):
        key = object()
        self.hooks[key] = fn
        return FakeHandle(self.hooks, key)

    def __call__(self, **kw):
        for h in tuple(self.hooks.values()):
            h(self, ())
        self.calls += 1
        self.clock.advance(100.0 if self.calls == 1 else 1.0)


class FakeOut:
    def __init__(self, ids):
        self.ids = ids
        self.shape = (1, len(ids))

    def __getitem__(self, i):
        return types.SimpleNamespace(tolist=lambda: list(self.ids))


FAKE_ENGINE_SRC = '''
_MAX_CONTEXT = 8192
OVERFLOW = {"value": False}
CLOCK = None

class _StaticDecoder:
    def stage_prefill(self, out, length):
        CLOCK.advance(3.0)

def _decode(model, head, input_ids, steps, eos_token_id, return_logits):
    model.model.calls = 0
    for _ in range(steps):
        model.model(input_ids=input_ids)
    return FakeOut([7] * steps)

def decode_greedy(model, input_ids, max_new_tokens, eos_token_id=None, return_logits=False):
    assert eos_token_id is None and return_logits is False
    if input_ids.n + max_new_tokens > _MAX_CONTEXT:
        return _decode(model, None, input_ids, max_new_tokens, eos_token_id, return_logits)
    CLOCK.advance(20.0)
    _StaticDecoder().stage_prefill(None, input_ids.n)
    if OVERFLOW["value"]:
        return _decode(model, None, input_ids, max_new_tokens, eos_token_id, return_logits)
    CLOCK.advance(127.0)
    return FakeOut([5] * max_new_tokens)
'''


def make_engine(clock):
    mod = types.ModuleType("fake_engine")
    mod.FakeOut = FakeOut
    exec(FAKE_ENGINE_SRC, mod.__dict__)
    mod.CLOCK = clock
    return mod


class FakeTorch:
    def __init__(self):
        self.syncs = 0
        self.peak_resets = 0
        self.cuda = types.SimpleNamespace(
            synchronize=self._sync, empty_cache=lambda: None,
            reset_peak_memory_stats=self._reset,
            max_memory_allocated=lambda: 100 * 2**20, max_memory_reserved=lambda: 200 * 2**20,
        )

    def _sync(self):
        self.syncs += 1

    def _reset(self):
        self.peak_resets += 1

    @staticmethod
    def tensor(rows, device=None):
        return types.SimpleNamespace(n=len(rows[0]))


@contextmanager
def fake_smi():
    orig = C.compute_apps
    C.compute_apps = lambda: {"cmd": "fake", "returncode": 0, "stdout": "pid, name, mem\n",
                              "stderr": "", "time": "t"}
    try:
        yield
    finally:
        C.compute_apps = orig


class BoundaryTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.mod = make_engine(self.clock)
        self.model = types.SimpleNamespace(model=FakeBackbone(self.clock))
        self.torch = FakeTorch()
        self.probe = M.BoundaryProbe(self.mod, sync=self.torch.cuda.synchronize, clock=self.clock)
        self.runner = M.NativeRunner(self.mod, self.model, self.torch, self.probe, clock=self.clock)
        self.orig = (self.mod._decode, self.mod._StaticDecoder.__dict__["stage_prefill"])

    def assert_restored(self):
        self.assertIs(self.mod._decode, self.orig[0])
        self.assertIs(self.mod._StaticDecoder.__dict__["stage_prefill"], self.orig[1])
        self.assertEqual(self.model.model.hooks, {})

    def test_static_path(self):
        rec = self.runner.one_run(types.SimpleNamespace(n=512), 512)
        self.assertEqual(rec["path"], "static_graph")
        self.assertAlmostEqual(rec["ttft_ms"], 23.0)
        self.assertAlmostEqual(rec["total_ms"], 150.0)
        self.assertEqual(rec["output_ids"], [5] * 128)
        self.assert_restored()

    def test_overflow_path(self):
        self.mod.OVERFLOW["value"] = True
        rec = self.runner.one_run(types.SimpleNamespace(n=4096), 4096)
        self.assertEqual(rec["path"], "eager_overflow")
        # 静的 23ms + eager prefill 100ms（2 回目の forward 直前）
        self.assertAlmostEqual(rec["ttft_ms"], 123.0)
        self.assertAlmostEqual(rec["static_attempt_first_token_ms"], 23.0)
        self.assertAlmostEqual(rec["total_ms"], 123.0 + 127.0)
        self.assert_restored()

    def test_context_limit_path(self):
        rec = self.runner.one_run(types.SimpleNamespace(n=32768), 32768)
        self.assertEqual(rec["path"], "eager_context_limit")
        self.assertEqual(rec["context_limit"], 8192)
        self.assertEqual(rec["decision_length"], 32896)
        self.assertTrue(rec["decode_called"])
        self.assertAlmostEqual(rec["ttft_ms"], 100.0)
        self.assert_restored()

    def test_weights_check_recorded(self):
        self.probe.weights_check = lambda model: {"weights": "int8_restored_bf16"}
        rec = self.runner.one_run(types.SimpleNamespace(n=32768), 32768)
        self.assertEqual(rec["weights"], {"weights": "int8_restored_bf16"})

    def test_int8_restored_check(self):
        a = types.SimpleNamespace(dtype="torch.bfloat16")
        b = types.SimpleNamespace(dtype="torch.bfloat16")
        mods = [types.SimpleNamespace(_parameters={"weight": a}), types.SimpleNamespace(_parameters={"weight": b})]
        pack = types.SimpleNamespace(restored=[(mods[0], a), (mods[1], b)])
        model = types.SimpleNamespace(_qwen_int8_backbone={"cuda": pack})
        info = M.int8_restored_check(model)
        self.assertEqual(info["restored_linear_count"], 2)
        self.assertEqual(info["weights"], "int8_restored_bf16")
        mods[1]._parameters["weight"] = object()
        with self.assertRaises(RuntimeError):
            M.int8_restored_check(model)

    def test_unexpected_path_raises_and_restores(self):
        def bad(model, input_ids, max_new_tokens, eos_token_id=None, return_logits=False):
            return FakeOut([1] * max_new_tokens)
        self.mod.decode_greedy = bad
        with self.assertRaises(RuntimeError):
            self.runner.one_run(types.SimpleNamespace(n=512), 512)
        self.assert_restored()

    def test_cell_ok_and_failed(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name) / "b.json"
        smi = Path(tmp.name) / "b.smi.log"
        store = M.ResultStore(out, "backbone", [512, 4096])
        tok = None
        orig_bp = C.build_prompt
        C.build_prompt = lambda tokenizer, n, prompts=None: ("t", list(range(n)))
        try:
            with fake_smi():
                M.run_native_cell("backbone", 512, tok, self.runner, self.torch, smi, store)
                calls = {"n": 0}
                real = self.runner.one_run

                def flaky(input_ids, n):
                    calls["n"] += 1
                    if calls["n"] == 5:  # ウォームアップ 2 回 + 試行 2 回の後
                        raise RuntimeError("cuda boom")
                    return real(input_ids, n)
                self.runner.one_run = flaky
                with self.assertRaises(RuntimeError):
                    M.run_native_cell("backbone", 4096, tok, self.runner, self.torch, smi, store)
        finally:
            C.build_prompt = orig_bp
        doc = json.loads(out.read_text())
        ok = doc["cells"]["512"]
        self.assertEqual(ok["status"], "ok")
        self.assertEqual(ok["warmups"], 2)
        self.assertEqual(len(ok["trials"]), 5)
        self.assertEqual(ok["trials"][0]["path"], "static_graph")
        self.assertEqual(ok["trials"][0]["output_ids"], [5] * 128)
        self.assertEqual(ok["vram_peak_allocated_mib"], 100.0)
        self.assertEqual(ok["vram_peak_reserved_mib"], 200.0)
        self.assertGreaterEqual(ok["gpu_poll_summary"]["polls"], 1)
        self.assertEqual(ok["prompt_ids"], list(range(512)))
        self.assertIn("ttft_ms", ok["aggregate"])
        failed = doc["cells"]["4096"]
        self.assertEqual(failed["status"], "failed")
        self.assertIn("cuda boom", failed["reason"])
        self.assertEqual(len(failed["trials"]), 2)
        self.assertEqual(self.torch.peak_resets, 2)


class StoreAndCliTest(unittest.TestCase):
    def test_parse_contexts(self):
        self.assertEqual(M.parse_contexts(None), [512, 4096, 32768])
        self.assertEqual(M.parse_contexts("32768,512"), [512, 32768])
        for bad in ("1024", "512,512", "", "x"):
            with self.assertRaises(ValueError):
                M.parse_contexts(bad)

    def test_resume_keeps_cells_and_refuses_ok(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "x.json"
            s = M.ResultStore(out, "final", [512, 4096])
            s.set_cell(512, {"status": "ok"})
            s.set_cell(4096, {"status": "failed", "reason": "r"})
            s.finish("failed")
            with self.assertRaises(ValueError):
                M.ResultStore(out, "final", [512])
            with self.assertRaises(ValueError):
                M.ResultStore(out, "backbone", [4096])
            s2 = M.ResultStore(out, "final", [4096])
            self.assertEqual(list(s2.doc["cells"]), ["512"])
            self.assertEqual(s2.doc["superseded_cells"][0]["context"], "4096")
            s2.set_cell(4096, {"status": "ok"})
            doc = json.loads(out.read_text())
            self.assertEqual(list(doc["cells"]), ["512", "4096"])
            self.assertEqual(len(doc["sessions"]), 2)
            for k in ("engine", "model", "model_revision", "config", "env", "cells"):
                self.assertIn(k, doc)
            self.assertEqual([p.name for p in Path(d).iterdir()], ["x.json"])

    def test_cli_help_and_bad_contexts(self):
        script = HERE / "measure.py"
        r = subprocess.run([sys.executable, "-B", str(script), "--help"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        for flag in ("--engine", "--output", "--smi-log", "--contexts"):
            self.assertIn(flag, r.stdout)
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, "-B", str(script), "--engine", "hf", "--output",
                                str(Path(d) / "o.json"), "--smi-log", str(Path(d) / "s.log"),
                                "--contexts", "100"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 2)
            self.assertIn("not one of", r.stderr)
            self.assertFalse((Path(d) / "o.json").exists())


if __name__ == "__main__":
    unittest.main()
