"""bench_vllm.py 用の vLLM ワーカー拡張（EngineArgs.worker_extension_cls で GPU ワーカーに混ぜ込む）。

推論を実際に行う GPU ワーカープロセスの torch CUDA アロケータ統計で、bench_hf.py と同じ
「ウォームアップ直後に synchronize → reset_peak_memory_stats、計測区間の max_memory_allocated / max_memory_reserved」
を取るためのもの。LLMEngine.collective_rpc("bench_reset_peak") / collective_rpc("bench_read_peak") で呼ぶ。
"""
from __future__ import annotations

import os


class BenchPeakExtension:
    def bench_reset_peak(self) -> dict:
        import torch

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        return {"pid": os.getpid(), "device": torch.cuda.current_device()}

    def bench_read_peak(self) -> dict:
        import torch

        torch.cuda.synchronize()
        return {
            "pid": os.getpid(),
            "device": torch.cuda.current_device(),
            "max_memory_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "max_memory_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        }
