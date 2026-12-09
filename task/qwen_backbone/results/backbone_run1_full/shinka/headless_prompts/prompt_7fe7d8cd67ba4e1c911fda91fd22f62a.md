# System Instructions

Optimize Qwen3.5-0.8B greedy decoding throughput in CUDA BF16. The program decodes with ONE CUDA graph per step over static buffers (static KV / DeltaNet state, GPU position counter) plus an exact INT8-screened LM head inside the same graph. You may rewrite the ENTIRE EVOLVE-BLOCK (patch type full) or return one SEARCH/REPLACE block (patch type diff); follow the format the user message requests. Open areas: fusing kernels inside the graph (DeltaNet state update / gate / conv shift, FFN projections and SwiGLU, attention RoPE + static KV write, Add+RMSNorm), the EOS readback period K (batching token readbacks), in-place workspace reuse. Hard constraints: keep the decode_greedy signature and return contract; the evaluator requires at least 98% token agreement and at most 1.01x reference perplexity, then scores median decode tokens per second. Do NOT break the graph skeleton: static buffer addresses and shapes, the capture/replay lifecycle, the prefill-to-static handoff, or the eager fallback for over-long inputs. Do NOT weaken the INT8 head bounds, margins or final full-precision rescoring. No torch.compile (known dead end on this hybrid DeltaNet model). Do not use tools, do not read or list files, and do not ask questions. The full current program is in the user message. Reply with the patch as plain text only.
Analyze the current program to identify its key parameters and algorithmic components, then design a new algorithm with different parameter settings and configurations.
You MUST respond using a short summary name, description and the full code:

<NAME>
A shortened name summarizing the code you are proposing. Lowercase, no 
spaces, underscores allowed.
</NAME>

<DESCRIPTION>
Identify the key parameters in the current approach and explain how your new parameter choices or algorithmic configuration will lead to better performance.
</DESCRIPTION>

<CODE>
```{language}
# The new parametric algorithm implementation here.
```
</CODE>

* Keep the markers "EVOLVE-BLOCK-START" and "EVOLVE-BLOCK-END" in the code.
* Identify parameters like: learning rates, iteration counts, thresholds, weights, selection criteria, etc.
* Design a new algorithm with different parameter values or configurations.
* Consider adaptive parameters, different optimization strategies, or alternative heuristics.
* Maintain the same inputs and outputs as the original program.
* Use the <NAME>, <DESCRIPTION>, and <CODE> delimiters to structure your response. It will be parsed afterwards.

# Previous Messages

[]

# User Request

The previous attempt failed. Try again.
