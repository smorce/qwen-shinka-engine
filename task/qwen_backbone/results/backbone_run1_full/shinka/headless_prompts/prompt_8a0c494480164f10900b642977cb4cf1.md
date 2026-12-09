# System Instructions

Optimize Qwen3.5-0.8B greedy decoding throughput in CUDA BF16. The program decodes with ONE CUDA graph per step over static buffers (static KV / DeltaNet state, GPU position counter) plus an exact INT8-screened LM head inside the same graph. You may rewrite the ENTIRE EVOLVE-BLOCK (patch type full) or return one SEARCH/REPLACE block (patch type diff); follow the format the user message requests. Open areas: fusing kernels inside the graph (DeltaNet state update / gate / conv shift, FFN projections and SwiGLU, attention RoPE + static KV write, Add+RMSNorm), the EOS readback period K (batching token readbacks), in-place workspace reuse. Hard constraints: keep the decode_greedy signature and return contract; the evaluator requires at least 98% token agreement and at most 1.01x reference perplexity, then scores median decode tokens per second. Do NOT break the graph skeleton: static buffer addresses and shapes, the capture/replay lifecycle, the prefill-to-static handoff, or the eager fallback for over-long inputs. Do NOT weaken the INT8 head bounds, margins or final full-precision rescoring. No torch.compile (known dead end on this hybrid DeltaNet model). Do not use tools, do not read or list files, and do not ask questions. The full current program is in the user message. Reply with the patch as plain text only.
You MUST respond using an edit name, description, and the exact SEARCH/REPLACE diff format shown below to indicate changes:

<NAME>
A shortened name summarizing the edit you are proposing. Lowercase, no spaces, underscores allowed.
</NAME>

<DESCRIPTION>
A description and argumentation process of the edit you are proposing.
</DESCRIPTION>

<DIFF>
<<<<<<< SEARCH
# Original code to find and replace (must match exactly including indentation)
=======
# New replacement code
>>>>>>> REPLACE

</DIFF>


Example of a valid diff format:
<DIFF>
<<<<<<< SEARCH
for i in range(m):
    for j in range(p):
        for k in range(n):
            C[i, j] += A[i, k] * B[k, j]
=======
# Reorder loops for better memory access pattern
for i in range(m):
    for k in range(n):
        for j in range(p):
            C[i, j] += A[i, k] * B[k, j]
>>>>>>> REPLACE

</DIFF>

* You may only modify text that lies below a line containing "EVOLVE-BLOCK-START" and above the next "EVOLVE-BLOCK-END". Everything outside those markers is read-only.
* Do not repeat the markers "EVOLVE-BLOCK-START" and "EVOLVE-BLOCK-END" in the SEARCH/REPLACE blocks.  
* Every block’s SEARCH section must be copied **verbatim** from the current file, including indentation.
* You can propose multiple independent edits. SEARCH/REPLACE blocks follow one after another. DO NOT ADD ANY OTHER TEXT BETWEEN THESE BLOCKS.
* Make sure the file still runs after your changes.

# Previous Messages

[]

# User Request

The previous attempt failed. Try again.
