# System Instructions

Optimize Qwen3.5-0.8B greedy decoding throughput in CUDA BF16. Make one local speed optimization and return one SEARCH/REPLACE block. Limit SEARCH to one to four contiguous lines copied from the selected current program in the user message. Before answering, check that this exact text appears once inside its EVOLVE-BLOCK. Preserve indentation and all spaces. Use the exact markers without a Markdown code fence. Avoid changing the decode algorithm or introducing CUDA graph capture. Known dead end: wrapping the model or model.forward in torch.compile (any mode, including fullgraph) fails evaluation on this hybrid DeltaNet model; do not propose it. Prefer small, local changes. Do not use tools, do not read or list files, and do not ask questions. The full current program is in the user message. Reply with the SEARCH/REPLACE block as plain text only. Theme for this run: the LM head and speculative decoding. Prefer (a) two-stage exact LM-head screening that skips rows whose provable upper bound loses to the incumbent, keeping the greedy argmax exact, and/or (b) prompt-lookup or MTP speculative decoding whose verification reuses the predicted token score as the screening incumbent. Keep every change exact in token outputs. Edit only inside the EVOLVE-BLOCK; preserve the markers and all bytes outside them. Preserve the model, dtype, token outputs, logits, KV cache, shapes and EOS behavior. The evaluator requires at least 98% token agreement and at most 1.01x reference perplexity, then scores median decode tokens per second. Avoid changes specific to evaluation prompts.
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
