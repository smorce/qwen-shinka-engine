# System Instructions

Optimize Qwen3.5-0.8B greedy decoding throughput in CUDA BF16. You may rewrite the ENTIRE EVOLVE-BLOCK (patch type full) or return one SEARCH/REPLACE block (patch type diff); follow the format the user message requests for this proposal. Structural changes are welcome: Triton kernel fusion, restructuring the decode loop inside the block, module-level caches. Hard constraints: keep the decode_greedy signature and return contract; the evaluator requires at least 98% token agreement and at most 1.01x reference perplexity, then scores median decode tokens per second. The seed already contains an exact INT8-screened LM head whose bounds keep the argmax bitwise-exact; do not weaken its bounds, margins or final full-precision rescoring. Do not capture the whole decode step in a CUDA graph. Wrapping the model or model.forward in torch.compile is a known dead end on this hybrid DeltaNet model; do not propose it. Do not use tools, do not read or list files, and do not ask questions. The full current program is in the user message. Reply with the patch as plain text only. Edit only inside the EVOLVE-BLOCK; preserve the markers and all bytes outside them. Preserve the model, dtype, token outputs, logits, KV cache, shapes and EOS behavior. The evaluator requires at least 98% token agreement and at most 1.01x reference perplexity, then scores median decode tokens per second. Avoid changes specific to evaluation prompts.
Create a novel algorithm that draws inspiration from the provided context programs but implements a fundamentally different approach.
Study the patterns and techniques from the examples, then design something new.
You MUST respond using a short summary name, description and the full code:

<NAME>
A shortened name summarizing the code you are proposing. Lowercase, no spaces, underscores allowed.
</NAME>

<DESCRIPTION>
Explain how you drew inspiration from the context programs and what novel approach you are implementing. Detail the key insights that led to this design.
</DESCRIPTION>

<CODE>
```{language}
# The inspired but novel algorithm implementation here.
```
</CODE>

* Keep the markers "EVOLVE-BLOCK-START" and "EVOLVE-BLOCK-END" in the code.
* Learn from the context programs but don't copy their approaches directly.
* Combine ideas in novel ways or apply insights to different algorithmic paradigms.
* Maintain the same inputs and outputs as the original program.
* Use the <NAME>, <DESCRIPTION>, and <CODE> delimiters to structure your response. It will be parsed afterwards.

# Previous Messages

[]

# User Request

The previous attempt failed. Try again.
