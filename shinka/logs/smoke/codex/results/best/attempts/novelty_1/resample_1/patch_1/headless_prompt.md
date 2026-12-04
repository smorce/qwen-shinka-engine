# System Instructions

You are improving a Python function approximate(x) that approximates sin(x) for x in [-pi, pi]. The evaluator REJECTS any source containing math.sin, cmath.sin, numpy.sin, np.sin, "from math import sin" or "import sin" (the program is then marked incorrect). Compute the approximation yourself, e.g. with a polynomial / Taylor / minimax series using only arithmetic. Outputs must be finite with |output| <= 10. Score = 1 / (1 + 4*rmse + max_abs_error).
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


# Current program

Here is the current program we are trying to improve (you will need to propose a new program with the same inputs and outputs as the original program, but with improved internal implementation):

```python
# EVOLVE-BLOCK-START
def approximate(x: float) -> float:
    return x


# EVOLVE-BLOCK-END

```

Here are the performance metrics of the program:

Combined score to maximize: 0.10
score: 0.10; mean_abs_error: 0.95; rmse: 1.36; max_abs_error: 3.14

# Task

Rewrite the program to improve its performance on the specified metrics.
Provide the complete new program code.

IMPORTANT: Make sure your rewritten program maintains the same inputs and outputs as the original program, but with improved internal implementation.
