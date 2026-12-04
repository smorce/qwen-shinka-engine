# System Instructions

You are improving a Python function approximate(x) that approximates sin(x) for x in [-pi, pi]. The evaluator REJECTS any source containing math.sin, cmath.sin, numpy.sin, np.sin, "from math import sin" or "import sin" (the program is then marked incorrect). Compute the approximation yourself, e.g. with a polynomial / Taylor / minimax series using only arithmetic. Outputs must be finite with |output| <= 10. Score = 1 / (1 + 4*rmse + max_abs_error).
Rewrite the program to improve its performance on the specified metrics.
Provide the complete new program code.
You MUST respond using a short summary name, description and the full code:

<NAME>
A shortened name summarizing the code you are proposing. Lowercase, no spaces, underscores allowed.
</NAME>

<DESCRIPTION>
A description and argumentation process of the code you are proposing.
</DESCRIPTION>

<CODE>
```{language}
# The new rewritten program here.
```
</CODE>

* Keep the markers "EVOLVE-BLOCK-START" and "EVOLVE-BLOCK-END" in the code. Do not change the code outside of these markers.
* Make sure your rewritten program maintains the same inputs and outputs as the original program, but with improved internal implementation.
* Make sure the file still runs after your changes.
* Use the <NAME>, <DESCRIPTION>, and <CODE> delimiters to structure your response. It will be parsed afterwards.

# Previous Messages

[]

# User Request

Here are the performance metrics of a set of previously implemented programs:

# Prior programs

```python
# EVOLVE-BLOCK-START
def approximate(x: float) -> float:
    return x


# EVOLVE-BLOCK-END

```

Performance metrics:
Combined score to maximize: 0.10
score: 0.10; mean_abs_error: 0.95; rmse: 1.36; max_abs_error: 3.14


# Current program

Here is the current program we are trying to improve (you will need to propose a new program with the same inputs and outputs as the original program, but with improved internal implementation):

```python
# EVOLVE-BLOCK-START
def approximate(x: float) -> float:
    pi = 3.141592653589793
    if x > pi / 2.0:
        x = pi - x
    elif x < -pi / 2.0:
        x = -pi - x
    z = x * x
    p = 1.0 / 51090942171709440000
    p = -1.0 / 121645100408832000 + z * p
    p = 1.0 / 355687428096000 + z * p
    p = -1.0 / 1307674368000 + z * p
    p = 1.0 / 6227020800 + z * p
    p = -1.0 / 39916800 + z * p
    p = 1.0 / 362880 + z * p
    p = -1.0 / 5040 + z * p
    p = 1.0 / 120 + z * p
    p = -1.0 / 6 + z * p
    return x * (1.0 + z * p)


# EVOLVE-BLOCK-END

```

Here are the performance metrics of the program:

Combined score to maximize: 1.00
score: 1.00; mean_abs_error: 0.00; rmse: 0.00; max_abs_error: 0.00

# Task

Rewrite the program to improve its performance on the specified metrics.
Provide the complete new program code.

IMPORTANT: Make sure your rewritten program maintains the same inputs and outputs as the original program, but with improved internal implementation.
