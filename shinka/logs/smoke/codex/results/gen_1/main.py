# EVOLVE-BLOCK-START
def approximate(x: float) -> float:
    x_squared = x * x
    term = x
    result = x
    for n in range(1, 17):
        term *= -x_squared / ((2 * n) * (2 * n + 1))
        result += term
    return result


# EVOLVE-BLOCK-END
