# EVOLVE-BLOCK-START
def approximate(x: float) -> float:
    pi = 3.141592653589793
    if x > pi * 0.5:
        x = pi - x
    elif x < -pi * 0.5:
        x = -pi - x
    x2 = x * x
    return x * (1.0 + x2 * (-1.0/6.0 + x2 * (1.0/120.0 + x2 * (-1.0/5040.0 + x2 * (1.0/362880.0 + x2 * (-1.0/39916800.0 + x2 * (1.0/6227020800.0 + x2 * (-1.0/1307674368000.0 + x2 / 355687428096000.0))))))))


# EVOLVE-BLOCK-END
