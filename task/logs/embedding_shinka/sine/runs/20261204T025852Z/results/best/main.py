# EVOLVE-BLOCK-START
def approximate(x: float) -> float:
    u = x * x
    r = 1.0 / 51090942171709440000.0
    r = -1.0 / 121645100408832000.0 + u * r
    r = 1.0 / 355687428096000.0 + u * r
    r = -1.0 / 1307674368000.0 + u * r
    r = 1.0 / 6227020800.0 + u * r
    r = -1.0 / 39916800.0 + u * r
    r = 1.0 / 362880.0 + u * r
    r = -1.0 / 5040.0 + u * r
    r = 1.0 / 120.0 + u * r
    r = -1.0 / 6.0 + u * r
    r = 1.0 + u * r
    return x * r


# EVOLVE-BLOCK-END
