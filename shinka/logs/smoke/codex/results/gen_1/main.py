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
