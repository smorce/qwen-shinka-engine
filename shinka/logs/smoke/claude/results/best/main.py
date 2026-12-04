# EVOLVE-BLOCK-START
def approximate(x: float) -> float:
    PI = 3.141592653589793
    sign = 1.0
    if x < 0.0:
        sign = -1.0
        x = -x
    if x > PI * 0.5:
        x = PI - x
    u = x * x
    s = 1.0 / 355687428096000.0
    s = s * u - 1.0 / 1307674368000.0
    s = s * u + 1.0 / 6227020800.0
    s = s * u - 1.0 / 39916800.0
    s = s * u + 1.0 / 362880.0
    s = s * u - 1.0 / 5040.0
    s = s * u + 1.0 / 120.0
    s = s * u - 1.0 / 6.0
    s = s * u + 1.0
    return sign * x * s
# EVOLVE-BLOCK-END
