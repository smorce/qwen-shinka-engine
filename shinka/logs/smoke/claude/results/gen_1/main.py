# EVOLVE-BLOCK-START
def approximate(x: float) -> float:
    PI = 3.141592653589793
    sign = 1.0
    if x < 0.0:
        x = -x
        sign = -1.0
    if x > PI * 0.5:
        x = PI - x
    x2 = x * x
    r = 1.0 - x2 / 210.0
    r = 1.0 - x2 / 156.0 * r
    r = 1.0 - x2 / 110.0 * r
    r = 1.0 - x2 / 72.0 * r
    r = 1.0 - x2 / 42.0 * r
    r = 1.0 - x2 / 20.0 * r
    r = 1.0 - x2 / 6.0 * r
    return sign * x * r
# EVOLVE-BLOCK-END
