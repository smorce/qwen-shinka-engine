# EVOLVE-BLOCK-START
import math
_HALF_PI = math.pi / 2.0
_TAU = 2.0 * math.pi
# sin(x) の23次多項式を、高次から評価するための係数。
_SINE_COEFFICIENTS = tuple(
    (-1.0 if k % 2 else 1.0) / math.factorial(2 * k + 1)
    for k in range(11, -1, -1)
)
def approximate(x: float) -> float:
    # 周期性と対称性を利用して、多項式の評価区間を狭める。
    r = math.remainder(x, _TAU)
    if r > _HALF_PI:
        r = math.pi - r
    elif r < -_HALF_PI:
        r = -math.pi - r
    z = r * r
    p = _SINE_COEFFICIENTS[0]
    for coefficient in _SINE_COEFFICIENTS[1:]:
        p = p * z + coefficient
    return r * p
# EVOLVE-BLOCK-END
