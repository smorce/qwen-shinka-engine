# EVOLVE-BLOCK-START
_PI_HI = 3.141592653589793
_PI_LO = 1.2246467991473532e-16
_HALF_PI_HI = _PI_HI * 0.5
_HALF_PI_LO = _PI_LO * 0.5
_QUARTER_PI = _PI_HI * 0.25
_THREE_QUARTER_PI = _PI_HI * 0.75
_TWO_PI_HI = _PI_HI * 2.0
_TWO_PI_LO = _PI_LO * 2.0


def _build_trig_tables(terms: int = 10) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Precompute Taylor coefficients for sin(u)/u and cos(u) in Horner order."""
    sin_coeffs = []
    fact = 1
    sign = 1.0
    for k in range(terms):
        if k > 0:
            fact *= (2 * k) * (2 * k + 1)
            sign = -sign
        sin_coeffs.append(sign / fact)
    sin_coeffs.reverse()

    cos_coeffs = []
    fact = 1
    sign = 1.0
    for k in range(terms):
        if k > 0:
            fact *= (2 * k - 1) * (2 * k)
            sign = -sign
        cos_coeffs.append(sign / fact)
    cos_coeffs.reverse()

    return tuple(sin_coeffs), tuple(cos_coeffs)


_SIN_COEFFS, _COS_COEFFS = _build_trig_tables()


def _reduce_angle(x: float) -> tuple[float, float, bool]:
    """Map x onto u in [0, pi/4] and return (u, sign, use_cosine)."""
    if x < 0.0:
        sign = -1.0
        ax = -x
    else:
        sign = 1.0
        ax = x

    if ax > _PI_HI + 1e-12:
        k = round(x / _TWO_PI_HI)
        rx = (x - k * _TWO_PI_HI) - k * _TWO_PI_LO
        if rx < 0.0:
            sign = -1.0
            ax = -rx
        else:
            sign = 1.0
            ax = rx

    if ax <= _QUARTER_PI:
        return ax, sign, False
    if ax <= _HALF_PI_HI:
        return (_HALF_PI_HI - ax) + _HALF_PI_LO, sign, True
    if ax <= _THREE_QUARTER_PI:
        return (ax - _HALF_PI_HI) - _HALF_PI_LO, sign, True
    return (_PI_HI - ax) + _PI_LO, sign, False


def _eval_horner(z: float, coeffs: tuple[float, ...]) -> float:
    """Evaluate polynomial sum(c * z^i) given coefficients from highest to lowest degree."""
    acc = 0.0
    for coeff in coeffs:
        acc = acc * z + coeff
    return acc


def approximate(x: float) -> float:
    if x == 0.0:
        return x
    if not (abs(x) < float("inf")):
        return float("nan")

    u, sign, use_cos = _reduce_angle(x)
    u2 = u * u
    if use_cos:
        magnitude = _eval_horner(u2, _COS_COEFFS)
    else:
        magnitude = u * _eval_horner(u2, _SIN_COEFFS)
    return sign * magnitude


# EVOLVE-BLOCK-END
