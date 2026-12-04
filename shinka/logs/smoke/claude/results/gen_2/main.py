# EVOLVE-BLOCK-START
def approximate(x: float) -> float:
    PI = 3.141592653589793
    HALF_PI = 1.5707963267948966
    # Use odd symmetry: sin(-x) = -sin(x)
    sign = 1.0
    if x < 0.0:
        sign = -1.0
        x = -x
    # Reduce to [0, pi/2] using sin(pi - x) = sin(x)
    if x > HALF_PI:
        x = PI - x
    # Precomputed high-precision coefficients for sin(x) via
    # factored Horner form: sin(x) = x * (c0 + c1*x^2 + c2*x^4 + ... + c8*x^16)
    # These are 1/n! values for the Taylor series to high order,
    # but organized as a flat coefficient table for Horner evaluation
    # on x^2, avoiding repeated division.
    c0 = 1.0
    c1 = -1.6666666666666666e-01   # -1/6
    c2 = 8.3333333333333332e-03    # 1/120
    c3 = -1.9841269841269841e-04   # -1/5040
    c4 = 2.7557319223985893e-06    # 1/362880
    c5 = -2.5052108385441719e-08   # -1/39916800
    c6 = 1.6059043836821613e-10    # 1/6227020800
    c7 = -7.6471637318198165e-13   # -1/1307674368000
    c8 = 2.8114572543455206e-15    # 1/355687428096000
    # Evaluate using Horner's method on u = x^2
    u = x * x
    # Process from highest degree coefficient down
    r = c8
    r = r * u + c7
    r = r * u + c6
    r = r * u + c5
    r = r * u + c4
    r = r * u + c3
    r = r * u + c2
    r = r * u + c1
    r = r * u + c0
    return sign * x * r
# EVOLVE-BLOCK-END
