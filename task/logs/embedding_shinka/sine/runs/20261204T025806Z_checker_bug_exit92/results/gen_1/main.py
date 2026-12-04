# EVOLVE-BLOCK-START
def approximate(x: float) -> float:
    # sin(x) = x * (1 - x^2/3! + x^4/5! - x^6/7! + ... )
    # Evaluated via Horner's method on u = x^2 for speed and stability.
    # 11 terms (through x^21) for near machine-epsilon accuracy on [-pi, pi].
    u = x * x
    # Coefficients: (-1)^n / (2n+1)! for n = 10 down to 0
    r = 1.0 / 51090942171709440000.0  # 1/21!
    r = r * u - 1.0 / 121645100408832000.0  # -1/19!
    r = r * u + 1.0 / 355687428096000.0     # 1/17!
    r = r * u - 1.0 / 1307674368000.0       # -1/15!
    r = r * u + 1.0 / 6227020800.0          # 1/13!
    r = r * u - 1.0 / 39916800.0            # -1/11!
    r = r * u + 1.0 / 362880.0              # 1/9!
    r = r * u - 1.0 / 5040.0                # -1/7!
    r = r * u + 1.0 / 120.0                 # 1/5!
    r = r * u - 1.0 / 6.0                   # -1/3!
    r = r * u + 1.0                         # 1/1!
    return x * r
# EVOLVE-BLOCK-END
