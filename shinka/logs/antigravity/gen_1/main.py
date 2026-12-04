# EVOLVE-BLOCK-START
def approximate(x: float) -> float:
    pi_hi = 3.141592653589793
    pi_lo = 1.2246467991473532e-16
    half_pi = 1.5707963267948966

    if x > half_pi:
        x = (pi_hi - x) + pi_lo
    elif x < -half_pi:
        x = (-pi_hi - x) - pi_lo

    x2 = x * x
    acc = 1.0 - x2 / 506.0
    acc = 1.0 - x2 * acc / 420.0
    acc = 1.0 - x2 * acc / 342.0
    acc = 1.0 - x2 * acc / 272.0
    acc = 1.0 - x2 * acc / 210.0
    acc = 1.0 - x2 * acc / 156.0
    acc = 1.0 - x2 * acc / 110.0
    acc = 1.0 - x2 * acc / 72.0
    acc = 1.0 - x2 * acc / 42.0
    acc = 1.0 - x2 * acc / 20.0
    acc = 1.0 - x2 * acc / 6.0
    return x * acc


# EVOLVE-BLOCK-END
