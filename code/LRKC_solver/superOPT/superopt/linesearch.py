import logging
import numpy as np


def line_search(
    fun_and_jac, x, s, g, f, args=(), c1=1e-8, c2=0.9, amax=2.0, maxiter=3, tol=5e-15
):
    """
    Algorithm 3.5 (Line Search Algorithm) from
    'Numerical Optimization' by J. Nocedal and S. Wright, 2nd edition, p. 60.
    """

    # At the end, the step length alpha, the function value and gradient at the
    # next point are stored in these arrays
    aval = [0.0]
    fval = [f]
    gval = [g]
    counter = [0]

    # Function and directional derivative along search direction
    def phi_and_dphi(a):
        counter[0] += 1
        aval[0] = a
        fval[0], gval[0] = fun_and_jac(x + a * s, *args)
        return fval[0], np.dot(gval[0], s)

    # Find an interval (a_0, a_1) in (a_min, a_max) that contains an  *(did we specify was a_min is?)*
    # a_* satisfying strong Wolfe conditions
    pref, dpref = f, np.dot(g, s)
    a0, a1 = 0.0, 1.0
    p0, dp0 = pref, dpref
    niter = 1
    while a1 <= amax and niter < maxiter:
        p1, dp1 = phi_and_dphi(a1)

        # If function difference is too small, exit early and do a Newton step
        if abs(pref - p1) < abs(pref) * tol:
            break

        # a_* exists in (a_0, a_1) if one of the following is fulfilled
        # A Sufficient decrease condition is violated
        if p1 > pref + c1 * a1 * dpref or (niter > 1 and p1 >= p0):
            # Use sub-routine to find a_* -> aval[0]
            niter += zoom(
                phi_and_dphi, a0, p0, dp0, a1, p1, dp1, pref, dpref, c1, c2, maxiter
            )
            break

        # B a1 already satisfies strong Wolfe conditions
        if abs(dp1) <= -c2 * dpref:
            break

        # B Derivative is non-negative at a1
        if dp1 >= 0:
            # Use sub-routine to find a_* -> aval[0]
            niter += zoom(
                phi_and_dphi, a1, p1, dp1, a0, p0, dp0, pref, dpref, c1, c2, maxiter
            )
            break

        # Otherwise, we extend the search interval
        a0 = a1
        a1 = min(2.0 * a1, amax)
        p0, dp0 = p1, dp1
        niter += 1

    return aval[0], fval[0], gval[0], niter, counter[0]


def zoom(phi_and_dphi, alo, plo, dplo, aup, pup, dpup, pref, dpref, c1, c2, maxiter):
    """
    Algorithm 3.6 (zoom) from
    'Numerical Optimization' by J. Nocedal and S. Wright, 2nd edition, p. 61.
    """

    i = 0
    for i in range(1, maxiter + 1):
        aj = get_step(alo, plo, dplo, aup, pup, dpup)
        paj, dpaj = phi_and_dphi(aj)
        if (paj > pref + c1 * aj * dpref) or (paj >= plo):
            aup, pup, dpup = aj, paj, dpaj
        else:
            if abs(dpaj) <= -c2 * dpref:
                break
            if dpaj * (aup - alo) >= 0:
                aup, pup, dpup = alo, plo, dplo
            alo, plo, dplo = aj, paj, dpaj

    return min(i, maxiter)


def get_step(a, fa, ga, b, fb, gb):
    """
    Finds the next trial step length via polynomial interpolation in the
    interval (min(a,b), max(a,b)) given function and derivative data
    Taken from
    'Numerical Optimization' by J. Nocedal and S. Wright, 2nd edition, p. 59.
    """
    # First try cubic interpolation
    d1 = ga + gb - 3.0 * (fa - fb) / (a - b)
    sgn = 1.0 if b - a > 0.0 else -1.0 if b - a < 0.0 else 0.0
    d2 = sgn * np.sqrt(abs(d1 * d1 - ga * gb))
    cmin = b - (b - a) * (gb + d2 - d1) / (gb - ga + 2.0 * d2)

    # safe guard
    cguard = 0.15 * abs(b - a)
    if cmin > min(a, b) + cguard and cmin < max(a, b) - cguard:
        return cmin
    else:
        # Bisection if too close to end points or outside the interval
        return 0.5 * (a + b)
