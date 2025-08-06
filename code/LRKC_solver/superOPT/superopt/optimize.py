# SPDX-FileCopyrightText: 2023 Andreas A. Buchheit <buchheit@num.uni-sb.de>, Torsten Keßler <t.kessler@tue.nl>, Daniel Seibel <seibel@num.uni-sb.de>
#
# SPDX-License-Identifier: CC-BY-NC-ND-4.0

import numpy as np
from .linesearch import line_search
import logging


def custom_bfgs(
    fun,
    jac,
    fun_and_jac,
    H0,
    x0,
    funtol=1e-14,
    jactol=1e-7,
    maxiter=100,
    lsmaxiter=3,
    maxmem=7,
    callback=None,
):
    """
    A custom Quasi-Newton method using  BFGS Hessian updates from
    Byrd, Nocedal, Schnabel (Mathematical Programming 1994).

    Args:
    fun: Callable function to be minimized.
    jac: Callable jacobian/gradient jac(x)
    fun_and_jac: Callable function and jacobian/gradient fun(x), jac(x)
    H0: Callable initial approximation H0(x, v) of the inverse of the Hessian in
    the sense of matrix-vector multiplication.
    x0: Initial real vector.
    funtol: Relative tolerance for the change in function values. If 10
    consecutive iterates produce function values that are equal up to this
    tolerance, the algorithm stops.
    jactol: Absolute tolerance for the norm of the gradient.
    maxiter: Maximum number of iterations.
    lsmaxiter: Maximum number of internal line search iterations.
    maxmem: Maximum number of low-rank updates to be saved.
    callback: Callback routine called at the end of every iteration.

    returns:
    The tuple solution x, function value at x, gradient at x, number of
    iterations, number of function evaluations.
    """

    niter_list= []
    grad_list=[]
    # We need access to the last two iterates in every step,
    # hence we make a preliminary step
    x = x0.copy()
    g0 = x.copy()
    f0, g0[:] = fun_and_jac(x)
    s = x.copy()
    s[:] = H0(x, -g0)
    x[:] = x + s
    g1 = g0.copy()
    f1, g1[:] = fun_and_jac(x)
    y = g1 - g0
    H0g1 = g1.copy()

    # Thin matrices containing the last m search directions and gradients
    m = maxmem
    S = np.zeros((*s.shape, m))
    Y = np.zeros((*y.shape, m))

    # Square matrices containing dot products between search directions and gradients
    # Rk is upper triangular
    R = np.eye(m)

    # D contains the diagonal of R. The numpy doc says this is a view from
    # numpy version 1.9+
    D = np.diagonal(R)

    # Auxiliary vectors/matrices
    Stg0 = np.zeros(m)
    Stg1 = Stg0.copy()
    Ytg1 = np.zeros(m)
    stg0 = 0.0
    tmpm = np.zeros(m)
    tmpn = x.copy()
    p = np.zeros(2 * m)

    # We stop if the gradient is smaller enough, the function value does not
    # change or if the maximum number of iterations is reached
    nfev = 2
    niter = 1
    jacres = jactol + 1.0
    funtol = max(5e-15, funtol)
    while jacres > jactol and niter < maxiter:
        # Update the matrices S and Y by deleting the first column and inserting
        # the new values s and y at the end
        S[:, :-1] = S[:, 1:]
        S[:, -1] = s
        Y[:, :-1] = Y[:, 1:]
        Y[:, -1] = y

        # Compute S^T g1 and s^T g0 and Y^T H0 g1
        np.matmul(S.transpose(), g1, out=Stg1)
        H0g1[:] = H0(x, g1)
        np.matmul(Y.transpose(), H0g1, out=Ytg1)
        stg0 = np.dot(s, g0)

        # Update R and D by removing the first row and column, shifting the
        # lower-right (m-1) x (m-1) sub-matrix diagonally up and inserting
        # a new column at the end
        R[:-1, :-1] = R[1:, 1:]
        R[:-1, -1] = Stg1[:-1] - Stg0[1:]
        R[-1, -1] = Stg1[-1] - stg0

        # Compute p with this complicated Woodbury formula
        tmpm[:] = Stg1
        # solve_triangular(R, tmpm, overwrite_b=True)
        solve_triangular(R, tmpm)
        p[m:] = -tmpm
        np.matmul(Y, tmpm, out=tmpn)
        tmpn[:] = H0(x, tmpn)
        np.matmul(Y.transpose(), tmpn, out=p[:m])
        p[:m] += D * tmpm - Ytg1
        # solve_triangular(R, p[:m], trans='T', overwrite_b=True)
        solve_triangular(R, p[:m], trans=True)

        # Compute the new search direction
        np.matmul(Y, p[m:], out=tmpn)
        tmpn[:] = H0(x, tmpn)
        np.matmul(S, p[:m], out=s)
        s[:] = -(H0g1 + s + tmpn)

        # Determine the step length with line search
        line_res = line_search(
            fun_and_jac=fun_and_jac, x=x, s=s, g=g1, f=f1, maxiter=lsmaxiter, tol=funtol
        )

        # Get the new iterate and update all quantities
        s[:] = line_res[0] * s
        x[:] = x + s
        g0[:] = g1
        Stg0[:] = Stg1
        g1[:] = line_res[2]
        y[:] = g1 - g0
        f0 = f1
        f1 = line_res[1]

        if callback is not None:
            callback(x)
        
        niter += 1
        nfev += line_res[4]
        jacres = np.sqrt((g1**2).sum())
        niter_list.append(niter)
        grad_list.append(jacres)
        logging.info(
            f"Iteration {niter - 1}: internal iterations: {line_res[3]} : step length: {line_res[0]:.3e} : gradient norm {jacres:.3e} : change in energy {f1 - f0:.3e}"
        )
        if niter == maxiter:
            logging.info("Maximum number of iterations reached.")

    return x, f1, g1, niter, nfev , niter_list, grad_list


def solve_triangular(A, x, trans=False):
    """
    Solve a A x = b with an upper triangular matrix A. On input the array x
    contains the right-hand side b and is overwritten with the solution x on
    return.

    Args:
    A: Upper triangular matrix A.
    x: On input right-hand side b. Is overwritten with solution x.
    trans: bool that if set to True, solves A^T x = b with A^T lower triangular.

    """

    n = A.shape[0]
    # forward substitution
    if trans:
        for i in range(n - 1):
            x[i] /= A[i, i]
            x[i + 1 :] -= x[i] * A[i, i + 1 :]
        x[-1] /= A[-1, -1]
    # backward substitution
    else:
        for i in range(n - 1, 0, -1):
            x[i] /= A[i, i]
            x[:i] -= x[i] * A[:i, i]
        x[0] /= A[0, 0]
