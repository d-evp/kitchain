# Modified by Dev during the 2025 RISE internship to support temperature-dependent calculations.
# import dependencies
import numpy as np
import jax as jax
import jax.numpy as jnp
from jax import jit
from functools import partial
import scipy.optimize
from superOPT.superopt import optimize

jax.config.update("jax_enable_x64", True)


def as_real(x):
    if not jnp.issubdtype(x.dtype, jnp.complexfloating):
        return x    # if x is real, then return x

    xr = jnp.zeros(x.shape + (2,), dtype=x.real.dtype)
    xr = xr.at[..., 0].set(x.real)
    xr = xr.at[..., 1].set(x.imag)
    return xr.flatten()     
    # if x is complex, then reformat as (re1,im1,re2,im2,...)


def as_complex(x):
    # assert x.shape[-1] == 2
    x_resh = x.reshape(int((x.shape[0]) / 2), 2)
    return jax.lax.complex(x_resh[..., 0], x_resh[..., 1])      
    # the inverse of as_real ?


class EnergyFunctional:
    def __init__(
        self,
        n,
        nu,
        tau,
        U0,
        mu=0.0,
        T = 0,
        dtype=np.complex128,
        invariant=False,
        periodic=False,
    ) -> None:
        """
        Class that contains optimization routines for the spinless self-consistent long-range Kitaev chain.

        Args:
            n: number of lattice sites
            nu: power law of the long-range interaction (>60 equals nearest neighbor interaction)
            tau: tunneling rate (1 is standard as the primary unit)
            U0: interaction strength (U0<tau for weak interaction)
            mu: chemical potential; scalar sets the potential the same at every site; numpy array or list of size n can be used for individual assignment
            dtype: datatype complex is the most general but float is more efficient and sufficient
            invariant: whether we assume that the gap is toeplitz like (i.e. delta(x,x')=delta(x-x'))
            periodic: whether periodic boundary conditions should be assumed

        """
        self.n = int(n)
        self.nu = nu
        self.tau = tau
        self.U0 = U0
        self.mu = mu
        self.dtype = dtype
        self.invariant = invariant
        self.periodic = periodic
        self.x_array = jnp.arange(n)
        self.T = T

        assert n > 0, "n must be a positive integer"
        assert isinstance(tau, (int, float)), "tau must be real"
        assert isinstance(U0, (int, float)), "U0 must be real"

        M = np.zeros((2 * n, 2 * n), dtype=dtype)       # d-type specifies the numerical precision
        M[:n, :n] = np.eye(n)
        self.M = M

        H_tau = np.zeros((2 * n, 2 * n), dtype=dtype)
        H_tau[:n, :n] -= np.eye(n, k=1) * tau / 2
        H_tau[:n, :n] -= np.eye(n, k=-1) * tau / 2
        H_tau[n:, n:] += np.eye(n, k=1) * tau / 2
        H_tau[n:, n:] += np.eye(n, k=-1) * tau / 2

        if periodic:
            H_tau[(n - 2) : n, :2] -= np.eye(2) * tau / 2
            H_tau[:2, (n - 2) : n] -= np.eye(2) * tau / 2
            H_tau[(2 * n - 2) : 2 * n, n : (2 + n)] += np.eye(2) * tau / 2
            H_tau[n : (n + 2), (2 * n - 2) : 2 * n] += np.eye(2) * tau / 2

        if isinstance(mu, (float, int)):
            H_tau[:n, :n] -= np.eye(n) * mu
            H_tau[n:, n:] += np.eye(n) * mu
        elif isinstance(mu, np.ndarray):
            assert mu.shape == (self.n,), (
                "mu must be of shape (n,) where each index represents one lattice site"
            )
            mu_spin = np.diag(mu)       # turns mu array into diagonal matrix for ease
            H_tau[:n, :n] -= mu_spin
            H_tau[n:, n:] += mu_spin
        else:
            raise TypeError("mu is not a scalar nor a ndarray")
        self.H_tau = jnp.array(H_tau)

        def get_interaction(U0, n, nu):
            interaction = np.zeros((n), dtype=dtype)        # array of numbers 1 to n-1
            lr_array = np.arange(1, n)
            interaction[lr_array] = -U0 / np.power(lr_array.astype(dtype), nu)      # populates the interaction array with interaction strength
            if self.invariant:
                return interaction
            if periodic:
                return interaction[
                    jnp.where(
                        jnp.abs(self.x_array[:, None] - self.x_array[None, :]) > n / 2,
                        n - jnp.abs(self.x_array[:, None] - self.x_array[None, :]),
                        jnp.abs(self.x_array[:, None] - self.x_array[None, :]),
                    ),
                ]
            return interaction[jnp.abs(self.x_array[:, None] - self.x_array[None, :])]

        self.interaction = jnp.array(get_interaction(U0, n, nu))        # defining the interaction
        self.inv_inter = np.where(self.interaction == 0, 0, 1 / self.interaction)       # assume this will be useful somewhere
        self.shape = self.interaction.shape

    @partial(jit, static_argnums=0)
    def __call__(self, alpha_real):
        """Returns the energy functional (sum over all negative energies + constant contributions)

        Args:
            alpha_real: correlation function (delta*self.inv_inter) may be complex as well
        """
                            # ^^^ energy at T = 0, since all E<0 states are fileld.
        # jnp.linalg.norm(delta_comp.transpose(2, 0, 3, 1).reshape(( self.n,  self.n)),ord='nuc')
        if self.invariant:          # if invariant == true, then run
            alpha_comp = as_complex(alpha_real)
            w = jnp.linalg.eigvalsh(self.H_whole(self.diaper(alpha_comp*self.interaction)))
            diagg=(jnp.conj(alpha_comp) * self.interaction * alpha_comp)
            return (
                0.5
                * (
                    # jnp.sum(jnp.where(w < 0, w, 0))
                    jnp.sum(w[: self.n])
                    # - (jnp.conj(delta_comp) * self.inv_inter * delta_comp).sum().real
                    
                    - jax.scipy.linalg.toeplitz(diagg,diagg).sum().real
                )
                # + ((jnp.abs(delta_comp + delta_comp.transpose(1, 0, 3, 2))) ** 2).sum()
            )

        else:
            alpha_comp = as_complex(alpha_real).reshape((self.n,) * 2)

            w = jnp.linalg.eigvalsh(self.H_whole(alpha_comp * self.interaction))
            # return (
            #     0.5
            #     * (
            #         jnp.sum(w[: self.n])
            #         - (jnp.conj(alpha_comp) * self.interaction * alpha_comp).sum().real
            #     )
            # )

            

            # delta term
            delta_term = 0.5 * ( -(jnp.conj(alpha_comp) * self.interaction * alpha_comp).sum().real )
            
            z = (-w[:self.n]) / self.T      # z = E/T ≥ 0
            thermal_term = - 0.5 * ( jnp.sum(w[: self.n]) ) - self.T * jnp.sum(jnp.logaddexp(0,z))
            
            return (delta_term + thermal_term)
                


# kb = 1, work with beta, find free energy
    @partial(jit, static_argnums=0)
    def grad(self, x):
        """
        Evaluate the gradient of the energy functional

        Args:
            x: Array

        Returns:
            Gradient of the energy functional
        """
        return jax.grad(self.__call__)(x)

    @partial(jit, static_argnums=0)
    def value_and_grad(self, x):
        """
        Evaluate the value and the gradient of the energy functional

        Args:
            x: Array

        Returns:
            Value and gradient of the energy functional
        """

        return jax.value_and_grad(self.__call__)(x)

    @partial(jit, static_argnums=0)
    def hesspapx(self, x, v):
        """
        Approximate inverse Hessian vector product

        Args:
            x: Position array 
            v: Vector multiplied with the hessian matrix

        Returns:
            Hessian of the energy functional times direction vector
        """
        if self.invariant: 
            return jnp.asarray(-as_real(1/(2*jnp.arange(self.n,0,-1))*(as_complex(v) * self.inv_inter)))
            #return  1/jax.jvp(self.grad,[x],[v])[1]#jnp.where(jax.jvp(self.grad,[x],[v])[1] == 0, 0, 1 / jax.jvp(self.grad,[x],[v])[1])
        else:
            res = jnp.asarray(-as_real(as_complex(v).reshape(self.shape) * self.inv_inter))
            return res.flatten()

    @partial(jit, static_argnums=0)
    def H_whole(self, delta):
        """
        BdG Hamiltonian with tunneling and gap parts

        Args:
            delta: Gap to be inserted in H_tau. delta should be in shape delta[x,x']

        Returns:
            Bdg Hamiltonian as a matrix H[2*n,2*n]
        """
        H = self.H_tau.at[self.n :, : self.n].set(-jnp.conj((delta)))
        return H.at[: self.n, self.n :].set((delta))

    @partial(jit, static_argnums=0)
    def eig(self, delta):
        """
        Eigensolver

        Args:
            delta: Gap to be inserted in H_tau. delta should be in shape delta[x,x']

        Returns:
            eigenvalues w[2*n], eigenvector i [2*n, i]
        """
        w, v = jnp.linalg.eigh(self.H_whole(delta))
        return w, v

    @partial(jit, static_argnums=0)
    def diaper(self, r):
        """
        Diagonal appender function for gaps, only relevant if self.invariant=True

        Args:
            r: Vector that contains the values of different diagonals of a toeplitz matrix

        Returns:
            gap delta[n,n] such that delta[i,i+j]=r[j] and delta(x,x')=-delta(x',x)
        """
        return jax.scipy.linalg.toeplitz(-r, r)

    @partial(jit, static_argnums=0)
    def density(self, H):
        """
        Density matrix of states, here T=0 is currently assumed, only used for fixed point optimization

        Args:
            H: Hamiltonian that can be obtained from self.H_whole

        Returns:
            rho[2*n,2*n] sorted as H
        """
        w, v = jnp.linalg.eigh(H)
        return v @ self.M @ jnp.conj(v.T)

    @partial(jit, static_argnums=0)
    def compute_new_delta(self, delta):
        """
        Fixed point iteration

        Args:
            delta: Gap to be computed for one fixed point step

        Returns:
            new delta exactly of the shape of the input
        """
        return (
            self.interaction
            * self.density(self.H_whole(delta))[
                self.x_array[:, None],
                self.x_array[None, :] + self.n,
            ]
        )

    def get_guess(self, method="rand"):
        """
        Gives a possible initalization for the gap; Currently p,p+edge probably the fastest

        Args:
            methods:
                "rand": random

                "rand_damp": random with decay in y

                "p": p-wave

                "p_damp": p-wave with exponential decay in y

                "p+rand": p-wave + random

                "p+edge": p-wave + edge (fse)
                
                "artific": p-wave with edge and exponential decay in y
        
        Returns:
            correlation function without symmetry constraints
        """
        n = self.n
        if method == "rand_damp":
            rng = np.random.default_rng()
            return (
                rng.random((self.n, self.n), dtype=np.float64)
                + 1.0j * rng.random((self.n, self.n), dtype=np.float64)
            ) * np.exp(-np.abs(self.x_array[:, None] - self.x_array[None, :]) * 2)
        if method == "rand":
            rng = np.random.default_rng()
            return rng.random((self.n, self.n), dtype=np.float64) + 1.0j * rng.random(
                (self.n, self.n), dtype=np.float64
            )
        if method == "p":
            delta = np.zeros((n, n))
            delta[:, :] = np.eye(n, k=1) * 0.1  # adds p-wave ansatz
            return delta * (1.0 + 1.0j)
        if method == "p_damp":
            rows_and_cols = np.indices((self.n,) * 2)
            solx = rows_and_cols[0] - rows_and_cols[1]
            delta = np.where(solx > 0, 1, 0)
            distances = np.zeros(((self.n,) * 2 * self.dim))
            for i in range(self.dim):
                distances += (
                    np.expand_dims(
                        self.x_array,
                        axis=tuple(range(i * 2))
                        + tuple(range(i * 2 + 1, self.dim * 2)),
                    )
                    - np.expand_dims(
                        self.x_array,
                        axis=tuple(range(i * 2 + 1))
                        + tuple(range((i + 1) * 2, (self.dim) * 2)),
                    )
                ) ** 2
            return delta * (1.0 + 1.0j) * np.exp(-np.sqrt(distances) * 4) * 100
        if method == "p+rand":
            rng = np.random.default_rng()
            delta = np.zeros((n, n))
            delta[:, :] = np.eye(n, k=1) * 0.1  # adds p-wave ansatz
            return (
                delta * (1.0 + 1.0j)
                + (
                    rng.random((self.n, self.n), dtype=np.float64)
                    + 1.0j * rng.random((self.n, self.n), dtype=np.float64)
                )
                * 0.01
            )
        if method == "p+edge":
            rng = np.random.default_rng()
            delta = np.zeros((n, n))
            delta[:, :] = np.eye(n, k=1) * 0.1  # adds p-wave ansatz
            delta[0, n - 1] = 0.05
            return delta * (1.0 + 1.0j)
        if method == "artific":
            delta_art = np.zeros((n, n))
            delta_art = (
                np.where(
                    (self.x_array[:, None] - self.x_array[None, :]) < 1,
                    0,
                    np.exp(
                        -(self.x_array[:, None] - self.x_array[None, :]) * 0.1 / self.nu
                    ),
                )
                * 0.1
            )
            delta_art_edge = (
                np.where(
                    (self.x_array[:, None] - self.x_array[None, :]) < 1,
                    0,
                    np.exp(
                        -(n - (self.x_array[:, None] - self.x_array[None, :]))
                        * 0.1
                        / self.nu
                    ),
                )
                * 0.1
                / self.nu
            )
            return (delta_art + delta_art_edge) * (1.0 + 1.0j)

    def asym_delta(self, delta):
        """
        Puts the constrain delta(x,x')=-delta(x',x) on any matrix

        Args:
            delta: Matrix

        Returns:
            Asymmetrical matrix
        """
        return (delta - delta.transpose(1, 0)) / 2

    def initialized_gap(self, method="rand"):
        """
        Gives a possible initalization for the gap; Currently p,p+edge probably the fastest

        Args:
            methods:
                "rand": random

                "rand_damp": random with decay in y

                "p": p-wave

                "p_damp": p-wave with exponential decay in y

                "p+rand": p-wave + random

                "p+edge": p-wave + edge (fse)

                "artific": p-wave with edge and exponential decay in y
        
        Returns:
            correlation function with symmetry constraints
        """
        if self.invariant:
            return self.asym_delta(self.get_guess(method))[0]
        else:
            return self.asym_delta(self.get_guess(method))

    def optimize_fix(self, delta, niter=1000, xtol=1e-15):
        """
        Fixed point optimzier

        Args:
            delta: Initial guess, use self.initialized_gap there
            niter: Maximal number of iterations
            xtol: Desired precision

        Returns:
            Optimized delta
        """
        for iter in range(niter):
            delta_new = self.compute_new_delta(delta)
            grad = np.linalg.norm(delta_new - delta)
            delta = delta_new
            print("Iterationstep: %s, " % iter + "Residual: %s" % grad)
            if jnp.isclose(grad, 0, atol=xtol):
                break
        return delta

    def optimize_scipy(self, alpha0, method="L-BFGS"):
        """
        Experimental optimizer, don't use

        Args:
            alpha0: Initial guess, use self.initialized_gap there
            method: scipy method to be called

        Returns:
            Optimized delta
        """
        if method == "L-BFGS":
            out = scipy.optimize.minimize(
                self.__call__,
                np.array(as_real(alpha0)),
                jac=self.grad,
                method="L-BFGS-B",
                options={"maxcor": 7, "ftol": 1e-14, "gtol": 1e-7, "maxls": 3},
            )
        if method == "BFGS":
            out = scipy.optimize.minimize(
                self.__call__,
                np.array(as_real(alpha0)),
                jac=self.grad,
                method="BFGS",
                options={"hess_inv0": self.hesspapx, "gtol": 1e-7},
            )
        return as_complex(out[0]).reshape(self.shape) * self.interaction

    def optimize(
        self,
        alpha0,
        funtol=5e-14,
        jactol=5e-14,
        lsmaxiter=3,
        maxmem=7,
        maxiter=1000,
        return_alpha=False,
    ):
        """
        Energy functional optimizer, recommended

        Args:
            alpha0: Initial guess of the correlation function, use self.initialized_gap there;
                matrix if self.invariant=False, else vector
            funtol: Precision of the functional
            jactol: Precsion of the gradiant
            lsmaxiter: Maximal linesearch iterations
            maxmem: Maximal memorized iteration steps
            maxiter: Maximal number of iterations
            return_alpha: Whether the correlation function should be returned. If false returns delta.
        Returns:
            Optimized delta/alpha, gradiant, number of iterations, number of functionals computed, iteration list, gradient list
        """
        coeff, energy, jac, niter, neval, niter_list, grad_list = optimize.custom_bfgs(
            fun=self,
            jac=self.grad,
            fun_and_jac=self.value_and_grad,
            H0=self.hesspapx,
            x0=np.array(as_real(alpha0)),
            funtol=funtol,
            jactol=jactol,
            lsmaxiter=lsmaxiter,
            maxmem=maxmem,
            maxiter=maxiter,
        )
        if return_alpha:
            if self.invariant:
                return (
                    self.diaper(as_complex(coeff)),
                    jac,
                    niter,
                    neval,
                    niter_list,
                    grad_list,
                )

            else:
                return (
                    as_complex(coeff).reshape(self.shape),
                    jac,
                    niter,
                    neval,
                    niter_list,
                    grad_list,
                )
        else:
            if self.invariant:
                return (
                    self.diaper(as_complex(coeff)* self.interaction),
                    jac,
                    niter,
                    neval,
                    niter_list,
                    grad_list,
                )

            else:
                return (
                    as_complex(coeff).reshape(self.shape) * self.interaction,
                    jac,
                    niter,
                    neval,
                    niter_list,
                    grad_list,
                )

    def optimize_size_scaling(
        self,
        start_n,
        stepsize,
        funtol=5e-14,
        jactol=5e-14,
        lsmaxiter=3,
        maxmem=7,
        maxiter=1000,
    ):
        """
        Energy functional optimizer, experimental, uses smaller solutions to guess larger ones

        Args:
            start_n: Number of lattice sites to start with
            stepsize: Size of steps to reach self.n
            funtol: Precision of the functional
            jactol: Precsion of the gradiant
            lsmaxiter: Maximal linesearch iterations
            maxmem: Maximal memorized iteration steps
            maxiter: Maximal number of iterations
            return_alpha: Whether the correlation function should be returned. If false returns delta.
        Returns:
            Optimized delta
        """
        n_array = np.arange(
            self.n - int((self.n - start_n) / stepsize) * stepsize, self.n + 1, stepsize
        )  # change
        ef = EnergyFunctional(
            n_array[0], nu=self.nu, tau=self.tau, U0=self.U0, mu=self.mu
        )
        delta, grad, niter, neval, niter_list, grad_list = ef.optimize(
            ef.initialized_gap("p"),
            funtol=funtol,
            jactol=jactol,
            lsmaxiter=lsmaxiter,
            maxmem=maxmem,
            maxiter=maxiter,
            return_alpha=True,
        )
        for n in n_array[1:]:
            # for i in range(len(delta.shape)):
            #    delta=np.insert(delta,(int(n/2)-1,)*stepsize,delta[int(n/2)-1,0],axis=i)
            # delta_new=np.zeros((n,n),dtype=delta.dtype)
            # for i in range(n):
            #    if i<int(n/2):
            #        delta_new[i]=np.insert(delta[i],(int((n-stepsize)/2)+i,)*stepsize,delta[i,int((n-stepsize)/2)+i])
            #    else:
            #        delta_new[i]=np.insert(delta[i],(i,)*stepsize,-delta[i,int((n-stepsize)/2)+i])
            # print(np.linalg.norm(delta_new+delta_new.T))
            # mid=int((n-stepsize)/2)
            # delta_new=np.zeros((n,n),dtype=delta.dtype)
            # for i in range(0,n-stepsize):
            #    diag = np.diag(delta,i)
            #    if i<mid:
            #        delta_new+=np.diag(np.insert(diag,(int(len(diag)/2),)*stepsize,diag[int(len(diag)/2)]),k=i)
            #    else:
            #        delta_new+=np.diag(diag,k=i+stepsize)
            # for i in range(stepsize):
            #    delta_new+=np.diag(np.ones((mid-i+stepsize+1,),dtype=delta.dtype)*delta[int(mid/2),int(3*mid/2)],k=i+mid)
            # diaper (diagonal apppender)
            mid = int((n - stepsize) / 2)
            delta_new = np.zeros((n, n), dtype=delta.dtype)
            for i in range(0, n - stepsize):
                diag = np.diag(delta, i)
                if i < mid:
                    delta_new += np.diag(
                        np.insert(diag, (mid,) * stepsize, diag[mid]), k=i
                    )
                else:
                    delta_new += np.diag(diag, k=i + stepsize)
            for i in range(stepsize):
                delta_new += np.diag(
                    np.ones((mid - i + stepsize + 1,), dtype=delta.dtype)
                    * delta[mid, 1],
                    k=i + mid,
                )
            delta_new -= delta_new.T
            ef = EnergyFunctional(n, nu=self.nu, tau=self.tau, U0=self.U0, mu=self.mu)
            delta, grad, niter, neval, niter_list, grad_list = ef.optimize(
                delta_new,
                funtol=funtol,
                jactol=jactol,
                lsmaxiter=lsmaxiter,
                maxmem=maxmem,
                maxiter=maxiter,
                return_alpha=True,
            )
            print("n: %s, steps: %s" % (ef.n, niter))
        return delta * ef.interaction

    def get_ew_const(self, method="const", periodic=False):
        """
        Computes the non-self-consistent eigenvalueproblem

        Args:
            method: deprecated
        Returns:
            Interaction, eigenvalues, eigenvector i ev[2*n,i]
        """
        dtype = np.float64
        H_tau = np.zeros((self.n * 2, self.n * 2), dtype=dtype)
        H_tau[: self.n, : self.n] -= np.eye(self.n) * self.mu
        H_tau[self.n :, self.n :] += np.eye(self.n) * self.mu
        H_tau[: self.n, : self.n] -= np.eye(self.n, k=1) * self.tau / 2
        H_tau[: self.n, : self.n] -= np.eye(self.n, k=-1) * self.tau / 2
        H_tau[self.n :, self.n :] += np.eye(self.n, k=1) * self.tau / 2
        H_tau[self.n :, self.n :] += np.eye(self.n, k=-1) * self.tau / 2
        if periodic:
            H_tau[self.n - 1, 0] -= self.tau / 2
            H_tau[0, self.n - 1] -= self.tau / 2
            H_tau[2 * self.n - 1, self.n] += self.tau / 2
            H_tau[self.n, 2 * self.n - 1] += self.tau / 2

        H_tau = jnp.array(H_tau)
        x_array = jnp.arange(self.n)

        def get_interaction(U0, n, nu, method="const"):
            interaction = np.zeros((n, n), dtype=dtype)
            interaction[:, 0] = 0
            lr_array = np.arange(1, n)

            if method == "bulk":
                interaction[:, 1:] = (
                    np.ones(n)[:, None]
                    * (-U0 * np.sin(np.pi / 2 * (lr_array[None, :])))
                    / np.power(lr_array.astype(dtype)[None, :], nu)
                )
            elif method == "full":
                interaction[:, 1:] = (
                    np.ones(n)[:, None]
                    * (-U0 * np.sin(np.pi / 2 * (lr_array[None, :])))
                    / np.power(lr_array.astype(dtype)[None, :], nu)
                    * (
                        1
                        - np.exp(
                            -(
                                np.min(
                                    [
                                        x_array[:, None] + 0 * lr_array[None, :],
                                        n - 1 - x_array[:, None] + lr_array[None, :],
                                    ],
                                    axis=0,
                                )
                            )
                        )
                    )
                    - 1.0
                    * U0
                    * np.cos(np.pi / 2 * (lr_array[None, :]))
                    / np.power(lr_array.astype(dtype)[None, :], nu)
                    * np.exp(
                        -(
                            0.5
                            * np.min(
                                [
                                    x_array[:, None] + 0 * lr_array[None, :],
                                    n - 1 - x_array[:, None] + lr_array[None, :],
                                ],
                                axis=0,
                            )
                        )
                    )
                    * np.cos(
                        np.pi
                        / 2
                        * np.min(
                            [
                                x_array[:, None] + 0 * lr_array[None, :],
                                n - 1 - x_array[:, None] + lr_array[None, :],
                            ],
                            axis=0,
                        )
                    )
                    ** 2
                )
            elif method == "const":
                interaction[:, 1:] = (
                    np.ones(n)[:, None]
                    * (-U0)
                    / np.power(lr_array.astype(dtype)[None, :], nu)
                )

            if periodic:  # shortest difference| not right!
                return interaction[
                    jnp.where(
                        jnp.abs(x_array[:, None] - x_array[None, :]) > n / 2,
                        n - jnp.abs(x_array[:, None] - x_array[None, :]),
                        jnp.abs(x_array[:, None] - x_array[None, :]),
                    ),
                ]

            return jnp.where(
                x_array[:, None] - x_array[None, :] >= 0,
                interaction[x_array[:, None], x_array[:, None] - x_array[None, :]],
                -interaction[
                    x_array[:, None], -(x_array[:, None] - x_array[None, :])
                ],  # ?
            )

        interaction = jnp.array(
            get_interaction(self.U0, self.n, self.nu, method=method)
        )

        # return interaction
        def compute_H(delta):
            H = H_tau.at[self.n :, : self.n].set(-jnp.conj((delta)))
            return H.at[: self.n, self.n :].set((delta))

        return interaction, *(jnp.linalg.eigh(compute_H(interaction)))

    def k_gap(self, delta):
        """Transforms the gap in the momentum representation

        Args:
            delta: gap
        Returns:
            delta[k], orderd like np.fft.fftfreq(n)
        """
        delta_k = np.fft.fft2(delta) / self.n
        return delta_k[
            self.x_array,
            -self.x_array,
        ]
    
    def get_winding_number(self, delta):        #look up berry phase
        """
        Computes the winding number in real space.

        Args:
            delta: gap
        Returns:
            Winding number
        """
        theta = np.arctan(delta.imag[0, 1] / delta[0, 1].real)
        delta_rot = delta.imag * np.sin(theta) + delta.real * np.cos(theta)
        h = self.H_tau[: self.n, : self.n] + delta_rot
        U_A, S, U_B_inv = np.linalg.svd(h)
        X_A = np.sum(
            [
                np.exp(1.0j * 2 * np.pi * (i + 1) / self.n)
                * np.outer(U_A.T.conj()[:, i], U_A[i, :])
                for i in range(self.n)
            ],
            axis=0,
        )
        X_B_inv = np.linalg.inv(
            np.sum(
                [
                    np.exp(1.0j * 2 * np.pi * (i + 1) / self.n)
                    * np.outer(U_B_inv[:, i], U_B_inv.T.conj()[i, :])
                    for i in range(self.n)
                ],
                axis=0,
            )
        )
        return (np.trace(scipy.linalg.logm(X_A @ X_B_inv)) / (2 * np.pi * 1.0j)).real
