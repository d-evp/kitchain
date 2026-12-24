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


def from_real(array, shape):
    return array.view(np.complex128).reshape(shape)


def to_real(array):
    return array.flatten().view(np.float64)


class EnergyFunctional:
    def __init__(
        self, n, nu, tau, C0, U0, mu=0.0, B=0.0, T=0, dtype=np.complex128, periodic=False
    ) -> None:
        self.n = int(n)
        self.nu = nu
        self.tau = tau
        self.C0 = C0
        self.U0 = U0
        self.B = B
        self.dtype = dtype
        self.periodic = periodic
        self.x_array = jnp.arange(n)
        self.sigma_array = jnp.arange(2)
        self.T = T

        assert n > 0, "n must be a positive integer"
        assert isinstance(tau, (int, float)), "tau must be real"
        assert isinstance(C0, (int, float)), "C0 must be real"
        assert isinstance(U0, (int, float)), "U0 must be real"
        assert isinstance(B, (int, float)), "B must be real"

        M = np.zeros((4 * n, 4 * n), dtype=dtype)
        M[: 2 * n, : 2 * n] = np.eye(2 * n)
        self.M = M

        H_tau = np.zeros((4 * n, 4 * n), dtype=dtype)
        H_tau[: 2 * n, : 2 * n] -= np.eye(2 * n, k=2) * tau / 2
        H_tau[: 2 * n, : 2 * n] -= np.eye(2 * n, k=-2) * tau / 2
        H_tau[2 * n :, 2 * n :] += np.eye(2 * n, k=2) * tau / 2
        H_tau[2 * n :, 2 * n :] += np.eye(2 * n, k=-2) * tau / 2

        if periodic:
            H_tau[(2 * n - 2) : 2 * n, :2] -= np.eye(2) * tau / 2
            H_tau[:2, (2 * n - 2) : 2 * n] -= np.eye(2) * tau / 2
            H_tau[(4 * n - 2) : 4 * n, 2 * n : (2 + 2 * n)] += np.eye(2) * tau / 2
            H_tau[2 * n : (2 * n + 2), (4 * n - 2) : 4 * n] += np.eye(2) * tau / 2

        idi = np.eye(2 * n)
        ind_x, ind_y = np.indices([2 * n, 2 * n])
        if isinstance(mu, (float, int)):
            H_tau[: 2 * n, : 2 * n] -= (
                np.where(ind_x % 2 == 1, -idi, idi) * B + np.eye(2 * n) * mu
            )
            H_tau[2 * n :, 2 * n :] += (
                np.where(ind_x % 2 == 1, -idi, idi) * B + np.eye(2 * n) * mu
            )
        elif isinstance(mu, np.ndarray):
            assert mu.shape == (
                self.n,
            ), "mu must be of shape (n,) where each index represents one lattice site"
            mu_spin = np.diag(np.kron(mu, np.ones(2)))
            H_tau[: 2 * n, : 2 * n] -= (
                np.where(ind_x % 2 == 1, -idi, idi) * B + mu_spin
            )
            H_tau[2 * n :, 2 * n :] += (
                np.where(ind_x % 2 == 1, -idi, idi) * B + mu_spin 
            )
        else:
            raise TypeError("mu is not a scalar nor a ndarray")
        self.H_tau = jnp.array(H_tau)

        def get_interaction(C0, U0, n, nu):
            interaction = np.zeros((2, 2, n), dtype=dtype)
            interaction[:, :, 0] = -C0 * np.array([[0, 1], [1, 0]])
            lr_array = np.arange(1, n)
            interaction[:, :, lr_array] = -U0 / np.power(lr_array.astype(dtype), nu)
            if periodic:
                return interaction[
                    :,
                    :,
                    jnp.where(
                        jnp.abs(self.x_array[:, None] - self.x_array[None, :]) > n / 2,
                        n - jnp.abs(self.x_array[:, None] - self.x_array[None, :]),
                        jnp.abs(self.x_array[:, None] - self.x_array[None, :]),
                    ),
                ]
            return interaction[
                :, :, jnp.abs(self.x_array[:, None] - self.x_array[None, :])
            ]

        self.interaction = jnp.array(get_interaction(C0, U0, n, nu))
        self.inv_inter = np.where(self.interaction == 0, 0, 1 / self.interaction)
        self.shape = self.interaction.shape

    @partial(jit, static_argnums=0)
    def __call__(self, alpha_real):
        """Returns the energy functional, given a gap delta real flattend to real values"""
        # jnp.linalg.norm(delta_comp.transpose(2, 0, 3, 1).reshape((2 * self.n, 2 * self.n)),ord='nuc')
        alpha_comp = from_real(alpha_real, (2, 2, self.n, self.n))
        w = jnp.linalg.eigvalsh(self.H_whole(alpha_comp*self.interaction))

        delta_term = 0.5 * ( -(jnp.conj(alpha_comp) * self.interaction * alpha_comp).sum().real )
        
        z = (-w[:2*self.n]) / self.T      # z = E/T ≥ 0
        thermal_term = - 0.5 * ( jnp.sum(w[: 2*self.n]) ) - self.T * jnp.sum(jnp.logaddexp(0,z))

        if self.T == 0:
            return (
                0.5
                * (
                    jnp.sum(w[:2*self.n])
                    - (jnp.conj(alpha_comp) * self.interaction * alpha_comp).sum().real
                )
                #+ ((jnp.abs(delta_comp + delta_comp.transpose(1, 0, 3, 2))) ** 2).sum()
            )
        else:
            return (delta_term + thermal_term)

    @partial(jit, static_argnums=0)
    def grad(self, x):
        return jax.grad(self.__call__)(x)

    @partial(jit, static_argnums=0)
    def value_and_grad(self, x):
        """
        Evaluate the value and the gradient of the energy functional for given
        coefficients

        Args:
            coeff: Array of Fourier coefficients. Must be real numbers only!

        Returns:
            Value and gradient of the energy functional
        """

        return jax.value_and_grad(self.__call__)(x)

    @partial(jit, static_argnums=0)
    def hesspapx(self, x, v):
        """
        Approximate inverse Hessian based on the interaction

        Args:
            coeff: Array of Fourier coefficients. Must be real numbers only!
            direction: Vector multiplied with the hessian matrix

        Returns:
            Hessian of the energy functional times direction vector
        """
        res = jnp.asarray(-to_real(from_real(v, self.shape) * self.inv_inter))
        return res.flatten()

    @partial(jit, static_argnums=0)
    def H_whole(self, delta):
        H = self.H_tau.at[2 * self.n :, : 2 * self.n].set(
            -jnp.conj((delta)).transpose(2, 0, 3, 1).reshape((2 * self.n, 2 * self.n))
        )
        return H.at[: 2 * self.n, 2 * self.n :].set(
            (delta).transpose(2, 0, 3, 1).reshape((2 * self.n, 2 * self.n))
        )

    @partial(jit, static_argnums=0)
    def eig(self, delta):
        """Returns the energy eigenvalues and the corresponding eigenvectors, given a gap delta"""
        w, v = jnp.linalg.eigh(self.H_whole(delta))
        return w, v

    @partial(jit, static_argnums=0)
    def density(self, H):
        w, v = jnp.linalg.eigh(H)
        return v @ self.M @ jnp.conj(v.T)

    @partial(jit, static_argnums=0)
    def compute_new_delta(self, delta):
        return (
            self.interaction
            * self.density(self.H_whole(delta))[
                self.sigma_array[:, None, None, None]
                + 2 * self.x_array[None, None, :, None],
                self.sigma_array[None, :, None, None]
                + 2 * self.x_array[None, None, None, :]
                + 2 * self.n,
            ]
        )

    def get_guess(self, method="rand"):
        """
        Gives a possible initalization for the gap
        methods:
            "rand": random
            "rand_damp": random with decay in y
            "s": s-wave
            "s+p": s+p-wave
        """
        n = self.n
        if method == "rand_damp":
            rng = np.random.default_rng()
            return (
                rng.random((2, 2, self.n, self.n), dtype=np.float64)
                + 1.0j * rng.random((2, 2, self.n, self.n), dtype=np.float64)
            ) * np.exp(
                -np.abs(
                    self.x_array[None, None, :, None]
                    - self.x_array[None, None, None, :]
                )
                * 2
            )
        if method == "rand":
            rng = np.random.default_rng()
            return rng.random(
                (2, 2, self.n, self.n), dtype=np.float64
            ) + 1.0j * rng.random((2, 2, self.n, self.n), dtype=np.float64)
        if method == "rand_s_channel":
            rng = np.random.default_rng()
            return (
                np.array([[0, 1], [1, 0]])[:, :, None, None]
                * (
                    rng.random((self.n, self.n), dtype=np.float64)
                    + 1.0j * rng.random((self.n, self.n), dtype=np.float64)
                )[None, None, :, :]
            ) * np.exp(
                -np.abs(
                    self.x_array[None, None, :, None]
                    - self.x_array[None, None, None, :]
                )
                * 0.5
            )
        if method == "s":
            delta = np.zeros((2, 2, n, n))
            delta[0, 1, :, :] = np.eye(n)  # adds s-wave ansatz
            return delta * (1.0 + 1.0j)
        if method == "s+p":
            delta = np.zeros((2, 2, n, n))
            delta[0, 1, :, :] = np.eye(n)  # adds s-wave ansatz
            delta[0, 0, :, :] = np.eye(n, k=1) * 0.1  # adds p-wave ansatz
            delta[1, 1, :, :] = np.eye(n, k=1) * 0.1
            return delta * (1.0 + 1.0j)

    def asym_delta(self, delta):
        return (delta - delta.transpose(1, 0, 3, 2)) / 2

    def initialized_gap(self, method="rand"):
        """Returns a rightly symmetrized guess from "get guess" """
        return self.asym_delta(self.get_guess(method))

    def optimize_fix(self, delta, niter=1000, xtol=1e-15):
        for iter in range(niter):
            delta_new = self.compute_new_delta(delta)
            grad = np.linalg.norm(delta_new - delta)
            delta = delta_new
            print("Iterationstep: %s, " % iter + "Residual: %s" % grad)
            if jnp.isclose(grad, 0, atol=xtol):
                break
        return delta

    def optimize_scipy(self, init, method="L-BFGS"):
        delta = self.initialized_gap(init)
        if method == "L-BFGS":
            out = scipy.optimize.minimize(
                self.__call__,
                to_real(delta),
                jac=self.grad,
                method="L-BFGS-B",
                options={"maxcor": 7, "ftol": 1e-14, "gtol": 1e-7, "maxls": 3},
            )
        if method == "BFGS":
            out = scipy.optimize.minimize(
                self.__call__,
                to_real(delta),
                jac=self.grad,
                method="BFGS",
                options={"hess_inv0": self.hesspapx, "gtol": 1e-7},
            )
        return from_real(out[0], self.shape)

    def optimize(
        self, delta0, funtol=5e-14, jactol=5e-14, lsmaxiter=3, maxmem=7, maxiter=1000
    ):
        """Uses the L-BFGS algorithm by Andreas, Thorsten and Daniel to find the gap that minimize the energy functional
        delta0: initial delta
        """
        coeff, energy, jac, niter, neval, niter_list, grad_list= optimize.custom_bfgs(
            fun=self,
            jac=self.grad,
            fun_and_jac=self.value_and_grad,
            H0=self.hesspapx,
            x0=to_real(delta0),
            funtol=funtol,
            jactol=jactol,
            lsmaxiter=lsmaxiter,
            maxmem=maxmem,
            maxiter=maxiter,
        )
        return np.array(from_real(coeff, self.shape)*self.interaction), jac, niter, neval

    def phase_check(self, delta):
        delta_y = delta[
            :, :, self.x_array[:, None], self.x_array[:, None] - self.x_array[None, :]
        ]
        s = np.abs(delta_y[:, :, :, 0]).sum() / (4 * self.n)
        p = np.abs((delta_y[:, :, :, 1] - delta_y[:, :, :, -1]) / 2.0j).sum() / (
            4 * self.n
        )
        return s, p

    def k_gap(self, delta):
        """Transforms the gap in the momentum representation"""
        delta_k = np.fft.fft2(delta) / self.n
        return delta_k[
            :,
            :,
            self.x_array,
            -self.x_array,
        ]
    
    def get_k_wind_sign(self,delta):
        delta_rot=delta
        theta=np.arctan(delta[0,0][0,1].real/delta[0,0].imag[0,1])
        delta_rot[0,0]=(delta[0,0].real*np.sin(theta)+delta[0,0].imag*np.cos(theta))*1.j
        delta_rot[1,1]=delta_rot[0,0]
        delta_k=self.k_gap(delta_rot)
        freqs=np.fft.fftfreq(self.n)
        h=delta_k-np.eye(2)[:,:,None]*np.cos(2*np.pi*freqs[None,None,:])
        h=h.transpose(2,0,1)
        A=-np.matmul(h,h.transpose(0,2,1)[::-1,:,:])
        return np.sign(np.linalg.det(A[int((self.n-1)/2)])/np.linalg.det(A[0]))


    #
    #def winding_number(self,delta):
    #    w,v=self.eig(delta)
    #    v.reshape
    #    """neg_v=v[2*self.n:,:2*self.n][
    #            self.sigma_array[:, None,]
    #            + 2 * self.x_array[None, :],:
    #        ]
    #    P = np.dot(neg_v[0], neg_v[0].conj().T)
    #    Q = np.eye(P.shape[0]) - 2 * P
    #    w_up=np.trace(Q).real / self.n
    #    P = np.dot(neg_v[1], neg_v[1].conj().T)
    #    Q = np.eye(P.shape[0]) - 2 * P
    #    w_down=np.trace(Q).real / self.n
    #    """
    #    neg_v=v[:,:2*self.n].reshape(self.n,2,2,2*self.n)
#
    #    A_B=(np.unwrap(np.angle(np.sum(np.conj(ev_shift[:-1])*ev_shift[1:],axis=1)),axis=0))
    #    w=np.sum(A_B,axis=0)/(2*np.pi)
    #    return w_up, w_down
    #
    def get_winding_number(self, delta):
        delta_rot=delta
        for i in range(2):
            for j in range(2):
                if (delta[i,j][0,1].real==0):
                    delta_rot[i,j].imag
                    break
                theta=np.arctan(delta[i,j].imag[0,1]/delta[i,j][0,1].real)
                delta_rot[i,j]=delta[i,j].imag*np.sin(theta)+delta[i,j].real*np.cos(theta)
        h=self.H_tau[:2*self.n, :2*self.n]+delta_rot.transpose(2, 0, 3, 1).reshape((2 * self.n, 2 * self.n))
        U_A,S,U_B_inv=np.linalg.svd(h)
        X_A=np.sum([np.exp(1.j*2*np.pi*(i+1)/(2*self.n))*np.outer(U_A.T.conj()[:,i],U_A[i,:]) for i in range(2*self.n)],axis=0)
        X_B_inv=np.linalg.inv(np.sum([np.exp(1.j*2*np.pi*(i+1)/(2*self.n))*np.outer(U_B_inv[:,i],U_B_inv.T.conj()[i,:]) for i in range(2*self.n)],axis=0))
        return (np.trace(scipy.linalg.logm(X_A@X_B_inv))/(2*np.pi*1.j)).real