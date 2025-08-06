import numpy as np

from kitaev_solver.Gap_solver_spinless import as_real, as_complex, EnergyFunctional

CPLX_SOL = [1, 1, 2, 2, 3, 3, 4, 4]

def test_as_real():
    real_array = np.array([1,2,3])
    cplx_array = np.array([[1+1.j, 2+2.j],
                           [3+3.j, 4+4.j]])
    real = as_real(real_array)
    cplx = as_real(cplx_array)

    assert np.allclose(real, real_array)
    assert np.allclose(cplx, CPLX_SOL)

test_as_real()



