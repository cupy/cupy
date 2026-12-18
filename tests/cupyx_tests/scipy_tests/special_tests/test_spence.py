from __future__ import annotations

from cupy import testing


@testing.with_requires('scipy')
class TestSpence:
    @testing.for_dtypes('fd')
    @testing.numpy_cupy_allclose(scipy_name='scp', rtol=1e-13)
    def test_real(self, xp, scp, dtype):
        x = xp.array([-1, 0, 0.25, 0.5, 1, 1.5, 2, 10, xp.nan], dtype=dtype)
        return scp.special.spence(x)

    @testing.for_dtypes('FD')
    @testing.numpy_cupy_allclose(scipy_name='scp', rtol=1e-13, atol=1e-14)
    def test_complex(self, xp, scp, dtype):
        z = xp.array([0, 1, 0.1j, 1 + 0.5j, 3 - 4j,
                      -1 + 0j, -1 + 1e-8j, -1 - 1e-8j], dtype=dtype)
        return scp.special.spence(z)
