import numpy as np

from needle.j7 import rho_bin, rho_from_counts


def test_rho_and_bins_toy():
    assert rho_from_counts(10, 5) == 0.5
    assert rho_from_counts(10, 10) == 1.0
    assert rho_from_counts(10, 90) == 9.0
    assert np.isnan(rho_from_counts(0, 3))
    assert rho_bin(0.5) == "rho<1"
    assert rho_bin(1.0) == "1<=rho<9"
    assert rho_bin(9.0) == "rho>=9"
    assert rho_bin(float("nan")) == "unknown"
