import numpy as np
import pytest
from lmfit import Model

from peaks.core.fitting.models import GaussianConvolvedFitModel


def _delta(x, amp=1.0):
    y = np.zeros_like(x)
    y[len(x) // 2] = amp
    return y


@pytest.mark.parametrize("n_points", [21, 201])
def test_sigma_conv_in_axis_units(n_points):
    # Convolving a delta must give a Gaussian of exactly the requested sigma
    x = np.linspace(-1, 1, n_points)
    sigma = 1.5 * (x[1] - x[0])
    model = GaussianConvolvedFitModel(Model(_delta))
    y = model.eval(model.make_params(amp=1.0, sigma_conv=sigma), x=x)
    measured = np.sqrt(np.sum(y * x**2) / np.sum(y))
    assert measured == pytest.approx(sigma, rel=1e-3)
