import pytest

from peaks.core.utils.sample_data import ExampleData


@pytest.fixture
def poly_gold():
    return ExampleData.gold_reference4().sel(
        eV=slice(16.4, 17), theta_par=slice(-10, 10)
    )
