import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from peaks.core.display.plotting import plot_DCs


def test_plot_dcs_labels_the_axes_it_is_given():
    k = np.linspace(-1, 1, 50)
    dcs = xr.DataArray(
        np.exp(-((k[None] - [[-0.2], [0.0], [0.2]]) ** 2) / 0.01),
        dims=("eV", "k_par"),
        coords={"eV": [-0.2, -0.1, 0.0], "k_par": k},
    )
    fig, ax = plt.subplots()
    position = ax.get_position().bounds
    other = plt.figure()  # pyplot's current figure is now another one
    plot_DCs(dcs, ax=ax)
    assert ax.get_ylabel() == "Intensity [arb. units]"
    assert not other.axes  # nothing drawn on, or added to, the current figure
    assert ax.get_position().bounds == position  # no tight_layout on the caller's figure
    plt.close("all")


def test_plot_dcs_and_fit_test_leave_the_input_unchanged():
    import lmfit

    import peaks  # noqa: F401  (registers the accessors)

    k = np.linspace(-1, 1, 50)
    dcs = xr.DataArray(
        np.exp(-((k[None] - [[-0.2], [0.0], [0.2]]) ** 2) / 0.01),
        dims=("eV", "k_par"),
        coords={"eV": [-0.2, -0.1, 0.0], "k_par": k},
    ).pint.quantify({"eV": "eV", "k_par": "1/angstrom"})
    before = dcs.copy(deep=True)
    tree = xr.DataTree.from_dict(
        {f"dc{i}": dc.to_dataset(name="data") for i, dc in enumerate(dcs)}
    )
    for DCs in (dcs, list(dcs), tree):
        plot_DCs(DCs, norm=True, offset=0.5)
        xr.testing.assert_identical(dcs, before)
    model = lmfit.models.GaussianModel()
    dcs[0].plot_fit_test(model, model.make_params(center=0, sigma=0.1, amplitude=1))
    xr.testing.assert_identical(dcs, before)
    plt.close("all")
