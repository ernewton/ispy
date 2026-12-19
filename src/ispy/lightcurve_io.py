"""Reading input lightcurve text files. Simulated lightcurves are astropy Tables, created in
`ispy.simulate`."""
import numpy as np


def read_lightcurve(path, time_column=0, flux_column=1):
    """
    Read a two-or-more-column text lightcurve.

    Any further columns, including an error column, are ignored: input flux errors are not
    propagated, because the output uncertainty comes from the Roman noise model instead.

    Parameters:
    path (str): The text file, readable with numpy.loadtxt
    time_column, flux_column (int): Column numbers, counting from 0 (default 0 and 1)

    Returns:
    tuple: (time, flux) arrays.
    """
    table = np.loadtxt(path, ndmin=2)
    if table.shape[1] <= max(time_column, flux_column):
        raise ValueError(f"{path} has {table.shape[1]} column(s); need at least "
                         f"{max(time_column, flux_column) + 1}.")
    return table[:, time_column], table[:, flux_column]
