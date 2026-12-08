"""Interaction Segregation Index."""

__author__ = (
    "Renan X. Cortes <renanc@ucr.edu>, "
    "Sergio J. Rey <sergio.rey@ucr.edu>, "
    "and Elijah Knaap <elijah.knaap@ucr.edu>"
)

import geopandas as gpd
import numpy as np

from .._base import SingleGroupIndex, SpatialImplicitIndex


def _interaction(data, group_pop_var, total_pop_var):
    """Calculate Interaction index.

    Parameters
    ----------
    data : pandas.DataFrame or geopandas.GeoDataFrame
        Dataframe or geodataframe if spatial index holding data for location of interest
    group_pop_var : str
        Variable containing the population count of the group of interest
    total_pop_var : str
        Variable in data that contains the total population count of the unit

    Returns
    ----------
    statistic : float
        MinMax index statistic value
    core_data : pandas.DataFrame
        A pandas DataFrame that contains the columns used to perform the estimate.

    Notes
    -----
    Based on Massey, Douglas S., and Nancy A. Denton. "The dimensions of
    residential segregation." Social forces 67.2 (1988): 281-315.

    Reference: :cite:`massey1988dimensions`.
    """
    x = np.array(data[group_pop_var])
    t = np.array(data[total_pop_var])

    if any(t < x):
        raise ValueError(
            "Group of interest population must equal or lower "
            "than the total population of the units."
        )

    yi = t - x

    X = x.sum()
    xPy = np.nansum((x / X) * (yi / t))

    if not isinstance(data, gpd.GeoDataFrame):
        core_data = data[[group_pop_var, total_pop_var]]

    else:
        core_data = data[[group_pop_var, total_pop_var, data.geometry.name]]

    return xPy, core_data


class Interaction(SingleGroupIndex, SpatialImplicitIndex):
    """Interaction Index.

    Parameters
    ----------
    data : pandas.DataFrame or geopandas.GeoDataFrame, required
        dataframe or geodataframe if spatial index holding data for location of interest
    group_pop_var : str, required
        name of column on dataframe holding population totals for focal group
    total_pop_var : str, required
        name of column on dataframe holding total overall population
    w : libpysal.weights.KernelW, optional
        lipysal spatial kernel weights object used to define an egohood
    network : pandarm.Network
        pandarm Network object representing the study area
    distance : int
        Maximum distance (in units of geodataframe CRS)
        to consider the extent of the egohood
    decay : str
        type of decay function to apply. Options include
    precompute : bool
        Whether to precompute the pandarm Network object

    Attributes
    ----------
    statistic : float
        Interaction Index
    core_data : pandas.DataFrame
        A pandas DataFrame that contains the columns used to perform the estimate.

    Notes
    -----
    The index is defined as

    .. math::
        {}_x P_y^* = \\sum_{i=1}^{n} \\frac{x_i}{X} \\frac{y_i}{t_i}

    where :math:`x_i` and :math:`t_i` are the group and total population of
    unit :math:`i`, :math:`y_i = t_i - x_i` is the rest of the population
    and :math:`X = \\sum_i x_i`. It is the share of the rest of the population
    in the unit of an average member of the group.

    Based on Massey, Douglas S., and Nancy A. Denton. "The dimensions of
    residential segregation." Social forces 67.2 (1988): 281-315.

    Reference: :cite:`massey1988dimensions`.
    """

    def __init__(
        self,
        data,
        group_pop_var,
        total_pop_var,
        w=None,
        network=None,
        distance=None,
        decay=None,
        precompute=None,
        function="triangular",
        **kwargs,  # noqa: ARG002 - Unused method argument - fails multiple tests
    ):
        """Init."""

        SingleGroupIndex.__init__(self, data, group_pop_var, total_pop_var)
        if any([w, network, distance]):
            SpatialImplicitIndex.__init__(
                self, w, network, distance, decay, function, precompute
            )
        aux = _interaction(self.data, self.group_pop_var, self.total_pop_var)

        self.statistic = aux[0]
        self.data = aux[1]
        self._function = _interaction
