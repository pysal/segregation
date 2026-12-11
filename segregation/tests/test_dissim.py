import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.examples import load_example

from segregation.dynamics import compute_multiscalar_profile
from segregation.singlegroup import Dissim


class TestDissim:
    def test(self):
        s_map = gpd.read_file(load_example("Sacramento1").get_path("sacramentot2.shp"))
        df = s_map[["geometry", "HISP", "TOT_POP"]]
        index = Dissim(df, "HISP", "TOT_POP")
        np.testing.assert_almost_equal(index.statistic, 0.32184656076566864)

    def test_ignores_zero_population_without_invalid_division(self):
        df = pd.DataFrame({"group": [8, 2, 1, 0], "total": [10, 10, 10, 0]})
        expected = Dissim(df.iloc[:-1], "group", "total").statistic

        with np.errstate(divide="raise", invalid="raise"):
            actual = Dissim(df, "group", "total").statistic

        np.testing.assert_allclose(actual, expected)
