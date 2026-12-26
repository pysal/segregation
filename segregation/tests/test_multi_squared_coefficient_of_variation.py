import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.examples import load_example

from segregation.multigroup import MultiSquaredCoefVar


class TestMultiSquaredCoefficientofVariation:
    def test(self):
        s_map = gpd.read_file(load_example("Sacramento1").get_path("sacramentot2.shp"))
        groups_list = ["WHITE", "BLACK", "ASIAN", "HISP"]
        df = s_map[groups_list]
        index = MultiSquaredCoefVar(df, groups_list)
        np.testing.assert_almost_equal(index.statistic, 0.11875484641127525)

    def test_group_without_population(self):
        df = pd.DataFrame({"a": [10, 40, 25], "b": [30, 5, 25], "empty": [0, 0, 0]})
        # the index divides by the number of groups minus one
        expected = MultiSquaredCoefVar(df, ["a", "b"]).statistic / 2
        index = MultiSquaredCoefVar(df, ["a", "b", "empty"])
        np.testing.assert_allclose(index.statistic, expected)
