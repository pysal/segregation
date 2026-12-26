import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.examples import load_example

from segregation.multigroup import MultiInfoTheory


class TestMultiInformationTheory:
    def test(self):
        s_map = gpd.read_file(load_example("Sacramento1").get_path("sacramentot2.shp"))
        groups_list = ["WHITE", "BLACK", "ASIAN", "HISP"]
        df = s_map[groups_list]
        index = MultiInfoTheory(df, groups_list)
        np.testing.assert_almost_equal(index.statistic, 0.1710160297858887)

    def test_group_without_population(self):
        df = pd.DataFrame({"a": [10, 40, 25], "b": [30, 5, 25], "empty": [0, 0, 0]})
        expected = MultiInfoTheory(df, ["a", "b"]).statistic
        index = MultiInfoTheory(df, ["a", "b", "empty"])
        np.testing.assert_allclose(index.statistic, expected)
