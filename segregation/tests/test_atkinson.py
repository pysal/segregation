import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.examples import load_example

from segregation.singlegroup import Atkinson


class TestAtkinson:
    def test(self):
        s_map = gpd.read_file(load_example("Sacramento1").get_path("sacramentot2.shp"))
        df = s_map[["geometry", "HISP", "TOT_POP"]]
        index = Atkinson(df, "HISP", "TOT_POP")
        np.testing.assert_almost_equal(index.statistic, 0.15079259382667654)

    def test_shape_parameter(self):
        df = pd.DataFrame(
            {"group": [10.0, 40.0, 5.0, 60.0], "total": [100.0, 120.0, 80.0, 150.0]}
        )
        x, t = df["group"].to_numpy(), df["total"].to_numpy()
        P = x.sum() / t.sum()
        p = x / t

        for b in (0.1, 0.5, 0.9):
            expected = 1 - (P / (1 - P)) * abs(
                ((1 - p) ** (1 - b) * p**b * t).sum() / (P * t.sum())
            ) ** (1 / (1 - b))
            index = Atkinson(df, "group", "total", b=b)
            np.testing.assert_almost_equal(index.statistic, expected)

        assert (
            Atkinson(df, "group", "total", b=0.1).statistic
            != Atkinson(df, "group", "total", b=0.9).statistic
        )
