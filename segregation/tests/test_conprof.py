import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.examples import load_example

from segregation.singlegroup import ConProf


class TestConProf:
    def test(self):
        s_map = gpd.read_file(load_example("Sacramento1").get_path("sacramentot2.shp"))
        df = s_map[["geometry", "HISP", "TOT_POP"]]
        index = ConProf(df, "HISP", "TOT_POP")
        np.testing.assert_almost_equal(index.statistic, 0.1376874794741899)

    def test_number_of_thresholds(self):
        df = pd.DataFrame({"group": [10, 40, 5, 60], "total": [100, 120, 80, 150]})
        assert len(ConProf(df, "group", "total").grid) == 1000
        index = ConProf(df, "group", "total", m=50)
        assert len(index.grid) == len(index.curve) == 50
