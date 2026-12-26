import geopandas as gpd
import numpy as np
from libpysal.examples import load_example

from segregation.singlegroup import DistanceDecayInteraction, DistanceDecayIsolation


class TestDistanceDecayIsolation:
    def test(self):
        s_map = gpd.read_file(load_example("Sacramento1").get_path("sacramentot2.shp"))
        df = s_map[["geometry", "HISP", "TOT_POP"]]
        df = df.to_crs(df.estimate_utm_crs())
        index = DistanceDecayIsolation(df, "HISP", "TOT_POP")
        np.testing.assert_almost_equal(index.statistic, 0.19209385005262936)

    def test_isolation_and_interaction_sum_to_one(self):
        s_map = gpd.read_file(load_example("Sacramento1").get_path("sacramentot2.shp"))
        df = s_map[["geometry", "HISP", "TOT_POP"]]
        df = df.to_crs(df.estimate_utm_crs())
        isolation = DistanceDecayIsolation(df, "HISP", "TOT_POP").statistic
        interaction = DistanceDecayInteraction(df, "HISP", "TOT_POP").statistic
        np.testing.assert_allclose(isolation + interaction, 1)

    def test_equal_composition_gives_the_group_share(self):
        s_map = gpd.read_file(load_example("Sacramento1").get_path("sacramentot2.shp"))
        df = s_map[["geometry", "TOT_POP"]]
        df = df[df["TOT_POP"] > 0].to_crs(df.estimate_utm_crs())
        df["group"] = 0.3 * df["TOT_POP"]
        index = DistanceDecayIsolation(df, "group", "TOT_POP")
        np.testing.assert_allclose(index.statistic, 0.3)
