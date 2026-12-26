import geopandas as gpd
import numpy as np
from libpysal.examples import load_example

from segregation.singlegroup import RelativeClustering


class TestRelativeClustering:
    def test_population_pairs(self):
        data = gpd.GeoDataFrame(
            {"group": [3, 1], "total": [4, 3]},
            geometry=gpd.points_from_xy([0, 1], [0, 0]),
            crs=3857,
        )
        # Points have zero area, so only the two cross-unit pairs contribute.
        # Their common weight cancels in the ratio of within-group proximities.
        pxx = 2 * 3 * 1 / 4**2
        pyy = 2 * 1 * 2 / 3**2
        index = RelativeClustering(data, "group", "total")
        np.testing.assert_almost_equal(index.statistic, pxx / pyy - 1)

    def test(self):
        s_map = gpd.read_file(load_example("Sacramento1").get_path("sacramentot2.shp"))
        s_map = s_map.to_crs(s_map.estimate_utm_crs())
        df = s_map[["geometry", "HISP", "TOT_POP"]]
        index = RelativeClustering(df, "HISP", "TOT_POP")
        np.testing.assert_almost_equal(index.statistic, 0.2761672948524161)
