import geopandas as gpd
import numpy as np
import pytest
from libpysal.examples import load_example
from shapely.geometry import box

from segregation.singlegroup import AbsoluteCentralization


class TestAbsoluteCentralization:
    def test(self):
        s_map = gpd.read_file(load_example("Sacramento1").get_path("sacramentot2.shp"))
        df = s_map[["geometry", "HISP", "TOT_POP"]]
        index = AbsoluteCentralization(df, "HISP", "TOT_POP")
        np.testing.assert_almost_equal(index.statistic, 0.6886275756281321)

    def test_haversine(self):
        s_map = gpd.read_file(load_example("Sacramento1").get_path("sacramentot2.shp"))
        df = s_map[["geometry", "HISP", "TOT_POP"]]
        # haversine on lon/lat should rank units by distance as euclidean
        # does on a projected CRS (UTM zone 10N)
        geographic = AbsoluteCentralization(
            df, "HISP", "TOT_POP", center=0, metric="haversine"
        )
        projected = AbsoluteCentralization(
            df.to_crs(32610), "HISP", "TOT_POP", center=0
        )
        np.testing.assert_almost_equal(
            geographic.statistic, projected.statistic, decimal=3
        )

    def test_geographic_area_latitude_weighting(self):
        # Two 1x1-degree polygons at 0N and 60N have identical area in square
        # degrees, but the 60N polygon covers roughly half the true ground area.
        gdf = gpd.GeoDataFrame(
            {"group": [50, 50], "total": [100, 100]},
            geometry=[box(0, 0, 1, 1), box(0, 60, 1, 61)],
            crs="EPSG:4326",
        )
        geographic = AbsoluteCentralization(
            gdf, "group", "total", center=0, metric="haversine"
        )
        projected = AbsoluteCentralization(
            gdf.to_crs("EPSG:6933"), "group", "total", center=0
        )
        # Square-degree areas would give ACE == 0.0 (equal area weights).
        assert geographic.statistic < -0.15
        np.testing.assert_almost_equal(
            geographic.statistic, projected.statistic, decimal=4
        )
