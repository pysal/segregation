import geopandas as gpd
import numpy as np
import pytest
from libpysal.examples import load_example
from libpysal.weights import Queen
from shapely import box

from segregation.local import LocalRelativeCentralization


@pytest.fixture
def grid():
    # uneven spacing, so that no two neighbors are equally far from a unit
    rng = np.random.default_rng(0)
    x, y = rng.uniform(1, 2, (2, 6)).cumsum(axis=1)
    return gpd.GeoDataFrame(
        {"group": rng.integers(1, 100, 25), "total": 200},
        geometry=[
            box(x[i], y[j], x[i + 1], y[j + 1]) for i in range(5) for j in range(5)
        ],
        crs="EPSG:3857",
    )


class TestLocalRelativeCentralization:
    def test(self):
        s_map = gpd.read_file(load_example("Sacramento1").get_path("sacramentot2.shp"))
        df = s_map[["geometry", "BLACK", "TOT_POP"]]
        index = LocalRelativeCentralization(df, "BLACK", "TOT_POP")
        np.testing.assert_almost_equal(
            index.statistics[0:10],
            np.array(
                [
                    0.03443055,
                    -0.29063264,
                    -0.19110976,
                    0.24978919,
                    0.01252249,
                    0.61152941,
                    0.78917647,
                    0.53129412,
                    0.04436346,
                    -0.20216325,
                ]
            ),
        )

    def test_w_unchanged(self, grid):
        w = Queen.from_dataframe(grid, use_index=True)
        neighbors = {k: list(v) for k, v in w.neighbors.items()}
        first = LocalRelativeCentralization(grid, "group", "total", w=w)
        second = LocalRelativeCentralization(grid, "group", "total", w=w)
        assert w.neighbors == neighbors
        np.testing.assert_allclose(first.statistics, second.statistics)

    def test_index(self, grid):
        # neither the index labels nor the order of the rows should matter
        def statistics(df):
            w = Queen.from_dataframe(df, use_index=True)
            return LocalRelativeCentralization(df, "group", "total", w=w).statistics

        expected = statistics(grid)
        labeled = grid.set_index("tract_" + grid.index.astype(str))
        np.testing.assert_allclose(statistics(labeled), expected)
        shuffled = grid.sample(frac=1, random_state=0)
        np.testing.assert_allclose(statistics(shuffled), expected[shuffled.index])
