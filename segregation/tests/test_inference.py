import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from libpysal.examples import load_example
from scipy import stats

from segregation.inference import SingleValueTest, TwoValueTest
from segregation.multigroup import MultiDissim
from segregation.singlegroup import Dissim


class TestInference:
    @pytest.mark.parametrize("null_approach", ["random_label", "bootstrap"])
    def test_comparative_tails(self, null_approach):
        data = gpd.GeoDataFrame(
            {
                "even": [45, 52, 48, 54, 50, 47, 51, 53],
                "clustered": [5, 8, 6, 2, 90, 92, 93, 95],
                "total": [100] * 8,
            },
            geometry=gpd.points_from_xy(range(8), [0] * 8),
        )
        less = Dissim(data, "even", "total")
        more = Dissim(data, "clustered", "total")
        options = {
            "null_approach": null_approach,
            "iterations_under_null": 32,
            "n_jobs": 1,
        }

        for tail_options in ({}, {"two_tailed": False}):
            np.random.seed(123)
            result = TwoValueTest(less, more, **options, **tail_options)
            if null_approach == "random_label":
                upper = (result.est_sim > result.est_point_diff).mean()
                lower = (result.est_sim < result.est_point_diff).mean()
            else:
                first, second = result.est_sim
                t = (first.mean() - second.mean()) / np.hypot(
                    np.std(first), np.std(second)
                )
                upper, lower = stats.t.sf(t, 31), stats.t.cdf(t, 31)
            # The first index is smaller, so the right tail is the larger one.
            assert upper > 0.5
            expected = upper if tail_options else 2 * min(upper, lower)
            assert result.p_value == pytest.approx(expected)

    def test(self):
        groups_list = ["WHITE", "BLACK", "ASIAN", "HISP"]
        s_map = gpd.read_file(load_example("Sacramento1").get_path("sacramentot2.shp"))
        s_map[groups_list] = s_map[groups_list].astype(int)
        # note need to recast as datafrme
        s_map_no_geom = s_map.drop(columns=["geometry"])

        index1 = Dissim(s_map, "HISP", "TOT_POP")
        index2 = Dissim(s_map, "BLACK", "TOT_POP")

        m_index = MultiDissim(s_map, groups_list)

        m_index_1 = MultiDissim(s_map[0:200], groups_list)
        m_index_2 = MultiDissim(s_map[200:], groups_list)

        # Single Value Tests #
        np.random.seed(123)
        res = SingleValueTest(
            index1,
            null_approach="systematic",
            iterations_under_null=50,
            backend="multiprocessing",
        )
        np.testing.assert_almost_equal(res.est_sim.mean(), 0.017621, decimal=2)

        index1_no_geom = Dissim(s_map_no_geom, "HISP", "TOT_POP")

        np.random.seed(123)
        res = SingleValueTest(
            index1_no_geom,
            null_approach="systematic",
            iterations_under_null=50,
            backend="multiprocessing",
        )
        np.testing.assert_almost_equal(res.est_sim.mean(), 0.017621, decimal=2)

        np.random.seed(123)
        res = SingleValueTest(
            index1, null_approach="bootstrap", iterations_under_null=50
        )
        np.testing.assert_almost_equal(res.est_sim.mean().round(2), 0.32, decimal=2)

        np.random.seed(123)
        res = SingleValueTest(
            index1, null_approach="evenness", iterations_under_null=50
        )
        np.testing.assert_almost_equal(
            res.est_sim.mean(), 0.01596295861644252, decimal=2
        )

        np.random.seed(123)
        res = SingleValueTest(
            index1, null_approach="geographic_permutation", iterations_under_null=50
        )
        np.testing.assert_almost_equal(
            res.est_sim.mean(), 0.32184656076566864, decimal=2
        )

        np.random.seed(123)
        res = SingleValueTest(
            index1, null_approach="systematic_permutation", iterations_under_null=50
        )
        np.testing.assert_almost_equal(res.est_sim.mean().round(2), 0.016, decimal=2)

        np.random.seed(123)
        res = SingleValueTest(
            index1, null_approach="even_permutation", iterations_under_null=50
        )
        np.testing.assert_almost_equal(
            res.est_sim.mean(), 0.01619436868061094, decimal=2
        )

        np.random.seed(123)
        res = SingleValueTest(
            m_index, null_approach="bootstrap", iterations_under_null=50
        )
        np.testing.assert_almost_equal(res.est_sim.mean().round(2), 0.41, decimal=2)

        np.random.seed(123)
        res = SingleValueTest(
            m_index, null_approach="evenness", iterations_under_null=50
        )
        np.testing.assert_almost_equal(
            res.est_sim.mean(), 0.01633979237418177, decimal=2
        )

        np.random.seed(123)
        res = SingleValueTest(
            m_index, null_approach="person_permutation", iterations_under_null=50
        )
        np.testing.assert_almost_equal(
            res.est_sim.mean(), 0.01633979237418177, decimal=2
        )

        # Two Value Tests #
        np.random.seed(123)
        res = TwoValueTest(
            index1,
            index2,
            null_approach="random_label",
            iterations_under_null=50,
            backend="multiprocessing",
        )
        np.testing.assert_almost_equal(
            res.est_sim.mean(), -0.0031386146371949076, decimal=2
        )

        np.random.seed(123)
        res = TwoValueTest(
            index1,
            index2,
            null_approach="composition",
            iterations_under_null=50,
        )
        np.testing.assert_almost_equal(
            res.est_sim.mean(), -0.005032145622504718, decimal=2
        )

        np.random.seed(123)
        res = TwoValueTest(
            index1,
            index2,
            null_approach="share",
            iterations_under_null=50,
        )
        np.testing.assert_almost_equal(
            res.est_sim.mean(), -0.034350440515125, decimal=2
        )

        np.random.seed(123)
        res = TwoValueTest(
            index1,
            index2,
            null_approach="dual_composition",
            iterations_under_null=50,
        )
        np.testing.assert_almost_equal(
            res.est_sim.mean(), -0.004771386292706747, decimal=2
        )

        np.random.seed(123)
        res = TwoValueTest(
            m_index_1, m_index_2, null_approach="random_label", iterations_under_null=50
        )
        np.testing.assert_almost_equal(
            res.est_sim.mean(), -0.0024327144012562685, decimal=2
        )

        np.random.seed(123)
        res = TwoValueTest(
            m_index_1, m_index_2, null_approach="bootstrap", iterations_under_null=50
        )
        np.testing.assert_almost_equal(res.est_sim[0].mean(), 0.38738, decimal=2)

        np.random.seed(123)
        res = TwoValueTest(
            m_index_1,
            m_index_2,
            null_approach="person_permutation",
            iterations_under_null=50,
        )
        np.testing.assert_almost_equal(res.est_sim.mean(), 0.0, decimal=2)
