import pickle
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import polars as pl
import pytest
import scipy.special
import scipy.stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.estimator_checks import estimator_checks_generator

from firthmodels import FirthLogisticRegression


class TestFirthLogisticRegression:
    """Tests for FirthLogisticRegression."""

    def test_matches_logistf_with_separation(self, separation_data):
        """Matches logistf on quasi-separated data."""
        X, y = separation_data
        model = FirthLogisticRegression()
        model.fit(X, y)
        model.lrt()
        ci = model.conf_int(alpha=0.05, method="pl")

        # coefficients
        expected_intercept = -0.4434562830
        expected_coef = np.array(
            [3.6577140153, 0.6759781501, -0.8633119501, 0.3385788510]
        )
        np.testing.assert_allclose(model.intercept_, expected_intercept, rtol=1e-4)
        np.testing.assert_allclose(model.coef_, expected_coef, rtol=1e-4)
        assert model.converged_

        # Wald standard errors from brglm2 1.0.1, which inverts the Fisher information
        expected_wald_bse = np.array(
            [1.5907658086, 0.2763740055, 0.3970783494, 0.1416492186, 0.3537771379]
        )
        np.testing.assert_allclose(model.bse_, expected_wald_bse, rtol=1e-4)

        # LRT
        expected_lrt_pvalues = np.array(
            [
                0.0002084147149,
                0.0093173148959,
                0.0236385713206,
                0.0055887969164,
                0.1997147194,
            ]
        )
        expected_lrt_bse = np.array(
            [0.9862809793, 0.2599729631, 0.3814979166, 0.1221874315, 0.3458113448]
        )
        np.testing.assert_allclose(model.lrt_pvalues_, expected_lrt_pvalues, rtol=1e-4)
        np.testing.assert_allclose(model.lrt_bse_, expected_lrt_bse, rtol=1e-4)

        # profile CI
        expected_lower = np.array(
            [1.3901042899, 0.1602568036, -1.6677883758, 0.0893054012, -1.16089382506]
        )
        expected_upper = np.array(
            [8.5876062114, 1.2568999211, -0.1135186948, 0.6572681313, 0.2295139209]
        )

        np.testing.assert_allclose(ci[:, 0], expected_lower, rtol=1e-4)
        np.testing.assert_allclose(ci[:, 1], expected_upper, rtol=1e-4)

    def test_fit_intercept_false(self, separation_data):
        """Fits without intercept."""
        X, y = separation_data
        n_features = X.shape[1]
        model = FirthLogisticRegression(fit_intercept=False)
        model.fit(X, y)

        assert model.intercept_ == 0.0
        assert len(model.coef_) == n_features

    def test_lrt_single_parameter(self):
        X = np.array([[0], [0], [0], [1], [1], [1]], dtype=float)
        y = np.array([0, 0, 1, 0, 1, 1])
        model = FirthLogisticRegression(fit_intercept=False).fit(X, y)

        model.lrt()

        # At beta = 0 every p is 0.5, so the Fisher information is 0.25 * sum(x**2).
        null_loglik = 6 * np.log(0.5) + 0.5 * np.log(0.25 * 3)
        chi2 = 2.0 * (model.loglik_ - null_loglik)
        np.testing.assert_allclose(
            model.lrt_pvalues_[0], scipy.stats.chi2.sf(chi2, df=1)
        )
        np.testing.assert_allclose(
            model.lrt_bse_[0], abs(model.coef_[0]) / np.sqrt(chi2)
        )

    def test_classes_encoded_correctly(self):
        """Handles arbitrary binary labels."""
        rng = np.random.default_rng(0)
        X = rng.standard_normal((50, 2))

        for labels in [(0, 1), (1, 2), (-1, 1)]:
            y = rng.choice(labels, 50)
            model = FirthLogisticRegression()
            model.fit(X, y)
            np.testing.assert_array_equal(model.classes_, sorted(labels))

    def test_prediction_methods_include_offset(self):
        X = np.arange(12, dtype=float).reshape(-1, 1)
        y = np.array([0, 1] * 6)
        offset = np.where(y == 1, 2.0, -2.0)
        model = FirthLogisticRegression().fit(X, y, offset=offset)

        expected_scores = X @ model.coef_ + model.intercept_ + offset
        expected_p1 = scipy.special.expit(expected_scores)
        expected_proba = np.column_stack([1 - expected_p1, expected_p1])

        np.testing.assert_allclose(
            model.decision_function(X, offset=offset), expected_scores
        )
        np.testing.assert_allclose(
            model.predict_proba(X, offset=offset), expected_proba
        )
        np.testing.assert_allclose(
            model.predict_log_proba(X, offset=offset), np.log(expected_proba)
        )
        np.testing.assert_array_equal(model.predict(X, offset=offset), y)
        assert model.score(X, y, offset=offset) == 1.0
        assert model.score(X, y) == 0.5

    def test_prediction_offset_defaults_to_zero(self):
        X = np.array([[-1.0], [0.0], [1.0], [2.0]])
        y = np.array([0, 0, 1, 1])
        model = FirthLogisticRegression().fit(X, y)
        zero_offset = np.zeros(X.shape[0])

        np.testing.assert_allclose(
            model.decision_function(X),
            model.decision_function(X, offset=zero_offset),
        )
        np.testing.assert_allclose(
            model.predict_proba(X),
            model.predict_proba(X, offset=zero_offset),
        )
        np.testing.assert_array_equal(
            model.predict(X),
            model.predict(X, offset=zero_offset),
        )

    def test_prediction_offset_validation(self):
        X = np.array([[-1.0], [0.0], [1.0], [2.0]])
        y = np.array([0, 0, 1, 1])
        model = FirthLogisticRegression().fit(X, y)

        with pytest.raises(ValueError, match="Length of offset"):
            model.predict_proba(X, offset=np.zeros(X.shape[0] - 1))

        with pytest.raises(ValueError, match="one-dimensional"):
            model.predict_proba(X, offset=np.zeros((X.shape[0], 1)))

    @pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
    def test_sklearn_compatible(self):
        """Passes sklearn's estimator checks."""
        for estimator, check in estimator_checks_generator(FirthLogisticRegression()):
            # the check's repeated-row data has fewer rows than parameters
            if check.func.__name__ == "check_sample_weight_equivalence_on_dense_data":
                continue
            check(estimator)

    def test_lrt_computes_on_demand(self, separation_data):
        """lrt() computes only requested features and accumulates results."""
        X, y = separation_data
        model = FirthLogisticRegression()
        model.fit(X, y)

        # After lrt(1), only index 1 should be populated
        model.lrt(1)
        assert np.isnan(model.lrt_pvalues_[0])
        assert not np.isnan(model.lrt_pvalues_[1])
        assert np.all(np.isnan(model.lrt_pvalues_[2:]))

        # After lrt([0, 3]), indices 0, 1, and 3 should be populated
        model.lrt([0, 3])
        assert not np.isnan(model.lrt_pvalues_[0])
        assert not np.isnan(model.lrt_pvalues_[1])
        assert np.isnan(model.lrt_pvalues_[2])
        assert not np.isnan(model.lrt_pvalues_[3])

    def test_lrt_warm_start_matches(self, separation_data):
        X, y = separation_data
        model_warm = FirthLogisticRegression().fit(X, y)
        model_warm.lrt(warm_start=True)

        model_cold = FirthLogisticRegression().fit(X, y)
        model_cold.lrt(warm_start=False)

        np.testing.assert_allclose(
            model_cold.lrt_pvalues_, model_warm.lrt_pvalues_, rtol=1e-6
        )
        np.testing.assert_allclose(model_cold.lrt_bse_, model_warm.lrt_bse_, rtol=1e-6)

    def test_failed_lrt_is_nan_and_can_retry(self):
        rng = np.random.default_rng(94)
        X = 3 * rng.standard_normal((60, 1))
        y = (rng.random(60) < 0.2).astype(int)
        # The full fit converges in 3 iterations. The constrained fit for parameter 0
        # needs more from a zero start, but not from the warm start.
        model = FirthLogisticRegression(max_iter=3).fit(X, y)
        assert model.converged_

        with pytest.warns(ConvergenceWarning, match="LRT for parameter 0") as caught:
            model.lrt(0, warm_start=False)

        assert len(caught) == 1
        assert caught[0].filename == __file__
        assert np.isnan(model.lrt_pvalues_[0])
        assert np.isnan(model.lrt_bse_[0])

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model.lrt(0, warm_start=True)

        assert np.isfinite(model.lrt_pvalues_[0])
        assert np.isfinite(model.lrt_bse_[0])

    def test_nonconverged_full_fit_withholds_inference(self):
        X = np.array([[0], [0], [0], [1], [1], [1]], dtype=float)
        y = np.array([0, 0, 1, 0, 1, 1])
        with pytest.warns(ConvergenceWarning, match="Maximum number of iterations"):
            model = FirthLogisticRegression(fit_intercept=False, max_iter=1).fit(X, y)

        assert not model.converged_
        assert np.isfinite(model.loglik_)
        assert np.isnan(model.bse_).all()

        with pytest.warns(
            ConvergenceWarning, match="full-model fit did not converge"
        ) as caught:
            model.lrt(0)

        assert len(caught) == 1
        assert caught[0].filename == __file__
        assert np.isnan(model.lrt_pvalues_[0])
        assert np.isnan(model.lrt_bse_[0])

        with pytest.warns(
            ConvergenceWarning, match="full-model fit did not converge"
        ) as caught:
            ci = model.conf_int(method="pl")

        assert len(caught) == 1
        assert caught[0].filename == __file__
        assert np.isnan(ci).all()

    def test_no_warning_when_halfstep_disabled(self):
        """max_halfstep=0 should not produce step-halving warnings."""
        X = np.array([[0], [0], [0], [1], [1], [1]], dtype=float)
        y = np.array([0, 0, 0, 1, 1, 1])

        model = FirthLogisticRegression(max_halfstep=0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model.fit(X, y)

    def test_converged_on_final_step(self, separation_data):
        X, y = separation_data
        model = FirthLogisticRegression().fit(X, y)
        assert model.converged_ and model.n_iter_ >= 2

        # max_iter equal to the steps needed certifies convergence on the
        # final permitted step
        refit = FirthLogisticRegression(max_iter=model.n_iter_)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            refit.fit(X, y)
        assert refit.converged_
        assert refit.n_iter_ == model.n_iter_

        short = FirthLogisticRegression(max_iter=model.n_iter_ - 1)
        with pytest.warns(ConvergenceWarning):
            short.fit(X, y)
        assert not short.converged_

    def test_lrt_with_string_feature_names(self, separation_data_df):
        X, y = separation_data_df
        model = FirthLogisticRegression().fit(X, y)

        # Test single string
        model.lrt("x1")
        assert not np.isnan(model.lrt_pvalues_[0])
        assert np.isnan(model.lrt_pvalues_[1])

        # Test list of strings
        model.lrt(["x2", "x4"])
        assert not np.isnan(model.lrt_pvalues_[1])
        assert np.isnan(model.lrt_pvalues_[2])
        assert not np.isnan(model.lrt_pvalues_[3])

        # Test mixed
        model.lrt([0, "x3"])
        assert not np.isnan(model.lrt_pvalues_[0])
        assert not np.isnan(model.lrt_pvalues_[2])

    def test_lrt_intercept_by_name(self, separation_data_df):
        X, y = separation_data_df
        model = FirthLogisticRegression().fit(X, y)

        model.lrt("intercept")
        assert np.all(np.isnan(model.lrt_pvalues_[:-1]))
        assert not np.isnan(model.lrt_pvalues_[-1])

    def test_lrt_intercept_raises_when_no_intercept(self, separation_data):
        X, y = separation_data
        model = FirthLogisticRegression(fit_intercept=False).fit(X, y)

        with pytest.raises(ValueError, match="Model has no intercept"):
            model.lrt("intercept")

    def test_lrt_string_raises_without_feature_names(self, separation_data):
        X, y = separation_data
        model = FirthLogisticRegression().fit(X, y)

        with pytest.raises(ValueError, match="No feature names available"):
            model.lrt("x1")

    def test_lrt_unknown_feature_raises(self, separation_data_df):
        X, y = separation_data_df
        model = FirthLogisticRegression().fit(X, y)

        with pytest.raises(KeyError, match="Unknown feature"):
            model.lrt("nonexistent")

    def test_joint_lrt_matches_logistf(self, separation_data_df):
        X, y = separation_data_df
        result = FirthLogisticRegression().fit(X, y).joint_lrt(["x2", "x3"])

        # logistftest from logistf 1.26.1
        np.testing.assert_allclose(result.statistic, 12.3894526806967, rtol=1e-6)
        np.testing.assert_allclose(result.pvalue, 0.00204016143317354, rtol=1e-6)
        assert result.df == 2

    def test_joint_lrt_of_nonconverged_fit_is_nan(self, separation_data):
        X, y = separation_data
        with pytest.warns(ConvergenceWarning, match="Maximum number of iterations"):
            model = FirthLogisticRegression(max_iter=1).fit(X, y)

        with pytest.warns(ConvergenceWarning, match="Joint LRT was not computed"):
            result = model.joint_lrt([1, 2])

        assert np.isnan(result.statistic)
        assert np.isnan(result.pvalue)
        assert result.df == 2

    def test_joint_lrt_rejects_invalid_feature_sets(self, separation_data):
        X, y = separation_data
        model = FirthLogisticRegression().fit(X, y)

        with pytest.raises(ValueError):
            model.joint_lrt([])
        with pytest.raises(ValueError):
            model.joint_lrt([1, 1])
        with pytest.raises(TypeError):
            model.joint_lrt(None)

    def test_accepts_pandas(self, separation_data_df):
        X, y = separation_data_df
        y = pd.Series(y, name="outcome")
        sample_weight = pd.Series(np.ones(len(y)), name="weight")
        offset = pd.Series(np.zeros(len(y)), name="offset")

        model = FirthLogisticRegression().fit(
            X, y, sample_weight=sample_weight, offset=offset
        )

        assert list(model.feature_names_in_) == ["x1", "x2", "x3", "x4"]

    def test_accepts_polars(self, separation_data_df):
        X, y = separation_data_df
        X = pl.from_pandas(X)
        y = pl.Series("y", y)
        sample_weight = pl.Series("weight", np.ones(len(y)))
        offset = pl.Series("offset", np.zeros(len(y)))

        model = FirthLogisticRegression().fit(
            X, y, sample_weight=sample_weight, offset=offset
        )

        assert list(model.feature_names_in_) == ["x1", "x2", "x3", "x4"]
        model.lrt(["x2", "x4"])
        proba = model.predict_proba(X)
        assert proba.shape == (len(y), 2)

    def test_polars_non_numeric_raises(self):
        X = pl.DataFrame({"x1": [0, 1, 0], "x2": ["a", "b", "c"]})
        y = pl.Series("y", [0, 1, 0])

        with pytest.raises(ValueError, match="could not convert|dtype"):
            FirthLogisticRegression().fit(X, y)

    def test_polars_lazyframe_raises(self, separation_data_df):
        X, y = separation_data_df
        X = pl.from_pandas(X).lazy()
        y = pl.Series("y", y)

        with pytest.raises(ValueError):
            FirthLogisticRegression().fit(X, y)

    def test_rank_deficient_design_raises(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(20)
        X = np.column_stack([x, 2 * x])
        y = rng.integers(0, 2, 20)

        with pytest.raises(np.linalg.LinAlgError, match="rank deficient"):
            FirthLogisticRegression().fit(X, y)

    def test_more_parameters_than_positive_weight_samples_raises(self):
        X = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        y = np.array([0, 1, 0])
        sample_weight = np.array([1.0, 1.0, 0.0])

        with pytest.raises(ValueError, match="positive-weight samples"):
            FirthLogisticRegression().fit(X, y, sample_weight=sample_weight)

    def test_penalty_weight_zero_matches_statsmodels_logit(self):
        rng = np.random.default_rng(42)
        n = 100
        X = rng.normal(size=(n, 2))
        y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(size=n) > 0).astype(int)

        model = FirthLogisticRegression(penalty_weight=0.0)
        model.fit(X, y)

        # reference values from statsmodels.Logit
        expected_coef = np.array([1.280948872082475, 0.8355492113556787])
        expected_intercept = -0.23946936192074375
        expected_loglik = -53.05056639711207
        expected_bse = np.array(
            [0.3234518226850226, 0.30390835495350266, 0.23902120281062053]
        )

        np.testing.assert_allclose(model.coef_, expected_coef, rtol=1e-5)
        np.testing.assert_allclose(model.intercept_, expected_intercept, rtol=1e-5)
        np.testing.assert_allclose(model.loglik_, expected_loglik, rtol=1e-5)
        np.testing.assert_allclose(model.bse_, expected_bse, rtol=1e-5)

    def test_memory_layouts_give_same_fit(self, separation_data):
        X, y = separation_data
        ref = FirthLogisticRegression().fit(np.ascontiguousarray(X), y)
        wide = np.zeros((X.shape[0], 2 * X.shape[1]))
        wide[:, ::2] = X

        for layout in (np.asfortranarray(X), wide[:, ::2]):
            model = FirthLogisticRegression().fit(layout, y)
            np.testing.assert_allclose(model.coef_, ref.coef_, rtol=1e-12)
            np.testing.assert_allclose(model.intercept_, ref.intercept_, rtol=1e-12)

    def test_lrt_index_out_of_range_raises(self, separation_data):
        X, y = separation_data
        model = FirthLogisticRegression().fit(X, y)

        for index in (-1, 5):
            with pytest.raises(IndexError, match="out of range"):
                model.lrt(index)

    def test_pickled_estimator_refits_for_inference(self, separation_data):
        X, y = separation_data
        X = X.copy()
        model = FirthLogisticRegression().fit(X, y)
        model.lrt(0)
        # the refit after unpickling uses the training data and options of the fit
        X *= 10
        model.set_params(max_iter=1)

        restored = pickle.loads(pickle.dumps(model))
        restored.lrt(1)
        model.lrt(1)

        np.testing.assert_allclose(restored.lrt_pvalues_[:2], model.lrt_pvalues_[:2])
        np.testing.assert_allclose(
            restored.conf_int(method="pl", features=[1])[1],
            model.conf_int(method="pl", features=[1])[1],
        )

    def test_profile_ci_cache_ignores_edits_to_returned_array(self, separation_data):
        X, y = separation_data
        expected = FirthLogisticRegression().fit(X, y).conf_int(method="pl")

        model = FirthLogisticRegression().fit(X, y)
        # Zeroing the returned array must not corrupt the cached bounds or prevent
        # uncomputed rows from being computed on later calls.
        ci = model.conf_int(method="pl", features=[0])
        ci[:] = 0.0

        np.testing.assert_array_equal(model.conf_int(method="pl"), expected)

    def test_failed_profile_bound_is_not_recomputed(self, separation_data):
        X, y = separation_data
        model = FirthLogisticRegression().fit(X, y)

        # With max_iter=1 every bound fails to converge.
        with pytest.warns(ConvergenceWarning, match="did not converge"):
            ci = model.conf_int(method="pl", max_iter=1)
        assert np.isnan(ci).all()

        # A repeat call would warn if it recomputed the failed bounds.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            repeat = model.conf_int(method="pl", max_iter=1)
        assert np.isnan(repeat).all()

    def test_concurrent_fits_match_sequential(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((500, 5))
        y = (rng.random(500) < scipy.special.expit(X @ rng.standard_normal(5))).astype(
            int
        )

        ref = FirthLogisticRegression().fit(X, y)

        with ThreadPoolExecutor(max_workers=4) as ex:
            fits = list(
                ex.map(lambda _: FirthLogisticRegression().fit(X, y), range(16))
            )

        for model in fits:
            np.testing.assert_array_equal(model.coef_, ref.coef_)
            np.testing.assert_array_equal(model.intercept_, ref.intercept_)
            assert model.loglik_ == ref.loglik_

    def test_threaded_inference_matches_serial(self, separation_data):
        X, y = separation_data
        serial = FirthLogisticRegression().fit(X, y)
        threaded = FirthLogisticRegression(n_jobs=2).fit(X, y)

        serial.lrt()
        threaded.lrt()
        np.testing.assert_array_equal(threaded.lrt_pvalues_, serial.lrt_pvalues_)
        np.testing.assert_array_equal(threaded.lrt_bse_, serial.lrt_bse_)
        np.testing.assert_array_equal(
            threaded.conf_int(method="pl"), serial.conf_int(method="pl")
        )

    def test_threaded_warnings_match_serial(self, separation_data):
        X, y = separation_data
        caught = []
        for n_jobs in (None, 2):
            model = FirthLogisticRegression(n_jobs=n_jobs).fit(X, y)
            # With max_iter=1 every bound fails to converge, so the captured warnings
            # verify that results are processed in feature order.
            with pytest.warns(ConvergenceWarning) as record:
                model.conf_int(method="pl", max_iter=1)
            caught.append([(str(w.message), w.filename) for w in record])

        assert caught[1] == caught[0]

    def test_rejects_zero_n_jobs(self, separation_data):
        X, y = separation_data
        with pytest.raises(ValueError, match="n_jobs"):
            FirthLogisticRegression(n_jobs=0).fit(X, y)

        model = FirthLogisticRegression().fit(X, y).lrt()
        model.set_params(n_jobs=0)
        # set_params after fit skips the check in fit, and every p-value is cached,
        # so only the check at the top of lrt() can raise.
        with pytest.raises(ValueError, match="n_jobs"):
            model.lrt()
