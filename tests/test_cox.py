import pickle
import warnings

import numpy as np
import pandas as pd
import polars as pl
import pytest
import scipy.linalg
import scipy.stats
from sklearn.exceptions import ConvergenceWarning

from firthmodels.cox import FirthCoxPH, _validate_survival_y


def _structured_y(event: np.ndarray, time: np.ndarray) -> np.ndarray:
    y = np.empty(len(time), dtype=[("event", bool), ("time", np.float64)])
    y["event"] = event
    y["time"] = time
    return y


class TestValidateSurvivalY:
    def test_accepts_structured_array(self):
        event = np.array([True, False, True])
        time = np.array([1.0, 2.0, 3.0])
        y = _structured_y(event, time)

        event_out, time_out = _validate_survival_y(y, n_samples=3)

        assert event_out.dtype == bool
        assert time_out.dtype == np.float64
        np.testing.assert_array_equal(event_out, event)
        np.testing.assert_allclose(time_out, time)

    def test_accepts_tuple_event_time(self):
        event = np.array([0, 1, 0], dtype=np.int64)
        time = np.array([5.0, 6.0, 7.0], dtype=np.float64)

        event_out, time_out = _validate_survival_y((event, time), n_samples=3)

        np.testing.assert_array_equal(event_out, np.array([False, True, False]))
        np.testing.assert_allclose(time_out, time)

    def test_rejects_event_values_not_binary(self):
        event = np.array([0, 2])
        time = np.array([1.0, 2.0])
        with pytest.raises(ValueError, match=r"event must contain only 0/1"):
            _validate_survival_y((event, time), n_samples=2)


class TestFirthCoxPH:
    def test_two_individual_example_matches_log3(self):
        # (Heinze and Schemper, 2001), Section 2: two individuals, one covariate.
        # The modified score has root exp(beta_hat) = 3.
        X = np.array([[1.0], [0.0]])
        time = np.array([1.0, 2.0])
        event = np.array([True, False])
        y = _structured_y(event, time)

        model = FirthCoxPH()
        model.fit(X, y)

        assert model.converged_
        np.testing.assert_allclose(model.coef_[0], np.log(3.0), rtol=1e-6, atol=1e-6)

    def test_lrt_single_parameter(self):
        X = np.array([[1.0], [0.0]])
        time = np.array([1.0, 2.0])
        event = np.array([True, False])
        y = _structured_y(event, time)
        model = FirthCoxPH().fit(X, y)

        model.lrt()

        # At beta = 0 the event's partial likelihood is 1/2, and the Fisher
        # information is the variance of x over the risk set, 0.25.
        null_loglik = np.log(0.5) + 0.5 * np.log(0.25)
        chi2 = 2.0 * (model.loglik_ - null_loglik)
        np.testing.assert_allclose(
            model.lrt_pvalues_[0], scipy.stats.chi2.sf(chi2, df=1)
        )
        np.testing.assert_allclose(
            model.lrt_bse_[0], abs(model.coef_[0]) / np.sqrt(chi2)
        )

    def test_breslow_baseline_hazard_two_individual(self):
        # Test Breslow estimator for two-individual example.
        # With beta = log(3):
        #   At time=1: risk set = {1,2}, S0 = exp(log(3)) + exp(0) = 4, H = 1/4
        X = np.array([[1.0], [0.0]])
        time = np.array([1.0, 2.0])
        event = np.array([True, False])
        y = _structured_y(event, time)

        model = FirthCoxPH().fit(X, y)

        np.testing.assert_array_equal(model.unique_times_, [1.0])
        np.testing.assert_allclose(model.cum_baseline_hazard_, [0.25], rtol=1e-6)
        np.testing.assert_allclose(
            model.baseline_survival_, np.exp(-model.cum_baseline_hazard_)
        )

    # With a shift of 680, the baseline hazard at x = 0 underflows to zero.
    @pytest.mark.parametrize("shift", [40.0, 680.0])
    def test_predictions_invariant_to_translation(self, shift):
        X = np.array([[1.0], [0.0]])
        time = np.array([1.0, 2.0])
        event = np.array([True, False])
        y = _structured_y(event, time)

        model = FirthCoxPH().fit(X, y)
        model_shifted = FirthCoxPH().fit(X + shift, y)

        np.testing.assert_allclose(model_shifted.coef_, model.coef_, rtol=1e-6)
        surv = model_shifted.predict_survival_function(X + shift)
        assert np.all((surv > 0) & (surv < 1))
        np.testing.assert_allclose(
            model_shifted.predict_cumulative_hazard_function(X + shift),
            model.predict_cumulative_hazard_function(X),
            rtol=1e-6,
        )

    @pytest.mark.parametrize("outlier", [400.0, 800.0])
    def test_large_eta_excluded_from_early_risk_set(self, outlier):
        X = np.array([[1.0], [0.0], [outlier]])
        time = np.array([3.0, 3.0, 1.0])
        event = np.array([True, False, False])

        model = FirthCoxPH().fit(X, _structured_y(event, time))
        clean = FirthCoxPH().fit(X[:2], _structured_y(event[:2], time[:2]))

        assert model.converged_
        np.testing.assert_allclose(model.coef_[0], np.log(3.0), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(model.bse_, clean.bse_, rtol=1e-6)

        model.lrt()
        clean.lrt()
        np.testing.assert_allclose(model.lrt_pvalues_, clean.lrt_pvalues_, rtol=1e-6)
        np.testing.assert_allclose(
            model.conf_int(method="pl"), clean.conf_int(method="pl"), rtol=1e-4
        )

        surv = model.predict_survival_function(X[:2])
        assert np.all((surv > 0) & (surv < 1))

    def test_matches_coxphf_with_monotone_likelihood(self, cox_separation_data):
        """Matches coxphf on data with monotone likelihood."""
        X, time, event = cox_separation_data
        y = _structured_y(event, time)

        model = FirthCoxPH()
        model.fit(X, y)

        expected_coef = np.array(
            [3.8815800583, 0.6042066427, -0.4202139201, 1.0415063080]
        )
        expected_bse = np.array(
            [1.4430190269, 0.1599607483, 0.2541800107, 0.3128784410]
        )
        expected_lr = 57.6071

        assert model.converged_
        np.testing.assert_allclose(model.coef_, expected_coef, rtol=1e-6)
        np.testing.assert_allclose(model.bse_, expected_bse, rtol=1e-6)

        # Absolute penalized log-likelihoods differ with coxphf by an
        # additive constant. Compare likelihood ratios instead.
        lr_stat = model._get_core_fit().likelihood_ratio_test(
            list(range(X.shape[1])), warm_start=True
        )
        np.testing.assert_allclose(lr_stat.chi_squared, expected_lr, rtol=1e-6)

        # LRT p-values
        model.lrt()
        expected_lrt_pvalues = np.array(
            [
                7.318984974e-09,  # separator
                1.686334002e-04,  # x1
                9.295083722e-02,  # x2
                8.463066114e-04,  # x3
            ]
        )
        np.testing.assert_allclose(model.lrt_pvalues_, expected_lrt_pvalues, rtol=1e-6)

        ci = model.conf_int(method="pl")
        # Profile likelihood CIs from coxphf (in log scale)
        expected_ci = np.array(
            [
                [1.9343469272, 8.7215676015],  # separator
                [0.2921186188, 0.9164270978],  # x1
                [-0.9217200647, 0.0699415336],  # x2
                [0.4348431279, 1.6550461482],  # x3
            ]
        )

        np.testing.assert_allclose(ci, expected_ci, rtol=1e-6)

    def test_accepts_pandas(self, cox_separation_data):
        X, time, event = cox_separation_data
        X_df = pd.DataFrame(X, columns=["x1", "x2", "x3", "x4"])
        event_s = pd.Series(event, name="event")
        time_s = pd.Series(time, name="time")

        model = FirthCoxPH().fit(X_df, (event_s, time_s))

        assert list(model.feature_names_in_) == ["x1", "x2", "x3", "x4"]
        model.lrt("x2")
        assert not np.isnan(model.lrt_pvalues_[1])

    def test_accepts_polars(self, cox_separation_data):
        X, time, event = cox_separation_data
        X_pl = pl.DataFrame(X, schema=["x1", "x2", "x3", "x4"])
        event_s = pl.Series("event", event)
        time_s = pl.Series("time", time)

        model = FirthCoxPH().fit(X_pl, (event_s, time_s))

        assert list(model.feature_names_in_) == ["x1", "x2", "x3", "x4"]
        model.lrt(["x2", "x4"])
        scores = model.predict(X_pl)
        assert scores.shape == (len(event),)

    def test_polars_non_numeric_raises(self):
        X = pl.DataFrame({"x1": [0, 1, 0], "x2": ["a", "b", "c"]})
        event = pl.Series("event", [1, 0, 1])
        time = pl.Series("time", [1.0, 2.0, 3.0])

        with pytest.raises(ValueError, match="could not convert|dtype"):
            FirthCoxPH().fit(X, (event, time))

    def test_polars_negative_time_raises(self):
        X = pl.DataFrame({"x1": [0, 1, 0], "x2": [0.1, 0.2, 0.3]})
        event = pl.Series("event", [1, 0, 1])
        time = pl.Series("time", [1.0, -1.0, 3.0])

        with pytest.raises(ValueError, match="non-negative"):
            FirthCoxPH().fit(X, (event, time))

    def test_polars_no_events_raises(self):
        X = pl.DataFrame({"x1": [0, 1, 0], "x2": [0.1, 0.2, 0.3]})
        event = pl.Series("event", [0, 0, 0])
        time = pl.Series("time", [1.0, 2.0, 3.0])

        with pytest.raises(ValueError, match="At least one event"):
            FirthCoxPH().fit(X, (event, time))

    def test_polars_lazyframe_raises(self, cox_separation_data):
        X, time, event = cox_separation_data
        X_pl = pl.DataFrame(X, schema=["x1", "x2", "x3", "x4"]).lazy()
        event_s = pl.Series("event", event)
        time_s = pl.Series("time", time)

        with pytest.raises(ValueError):
            FirthCoxPH().fit(X_pl, (event_s, time_s))

    def test_lrt_warm_start_matches(self, cox_separation_data):
        X, time, event = cox_separation_data
        y = _structured_y(event, time)

        model_warm = FirthCoxPH().fit(X, y)
        model_warm.lrt(warm_start=True)

        model_cold = FirthCoxPH().fit(X, y)
        model_cold.lrt(warm_start=False)

        np.testing.assert_allclose(
            model_cold.lrt_pvalues_, model_warm.lrt_pvalues_, rtol=1e-6
        )
        np.testing.assert_allclose(model_cold.lrt_bse_, model_warm.lrt_bse_, rtol=1e-6)

    def test_joint_lrt_matches_coxphf(self, cox_separation_data):
        X, time, event = cox_separation_data
        result = FirthCoxPH().fit(X, _structured_y(event, time)).joint_lrt([1, 2])

        # coxphftest from coxphf 1.13.4
        np.testing.assert_allclose(result.statistic, 17.2510409645963, rtol=1e-6)
        np.testing.assert_allclose(result.pvalue, 0.00017946677183478, rtol=1e-6)
        assert result.df == 2

    def test_failed_lrt_is_nan_and_can_retry(self):
        rng = np.random.default_rng(55)
        z = rng.standard_normal(50)
        X = 2 * np.column_stack([z, z + 0.3 * rng.standard_normal(50)])
        time = rng.exponential(1 / np.exp(X @ [1.0, -0.5]))
        event = rng.random(50) < 0.7
        # The full fit converges in 4 iterations. The constrained fit for parameter 1
        # needs more from a zero start, but not from the warm start.
        model = FirthCoxPH(max_iter=4).fit(X, (event, time))
        assert model.converged_

        with pytest.warns(ConvergenceWarning, match="LRT for parameter 1") as caught:
            model.lrt(1, warm_start=False)

        assert len(caught) == 1
        assert caught[0].filename == __file__
        assert np.isnan(model.lrt_pvalues_[1])
        assert np.isnan(model.lrt_bse_[1])

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model.lrt(1, warm_start=True)

        assert np.isfinite(model.lrt_pvalues_[1])
        assert np.isfinite(model.lrt_bse_[1])

    def test_nonconverged_full_fit_withholds_inference(self):
        X = np.array([[1.0], [0.0]])
        y = _structured_y(
            event=np.array([True, False]),
            time=np.array([1.0, 2.0]),
        )
        with pytest.warns(ConvergenceWarning, match="Maximum number of iterations"):
            model = FirthCoxPH(max_iter=1).fit(X, y)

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

    def test_rank_deficient_raises(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(8)
        X = np.column_stack([x, x])
        time = rng.uniform(1, 10, 8)
        event = rng.choice([True, False], size=8)
        event[0] = True
        y = _structured_y(event, time)

        with pytest.raises(scipy.linalg.LinAlgError, match="rank deficient"):
            FirthCoxPH().fit(X, y)

    def test_penalty_weight_zero_matches_lifelines_coxph(self):
        rng = np.random.default_rng(42)
        n = 100

        x1 = rng.standard_normal(n)
        x2 = rng.uniform(-1, 1, n)
        X = np.column_stack([x1, x2])

        beta_true = np.array([0.5, -0.3])
        eta = X @ beta_true

        baseline_hazard = 0.1
        survival_time = rng.exponential(1 / (baseline_hazard * np.exp(eta)))
        censor_time = rng.exponential(scale=10.0, size=n)

        time = np.minimum(survival_time, censor_time)
        event = survival_time <= censor_time
        y = _structured_y(event, time)

        model = FirthCoxPH(penalty_weight=0.0)
        model.fit(X, y)

        # reference values from lifelines CoxPHFitter
        expected_coef = np.array([0.524213441484833, -0.027371010108854982])
        expected_loglik = -200.1427020304977
        expected_bse = np.array([0.17439918364226892, 0.24924619900371428])

        np.testing.assert_allclose(model.coef_, expected_coef, rtol=1e-5)
        np.testing.assert_allclose(model.loglik_, expected_loglik, rtol=1e-5)
        np.testing.assert_allclose(model.bse_, expected_bse, rtol=1e-5)

    def test_integer_weights_match_duplicated_rows(self, cox_separation_data):
        X, time, event = cox_separation_data
        weights = np.arange(len(time)) % 3

        weighted = FirthCoxPH().fit(X, (event, time), sample_weight=weights)
        duplicated = FirthCoxPH().fit(
            np.repeat(X, weights, axis=0),
            (np.repeat(event, weights), np.repeat(time, weights)),
        )

        np.testing.assert_allclose(weighted.coef_, duplicated.coef_, rtol=1e-8)
        np.testing.assert_allclose(weighted.bse_, duplicated.bse_, rtol=1e-8)
        np.testing.assert_allclose(
            weighted.cum_baseline_hazard_, duplicated.cum_baseline_hazard_, rtol=1e-8
        )

    def test_offset_matches_coefficient_shift(self, cox_separation_data):
        X, time, event = cox_separation_data
        tight = {"penalty_weight": 0.0, "gtol": 1e-8, "xtol": 1e-8}
        model = FirthCoxPH(**tight).fit(X[:, 1:], (event, time))
        # An offset of 0.5 * x1 shifts the coefficient of x1 by -0.5.
        shifted = FirthCoxPH(**tight).fit(X[:, 1:], (event, time), offset=0.5 * X[:, 1])

        expected = model.coef_ - np.array([0.5, 0.0, 0.0])
        np.testing.assert_allclose(shifted.coef_, expected, rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(
            shifted.predict_survival_function(X[:, 1:], offset=0.5 * X[:, 1]),
            model.predict_survival_function(X[:, 1:]),
            rtol=1e-6,
        )

    def test_score_matches_pairwise_concordance(self, cox_separation_data):
        X, time, event = cox_separation_data
        time = np.round(time)  # ties in time, including events tied with censoring
        model = FirthCoxPH().fit(X, (event, time))
        risk = model.predict(X)

        concordant = comparable = 0.0
        for i in np.flatnonzero(event):
            # a sample censored at the event time is still at risk after it
            later = (time > time[i]) | ((time == time[i]) & ~event)
            comparable += later.sum()
            concordant += (risk[i] > risk[later]).sum()
            concordant += 0.5 * (risk[i] == risk[later]).sum()

        np.testing.assert_allclose(
            model.score(X, (event, time)), concordant / comparable, rtol=1e-12
        )

    def test_pickled_estimator_refits_for_inference(self, cox_separation_data):
        X, time, event = cox_separation_data
        X = X.copy()
        weights = np.arange(len(time)) % 3 + 0.5
        model = FirthCoxPH().fit(X, (event, time), sample_weight=weights)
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

    def test_threaded_inference_matches_serial(self, cox_separation_data):
        X, time, event = cox_separation_data
        y = _structured_y(event, time)
        serial = FirthCoxPH().fit(X, y)
        threaded = FirthCoxPH(n_jobs=2).fit(X, y)

        serial.lrt()
        threaded.lrt()
        np.testing.assert_array_equal(threaded.lrt_pvalues_, serial.lrt_pvalues_)
        np.testing.assert_array_equal(threaded.lrt_bse_, serial.lrt_bse_)
        np.testing.assert_array_equal(
            threaded.conf_int(method="pl"), serial.conf_int(method="pl")
        )
