"""Tests for the paired Krippendorff alpha difference bootstrap interval.

The paired interface resamples units once and applies the same unit draws to both scoring
schemes, so the difference distribution preserves the within-unit pairing. The most strict
contract is that every returned replicate difference agrees with the difference obtained by
directly recomputing ``alpha`` on the corresponding resampled matrices to within 1e-10.
"""

from typing import Literal

import numpy as np
import pytest

import krippendorff
from krippendorff import (
    BootstrapDifferenceResult,
    BootstrapResult,
    PairedBootstrapResult,
    alpha,
    paired_bootstrap_ci,
)


@pytest.fixture
def nominal_pair() -> tuple[np.ndarray, np.ndarray]:
    a = np.array(
        [
            [np.nan, np.nan, np.nan, np.nan, np.nan, 3, 4, 1, 2, 1, 1, 3, 3, np.nan, 3],
            [1, np.nan, 2, 1, 3, 3, 4, 3, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
            [np.nan, np.nan, 2, 1, 3, 4, 4, np.nan, 2, 1, 1, 3, 3, np.nan, 4],
        ]
    )
    # Same 15 units, different ratings and a different partial-missingness pattern.
    b = np.array(
        [
            [np.nan, 2, np.nan, np.nan, np.nan, 3, 4, 1, 2, 1, 1, 3, 3, 2, 3],
            [1, np.nan, 2, 1, 3, 2, 4, 3, 2, np.nan, np.nan, 2, np.nan, np.nan, np.nan],
            [np.nan, np.nan, 2, 1, 3, 4, 4, 2, 2, 1, 1, 3, 3, np.nan, 4],
        ]
    )
    return a, b


@pytest.fixture
def ordinal_pair() -> tuple[np.ndarray, np.ndarray]:
    a = np.array(
        [
            [1, 2, 3, 3, 2, 1, 4, 1, 2, np.nan, np.nan, np.nan],
            [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, np.nan, 3],
            [np.nan, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, np.nan],
            [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, np.nan],
        ]
    )
    b = np.array(
        [
            [1, 2, 3, 3, 2, 1, 4, 1, 2, 2, 2, np.nan],
            [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, np.nan, 3],
            [2, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, np.nan],
            [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, 2],
        ]
    )
    return a, b


@pytest.fixture
def interval_pair() -> tuple[np.ndarray, np.ndarray]:
    a = np.array(
        [
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            [1, 2, 4, 4, 5, 6, 8, 8, 9, 10],
        ]
    )
    b = np.array(
        [
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            [1, 3, 3, 4, 5, 7, 8, 8, 10, 10],
        ]
    )
    return a, b


def _reproduced_weights(n_units: int, n_resamples: int, seed: int) -> np.ndarray:
    """Reproduce the canonical shared multinomial unit draws of the paired function."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_units, [1.0 / n_units] * n_units, size=n_resamples)


def test_paired_result_type_and_point_estimates(nominal_pair: tuple[np.ndarray, np.ndarray]) -> None:
    a, b = nominal_pair
    res = paired_bootstrap_ci(a, b, level_of_measurement="nominal", n_resamples=50, random_state=42)

    assert isinstance(res, BootstrapResult)
    assert isinstance(res, PairedBootstrapResult)
    assert isinstance(res, BootstrapDifferenceResult)
    assert PairedBootstrapResult is BootstrapResult
    assert BootstrapDifferenceResult is BootstrapResult

    point_a = alpha(a, level_of_measurement="nominal")
    point_b = alpha(b, level_of_measurement="nominal")
    assert np.isclose(res.alpha_a, point_a)
    assert np.isclose(res.alpha_b, point_b)
    assert np.isclose(res.alpha, point_a - point_b)
    assert res.difference == res.alpha
    assert res.diff == res.alpha
    assert res.delta == res.alpha
    assert res.alpha_1 == res.alpha_a
    assert res.alpha_2 == res.alpha_b
    assert len(res.confidence_interval) == 2
    assert res.ci_low == res.confidence_interval[0]
    assert res.ci_high == res.confidence_interval[1]
    assert res.ci_low < res.ci_high
    assert res.standard_error > 0.0
    assert res.q_value is None
    assert res.resamples is None
    assert res.resamples_a is None
    assert res.resamples_b is None


@pytest.mark.parametrize(
    ("pair_fixture", "level", "n_units"),
    [
        ("nominal_pair", "nominal", 15),
        ("ordinal_pair", "ordinal", 12),
        ("interval_pair", "interval", 10),
    ],
)
def test_paired_replicates_match_direct_difference_within_1e10(
    request: pytest.FixtureRequest,
    pair_fixture: str,
    level: Literal["nominal", "ordinal", "interval"],
    n_units: int,
) -> None:
    a, b = request.getfixturevalue(pair_fixture)
    n_resamples = 10
    seed = 42
    res = paired_bootstrap_ci(
        a,
        b,
        level_of_measurement=level,
        n_resamples=n_resamples,
        random_state=seed,
        return_distribution=True,
    )
    assert res.resamples is not None
    assert res.resamples.shape == (n_resamples,)
    assert res.resamples_a is not None and res.resamples_b is not None

    w_draws = _reproduced_weights(n_units, n_resamples, seed)
    max_error = 0.0
    for k in range(n_resamples):
        unit_cols = np.repeat(np.arange(n_units), w_draws[k])
        direct_a = alpha(a[:, unit_cols], level_of_measurement=level)
        direct_b = alpha(b[:, unit_cols], level_of_measurement=level)
        direct_diff = direct_a - direct_b
        error = abs(float(res.resamples[k]) - float(direct_diff))
        max_error = max(max_error, error)
        # The task contract: per-resample error no larger than one part in ten billion.
        assert error <= 1e-10, (k, error, res.resamples[k], direct_diff)
        assert np.isclose(res.resamples_a[k], direct_a, atol=1e-12)
        assert np.isclose(res.resamples_b[k], direct_b, atol=1e-12)

    assert max_error <= 1e-10
    # The paired distribution is exactly the difference of the two aligned side distributions.
    assert np.array_equal(res.resamples, res.resamples_a - res.resamples_b, equal_nan=True)


def test_paired_replicates_match_direct_difference_for_list_input(
    nominal_pair: tuple[np.ndarray, np.ndarray],
) -> None:
    a_arr, b_arr = nominal_pair
    a_list = a_arr.tolist()
    b_list = b_arr.tolist()
    n_units = a_arr.shape[1]
    seed = 42
    res = paired_bootstrap_ci(
        a_list,
        b_list,
        level_of_measurement="nominal",
        n_resamples=10,
        random_state=seed,
        return_distribution=True,
    )
    w_draws = _reproduced_weights(n_units, 10, seed)
    assert res.resamples is not None
    for k in range(10):
        unit_cols = np.repeat(np.arange(n_units), w_draws[k])
        direct = alpha(np.array(a_list)[:, unit_cols], level_of_measurement="nominal") - alpha(
            np.array(b_list)[:, unit_cols], level_of_measurement="nominal"
        )
        assert abs(res.resamples[k] - direct) <= 1e-10


def test_paired_identical_schemes_have_zero_width_interval(
    nominal_pair: tuple[np.ndarray, np.ndarray],
) -> None:
    a, _ = nominal_pair

    # Same array object for both schemes.
    res = paired_bootstrap_ci(
        a, a, level_of_measurement="nominal", n_resamples=500, random_state=42, return_distribution=True
    )
    assert res.alpha_a == res.alpha_b
    assert res.difference == 0.0
    assert res.standard_error == 0.0
    assert res.ci_low == 0.0
    assert res.ci_high == 0.0
    assert res.ci_high - res.ci_low == 0.0
    assert res.resamples is not None
    assert np.all(np.isfinite(res.resamples))
    assert np.all(res.resamples == 0.0)

    # Two equal-but-distinct inputs (lists and arrays) give the same exact zero difference.
    equal_copy = a.copy()
    res_copy = paired_bootstrap_ci(
        a.tolist(), equal_copy.tolist(), level_of_measurement="nominal", n_resamples=100, random_state=1
    )
    assert res_copy.confidence_interval == (0.0, 0.0)


def test_paired_swap_negates_difference_and_interval(
    nominal_pair: tuple[np.ndarray, np.ndarray],
) -> None:
    a, b = nominal_pair
    res_ab = paired_bootstrap_ci(
        a,
        b,
        level_of_measurement="nominal",
        n_resamples=300,
        random_state=42,
        return_distribution=True,
    )
    res_ba = paired_bootstrap_ci(
        b,
        a,
        level_of_measurement="nominal",
        n_resamples=300,
        random_state=42,
        return_distribution=True,
    )
    assert res_ab.resamples is not None and res_ba.resamples is not None

    assert res_ba.difference == -res_ab.difference
    assert np.array_equal(res_ba.resamples, -res_ab.resamples, equal_nan=True)
    assert np.isclose(res_ba.ci_low, -res_ab.ci_high, atol=1e-12)
    assert np.isclose(res_ba.ci_high, -res_ab.ci_low, atol=1e-12)
    assert np.isclose(res_ba.standard_error, res_ab.standard_error)

    # The sign flip is also exposed through the descriptive alias entry point.
    res_swap_alias = krippendorff.bootstrap_ci_difference(
        b,
        a,
        level_of_measurement="nominal",
        n_resamples=300,
        random_state=42,
        return_distribution=True,
    )
    assert np.isclose(res_swap_alias.ci_low, -res_ab.ci_high, atol=1e-12)
    assert np.isclose(res_swap_alias.ci_high, -res_ab.ci_low, atol=1e-12)


def test_paired_missing_values_follow_original_units() -> None:
    # Deliberately different missing patterns per scheme; columns are aligned by unit position.
    a = np.array(
        [
            [1.0, np.nan, 2.0, 3.0, np.nan, 4.0],
            [1.0, 2.0, 2.0, np.nan, 3.0, 4.0],
            [np.nan, 2.0, 3.0, 3.0, 3.0, np.nan],
        ]
    )
    b = np.array(
        [
            [1.0, 2.0, np.nan, 3.0, 3.0, 4.0],
            [np.nan, 2.0, 2.0, 3.0, np.nan, 4.0],
            [1.0, np.nan, 2.0, 3.0, 3.0, 4.0],
        ]
    )
    n_units = 6
    seed = 11
    res = paired_bootstrap_ci(
        a, b, level_of_measurement="ordinal", n_resamples=20, random_state=seed, return_distribution=True
    )
    w_draws = _reproduced_weights(n_units, 20, seed)
    assert res.resamples is not None
    for k in range(20):
        cols = np.repeat(np.arange(n_units), w_draws[k])
        direct = alpha(a[:, cols], level_of_measurement="ordinal") - alpha(b[:, cols], level_of_measurement="ordinal")
        assert abs(res.resamples[k] - direct) <= 1e-10

    # A resample that duplicates a unit must carry that unit's missing pattern in each scheme:
    # unit 1 (index 1) is missing in A's coder 0 but present in B; duplicating it keeps the
    # asymmetry, which the direct recomputation above already pins down exactly.
    assert res.ci_low <= res.ci_high


def test_paired_reproducibility(nominal_pair: tuple[np.ndarray, np.ndarray]) -> None:
    a, b = nominal_pair
    res1 = paired_bootstrap_ci(
        a, b, level_of_measurement="nominal", n_resamples=200, random_state=42, return_distribution=True
    )
    res2 = paired_bootstrap_ci(
        a, b, level_of_measurement="nominal", n_resamples=200, random_state=42, return_distribution=True
    )
    res3 = paired_bootstrap_ci(
        a, b, level_of_measurement="nominal", n_resamples=200, random_state=99, return_distribution=True
    )

    assert res1.confidence_interval == res2.confidence_interval
    assert res1.standard_error == res2.standard_error
    assert res1.resamples is not None and res2.resamples is not None and res3.resamples is not None
    assert np.array_equal(res1.resamples, res2.resamples)
    assert not np.array_equal(res1.resamples, res3.resamples)


@pytest.mark.parametrize("method", ["percentile", "basic", "normal", "bca"])
def test_paired_methods(
    ordinal_pair: tuple[np.ndarray, np.ndarray], method: Literal["percentile", "basic", "normal", "bca"]
) -> None:
    a, b = ordinal_pair
    res = paired_bootstrap_ci(
        a,
        b,
        level_of_measurement="ordinal",
        n_resamples=300,
        method=method,
        random_state=42,
        return_distribution=True,
    )
    assert np.isfinite(res.ci_low) and np.isfinite(res.ci_high)
    assert res.ci_low <= res.ci_high
    assert res.resamples is not None
    assert np.all(np.isfinite(res.resamples))


def test_paired_confidence_level_widths(nominal_pair: tuple[np.ndarray, np.ndarray]) -> None:
    a, b = nominal_pair
    widths = []
    for level in (0.90, 0.95, 0.99):
        res = paired_bootstrap_ci(
            a, b, level_of_measurement="nominal", confidence_level=level, n_resamples=1000, random_state=42
        )
        widths.append(res.ci_high - res.ci_low)
    assert widths[0] < widths[1] < widths[2]


def test_paired_direction_matches_sign_of_difference() -> None:
    # Scheme A is near-perfect interval agreement; scheme B is systematically inverted.
    high = np.array(
        [
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        ]
    )
    low = np.array(
        [
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            [10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
            [1, 3, 2, 5, 4, 7, 6, 9, 8, 10],
        ]
    )
    res = paired_bootstrap_ci(high, low, level_of_measurement="interval", n_resamples=500, random_state=42)
    assert res.difference > 1.0
    assert res.ci_low > 0.0

    swapped = paired_bootstrap_ci(low, high, level_of_measurement="interval", n_resamples=500, random_state=42)
    assert swapped.difference < -1.0
    assert swapped.ci_high < 0.0


def test_paired_different_numbers_of_coders() -> None:
    a = np.array(
        [
            [1, 2, 3, 4, 5, 6],
            [1, 2, 3, 4, 5, 6],
            [1, 2, 4, 4, 6, 6],
        ]
    )  # 3 coders
    b = np.array(
        [
            [1, 2, 3, 4, 5, 6],
            [1, 3, 3, 5, 5, 6],
        ]
    )  # 2 coders, same units
    res = paired_bootstrap_ci(a, b, level_of_measurement="interval", n_resamples=100, random_state=42)
    assert np.isfinite(res.difference)
    assert res.ci_low <= res.ci_high


def test_paired_tuple_and_separate_levels(ordinal_pair: tuple[np.ndarray, np.ndarray]) -> None:
    a, b = ordinal_pair
    res_tuple = paired_bootstrap_ci(a, b, level_of_measurement=("nominal", "interval"), n_resamples=50, random_state=1)
    res_separate = paired_bootstrap_ci(
        a,
        b,
        level_of_measurement="interval",
        level_of_measurement_a="nominal",
        level_of_measurement_b="interval",
        n_resamples=50,
        random_state=1,
    )
    assert np.isclose(res_tuple.difference, res_separate.difference)
    assert res_tuple.confidence_interval == res_separate.confidence_interval


def test_paired_keyword_and_alias_styles(nominal_pair: tuple[np.ndarray, np.ndarray]) -> None:
    a, b = nominal_pair
    canonical = paired_bootstrap_ci(
        reliability_data_a=a,
        reliability_data_b=b,
        level_of_measurement="nominal",
        n_resamples=40,
        random_state=42,
        return_distribution=True,
    )
    alias_style = krippendorff.bootstrap_difference_ci(
        data1=a, data2=b, level="nominal", n_boot=40, seed=42, return_dist=True
    )
    kwargs_style = paired_bootstrap_ci(
        data_a=a,
        data_b=b,
        metric="nominal",
        n_resamples=40,
        random_state=42,
        return_distribution=True,
    )
    assert alias_style.confidence_interval == canonical.confidence_interval
    assert alias_style.resamples is not None and canonical.resamples is not None
    assert np.array_equal(alias_style.resamples, canonical.resamples)
    assert kwargs_style.confidence_interval == canonical.confidence_interval
    assert kwargs_style.resamples is not None
    assert np.array_equal(kwargs_style.resamples, canonical.resamples)


def test_paired_pair_container_inputs(nominal_pair: tuple[np.ndarray, np.ndarray]) -> None:
    a, b = nominal_pair
    expected = paired_bootstrap_ci(a, b, level_of_measurement="nominal", n_resamples=30, random_state=42)

    via_list = paired_bootstrap_ci(
        [a.tolist(), b.tolist()], level_of_measurement="nominal", n_resamples=30, random_state=42
    )
    via_array = paired_bootstrap_ci(np.stack([a, b]), level_of_measurement="nominal", n_resamples=30, random_state=42)
    via_tuple = paired_bootstrap_ci((a, b), level_of_measurement="nominal", n_resamples=30, random_state=42)
    assert via_list.confidence_interval == expected.confidence_interval
    assert via_array.confidence_interval == expected.confidence_interval
    assert via_tuple.confidence_interval == expected.confidence_interval

    # A single 2D matrix (one scheme with two coder rows) must not be unpacked as a pair.
    with pytest.raises(ValueError, match="Both scoring schemes must be provided"):
        paired_bootstrap_ci(a[:2, :], level_of_measurement="nominal")


def test_paired_random_state_types(nominal_pair: tuple[np.ndarray, np.ndarray]) -> None:
    a, b = nominal_pair
    rng_generator = np.random.default_rng(123)
    res_gen = paired_bootstrap_ci(a, b, n_resamples=50, random_state=rng_generator)
    assert np.isfinite(res_gen.ci_low) and np.isfinite(res_gen.ci_high)

    legacy_rng = np.random.RandomState(123)
    res_legacy = paired_bootstrap_ci(a, b, n_resamples=50, random_state=legacy_rng)
    assert np.isfinite(res_legacy.ci_low) and np.isfinite(res_legacy.ci_high)

    res_none = paired_bootstrap_ci(a, b, n_resamples=50, random_state=None)
    assert np.isfinite(res_none.ci_low) and np.isfinite(res_none.ci_high)


def test_paired_dtype_float32(ordinal_pair: tuple[np.ndarray, np.ndarray]) -> None:
    a, b = ordinal_pair
    res = paired_bootstrap_ci(
        a,
        b,
        level_of_measurement="ordinal",
        n_resamples=20,
        random_state=42,
        return_distribution=True,
        dtype=np.float32,
    )
    assert res.resamples is not None
    assert res.resamples.dtype == np.float32
    assert res.resamples_a is not None and res.resamples_a.dtype == np.float32
    assert res.resamples_b is not None and res.resamples_b.dtype == np.float32


def test_paired_alternative_threshold_q_value(nominal_pair: tuple[np.ndarray, np.ndarray]) -> None:
    a, b = nominal_pair
    res = paired_bootstrap_ci(
        a,
        b,
        level_of_measurement="nominal",
        n_resamples=300,
        random_state=42,
        alternative_threshold=0.0,
        return_distribution=True,
    )
    assert res.q_value is not None
    assert res.resamples is not None
    expected_q = float(np.mean(res.resamples[np.isfinite(res.resamples)] < 0.0))
    assert np.isclose(res.q_value, expected_q)
    assert 0.0 <= res.q_value <= 1.0


def test_paired_custom_callable_metric(interval_pair: tuple[np.ndarray, np.ndarray]) -> None:
    a, b = interval_pair
    custom_metric = krippendorff.krippendorff._interval_metric
    res = paired_bootstrap_ci(
        a,
        b,
        level_of_measurement=custom_metric,
        n_resamples=20,
        random_state=42,
        return_distribution=True,
    )
    point = alpha(a, level_of_measurement=custom_metric) - alpha(b, level_of_measurement=custom_metric)
    assert np.isclose(res.difference, point)

    n_units = a.shape[1]
    w_draws = _reproduced_weights(n_units, 20, 42)
    assert res.resamples is not None
    for k in range(20):
        cols = np.repeat(np.arange(n_units), w_draws[k])
        direct = alpha(a[:, cols], level_of_measurement=custom_metric) - alpha(
            b[:, cols], level_of_measurement=custom_metric
        )
        assert abs(res.resamples[k] - direct) <= 1e-10


def test_paired_validation_errors(nominal_pair: tuple[np.ndarray, np.ndarray]) -> None:
    a, b = nominal_pair

    with pytest.raises(ValueError, match="Both scoring schemes must be provided"):
        paired_bootstrap_ci()

    with pytest.raises(ValueError, match="Both scoring schemes must be provided"):
        paired_bootstrap_ci(a)

    with pytest.raises(ValueError, match="same units"):
        paired_bootstrap_ci(a, b[:, :5], level_of_measurement="nominal")

    with pytest.raises(ValueError, match="2D reliability data matrices"):
        paired_bootstrap_ci(np.array([1.0, 2.0, 3.0]), b, level_of_measurement="nominal")

    with pytest.raises(ValueError, match="confidence_level must be between 0 and 1"):
        paired_bootstrap_ci(a, b, confidence_level=0.0)

    with pytest.raises(ValueError, match="confidence_level must be between 0 and 1"):
        paired_bootstrap_ci(a, b, confidence_level=1.0)

    with pytest.raises(ValueError, match="n_resamples must be an integer >= 2"):
        paired_bootstrap_ci(a, b, n_resamples=1)

    with pytest.raises(ValueError, match="Invalid method 'invalid'"):
        paired_bootstrap_ci(a, b, method="invalid")  # ty:ignore[invalid-argument-type]

    with pytest.raises(ValueError, match="`dtype` must be an inexact type"):
        paired_bootstrap_ci(a, b, dtype=int)

    with pytest.raises(ValueError, match="does not support complex dtypes"):
        paired_bootstrap_ci(a, b, dtype=complex)

    with pytest.raises(ValueError, match="alternative_threshold must be a finite real number"):
        paired_bootstrap_ci(a, b, alternative_threshold=np.nan)

    with pytest.raises(ValueError, match="Invalid random_state"):
        paired_bootstrap_ci(a, b, random_state="invalid")  # ty:ignore[invalid-argument-type]

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        paired_bootstrap_ci(a, b, unknown_option=1)


def test_paired_degenerate_resamples_warning_and_raise() -> None:
    degenerate = [[1, 1, 2], [1, 1, 2]]
    with pytest.warns(UserWarning, match="paired bootstrap resamples were undefined"):
        res = paired_bootstrap_ci(
            degenerate,
            degenerate,
            level_of_measurement="nominal",
            n_resamples=500,
            random_state=42,
            return_distribution=True,
        )
    assert res.ci_low == 0.0 and res.ci_high == 0.0
    assert np.isfinite(res.standard_error)

    tiny = [[1, 1, 1], [1, 1, 2]]
    with pytest.raises(ValueError, match="Fewer than 2 valid paired bootstrap resamples"):
        paired_bootstrap_ci(tiny, tiny, level_of_measurement="nominal", n_resamples=2, random_state=1)


def test_paired_exports() -> None:
    for name in [
        "paired_bootstrap_ci",
        "bootstrap_ci_difference",
        "bootstrap_difference_ci",
        "bootstrap_paired_ci",
        "bootstrap_diff_ci",
        "paired_difference_ci",
        "difference_bootstrap_ci",
        "bootstrap_paired_difference_ci",
        "paired_alpha_difference_ci",
        "paired_bootstrap_ci_difference",
        "bootstrap_ci_paired_difference",
        "paired_ci_difference",
        "compare_bootstrap_ci",
        "PairedBootstrapResult",
        "BootstrapDifferenceResult",
    ]:
        assert hasattr(krippendorff, name), name
        assert name in krippendorff.__all__, name

    assert krippendorff.bootstrap_ci_difference is krippendorff.paired_bootstrap_ci
    assert krippendorff.bootstrap_difference_ci is krippendorff.paired_bootstrap_ci
    # The original single-scheme interface and result type remain available.
    assert callable(krippendorff.bootstrap_ci)
    assert krippendorff.BootstrapResult is BootstrapResult


def test_original_bootstrap_ci_still_matches_direct(nominal_pair: tuple[np.ndarray, np.ndarray]) -> None:
    a, _ = nominal_pair
    res = krippendorff.bootstrap_ci(
        a, level_of_measurement="nominal", n_resamples=50, random_state=42, return_distribution=True
    )
    point = alpha(a, level_of_measurement="nominal")
    assert np.isclose(res.alpha, point)
    assert res.resamples is not None and res.resamples.shape == (50,)
    assert res.q_value is None
