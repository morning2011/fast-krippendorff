"""Regression tests for interval-scale alpha with narrow integer storage.

Annotations saved as narrow integer arrays (``np.int8``/``np.int16``/``np.int32``)
used to hit ``(v1 - v2).astype(dtype) ** 2`` in :func:`krippendorff.krippendorff._interval_metric`:
the subtraction ran in the narrow integer dtype and wrapped around whenever two
readings were farther apart than that dtype's range. The corrupted distance matrix
biased observed disagreement (``d_o``), expected disagreement (``d_e``) and hence
alpha -- for one deterministic fixture the precise interval alpha is about
``0.3704`` while int32 storage produced about ``-0.002`` (reported as ~0.001).

The metric now subtracts through the overflow-safe :func:`_safe_diff` helper and
only casts the exact difference to the computation dtype before squaring, so the
true spacing of the readings is preserved for every integer storage width.
"""

from fractions import Fraction

import numpy as np
import pytest

import krippendorff
from krippendorff.krippendorff import _interval_metric


def _rel_error(got: float | np.floating, exact: Fraction) -> float:
    """Relative error of a float result against an exact rational reference."""
    exact_float = float(exact)
    if exact_float == 0.0:
        return abs(float(got))
    return abs(float(got) - exact_float) / abs(exact_float)


def _exact_interval_components(
    data: list[list[int | float | None]],
) -> tuple[Fraction, Fraction, Fraction]:
    """Exact Krippendorff interval ``(alpha, d_o, d_e)`` from a dense M x N matrix.

    Missing ratings are ``None`` or ``NaN`` and are excluded exactly as in the
    coincidence-matrix definition. All coincidence and expected-coincidence
    weights are kept as :class:`~fractions.Fraction`; interval distances are the
    exact squared differences of the integer readings.
    """
    arr = np.asarray(data, dtype=object)
    n_coders, n_units = arr.shape

    values = sorted(
        {int(v) for row in arr for v in row if v is not None and not (isinstance(v, float) and np.isnan(v))}
    )
    value_index = {v: i for i, v in enumerate(values)}
    v_len = len(values)

    coincidence = [[Fraction(0) for _ in range(v_len)] for _ in range(v_len)]
    total_pairable = 0

    for unit in range(n_units):
        counts = [0] * v_len
        n_ratings = 0
        for coder in range(n_coders):
            value = arr[coder, unit]
            if value is None or (isinstance(value, float) and np.isnan(value)):
                continue
            counts[value_index[int(value)]] += 1
            n_ratings += 1
        if n_ratings < 2:
            continue

        total_pairable += n_ratings
        for i in range(v_len):
            for j in range(v_len):
                # Ordered pairs of distinct coders: off-diagonal c_i*c_j,
                # diagonal c_i*(c_i-1), each weighted by 1/(k-1).
                pair_count = counts[i] * counts[j] if i != j else counts[i] * (counts[i] - 1)
                coincidence[i][j] += Fraction(pair_count, n_ratings - 1)

    n_v = [sum(coincidence[i][j] for i in range(v_len)) for j in range(v_len)]

    do_numerator = Fraction(0)
    de_numerator = Fraction(0)
    for i in range(v_len):
        for j in range(v_len):
            distance = (values[i] - values[j]) ** 2
            do_numerator += coincidence[i][j] * distance
            expected_ij = Fraction(
                n_v[i] * n_v[j] - (n_v[i] if i == j else 0),
                total_pairable - 1,
            )
            de_numerator += expected_ij * distance

    d_o = do_numerator / total_pairable
    d_e = de_numerator / total_pairable
    return 1 - d_o / d_e, d_o, d_e


# Compact int8-range fixture with legal negative readings and wide cross-value
# spacing (pairwise differences can exceed the int8 range). Its precise interval
# alpha is ~0.3244; under the old wrapping int8 subtraction the stored int8
# array yielded alpha ~= 0.0014.
COMPACT_INT8_DATA: list[list[int | float | None]] = [
    [
        108,
        90,
        99,
        127,
        95,
        7,
        -112,
        -128,
        61,
        -128,
        -42,
        31,
        35,
        -43,
        55,
        23,
        116,
        17,
        -21,
        56,
        -102,
        6,
        30,
        35,
        0,
        39,
        -47,
        -66,
        -128,
        127,
        -13,
        62,
        -128,
    ],
    [
        98,
        56,
        127,
        -67,
        -1,
        97,
        -94,
        -118,
        -36,
        63,
        46,
        -11,
        47,
        -108,
        -20,
        -60,
        90,
        70,
        31,
        -57,
        -128,
        -25,
        -104,
        -92,
        -113,
        66,
        -68,
        74,
        46,
        101,
        -115,
        -46,
        -44,
    ],
]

# Small negative-bearing int16-range fixture whose endpoint gap (60000) overflows
# int16 subtraction even though every reading itself fits in int16.
NEGATIVE_INT16_DATA: list[list[int | float | None]] = [
    [-30000, -10000, 5000, 30000, -30000, 0],
    [-29000, -12000, 6000, 29000, -28000, 100],
    [-31000, -9000, 4000, 31000, -31000, -50],
]


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
def test_interval_metric_preserves_spacing_for_narrow_integers(dtype: np.dtype) -> None:
    """The distance matrix must equal the true squared gaps for every width."""
    values = np.array([-120, -40, 0, 40, 120], dtype=np.int64)
    domain = values.astype(dtype)
    indices = np.arange(len(domain))

    distances = _interval_metric(
        domain[:, np.newaxis],
        domain[np.newaxis, :],
        i1=indices[:, np.newaxis],
        i2=indices[np.newaxis, :],
        n_v=np.ones(len(domain)),
        dtype=np.dtype(np.float64),
    )
    expected = (values[:, np.newaxis].astype(np.float64) - values[np.newaxis, :].astype(np.float64)) ** 2

    assert distances.dtype == np.float64
    np.testing.assert_allclose(distances, expected, rtol=1e-12, atol=0.0)

    # The decisive wrap pair: 120 - (-120) = 240, which wraps to -16 in int8.
    wrap_pair = _interval_metric(
        domain[4:5, np.newaxis],
        domain[0:1, np.newaxis],
        i1=np.array([[4]]),
        i2=np.array([[0]]),
        n_v=np.ones(len(domain)),
        dtype=np.dtype(np.float64),
    )
    assert wrap_pair[0, 0] == pytest.approx(240.0**2, rel=1e-12)


def test_interval_metric_int16_endpoint_gap_does_not_wrap() -> None:
    """(-30000, +30000): true gap 60000 wraps to -5536 under int16 subtraction."""
    v1 = np.array([[-30000]], dtype=np.int16)
    v2 = np.array([[30000]], dtype=np.int16)
    distances = _interval_metric(
        v1,
        v2,
        i1=np.array([[0]]),
        i2=np.array([[1]]),
        n_v=np.array([1.0]),
        dtype=np.dtype(np.float64),
    )
    assert distances[0, 0] == pytest.approx(60000**2, rel=1e-12)
    # The old wrapped result was 5536**2, roughly 117x too small.
    assert distances[0, 0] > 100.0 * (5536**2)


def test_interval_metric_int32_full_range_gap_does_not_wrap() -> None:
    """The full int32 span gap (~4e9) overflows int32 subtraction and must survive."""
    v1 = np.array([[-2_000_000_000]], dtype=np.int32)
    v2 = np.array([[2_000_000_000]], dtype=np.int32)
    distances = _interval_metric(
        v1,
        v2,
        i1=np.array([[0]]),
        i2=np.array([[1]]),
        n_v=np.array([1.0]),
        dtype=np.dtype(np.float64),
    )
    assert distances[0, 0] == pytest.approx((4_000_000_000) ** 2, rel=1e-12)


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
def test_interval_alpha_width_invariant_and_within_1e10_of_exact(dtype: np.dtype) -> None:
    """alpha, d_o and d_e from any integer storage match the exact rational result."""
    exact_alpha, exact_do, exact_de = _exact_interval_components(COMPACT_INT8_DATA)
    reference = krippendorff.alpha(COMPACT_INT8_DATA, level_of_measurement="interval", return_components=True)
    stored = np.asarray(COMPACT_INT8_DATA, dtype=dtype)
    result = krippendorff.alpha(stored, level_of_measurement="interval", return_components=True)

    # Hard anchor for the reported phenomenon: precise alpha ~= 0.3244, and the
    # old int8-wrapping path reported ~= 0.0014 for this same fixture.
    assert result.alpha == pytest.approx(0.324401163664, rel=1e-10)

    assert _rel_error(result.alpha, exact_alpha) < 1e-10
    assert _rel_error(result.d_o, exact_do) < 1e-10
    assert _rel_error(result.d_e, exact_de) < 1e-10

    # Different integer storage precisions must agree with the Python-int path.
    np.testing.assert_allclose(
        [result.alpha, result.d_o, result.d_e],
        [reference.alpha, reference.d_o, reference.d_e],
        rtol=1e-12,
        atol=0.0,
    )
    assert result.alpha == pytest.approx(1.0 - result.d_o / result.d_e, rel=1e-12)


@pytest.mark.parametrize("dtype", [np.int16, np.int32, np.int64])
def test_negative_readings_interval_components_match_exact(dtype: np.dtype) -> None:
    """Legal negative readings keep their real spacing under narrow storage."""
    exact_alpha, exact_do, exact_de = _exact_interval_components(NEGATIVE_INT16_DATA)
    reference = krippendorff.alpha(NEGATIVE_INT16_DATA, level_of_measurement="interval", return_components=True)
    stored = np.asarray(NEGATIVE_INT16_DATA, dtype=dtype)
    result = krippendorff.alpha(stored, level_of_measurement="interval", return_components=True)

    assert _rel_error(result.alpha, exact_alpha) < 1e-10
    assert _rel_error(result.d_o, exact_do) < 1e-10
    assert _rel_error(result.d_e, exact_de) < 1e-10
    np.testing.assert_allclose(
        [result.alpha, result.d_o, result.d_e],
        [reference.alpha, reference.d_o, reference.d_e],
        rtol=1e-12,
        atol=0.0,
    )


def test_narrow_integer_dict_with_negative_and_missing_values() -> None:
    """Dict annotations with np.int16 values, negatives and None missing agree."""
    narrow_dicts = [
        {"u1": np.int16(-30000), "u2": np.int16(0), "u3": np.int16(30000), "u4": None},
        {"u1": np.int16(-29000), "u2": np.int16(100), "u3": np.int16(29000), "u4": np.int16(-30000)},
        {"u1": np.int16(-31000), "u2": np.int16(-50), "u3": np.int16(31000), "u4": None},
    ]
    precise_dicts = [
        {"u1": -30000, "u2": 0, "u3": 30000, "u4": None},
        {"u1": -29000, "u2": 100, "u3": 29000, "u4": -30000},
        {"u1": -31000, "u2": -50, "u3": 31000, "u4": None},
    ]

    result = krippendorff.alpha(narrow_dicts, level_of_measurement="interval", return_components=True)
    reference = krippendorff.alpha(precise_dicts, level_of_measurement="interval", return_components=True)

    assert np.isfinite(result.alpha)
    np.testing.assert_allclose(
        [result.alpha, result.d_o, result.d_e],
        [reference.alpha, reference.d_o, reference.d_e],
        rtol=1e-12,
        atol=0.0,
    )


def test_value_counts_with_narrow_value_domain() -> None:
    """The value_counts entry path must use the narrow domain's true spacing."""
    data = np.asarray(COMPACT_INT8_DATA, dtype=np.int8)
    domain = np.unique(data)
    counts = krippendorff.krippendorff._reliability_data_to_value_counts(data, domain)

    narrow_result = krippendorff.alpha(
        value_counts=counts,
        value_domain=domain,
        level_of_measurement="interval",
        return_components=True,
    )
    wide_result = krippendorff.alpha(
        value_counts=counts,
        value_domain=domain.astype(np.int64),
        level_of_measurement="interval",
        return_components=True,
    )

    np.testing.assert_allclose(
        [narrow_result.alpha, narrow_result.d_o, narrow_result.d_e],
        [wide_result.alpha, wide_result.d_o, wide_result.d_e],
        rtol=1e-12,
        atol=0.0,
    )


def test_bootstrap_interval_narrow_integer_point_estimate() -> None:
    """Bootstrap on narrow integer data reuses the corrected distance matrix."""
    data = np.asarray(COMPACT_INT8_DATA, dtype=np.int8)
    bootstrap = krippendorff.bootstrap_ci(
        data,
        level_of_measurement="interval",
        n_resamples=200,
        method="percentile",
        random_state=123,
    )
    point = krippendorff.alpha(COMPACT_INT8_DATA, level_of_measurement="interval")

    assert bootstrap.alpha == pytest.approx(point, rel=1e-12)
    assert np.isfinite(bootstrap.standard_error) and bootstrap.standard_error > 0.0
    assert bootstrap.ci_low <= bootstrap.alpha <= bootstrap.ci_high
