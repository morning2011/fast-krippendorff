import re
import tracemalloc

import numpy as np
import numpy.typing as npt
import pytest

import krippendorff
from krippendorff import DEFAULT_DTYPE, alpha


def test_nominal_metric_reliability_data() -> None:
    data = [
        [np.nan, np.nan, np.nan, np.nan, np.nan, 3, 4, 1, 2, 1, 1, 3, 3, np.nan, 3],
        [1, np.nan, 2, 1, 3, 3, 4, 3, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        [np.nan, np.nan, 2, 1, 3, 4, 4, np.nan, 2, 1, 1, 3, 3, np.nan, 4],
    ]
    res = alpha(reliability_data=data, level_of_measurement="nominal")
    assert round(res, 6) == 0.691358


def test_nominal_metric_value_counts() -> None:
    value_counts = np.array(
        [
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 2, 0, 0],
            [2, 0, 0, 0],
            [0, 0, 2, 0],
            [0, 0, 2, 1],
            [0, 0, 0, 3],
            [1, 0, 1, 0],
            [0, 2, 0, 0],
            [2, 0, 0, 0],
            [2, 0, 0, 0],
            [0, 0, 2, 0],
            [0, 0, 2, 0],
            [0, 0, 0, 0],
            [0, 0, 1, 1],
        ]
    )
    res = alpha(value_counts=value_counts, level_of_measurement="nominal")
    assert round(res, 6) == 0.691358


def test_ordinal_metric() -> None:
    data = [
        [1, 2, 3, 3, 2, 1, 4, 1, 2, np.nan, np.nan, np.nan],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, np.nan, 3],
        [np.nan, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, np.nan],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, np.nan],
    ]
    res = alpha(data, level_of_measurement="ordinal")
    assert round(res, 3) == 0.815


def test_interval_metric() -> None:
    data = [
        [np.nan, np.nan, np.nan, np.nan, np.nan, 3, 4, 1, 2, 1, 1, 3, 3, np.nan, 3],
        [1, np.nan, 2, 1, 3, 3, 4, 3, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        [np.nan, np.nan, 2, 1, 3, 4, 4, np.nan, 2, 1, 1, 3, 3, np.nan, 4],
    ]
    res = alpha(reliability_data=data, level_of_measurement="interval")
    assert round(res, 6) == 0.810845


def test_ratio_metric() -> None:
    data = [
        [1, 2, 3, 3, 2, 1, 4, 1, 2, np.nan, np.nan, np.nan],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, np.nan, 3],
        [np.nan, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, np.nan],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, np.nan],
    ]
    res = alpha(data, level_of_measurement="ratio")
    assert round(res, 3) == 0.797


def test_ratio_metric_with_zeros() -> None:
    data = [
        [0, 1, 2],
        [0, 1, 2],
    ]
    res = alpha(data, level_of_measurement="ratio")
    assert res == 1.0


def test_string_labels_nominal() -> None:
    data = [
        ["pos", "neg", "neu", np.nan],
        ["pos", "neg", "neu", "pos"],
        ["pos", "neg", "pos", "pos"],
    ]
    res = alpha(data, level_of_measurement="nominal")
    assert isinstance(res, float)
    assert round(res, 6) == 0.722222


def test_string_labels_ordinal_with_domain() -> None:
    data = [
        ["very low", "low", "mid", "mid", "low", "very low", "high", "very low", "low", np.nan, np.nan, np.nan],
        ["very low", "low", "mid", "mid", "low", "low", "high", "very low", "low", "very high", np.nan, "mid"],
        [np.nan, "mid", "mid", "mid", "low", "mid", "high", "low", "low", "very high", "very low", np.nan],
        ["very low", "low", "mid", "mid", "low", "high", "high", "very low", "low", "very high", "very low", np.nan],
    ]
    domain = ["very low", "low", "mid", "high", "very high"]
    res = alpha(data, level_of_measurement="ordinal", value_domain=domain)
    assert round(res, 3) == 0.815


def test_custom_distance_metric() -> None:
    def absolute_distance(
        v1: npt.NDArray[np.generic],
        v2: npt.NDArray[np.generic],
        i1: npt.NDArray[np.int_],
        i2: npt.NDArray[np.int_],
        n_v: npt.NDArray[np.inexact],
        dtype: np.dtype[np.inexact] = DEFAULT_DTYPE,  # ty:ignore[invalid-parameter-default]
    ) -> npt.NDArray[np.inexact]:
        return np.abs(v1.astype(float) - v2.astype(float)).astype(dtype)

    data = [
        [1, 2, 3],
        [1, 2, 4],
    ]
    res = alpha(data, level_of_measurement=absolute_distance)
    assert isinstance(res, float)
    assert round(res, 6) == 0.761905


def test_perfect_agreement() -> None:
    data = [
        [1, 2, 3, 4],
        [1, 2, 3, 4],
        [1, 2, 3, 4],
    ]
    assert alpha(data, level_of_measurement="nominal") == 1.0
    assert alpha(data, level_of_measurement="interval") == 1.0


def test_float_dtype() -> None:
    data = [
        [1.0, 2.0, 3.0],
        [1.0, 2.0, 3.0],
    ]
    res_f32 = alpha(data, dtype=np.float32)
    res_f64 = alpha(data, dtype=np.float64)
    assert res_f32 == 1.0
    assert res_f64 == 1.0


def test_error_both_reliability_and_value_counts() -> None:
    with pytest.raises(
        ValueError, match=re.escape("Either reliability_data or value_counts must be provided, but not both.")
    ):
        alpha(reliability_data=[[1, 2], [1, 2]], value_counts=[[2, 0], [0, 2]])


def test_error_neither_reliability_nor_value_counts() -> None:
    with pytest.raises(
        ValueError, match=re.escape("Either reliability_data or value_counts must be provided, but not both.")
    ):
        alpha()


def test_error_single_value_in_domain() -> None:
    with pytest.raises(ValueError, match=re.escape("There has to be more than one value in the domain.")):
        alpha(reliability_data=[[1, 1], [1, 1]])


def test_error_insufficient_coders_per_unit() -> None:
    data = [
        [1, np.nan],
        [np.nan, 2],
    ]
    with pytest.raises(
        ValueError,
        match=re.escape("There has to be at least one unit with values assigned by at least two coders."),
    ):
        alpha(reliability_data=data)


def test_error_invalid_dtype() -> None:
    with pytest.raises(ValueError, match=re.escape("`dtype` must be an inexact type.")):
        alpha(reliability_data=[[1, 2], [1, 2]], dtype=int)


def test_error_out_of_domain() -> None:
    data = [
        [1, 2],
        [1, 3],
    ]
    with pytest.raises(ValueError, match=re.escape("The reliability data contains out-of-domain values.")):
        alpha(reliability_data=data, value_domain=[1, 2])


def test_error_mismatched_value_counts_and_domain() -> None:
    counts = [
        [2, 0, 0],
        [0, 2, 0],
    ]
    with pytest.raises(
        ValueError,
        match=re.escape("The value domain should be equal to the number of columns of value_counts."),
    ):
        alpha(value_counts=counts, value_domain=[0, 1])


def test_error_strings_without_ordered_domain_non_nominal() -> None:
    data = [
        ["low", "high"],
        ["low", "high"],
    ]
    with pytest.raises(ValueError, match="When using strings, an ordered value_domain is required"):
        alpha(data, level_of_measurement="ordinal")


def test_error_unsupported_dtype_kind() -> None:
    data = np.array(
        [
            [object(), object()],
            [object(), object()],
        ],
        dtype=object,
    )
    with pytest.raises(ValueError, match="Don't know how to construct value domain for dtype kind"):
        alpha(data)


def test_package_exports() -> None:
    for name in [
        "DEFAULT_DTYPE",
        "DistanceMetric",
        "LevelOfMeasurement",
        "MetricResultScalarType",
        "ValueScalarType",
        "alpha",
    ]:
        assert hasattr(krippendorff, name)


def test_coincidences_peak_memory() -> None:
    """Ensure coincidence matrix computation uses O(N * V + V^2) memory rather than O(N * V^2) (fixes #38)."""
    n_units = 2000
    n_values = 200
    rng = np.random.default_rng(42)
    unit_indices = np.repeat(np.arange(n_units), 2)
    coder_values = rng.integers(0, n_values, size=2 * n_units)
    value_counts = np.zeros((n_units, n_values), dtype=np.int_)
    np.add.at(value_counts, (unit_indices, coder_values), 1)

    tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        coincidences = krippendorff.krippendorff._coincidences(value_counts)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert coincidences.shape == (n_values, n_values)
    # The old O(N * V^2) tensor broadcast allocated ~640 MB of RAM for N=2000, V=200.
    # The BLAS matrix product operates in O(N * V + V^2) space, allocating < 25 MB.
    assert peak < 25 * 1024 * 1024


def test_coincidences_diagonal_numerical_stability() -> None:
    """Ensure diagonal computation avoids catastrophic cancellation in low precision."""
    n_units = 5000
    n_values = 2
    value_counts = np.ones((n_units + 1, n_values), dtype=np.int_)
    value_counts[-1, 0] = 2
    value_counts[-1, 1] = 1

    coincidences = krippendorff.krippendorff._coincidences(value_counts, dtype=np.dtype(np.float16))
    assert coincidences.dtype == np.float16
    assert np.isclose(coincidences[0, 0], 1.0)
    assert np.isclose(coincidences[1, 1], 0.0)


def _nominal_reference_components(
    reliability_data: npt.NDArray,
    value_domain: npt.NDArray,
    dtype: np.dtype | None = None,
) -> tuple[float, float, float]:
    """Reference nominal components via the dense coincidence/distance formulation."""
    if dtype is None:
        dtype = np.dtype(np.float64)
    counts = krippendorff.krippendorff._reliability_data_to_value_counts(reliability_data, value_domain)
    o = krippendorff.krippendorff._coincidences(counts, dtype=dtype)
    n_v = o.sum(axis=0)
    e, _, _ = krippendorff.krippendorff._compute_expected_coincidences(value_domain, n_v, dtype, None, None, None)
    d = krippendorff.krippendorff._distances(
        value_domain, krippendorff.krippendorff._nominal_metric, n_v.astype(np.int_), dtype=dtype
    )
    do = (o * d).sum() / o.sum()
    de = (e * d).sum() / e.sum()
    return float(do), float(de), float(1 - do / de)


def test_nominal_large_domain_peak_memory() -> None:
    """Nominal alpha over a 4096-value domain with two ratings per unit stays well under 64 MiB."""
    n_units = 4096
    n_values = 4096
    rng = np.random.default_rng(7)
    reliability_data = rng.integers(0, n_values, size=(2, n_units)).astype(np.float64)
    reliability_data[0, ::7] = np.nan

    tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        res = alpha(
            reliability_data=reliability_data,
            level_of_measurement="nominal",
            return_components=True,
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert np.isfinite(res.alpha)
    assert peak < 64 * 1024 * 1024


def test_nominal_large_domain_matches_dense_formulation() -> None:
    """The compact nominal path reproduces the dense coincidence/distance statistics exactly."""
    rng = np.random.default_rng(11)
    for n_units, n_values in ((300, 400), (1500, 900), (2000, 2000)):
        reliability_data = rng.integers(0, n_values, size=(3, n_units)).astype(np.float64)
        reliability_data[rng.random(reliability_data.shape) < 0.15] = np.nan
        domain = np.unique(reliability_data[~np.isnan(reliability_data)])
        do_ref, de_ref, alpha_ref = _nominal_reference_components(reliability_data, domain)

        res = alpha(
            reliability_data=reliability_data,
            level_of_measurement="nominal",
            return_components=True,
        )
        assert abs(res.d_o - do_ref) <= 1e-12
        assert abs(res.d_e - de_ref) <= 1e-12
        assert abs(res.alpha - alpha_ref) <= 1e-12


def test_nominal_alpha_invariant_under_category_renaming() -> None:
    """Relabeling categories must not change the nominal alpha or its components."""
    rng = np.random.default_rng(3)
    n_units, n_values = 1200, 300
    reliability_data = rng.integers(0, n_values, size=(4, n_units)).astype(np.float64)
    reliability_data[rng.random(reliability_data.shape) < 0.1] = np.nan
    permutation = rng.permutation(n_values)
    renamed = reliability_data.copy()
    valid = ~np.isnan(reliability_data)
    renamed[valid] = permutation[reliability_data[valid].astype(np.int64)]

    base = alpha(reliability_data=reliability_data, level_of_measurement="nominal", return_components=True)
    other = alpha(reliability_data=renamed, level_of_measurement="nominal", return_components=True)
    assert base.alpha == other.alpha
    assert base.d_o == other.d_o
    assert base.d_e == other.d_e


def test_nominal_missing_and_unpairable_units_semantics() -> None:
    """Units with a single rating (or none) are excluded exactly as in the dense formulation."""
    rng = np.random.default_rng(5)
    n_units, n_values = 500, 350
    reliability_data = rng.integers(0, n_values, size=(3, n_units)).astype(np.float64)
    reliability_data[rng.random(reliability_data.shape) < 0.35] = np.nan
    # Force some units to be entirely missing.
    reliability_data[:, :20] = np.nan
    domain = np.unique(reliability_data[~np.isnan(reliability_data)])

    do_ref, de_ref, alpha_ref = _nominal_reference_components(reliability_data, domain)
    res = alpha(reliability_data=reliability_data, level_of_measurement="nominal", return_components=True)
    assert abs(res.d_o - do_ref) <= 1e-12
    assert abs(res.d_e - de_ref) <= 1e-12
    assert abs(res.alpha - alpha_ref) <= 1e-12


def test_nominal_compact_path_with_reference_data() -> None:
    """Subsample alpha over a large domain matches the dense reference variant."""
    rng = np.random.default_rng(9)
    n_units, n_values = 1500, 1200
    all_data = rng.integers(0, n_values, size=(2, n_units)).astype(np.float64)
    subsample = all_data[:, :600]
    domain = np.unique(all_data[~np.isnan(all_data)])

    res = alpha(
        reliability_data=subsample,
        value_domain=domain,
        level_of_measurement="nominal",
        all_reliability_data=all_data,
        return_components=True,
    )

    counts = krippendorff.krippendorff._reliability_data_to_value_counts(subsample, domain)
    o = krippendorff.krippendorff._coincidences(counts)
    e, _, _ = krippendorff.krippendorff._compute_expected_coincidences(
        domain, o.sum(axis=0), np.dtype(np.float64), all_data, None, None
    )
    d = krippendorff.krippendorff._distances(
        domain, krippendorff.krippendorff._nominal_metric, o.sum(axis=0).astype(np.int_)
    )
    do_ref = (o * d).sum() / o.sum()
    de_ref = (e * d).sum() / e.sum()
    assert abs(res.d_o - do_ref) <= 1e-12
    assert abs(res.d_e - de_ref) <= 1e-12
    assert abs(res.alpha - (1 - do_ref / de_ref)) <= 1e-12
