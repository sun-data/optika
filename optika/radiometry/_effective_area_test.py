import pytest
import numpy as np
import astropy.units as u
import named_arrays as na
import optika
from .._tests import test_mixins


def _wavelength() -> na.AbstractScalar:
    return na.linspace(100, 1000, axis="wavelength", num=10) * u.AA


def _area() -> na.AbstractScalar:
    return na.linspace(1, 5, axis="wavelength", num=10) * u.cm**2


def _order() -> dict[str, na.AbstractScalar]:
    """An order of the calibration points which is neither up nor down."""
    order = np.array([7, 2, 9, 0, 4, 1, 8, 3, 6, 5])
    return dict(wavelength=na.ScalarArray(order, axes="wavelength"))


def _order_channel() -> dict[str, na.AbstractScalar]:
    """A different order of the calibration points for each channel."""
    order = np.array(
        [
            [7, 2, 9, 0, 4, 1, 8, 3, 6, 5],
            [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
        ]
    )
    return dict(wavelength=na.ScalarArray(order, axes=("channel", "wavelength")))


class AbstractTestAbstractEffectiveAreaModel(
    test_mixins.AbstractTestPrintable,
    test_mixins.AbstractTestReplaceable,
    test_mixins.AbstractTestShaped,
):
    def test__call__(self, a: optika.radiometry.AbstractEffectiveAreaModel):
        wavelength = na.linspace(200, 900, axis="wavelength", num=5) * u.AA
        result = a(wavelength)
        assert isinstance(result, na.AbstractScalar)
        assert na.unit_normalized(result).is_equivalent(u.cm**2)


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        optika.radiometry.InterpolatedEffectiveAreaModel(
            wavelength=_wavelength(),
            area=_area(),
            axis_wavelength="wavelength",
        ),
        optika.radiometry.InterpolatedEffectiveAreaModel(
            wavelength=_wavelength()[_order()],
            area=_area()[_order()],
            axis_wavelength="wavelength",
        ),
        optika.radiometry.InterpolatedEffectiveAreaModel(
            wavelength=_wavelength()[_order()],
            area=na.UniformUncertainScalarArray(
                nominal=_area()[_order()],
                width=0.1 * u.cm**2,
                num_distribution=5,
                seed=42,
            ),
            axis_wavelength="wavelength",
        ),
    ],
)
class TestInterpolatedEffectiveAreaModel(
    AbstractTestAbstractEffectiveAreaModel,
):
    def test_wavelength(self, a: optika.radiometry.InterpolatedEffectiveAreaModel):
        assert isinstance(a.wavelength, na.AbstractScalar)

    def test_area(self, a: optika.radiometry.InterpolatedEffectiveAreaModel):
        assert isinstance(a.area, na.AbstractScalar)

    def test_axis_wavelength(
        self,
        a: optika.radiometry.InterpolatedEffectiveAreaModel,
    ):
        assert isinstance(a.axis_wavelength, str)

    def test_interpolates_calibration(
        self,
        a: optika.radiometry.InterpolatedEffectiveAreaModel,
    ):
        # evaluating at the calibration wavelengths returns the calibration areas
        result = a(a.wavelength)
        assert np.all(result == a.area)


@pytest.mark.parametrize("order", [_order(), _order_channel()])
def test_interpolated_effective_area_model_order(
    order: dict[str, na.AbstractScalar],
):
    # the order of the calibration points does not change the areas,
    # on or between the points, or beyond either end
    kwargs = dict(axis_wavelength="wavelength")
    a = optika.radiometry.InterpolatedEffectiveAreaModel(
        wavelength=_wavelength(),
        area=_area() ** 2,
        **kwargs,
    )
    b = optika.radiometry.InterpolatedEffectiveAreaModel(
        wavelength=_wavelength()[order],
        area=(_area() ** 2)[order],
        **kwargs,
    )
    wavelength = na.linspace(50, 1050, axis="wavelength", num=41) * u.AA
    assert np.allclose(b(wavelength), a(wavelength))


@pytest.mark.parametrize(
    argnames="num_wavelength,num_area",
    argvalues=[(1, 2), (2, 1), (2, 2)],
)
def test_interpolated_effective_area_model_broadcast(
    num_wavelength: int,
    num_area: int,
):
    # a channel axis of length one in either field broadcasts against the other
    scale_wavelength = na.ScalarArray(np.array([1, 1.1]), axes="channel")
    scale_area = na.ScalarArray(np.array([1, 2]), axes="channel")
    scale_wavelength = scale_wavelength[dict(channel=slice(num_wavelength))]
    scale_area = scale_area[dict(channel=slice(num_area))]
    a = optika.radiometry.InterpolatedEffectiveAreaModel(
        wavelength=(_wavelength() * scale_wavelength)[_order()],
        area=(_area() * scale_area)[_order()],
        axis_wavelength="wavelength",
    )
    wavelength = na.linspace(200, 900, axis="wavelength", num=5) * u.AA
    result = a(wavelength)
    assert result.shape == dict(wavelength=5, channel=2)
    for i in range(2):
        expected = na.interp(
            wavelength,
            _wavelength() * scale_wavelength[dict(channel=i % num_wavelength)],
            _area() * scale_area[dict(channel=i % num_area)],
            axis="wavelength",
        )
        assert np.allclose(result[dict(channel=i)], expected)


@pytest.mark.parametrize(
    argnames="index_wavelength,index_area",
    argvalues=[
        (slice(4), slice(None)),
        (slice(None), slice(4)),
        (slice(1), slice(None)),
        (slice(None), slice(1)),
    ],
)
def test_interpolated_effective_area_model_mismatched(
    index_wavelength: slice,
    index_area: slice,
):
    a = optika.radiometry.InterpolatedEffectiveAreaModel(
        wavelength=_wavelength()[dict(wavelength=index_wavelength)],
        area=_area()[dict(wavelength=index_area)],
        axis_wavelength="wavelength",
    )
    with pytest.raises(ValueError, match="same number of points"):
        a(500 * u.AA)
