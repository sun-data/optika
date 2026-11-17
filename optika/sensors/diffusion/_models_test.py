from typing import Callable
import warnings
import pytest
import numpy as np
import scipy.special
import astropy.units as u
import named_arrays as na
import optika
from optika._tests import test_mixins

_thickness_substrate = 14 * u.um

_width_pixel = [
    15 * u.um,
    na.Cartesian2dVectorArray(10, 20) * u.um,
]


def _depth(
    depth: u.Quantity | na.AbstractScalar,
) -> u.Quantity | na.AbstractScalar:
    """The depth itself, whose average is the mean depth of absorption."""
    return depth


def _uncertain(
    nominal: u.Quantity,
    distribution: u.Quantity,
) -> na.UncertainScalarArray:
    """
    An uncertain value with fixed samples, so that the tests do not depend
    on the random samples a normal distribution would draw.
    """
    return na.UncertainScalarArray(
        nominal=nominal,
        distribution=na.ScalarArray(distribution, axes="_distribution"),
    )


class AbstractTestAbstractDiffusionModel(
    test_mixins.AbstractTestPrintable,
    test_mixins.AbstractTestReplaceable,
    test_mixins.AbstractTestShaped,
):
    rtol_average_depth = 1e-5
    """
    The relative accuracy of the averages over depth at the default number of
    quadrature nodes, see :meth:`test_average_depth_converged`.
    """

    def test_thickness_depletion(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
    ) -> None:
        result = a.thickness_depletion
        assert np.all(result >= 0 * u.um)

    @pytest.mark.parametrize(
        argnames="depth",
        argvalues=[
            0 * u.um,
            na.linspace(0, 14, axis="depth", num=15) * u.um,
        ],
    )
    def test_width(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
        depth: u.Quantity | na.AbstractScalar,
    ) -> None:
        s = _thickness_substrate
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = a.width(depth, s)
        assert np.all(np.isfinite(result))
        assert np.all(result >= 0 * u.um)

        # the charge created at the back surface spreads the most,
        # and the charge created at the gates not at all, if it has a
        # depletion region to be created in
        back = a.width(0 * u.um, s)
        assert np.all(result <= back * (1 + 1e-12))
        depleted = a.thickness_depletion > 0 * u.um
        gates = np.where(depleted, a.width(s, s), 0 * u.um)
        assert np.allclose(gates, 0 * u.um)

    def test_mixture(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
    ) -> None:
        """
        The weights of the Gaussians are positive and sum to one,
        and their variances are areas which are never negative.
        """
        s = _thickness_substrate
        depth = na.linspace(0, 14, axis="depth", num=15) * u.um
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            variance, weight = a.mixture(depth, s, axis="g")
        assert "g" in na.shape(variance)
        assert na.shape(weight)["g"] == na.shape(variance)["g"]
        assert np.all(weight > 0)
        assert np.allclose(weight.sum("g"), 1, rtol=1e-12)
        assert np.all(np.isfinite(variance))
        assert np.all(variance >= 0 * u.um**2)

    def test_cdf(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
    ) -> None:
        """
        The profile rises from zero to one, is symmetric about where the
        charge was created, and has the variance of :meth:`width`.
        """
        s = _thickness_substrate
        depth = na.linspace(0, 14, axis="depth", num=8) * u.um

        # far enough out that even an exponential tail has died away
        extent = np.maximum(30 * a.width(0 * u.um, s), 1 * u.um)
        num = 16001
        edges = na.linspace(-extent, extent, axis="edge", num=num)
        spacing = 2 * extent / (num - 1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = a.cdf(edges, depth, s)

        assert np.all(np.diff(result, axis="edge") >= 0)
        assert np.allclose(result[dict(edge=0)], 0, atol=1e-12)
        assert np.allclose(result[dict(edge=-1)], 1, atol=1e-12)

        above = a.cdf(5 * u.um, depth, s)
        below = a.cdf(-5 * u.um, depth, s)
        assert np.allclose(above + below, 1)

        fraction = np.diff(result, axis="edge")
        lower = edges[dict(edge=slice(None, -1))]
        upper = edges[dict(edge=slice(1, None))]
        center = (lower + upper) / 2
        variance = (fraction * np.square(center)).sum("edge")

        # binning a cloud of no width puts it half a bin from its center,
        # and the bins are as wide as each element of the model needs
        atol = 0.02 * u.um + spacing / 2
        assert np.all(np.abs(np.sqrt(variance) - a.width(depth, s)) <= atol)

    @pytest.mark.parametrize("width_pixel", _width_pixel + [0 * u.um])
    def test_probability_same_pixel(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
        width_pixel: u.Quantity | na.AbstractCartesian2dVectorArray,
    ) -> None:
        depth = na.linspace(0, 14, axis="depth", num=15) * u.um
        result = a.probability_same_pixel(depth, _thickness_substrate, width_pixel)
        assert np.all(result >= 0)
        assert np.all(result <= 1)
        if not isinstance(width_pixel, na.AbstractCartesian2dVectorArray):
            if width_pixel == 0 * u.um:
                assert np.all(result == 1)

    @pytest.mark.parametrize(
        argnames="absorption",
        argvalues=[
            0.01 / u.um,
            0.3 / u.um,
            10 / u.um,
        ],
    )
    def test_width_average(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
        absorption: u.Quantity | na.AbstractScalar,
    ) -> None:
        """
        The average width is the square root of the variance of the width
        averaged over the depth at which the photons are absorbed.
        """
        s = _thickness_substrate
        result = a.width_average(absorption, s)

        axis = "depth"
        num = 100000
        depth = (na.arange(0, num, axis=axis) + 0.5) * s / num
        weight = np.exp(-absorption * depth)
        variance = (np.square(a.width(depth, s)) * weight).sum(axis) / weight.sum(axis)

        assert np.allclose(result, np.sqrt(variance), rtol=1e-5, atol=1e-9 * u.um)

        # the average the base class takes over depth agrees with any closed
        # form a model overrides it with
        generic = optika.sensors.diffusion.AbstractDiffusionModel.width_average
        result_generic = generic(a, absorption, s)
        assert np.allclose(result_generic, result, rtol=1e-6, atol=1e-9 * u.um)

    @pytest.mark.parametrize("width_pixel", _width_pixel + [4 * u.um, 0 * u.um])
    @pytest.mark.parametrize("num", [None, 1, 3, 5])
    def test_kernel(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
        width_pixel: u.Quantity | na.AbstractCartesian2dVectorArray,
        num: None | int,
    ) -> None:
        s = _thickness_substrate
        depth = na.linspace(0, 14, axis="depth", num=8) * u.um
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = a.kernel(depth, s, width_pixel, "x", "y", num=num)
        assert isinstance(result, na.FunctionArray)

        outputs = result.outputs
        size = outputs.shape["x"]
        assert outputs.shape["y"] == size
        assert size % 2 == 1
        if num is not None:
            assert size == num
        assert np.all(outputs >= 0)

        # the fractions are not normalized, and the default size leaves out
        # no more than one part in a million of the charge
        total = outputs.sum(("x", "y"))
        assert np.all(total <= 1 + 1e-12)
        if num is None:
            assert np.all(total >= 1 - 1e-6)

        # the kernel is centered on the pixel the photon was absorbed in,
        # and the fraction in each pixel does not depend on the size of the
        # kernel
        center = outputs[dict(x=size // 2, y=size // 2)]
        assert np.all(center == outputs.max(("x", "y")))
        capture = a.kernel(depth, s, width_pixel, "x", "y", num=1).outputs
        assert np.allclose(capture.sum(("x", "y")), center, rtol=1e-12)

        for invalid in [0, 2, -1, 3.0]:
            with pytest.raises(ValueError, match="odd"):
                a.kernel(depth, s, width_pixel, "x", "y", num=invalid)

    def test_kernel_empty(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
    ) -> None:
        """An empty array of depths gives an empty kernel."""
        depth = na.ScalarArray(np.zeros(0), axes="depth") * u.um
        result = a.kernel(depth, _thickness_substrate, 15 * u.um, "x", "y", num=3)
        assert result.outputs.shape["depth"] == 0
        assert result.outputs.shape["x"] == result.outputs.shape["y"] == 3

    def test_kernel_limit(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """
        The default kernel is unchanged at the limit,
        and a limit just below it raises an error,
        which the search for its size finds only once it has bisected.
        """
        s = _thickness_substrate
        width_pixel = 4 * u.um
        num = a._num_kernel(None, s, width_pixel)
        models = optika.sensors.diffusion._models
        monkeypatch.setattr(models, "_num_kernel_max", num)
        assert a._num_kernel(None, s, width_pixel) == num
        if num > 1:
            monkeypatch.setattr(models, "_num_kernel_max", num - 2)
            with pytest.raises(ValueError, match="wrong unit"):
                a._num_kernel(None, s, width_pixel)

    def test_kernel_too_large(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
    ) -> None:
        """
        A pixel width in the wrong unit would need a default kernel of
        thousands of pixels, so it raises an error instead, while a kernel
        of a given size can still be computed.
        """
        s = _thickness_substrate
        absorption = 0.3 / u.um
        width_pixel = 15 * u.nm
        with pytest.raises(ValueError, match="wrong unit"):
            a.kernel(0 * u.um, s, width_pixel, "x", "y")
        with pytest.raises(ValueError, match="wrong unit"):
            a.kernel_average(absorption, s, width_pixel, "x", "y")
        with pytest.raises(ValueError, match="wrong unit"):
            a.kernel_pair(0 * u.um, s, width_pixel, "x", "y")
        result = a.kernel_average(absorption, s, width_pixel, "x", "y", num=3)
        assert result.outputs.shape["x"] == 3

    @pytest.mark.parametrize("width_pixel", _width_pixel + [4 * u.um, 0 * u.um])
    @pytest.mark.parametrize("num", [None, 1, 3])
    def test_kernel_pair(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
        width_pixel: u.Quantity | na.AbstractCartesian2dVectorArray,
        num: None | int,
    ) -> None:
        """
        The center of the kernel of pairs of electrons is the probability that
        they share a pixel, the kernel is symmetric,
        and the default size leaves out no more than one part in a million of
        the pairs, which needs a kernel at least as large as :meth:`kernel`.
        """
        s = _thickness_substrate
        depth = na.linspace(0, 14, axis="depth", num=8) * u.um
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = a.kernel_pair(depth, s, width_pixel, "x", "y", num=num)
        assert isinstance(result, na.FunctionArray)

        outputs = result.outputs
        size = outputs.shape["x"]
        assert outputs.shape["y"] == size
        if num is not None:
            assert size == num
        else:
            kernel = a.kernel(depth, s, width_pixel, "x", "y")
            assert size >= kernel.outputs.shape["x"]
        assert np.all(outputs >= 0)

        total = outputs.sum(("x", "y"))
        assert np.all(total <= 1 + 1e-12)
        if num is None:
            assert np.all(total >= 1 - 1e-6)

        center = outputs[dict(x=size // 2, y=size // 2)]
        same = a.probability_same_pixel(depth, s, width_pixel)
        assert np.allclose(center, same, rtol=1e-12)

        flipped = outputs[dict(x=slice(None, None, -1), y=slice(None, None, -1))]
        assert np.allclose(outputs, flipped, rtol=1e-12)

    @pytest.mark.parametrize("width_pixel", _width_pixel)
    @pytest.mark.parametrize("num", [None, 3, 5])
    def test_kernel_average(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
        width_pixel: u.Quantity | na.AbstractCartesian2dVectorArray,
        num: None | int,
    ) -> None:
        absorption = na.geomspace(1e-3, 1e3, axis="absorption", num=4) / u.um
        s = _thickness_substrate
        result = a.kernel_average(absorption, s, width_pixel, "x", "y", num=num)
        assert isinstance(result, na.FunctionArray)

        outputs = result.outputs
        size = outputs.shape["x"]
        assert outputs.shape["y"] == size
        assert size % 2 == 1
        if num is not None:
            assert size == num
        assert np.all(outputs >= 0)

        # the fractions are not normalized, and the default size leaves out
        # no more than one part in a million of the charge
        total = outputs.sum(("x", "y"))
        assert np.all(total <= 1 + 1e-12)
        if num is None:
            assert np.all(total >= 1 - 1e-6)

        # the kernel is centered on the pixel the photon was absorbed in,
        # and its center is the mean charge capture whatever its size
        center = outputs[dict(x=size // 2, y=size // 2)]
        assert np.all(center == outputs.max(("x", "y")))
        mcc = a.mean_charge_capture(absorption, s, width_pixel)
        assert np.allclose(center, mcc, rtol=1e-12)

        # the inputs are the indices of the pixels relative to the center
        assert np.all(result.inputs.x[dict(x=size // 2)] == 0)
        assert np.all(result.inputs.y[dict(y=size // 2)] == 0)

        with pytest.raises(ValueError, match="odd"):
            a.kernel_average(absorption, s, width_pixel, "x", "y", num=2)

    def test_mtf(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
    ) -> None:
        """
        The MTF of the charge cloud created at each depth is one at zero
        frequency, falls with frequency the same way in every direction, and
        curves away from one by the variance of the cloud, the square of
        :meth:`width`.
        """
        s = _thickness_substrate
        depth = na.linspace(0, 14, axis="depth", num=8) * u.um
        frequency = na.Cartesian2dVectorArray(
            x=na.linspace(0, 100, axis="f", num=11) / u.mm,
            y=0 / u.mm,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = a.mtf(depth, s, frequency)

        assert np.allclose(result[dict(f=0)], 1, rtol=1e-12)
        assert np.all(result > 0)
        assert np.all(result <= 1 + 1e-12)
        later = result[dict(f=slice(1, None))]
        earlier = result[dict(f=slice(None, ~0))]
        assert np.all(later <= earlier * (1 + 1e-12))

        diagonal = na.Cartesian2dVectorArray(
            x=frequency.x / np.sqrt(2),
            y=frequency.x / np.sqrt(2),
        )
        assert np.allclose(a.mtf(depth, s, diagonal), result, rtol=1e-12)

        f = 0.1 / u.mm
        small = a.mtf(depth, s, na.Cartesian2dVectorArray(f, 0 / u.mm))
        variance = (1 - small) / (2 * np.square(np.pi) * np.square(f))
        assert np.allclose(
            variance,
            np.square(a.width(depth, s)),
            rtol=1e-3,
            atol=1e-8 * u.um**2,
        )

    @pytest.mark.parametrize("width_pixel", _width_pixel)
    def test_mtf_kernel(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
        width_pixel: u.Quantity | na.AbstractCartesian2dVectorArray,
    ) -> None:
        """
        The transform of the kernel at a depth is the MTF of the charge cloud
        times the transfer function of a pixel twice, once for the pixel the
        charge is collected in and once for the position of the photon within
        its own, summed over the frequencies the pixels fold onto each other.

        A cloud much narrower than a pixel, as in a sensor depleted to its
        back surface, needs many folded frequencies before its MTF vanishes,
        and the charge which does not spread at all, if any, has an MTF of one
        at every frequency, so its share of the sum, which converges slowly,
        is added whole, as the MTF at a frequency far beyond any of the others.
        """
        s = _thickness_substrate
        depth = 0 * u.um
        if isinstance(width_pixel, na.AbstractCartesian2dVectorArray):
            width_x = width_pixel.x
        else:
            width_x = width_pixel

        kernel = a.kernel(depth, s, width_pixel, "x", "y")
        line = kernel.outputs.sum("y")

        frequency = na.linspace(0, 50, axis="f", num=6) / u.mm
        phase = -2 * np.pi * frequency * kernel.inputs.x * width_x
        phase = phase.to(u.dimensionless_unscaled).value
        result = (line * np.exp(1j * phase)).sum("x")

        fold = frequency + na.arange(-200, 201, axis="fold") / width_x
        x = (fold * width_x).to(u.dimensionless_unscaled).value
        sinc = np.sin(np.pi * x) / (np.pi * np.where(x == 0, 1, x))
        sinc = np.where(x == 0, 1, sinc)
        weight = np.square(sinc)
        mtf = a.mtf(depth, s, na.Cartesian2dVectorArray(fold, 0 / u.mm))
        sharp = a.mtf(depth, s, na.Cartesian2dVectorArray(1e9, 0) / u.mm)
        expected = (weight * mtf).sum("fold") + (1 - weight.sum("fold")) * sharp

        assert np.allclose(result, expected, rtol=0, atol=2e-6)

    @pytest.mark.parametrize(
        argnames="absorption",
        argvalues=[
            0.01 / u.um,
            0.3 / u.um,
            10 / u.um,
        ],
    )
    def test_mtf_average(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
        absorption: u.Quantity | na.AbstractScalar,
    ) -> None:
        """
        The average MTF is the MTF averaged over the depth at which the
        photons are absorbed, so it is one at zero frequency and curves away
        from one by the square of :meth:`width_average`.
        """
        s = _thickness_substrate
        frequency = na.Cartesian2dVectorArray(
            x=na.linspace(0, 100, axis="f", num=5) / u.mm,
            y=0 / u.mm,
        )
        result = a.mtf_average(absorption, s, frequency)

        axis = "depth"
        num = 100000
        depth = (na.arange(0, num, axis=axis) + 0.5) * s / num
        weight = np.exp(-absorption * depth)
        mtf = a.mtf(depth, s, frequency)
        expected = (mtf * weight).sum(axis) / weight.sum(axis)
        assert np.allclose(result, expected, rtol=1e-5)
        assert np.allclose(result[dict(f=0)], 1, rtol=1e-12)

        f = 0.1 / u.mm
        small = a.mtf_average(absorption, s, na.Cartesian2dVectorArray(f, 0 / u.mm))
        variance = (1 - small) / (2 * np.square(np.pi) * np.square(f))
        width = a.width_average(absorption, s)
        assert np.allclose(variance, np.square(width), rtol=1e-3)

    @pytest.mark.parametrize("width_pixel", _width_pixel)
    def test_mean_charge_capture(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
        width_pixel: u.Quantity | na.AbstractCartesian2dVectorArray,
    ) -> None:
        s = _thickness_substrate
        absorption = na.geomspace(1e-3, 1e3, axis="absorption", num=7) / u.um
        result = a.mean_charge_capture(absorption, s, width_pixel)
        assert np.all(result > 0)
        assert np.all(result <= 1)

        # the mean charge capture is the center of a kernel wide enough to
        # hold all of the charge
        kernel = a.kernel_average(absorption, s, width_pixel, "x", "y", num=15)
        kernel = kernel.outputs
        center = kernel[dict(x=7, y=7)]
        assert np.allclose(result, center, rtol=1e-9)

    @pytest.mark.parametrize("width_pixel", _width_pixel + [4 * u.um])
    def test_average_depth_converged(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
        width_pixel: u.Quantity | na.AbstractCartesian2dVectorArray,
    ) -> None:
        """
        The averages over depth are converged at the default number of
        quadrature nodes, across the full range of optical depths that silicon
        spans between 1 and 10000 angstroms.
        """
        s = _thickness_substrate
        wavelength = na.geomspace(1, 10000, axis="wavelength", num=101) * u.AA
        absorption = optika.chemicals.Chemical("Si").absorption(wavelength)

        def averages() -> tuple[na.AbstractScalar, na.AbstractScalar]:
            """The mean charge capture and a kernel, averaged over depth."""
            mcc = a.mean_charge_capture(absorption, s, width_pixel)
            kernel = a.kernel_average(absorption, s, width_pixel, "x", "y", num=5)
            return mcc, kernel.outputs

        mcc, kernel = averages()

        quadrature = optika.sensors.diffusion._quadrature
        num = quadrature._num_gauss_legendre
        try:
            quadrature._num_gauss_legendre = 8 * num
            mcc_expected, kernel_expected = averages()
        finally:
            quadrature._num_gauss_legendre = num

        assert np.allclose(mcc, mcc_expected, rtol=self.rtol_average_depth)
        assert np.allclose(kernel, kernel_expected, atol=1e-6)

    @pytest.mark.parametrize(
        argnames="absorption",
        argvalues=[
            1e-4 / u.um,
            0.3 / u.um,
            1e4 / u.um,
            na.geomspace(1e-3, 1e3, axis="absorption", num=7) / u.um,
        ],
    )
    def test_average_depth(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
        absorption: u.Quantity | na.AbstractScalar,
    ) -> None:
        """
        The quadrature over depth reproduces averages known in closed form:
        a constant, the variance of the charge cloud, and a function with a
        kink, wherever the kink falls.
        """
        s = _thickness_substrate

        def average_depth(
            function: Callable[[u.Quantity | na.AbstractScalar], na.AbstractScalar],
            depth_break: None | u.Quantity = None,
        ) -> na.AbstractScalar:
            """The average of `function`, failing on any warning."""
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                return a.average_depth(
                    function=function,
                    absorption=absorption,
                    thickness_substrate=s,
                    depth_break=depth_break,
                )

        def one(depth: u.Quantity | na.AbstractScalar) -> na.AbstractScalar:
            """One at every depth."""
            return 0 * depth / u.um + 1

        def variance(depth: u.Quantity | na.AbstractScalar) -> na.AbstractScalar:
            """The variance of the charge cloud."""
            return np.square(a.width(depth, s))

        result = average_depth(one)
        assert np.allclose(result, 1)

        result = average_depth(variance)
        expected = np.square(a.width_average(absorption, s))
        assert np.allclose(result, expected, rtol=1e-6, atol=1e-12 * u.um**2)

        alpha = absorption
        absorbed = -np.expm1(-alpha * s)
        mean = 1 / alpha - s * np.exp(-alpha * s) / absorbed
        for depth_break in [None, 0.01 * u.um, 1 * u.um, 12 * u.um, s, 20 * u.um]:
            # the mean depth, which is finite only if the quadrature never
            # reaches beyond the depletion region
            result = average_depth(_depth, depth_break)
            assert np.allclose(result, mean, rtol=1e-6)

            if depth_break is None:
                continue

            def clipped(depth: u.Quantity | na.AbstractScalar) -> na.AbstractScalar:
                """A ramp from zero to one which is flat beyond the break."""
                return np.minimum(depth / depth_break, 1)

            result = average_depth(clipped, depth_break)
            b = np.minimum(depth_break, s)
            ramp = -np.expm1(-alpha * b) - alpha * b * np.exp(-alpha * b)
            ramp = ramp / (alpha * depth_break)
            expected = ramp + np.exp(-alpha * b) - np.exp(-alpha * s)
            expected = expected / absorbed
            assert np.allclose(result, expected, rtol=1e-6)

    def test_average_depth_nested(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
    ) -> None:
        """
        An average over depth may take another one over a second depth,
        whose nodes are independent of the first, so the average of a
        product of the two depths is the square of the mean depth.
        """
        s = _thickness_substrate
        absorption = na.geomspace(1e-3, 1e3, axis="absorption", num=4) / u.um

        def outer(depth: u.Quantity | na.AbstractScalar) -> na.AbstractScalar:
            """The first depth times the mean of the second."""

            def product(
                depth_other: u.Quantity | na.AbstractScalar,
            ) -> na.AbstractScalar:
                """The product of the two depths."""
                return depth * depth_other

            return a.average_depth(product, absorption, s)

        result = a.average_depth(outer, absorption, s)
        mean = a.average_depth(_depth, absorption, s)
        assert np.allclose(result, np.square(mean), rtol=1e-12)

    @pytest.mark.parametrize(
        argnames="depth_break",
        argvalues=[None, 0.2 * u.um, 12 * u.um],
    )
    def test_average_depth_intervals(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
        depth_break: None | u.Quantity,
    ) -> None:
        """
        The quadrature evaluates the function on each side of the break in
        each region which absorbs photons, and nowhere else.
        """
        s = _thickness_substrate
        absorption = 0.3 / u.um
        calls = []

        def counted(depth: u.Quantity | na.AbstractScalar) -> na.AbstractScalar:
            """The depth, counting the times it is evaluated."""
            calls.append(depth)
            return depth

        a.average_depth(counted, absorption, s, depth_break=depth_break)

        d = np.minimum(a.thickness_depletion, s)
        f = s - d
        expected = 0
        for start, end in [(0 * u.um, f), (f, s)]:
            if not np.any(end > start):
                continue
            expected += 1
            if depth_break is not None:
                if np.any((start < depth_break) & (depth_break < end)):
                    expected += 1
        assert len(calls) == expected

    @pytest.mark.parametrize("width_pixel", _width_pixel)
    def test_transparent(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
        width_pixel: u.Quantity | na.AbstractCartesian2dVectorArray,
    ) -> None:
        """
        A sensor which absorbs weakly absorbs photons uniformly in depth,
        and the averages for one which does not absorb are that limit.
        """
        s = _thickness_substrate

        def averages(absorption: u.Quantity) -> list[na.AbstractScalar]:
            """The averages over depth, failing on any warning."""
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                return [
                    a.average_depth(_depth, absorption, s),
                    a.width_average(absorption, s),
                    a.mean_charge_capture(absorption, s, width_pixel),
                    a.kernel_average(absorption, s, width_pixel, "x", "y").outputs,
                ]

        result = averages(0 / u.um)
        expected = averages(1e-9 / u.um)

        assert np.allclose(result[0], s / 2)
        for r, e in zip(result, expected):
            assert np.all(np.isfinite(r))
            assert np.all(np.abs(r - e) <= 1e-7 * np.abs(e))

    def test_fit_mean_charge_capture(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
    ) -> None:
        """
        The fit reproduces a mean charge capture computed by the model with
        a depletion region inside the light-sensitive region,
        for every element and sample of the model.
        """
        s = _thickness_substrate
        width_pixel = 16 * u.um
        wavelength = na.geomspace(10, 1e4, axis="wavelength", num=31) * u.AA
        absorption = optika.chemicals.Chemical("Si").absorption(wavelength)
        target = a.replace(thickness_depletion=0.3 * s)
        mcc_measured = optika.sensors.diffusion.MeanChargeCapture(
            inputs=wavelength,
            outputs=target.mean_charge_capture(absorption, s, width_pixel),
            thickness_substrate=s,
            width_pixel=width_pixel,
        )
        start = a.replace(thickness_depletion=s / 2)
        result = start.fit_mean_charge_capture(mcc_measured)
        assert isinstance(result, type(a))
        assert np.allclose(result.thickness_depletion, 0.3 * s, atol=1e-3 * u.um)
        mcc = result.mean_charge_capture(absorption, s, width_pixel)
        assert np.allclose(mcc, mcc_measured.outputs, atol=1e-4)

    def test_parameters_monte_carlo(
        self,
        a: optika.sensors.diffusion.AbstractDiffusionModel,
    ) -> None:
        result = a._parameters_monte_carlo(_thickness_substrate)
        assert isinstance(result, dict)
        for value in result.values():
            assert np.all(value >= 0 * u.um)


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=8.7 * u.um,
        ),
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=8.7 * u.um,
            width_backsurface=4 * u.um,
        ),
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=8.7 * u.um,
            width_depletion=0.8 * u.um,
        ),
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=8.7 * u.um,
            width_backsurface=4 * u.um,
            width_depletion=0.8 * u.um,
        ),
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=14 * u.um,
            width_depletion=0.8 * u.um,
        ),
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=0 * u.um,
            width_backsurface=4 * u.um,
            width_depletion=0.8 * u.um,
        ),
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=20 * u.um,
            width_depletion=0.8 * u.um,
        ),
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=_uncertain(8.7 * u.um, [8.2, 8.7, 9.2] * u.um),
            width_depletion=0.8 * u.um,
        ),
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=na.linspace(6, 10, axis="depletion", num=2) * u.um,
            width_backsurface=_uncertain(4 * u.um, [3.8, 4, 4.2] * u.um),
            width_depletion=na.linspace(0.5, 1, axis="spread", num=2) * u.um,
        ),
    ],
)
class TestJanesickDiffusionModel(
    AbstractTestAbstractDiffusionModel,
):
    def test_width_limits(
        self,
        a: optika.sensors.diffusion.JanesickDiffusionModel,
    ) -> None:
        """
        The width is the width at the back surface plus the whole spread of the
        depletion region there, and the spread of the depletion region alone
        at its edge.
        """
        s = _thickness_substrate
        f = s - a.thickness_depletion
        width_backsurface = f if a.width_backsurface is None else a.width_backsurface
        width_depletion = 0 * u.um if a.width_depletion is None else a.width_depletion
        back = np.sqrt(np.square(width_backsurface) + np.square(width_depletion))
        back = np.where(f > 0 * u.um, back, a.width(0 * u.um, s))
        assert np.allclose(a.width(0 * u.um, s), back)
        assert np.allclose(a.width(f, s), width_depletion)

    def test_mixture_single(
        self,
        a: optika.sensors.diffusion.JanesickDiffusionModel,
    ) -> None:
        """The mixture is a single Gaussian with the variance of the width."""
        s = _thickness_substrate
        depth = na.linspace(0, 14, axis="depth", num=15) * u.um
        variance, weight = a.mixture(depth, s, axis="g")
        assert na.shape(weight) == dict(g=1)
        assert np.all(weight == 1)
        expected = np.square(a.width(depth, s))
        assert np.allclose(variance.sum("g"), expected, atol=1e-12 * u.um**2)

    def test_width_average_janesick(
        self,
        a: optika.sensors.diffusion.JanesickDiffusionModel,
    ) -> None:
        """
        With Janesick's widths the average is the closed-form average of the
        width he gives.
        """
        s = _thickness_substrate
        absorption = na.geomspace(1e-4, 1e3, axis="absorption", num=8) / u.um
        janesick = a.replace(width_backsurface=None, width_depletion=None)
        result = janesick.width_average(absorption, s)
        f = np.maximum(s - a.thickness_depletion, 0 * s)
        k = absorption
        expected = np.sqrt(
            f * (k * f + np.exp(-k * f) - 1) / (k * (1 - np.exp(-k * s)))
        )
        assert np.allclose(result, expected, rtol=1e-6, atol=1e-12 * u.um)

    @pytest.mark.parametrize("width_pixel", _width_pixel)
    def test_mean_charge_capture_depth(
        self,
        a: optika.sensors.diffusion.JanesickDiffusionModel,
        width_pixel: u.Quantity | na.AbstractCartesian2dVectorArray,
    ) -> None:
        """
        The mean charge capture averages that of the Gaussian charge cloud of
        each depth over the depth at which the photons are absorbed,
        rather than taking that of a single Gaussian with the average variance.
        """
        s = _thickness_substrate
        absorption = na.geomspace(1e-3, 1e3, axis="absorption", num=7) / u.um
        result = a.mean_charge_capture(absorption, s, width_pixel)

        if not isinstance(width_pixel, na.AbstractCartesian2dVectorArray):
            width_pixel = na.Cartesian2dVectorArray(width_pixel, width_pixel)

        def capture(sigma: na.AbstractScalar) -> na.AbstractScalar:
            # Gaussian charge cloud of standard deviation `sigma`, in pixels,
            # convolved with a pixel and integrated over another,
            # one for zero width
            with np.errstate(divide="ignore"):
                return np.sqrt(2 / np.pi) * sigma * np.expm1(
                    -1 / (2 * np.square(sigma))
                ) + scipy.special.erf(1 / (np.sqrt(2) * sigma))

        axis = "depth"
        num = 100000
        depth = (na.arange(0, num, axis=axis) + 0.5) * s / num
        weight = np.exp(-absorption * depth)
        width = a.width(depth, s)
        x = (width / width_pixel.x).to(u.dimensionless_unscaled).value
        y = (width / width_pixel.y).to(u.dimensionless_unscaled).value
        expected = (capture(x) * capture(y) * weight).sum(axis) / weight.sum(axis)

        assert np.allclose(result, expected, rtol=1e-5)


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=8.7 * u.um,
        ),
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=8.7 * u.um,
            width_depletion=0.8 * u.um,
        ),
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=14 * u.um,
            width_depletion=0.8 * u.um,
        ),
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=0 * u.um,
        ),
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=0 * u.um,
            width_depletion=0.8 * u.um,
        ),
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=20 * u.um,
            width_depletion=0.8 * u.um,
        ),
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=_uncertain(8.7 * u.um, [8.2, 8.7, 9.2] * u.um),
        ),
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=na.linspace(6, 10, axis="depletion", num=2) * u.um,
            width_depletion=_uncertain(0.8 * u.um, [0.7, 0.8, 0.9] * u.um),
        ),
    ],
)
class TestSlabDiffusionModel(
    AbstractTestAbstractDiffusionModel,
):
    # the tail of the cloud near the depletion region slows the convergence
    # of the averages over depth when the pixels are narrow compared to the
    # field-free region, as the notes of the model describe
    rtol_average_depth = 3e-5

    def test_width_exact(
        self,
        a: optika.sensors.diffusion.SlabDiffusionModel,
    ) -> None:
        """
        The variance of the charge crossing the field-free region is the
        square of its thickness less the square of the depth,
        never less than that of the model of Janesick (2001),
        plus the spread of the depletion region.
        """
        s = _thickness_substrate
        d = a.thickness_depletion
        depth = na.linspace(0, 14, axis="depth", num=29) * u.um
        f = np.maximum(s - d, 0 * s)
        result = a.width(depth, s)

        variance = np.square(f) - np.square(np.minimum(depth, f))
        if a.width_depletion is not None:
            depleted = d > 0 * u.um
            crossed = np.minimum(np.maximum(s - depth, 0 * d), d)
            crossed = crossed / np.where(depleted, d, 1 * u.um)
            crossed = np.where(depleted, crossed, 1)
            variance = variance + np.square(a.width_depletion) * crossed
        assert np.allclose(np.square(result), variance, atol=1e-12 * u.um**2)

        janesick = optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=d,
            width_depletion=a.width_depletion,
        )
        assert np.all(result >= janesick.width(depth, s) * (1 - 1e-12))

    def test_cdf_exact(
        self,
        a: optika.sensors.diffusion.SlabDiffusionModel,
    ) -> None:
        """
        Without a spread in the depletion region, the profile along one axis
        is the closed form of the reflected diffusion across the field-free
        region, to the accuracy of the mixture of Gaussians at a single depth.
        """
        s = _thickness_substrate
        f = s - a.thickness_depletion
        if a.width_depletion is not None or np.any(f <= 0 * u.um):
            return
        depth = na.linspace(0, 0.999, axis="depth", num=7) * f
        position = na.geomspace(0.01, 5, axis="position", num=9) * f
        result = a.cdf(position, depth, s)
        ratio = (position / f).to(u.dimensionless_unscaled).value
        u_depth = (depth / f).to(u.dimensionless_unscaled).value
        expected = np.arctan(np.sinh(np.pi * ratio / 2) / np.cos(np.pi * u_depth / 2))
        expected = 1 / 2 + expected / np.pi
        assert np.allclose(result, expected, atol=3e-3)

    def test_mixture_scaling(
        self,
        a: optika.sensors.diffusion.SlabDiffusionModel,
    ) -> None:
        """
        Without a spread in the depletion region, the variances of the
        Gaussians at a given fraction of the way across the field-free region
        are proportional to the square of its thickness, their weights do not
        depend on it, and their weighted sum is the square of the width,
        to a few parts in ten thousand a tenth of the field-free region from
        the depletion region, and to a percent a hundredth of the field-free
        region from it.
        """
        s = _thickness_substrate
        f = s - a.thickness_depletion
        if a.width_depletion is not None or np.any(f <= 0 * u.um):
            return
        fraction = na.ScalarArray(
            ndarray=np.array([0, 0.25, 0.5, 0.75, 0.9, 0.99, 1]),
            axes="depth",
        )
        variance, weight = a.mixture(fraction * f, s, axis="g")

        s_double = a.thickness_depletion + 2 * f
        variance_double, weight_double = a.mixture(fraction * 2 * f, s_double, "g")
        assert np.allclose(weight_double, weight, rtol=1e-14)
        assert np.allclose(variance_double, 4 * variance, rtol=1e-12)

        result = (weight * variance).sum("g")
        expected = np.square(a.width(fraction * f, s))
        for index, rtol in [(slice(None, 5), 3e-4), (slice(5, None), 1e-2)]:
            i = dict(depth=index)
            assert np.allclose(result[i], expected[i], rtol=rtol)

    def test_mixture_pairs(
        self,
        a: optika.sensors.diffusion.SlabDiffusionModel,
    ) -> None:
        """
        The pairs of Gaussians formed by the compiled lookup of the model are
        those the base class forms from :meth:`mixture`.
        """
        s = _thickness_substrate
        depth = na.linspace(0, 14, axis="depth", num=15) * u.um
        variance, weight = a._mixture_pairs(depth, s, axis="pair")
        base = optika.sensors.diffusion.AbstractDiffusionModel
        variance_expected, weight_expected = base._mixture_pairs(a, depth, s, "pair")
        assert np.allclose(variance, variance_expected, atol=1e-12 * u.um**2)
        assert np.allclose(weight, weight_expected, rtol=1e-14, atol=1e-16)


@pytest.mark.parametrize(
    argnames="thickness_field_free,depth,expected",
    argvalues=[
        (9 * u.um, 0 * u.um, 0.2145358),
        (9 * u.um, 4.5 * u.um, 0.2892722),
        (9 * u.um, 7.2 * u.um, 0.4959171),
        (5 * u.um, 0 * u.um, 0.4284261),
        (5 * u.um, 2.5 * u.um, 0.5034380),
        (5 * u.um, 4 * u.um, 0.6716009),
    ],
)
def test_slab_probability_same_pixel_fourier(
    thickness_field_free: u.Quantity,
    depth: u.Quantity,
    expected: float,
) -> None:
    r"""
    The probability that two electrons share a 15 micron pixel agrees,
    to the accuracy of the mixture of Gaussians at a single depth,
    with the integral over the Fourier transform of the separation of the two
    electrons,

    .. math::

        \int \frac{d^2 k}{(2 \pi)^2}
            \left( \frac{\cosh k x}{\cosh k x_{ff}} \right)^2
            \prod_{i} p \, \text{sinc}^2 \frac{k_i p}{2},

    evaluated on a fine grid, independently of the tables of the model.
    """
    s = 14 * u.um
    model = optika.sensors.diffusion.SlabDiffusionModel(
        thickness_depletion=s - thickness_field_free,
    )
    result = model.probability_same_pixel(depth, s, 15 * u.um)
    assert np.allclose(result, expected, atol=3e-4)


@pytest.mark.parametrize("width_pixel", [15 * u.um, 4 * u.um])
def test_slab_mixture_converged(
    width_pixel: u.Quantity,
) -> None:
    """
    Averaged over the depth at which the charge was created,
    the kernel and the probability that two electrons share a pixel of the
    mixture of Gaussians agree with those of a mixture of many more,
    which converges to the exact charge cloud.
    """
    s = _thickness_substrate
    model = optika.sensors.diffusion.SlabDiffusionModel(
        thickness_depletion=8.7 * u.um,
    )
    absorption = na.geomspace(1e-3, 1e3, axis="absorption", num=7) / u.um

    def probability(depth: u.Quantity | na.AbstractScalar) -> na.AbstractScalar:
        """The probability that two electrons share a pixel."""
        return model.probability_same_pixel(depth, s, width_pixel)

    def averages() -> tuple[na.AbstractScalar, na.AbstractScalar]:
        """The kernel and the probability averaged over depth."""
        kernel = model.kernel_average(absorption, s, width_pixel, "x", "y", num=5)
        same = model.average_depth(
            function=probability,
            absorption=absorption,
            thickness_substrate=s,
        )
        return kernel.outputs, same

    kernel, same = averages()

    slab = optika.sensors.diffusion._slab
    num = slab._num_nodes
    try:
        slab._num_nodes = 24
        slab._table.cache_clear()
        kernel_expected, same_expected = averages()
    finally:
        slab._num_nodes = num
        slab._table.cache_clear()

    assert np.allclose(kernel, kernel_expected, atol=2e-5)
    assert np.allclose(same, same_expected, atol=2e-5)


@pytest.mark.parametrize(
    argnames="model",
    argvalues=[
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=8.7 * u.um,
            width_depletion=0.8 * u.um,
        ),
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=8.7 * u.um,
            width_depletion=0.8 * u.um,
        ),
    ],
)
def test_kernel_pair_brute_force(
    model: optika.sensors.diffusion.AbstractDiffusionModel,
) -> None:
    """
    Along each axis, the kernel of pairs of electrons is the probability that
    the two electrons are collected in pixels a given offset apart,
    summed over the pixels and averaged over the position of the photon
    within its pixel,
    with each electron drawn from the mixture independently.
    """
    s = _thickness_substrate
    p = 10 * u.um
    depth = na.ScalarArray(np.array([0, 3, 5.2, 9]) * u.um, axes="depth")
    num = 7
    result = model.kernel_pair(
        depth, s, na.Cartesian2dVectorArray(p, 1e6 * u.um), "x", "y", num=num
    )
    result = result.outputs.sum("y").ndarray_aligned(("depth", "x"))

    variance, weight = model.mixture(depth, s, "g")
    sigma = np.sqrt(variance / np.square(p)).to(u.dimensionless_unscaled)
    sigma = na.as_named_array(sigma).ndarray_aligned(("depth", "g")).value
    shape = dict(depth=sigma.shape[0], g=sigma.shape[1])
    weight = na.broadcast_to(weight, shape).ndarray_aligned(("depth", "g"))

    # the fraction of each Gaussian collected in each pixel, for each
    # position of the photon within its pixel, by the midpoint rule
    position = (np.arange(2000) + 0.5) / 2000 - 0.5
    pixel = np.arange(-40, 41)
    t = (pixel[:, None] - position[None, :])[None, None]
    sigma = np.maximum(sigma, 1e-12)[..., None, None]
    erf = scipy.special.erf
    q = erf((t + 0.5) / (np.sqrt(2) * sigma)) - erf((t - 0.5) / (np.sqrt(2) * sigma))
    q = q / 2

    expected = np.empty_like(result)
    for i, offset in enumerate(range(-(num // 2), num // 2 + 1)):
        shifted = np.zeros_like(q)
        if offset >= 0:
            shifted[:, :, : pixel.size - offset] = q[:, :, offset:]
        else:
            shifted[:, :, -offset:] = q[:, :, :offset]
        pair = np.einsum("dgkp,dhkp->dgh", q, shifted) / position.size
        expected[:, i] = np.einsum("dg,dh,dgh->d", weight, weight, pair)

    assert np.allclose(result, expected, atol=1e-7)


def test_kernel_sharp() -> None:
    """A model which does not spread the charge has a kernel of one pixel."""
    s = _thickness_substrate
    model = optika.sensors.diffusion.JanesickDiffusionModel(thickness_depletion=s)
    result = model.kernel(0 * u.um, s, 15 * u.um, "x", "y")
    assert result.outputs.shape == dict(x=1, y=1)
    assert np.all(result.outputs == 1)
