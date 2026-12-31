from typing import Callable
import pytest
import dataclasses
import numpy as np
import astropy.units as u
import named_arrays as na
import optika
from optika._tests.test_surfaces import AbstractTestAbstractSurface

_axis_kernel = ("kernel_x", "kernel_y")
"""The names of the axes of the kernels of the sensors."""


class AbstractTestAbstractImagingSensor(
    AbstractTestAbstractSurface,
):
    def test_num_pixel(self, a: optika.sensors.AbstractImagingSensor):
        result = a.num_pixel
        assert isinstance(result, na.AbstractCartesian2dVectorArray)
        assert np.issubdtype(na.get_dtype(result.x), int)
        assert np.issubdtype(na.get_dtype(result.y), int)

    def test_timedelta_exposure(self, a: optika.sensors.AbstractImagingSensor):
        result = a.timedelta_exposure
        assert result >= 0 * u.s

    def test_read_noise(self, a: optika.sensors.AbstractImagingSensor):
        result = a.read_noise
        assert result >= 0 * u.electron

    def test_clip_rays(self, a: optika.sensors.AbstractImagingSensor):
        assert isinstance(a.clip_rays, bool)
        # the light-sensitive area is the same either way, and only whether
        # it vignettes follows the flag
        assert a.aperture.active == a.clip_rays

    def test_pixels(self, a: optika.sensors.AbstractImagingSensor):
        # the corners of the light-sensitive area map to pixel 0 and
        # `num_pixel`
        pixels_lower = a.pixels(a.aperture.bound_lower.xy)
        pixels_upper = a.pixels(a.aperture.bound_upper.xy)
        assert na.unit(pixels_lower).is_equivalent(u.pix)
        assert np.allclose(pixels_lower, 0 * u.pix)
        assert np.allclose(pixels_upper, a.num_pixel * u.pix)

    @pytest.mark.parametrize(
        argnames="rays",
        argvalues=[
            optika.rays.RayVectorArray(
                intensity=100 * u.photon / u.s,
                wavelength=500 * u.nm,
                position=na.Cartesian3dVectorArray() * u.mm,
                direction=na.Cartesian3dVectorArray(0, 0, 1),
            ),
            optika.rays.RayVectorArray(
                intensity=na.random.poisson(100, shape_random=dict(t=11)) * u.erg / u.s,
                wavelength=500 * u.nm,
                position=na.Cartesian3dVectorArray(
                    x=na.random.uniform(-1, 1, shape_random=dict(t=11)) * u.mm,
                    y=na.random.uniform(-1, 1, shape_random=dict(t=11)) * u.mm,
                    z=0 * u.mm,
                ),
                direction=na.Cartesian3dVectorArray(0, 0, 1),
            ),
        ],
    )
    @pytest.mark.parametrize(
        argnames="wavelength",
        argvalues=[
            na.linspace(500, 600, axis="wavelength", num=11) * u.nm,
        ],
    )
    def test_measure(
        self,
        a: optika.sensors.AbstractImagingSensor,
        rays: optika.rays.RayVectorArray,
        wavelength: u.Quantity | na.AbstractScalar,
    ):
        result = a.measure(rays, wavelength)
        assert isinstance(result, na.FunctionArray)
        assert isinstance(result.inputs, na.SpectralPositionalVectorArray)
        assert isinstance(result.outputs, na.AbstractScalar)
        assert result.outputs.unit.is_equivalent(u.electron)
        assert a.axis_pixel.x in result.outputs.shape
        assert a.axis_pixel.y in result.outputs.shape

        # Also measure rays whose wavelength varies along more than one axis,
        # for example a scene composed of several disjoint spectral lines, each
        # sampled by its own set of wavelength bins.
        line = na.ScalarArray([500, 600] * u.nm, axes="line")
        wavelength_lines = line + na.linspace(-1, 1, axis="wavelength", num=3) * u.nm
        rays_lines = optika.rays.RayVectorArray(
            intensity=100 * u.photon / u.s,
            wavelength=line + na.linspace(-0.5, 0.5, axis="wavelength", num=2) * u.nm,
            position=na.Cartesian3dVectorArray(
                x=na.random.uniform(-1, 1, shape_random=dict(wavelength=2, t=11)),
                y=na.random.uniform(-1, 1, shape_random=dict(wavelength=2, t=11)),
                z=0,
            )
            * u.mm,
            direction=na.Cartesian3dVectorArray(0, 0, 1),
        )
        result_lines = a.measure(
            rays_lines,
            wavelength_lines,
            axis=("wavelength", "t"),
            axis_wavelength="wavelength",
        )
        assert isinstance(result_lines, na.FunctionArray)
        assert result_lines.outputs.unit.is_equivalent(u.electron)
        assert "line" in result_lines.outputs.shape
        assert a.axis_pixel.x in result_lines.outputs.shape
        assert a.axis_pixel.y in result_lines.outputs.shape

    @staticmethod
    def _image(
        a: optika.sensors.AbstractImagingSensor,
        outputs: float | na.AbstractScalar,
    ) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:
        """An image on 12 by 10 pixels of the sensor, in three wavelength bins."""
        return na.FunctionArray(
            inputs=na.SpectralPositionalVectorArray(
                wavelength=na.linspace(500, 600, axis="wavelength", num=4) * u.nm,
                position=na.Cartesian2dVectorArray(
                    x=na.arange(0, 12, axis=a.axis_pixel.x) * u.pix,
                    y=na.arange(0, 10, axis=a.axis_pixel.y) * u.pix,
                ),
            ),
            outputs=outputs,
        )

    @staticmethod
    def _shape(
        a: optika.sensors.AbstractImagingSensor,
        wavelength: bool = True,
    ) -> dict[str, int]:
        """The shape of the outputs of :meth:`_image`, with or without wavelength."""
        result = {a.axis_pixel.x: 12, a.axis_pixel.y: 10}
        if wavelength:
            result = dict(wavelength=3) | result
        return result

    def test_kernel(self, a: optika.sensors.AbstractImagingSensor) -> None:
        """
        The noiseless exposure of photons absorbed in a single pixel is the
        kernel, centered on that pixel.
        """
        a = dataclasses.replace(a, timedelta_exposure=10 * u.s)
        result = a.kernel(550 * u.nm, *_axis_kernel)

        assert isinstance(result, na.FunctionArray)
        assert result.outputs.unit.is_equivalent(u.electron / u.photon)
        num_x, num_y = (result.outputs.shape[axis] for axis in _axis_kernel)

        rate = np.zeros((12, 10)) * u.photon / u.s
        rate[6, 5] = 100 * u.photon / u.s
        image = na.FunctionArray(
            inputs=na.SpectralPositionalVectorArray(
                wavelength=na.ScalarArray([549, 551] * u.nm, axes="wavelength"),
                position=self._image(a, 0).inputs.position,
            ),
            outputs=na.ScalarArray(rate, axes=(a.axis_pixel.x, a.axis_pixel.y)),
        )
        electrons = a.expose(image, noise=False, integrate=False).outputs
        electrons = electrons[dict(wavelength=0)]

        window = {
            a.axis_pixel.x: slice(6 - num_x // 2, 6 + num_x // 2 + 1),
            a.axis_pixel.y: slice(5 - num_y // 2, 5 + num_y // 2 + 1),
        }
        expected = 100 * u.photon / u.s * a.timedelta_exposure * result.outputs
        assert np.allclose(
            electrons[window].ndarray_aligned((a.axis_pixel.x, a.axis_pixel.y)),
            expected.ndarray_aligned(_axis_kernel),
        )
        assert np.isclose(electrons.sum(), expected.sum())
        assert electrons[{a.axis_pixel.x: 6, a.axis_pixel.y: 5}] == electrons.max()

    def test_kernel_direction(self, a: optika.sensors.AbstractImagingSensor) -> None:
        """
        A direction which varies over the pixel grid gives each pixel the
        kernel of its own direction,
        and the axes of the kernel must not be axes of the direction.
        """
        wavelength = 304 * u.AA
        angle = na.linspace(0, 20, axis=a.axis_pixel.x, num=3) * u.deg
        direction = np.cos(angle)

        result = a.kernel(wavelength, *_axis_kernel, direction=direction)
        for i in range(direction.shape[a.axis_pixel.x]):
            index = {a.axis_pixel.x: i}
            expected = a.kernel(wavelength, *_axis_kernel, direction=direction[index])
            assert result.inputs.shape == expected.inputs.shape
            assert np.allclose(result.outputs[index], expected.outputs)

        with pytest.raises(ValueError, match="axes of the kernel"):
            a.kernel(wavelength, a.axis_pixel.x, a.axis_pixel.y, direction=direction)

    def test_mtf(self, a: optika.sensors.AbstractImagingSensor) -> None:
        """
        The MTF of the sensor is that of the charge diffusion of its material
        times that of a pixel, which is :math:`2 / \\pi` at half the sampling
        frequency of the pixels and zero at every multiple of it, along
        either axis.
        """
        wavelength = 550 * u.nm
        width = a.width_pixel
        cycles = na.ScalarArray(np.array([0, 0.5, 1, 2]), axes="f")
        pixel = na.ScalarArray(np.array([1, 2 / np.pi, 0, 0]), axes="f")

        for frequency in [
            na.Cartesian2dVectorArray(cycles / width, 0 / u.mm),
            na.Cartesian2dVectorArray(0 / u.mm, cycles / width),
        ]:
            result = a.mtf(wavelength, frequency)
            material = a.material.mtf(wavelength, frequency)
            assert np.allclose(result, pixel * material, rtol=1e-12, atol=1e-15)

    def test_mtf_rectangular(self, a: optika.sensors.AbstractImagingSensor) -> None:
        """
        The MTF of a sensor with rectangular pixels vanishes at the sampling
        frequency of the pixels along each axis,
        and not at that of the other axis.
        """
        wavelength = 550 * u.nm
        width = na.Cartesian2dVectorArray(10, 20) * u.um
        a = dataclasses.replace(a, width_pixel=width)

        along_x = na.Cartesian2dVectorArray(1 / width.x, 0 / u.mm)
        along_y = na.Cartesian2dVectorArray(0 / u.mm, 1 / width.y)
        assert np.allclose(a.mtf(wavelength, along_x), 0, atol=1e-15)
        assert np.allclose(a.mtf(wavelength, along_y), 0, atol=1e-15)

        swapped_x = na.Cartesian2dVectorArray(1 / width.y, 0 / u.mm)
        swapped_y = na.Cartesian2dVectorArray(0 / u.mm, 1 / width.x)
        material = a.material.mtf(wavelength, swapped_x)
        assert np.allclose(a.mtf(wavelength, swapped_x), 2 / np.pi * material)
        assert np.allclose(a.mtf(wavelength, swapped_y), 0, atol=1e-15)

    def test_mtf_kernel(self, a: optika.sensors.AbstractImagingSensor) -> None:
        """
        The transform of the kernel of the sensor, at a frequency along
        neither axis of its pixels, is its MTF times the transfer function of
        a pixel once more, for the position of each photon within its pixel,
        summed over the frequencies which the pixels fold onto each other
        along both axes.

        The charge which does not spread, if any, has an MTF of one at every
        frequency, so its share of the sum, which converges slowly, is added
        whole, as the MTF of the material at a frequency far beyond the others.
        """
        wavelength = 550 * u.nm
        width = a.width_pixel
        kernel = a.kernel(wavelength, *_axis_kernel)
        shape = kernel.outputs / kernel.outputs.sum(_axis_kernel)

        frequency = na.Cartesian2dVectorArray(20, 12) / u.mm
        phase = frequency.x * kernel.inputs.x + frequency.y * kernel.inputs.y
        phase = -2 * np.pi * (phase * width).to(u.dimensionless_unscaled).value
        result = (shape * np.exp(1j * phase)).sum(_axis_kernel)

        fold = na.Cartesian2dVectorArray(
            x=frequency.x + na.arange(-60, 61, axis="fold_x") / width,
            y=frequency.y + na.arange(-60, 61, axis="fold_y") / width,
        )
        cycles = (fold * width).to(u.dimensionless_unscaled).value

        def sinc(x: na.AbstractScalar) -> na.AbstractScalar:
            """The transfer function of a pixel, for cycles per pixel."""
            zero = x == 0
            x = np.pi * np.where(zero, 1, x)
            return np.where(zero, 1, np.sin(x) / x)

        pixel = np.abs(sinc(cycles.x) * sinc(cycles.y))
        sharp = a.material.mtf(wavelength, 1e9 * frequency)
        expected = (pixel * a.mtf(wavelength, fold)).sum(("fold_x", "fold_y"))
        expected = expected + (1 - np.square(pixel).sum()) * sharp

        assert np.allclose(result, expected, rtol=0, atol=2e-6)

    def test_kernel_variance(self, a: optika.sensors.AbstractImagingSensor) -> None:
        wavelength = 550 * u.nm
        kernel = a.kernel(wavelength, *_axis_kernel)
        result = a.kernel_variance(wavelength, *_axis_kernel)
        assert isinstance(result, na.FunctionArray)
        assert result.outputs.unit.is_equivalent(u.electron**2 / u.photon)

        # the ratio of the variance to the mean is that of the noise model
        electrons = 1000 * u.electron
        uncertainty = a.material.uncertainty(
            electrons=electrons,
            wavelength=wavelength,
            width_pixel=a.width_pixel,
        )
        vmr = np.square(uncertainty) / electrons
        assert np.allclose(result.outputs, vmr * kernel.outputs)

    def test_kernel_covariance(self, a: optika.sensors.AbstractImagingSensor) -> None:
        """
        Under uniform illumination, the variance of a pixel, the center of the
        covariance, is the sum of the variance spread by
        :meth:`kernel_variance`,
        and the noise of different pixels is correlated only positively.
        The axes of the kernel must be named differently from those of a
        direction which varies over the pixel grid.
        """
        wavelength = 304 * u.AA
        axis = _axis_kernel
        result = a.kernel_covariance(wavelength, *axis)
        assert isinstance(result, na.FunctionArray)
        outputs = result.outputs
        assert outputs.unit.is_equivalent(u.electron**2 / u.photon)
        assert np.all(outputs >= 0 * outputs.unit)

        num = outputs.shape[axis[0]]
        center = outputs[{axis[0]: num // 2, axis[1]: num // 2}]
        variance = a.kernel_variance(wavelength, *axis).outputs.sum(axis)
        assert np.allclose(center, variance, rtol=1e-6)

        # the axes of the kernel must not be axes of the direction
        angle = na.linspace(0, 20, axis=a.axis_pixel.x, num=3) * u.deg
        with pytest.raises(ValueError, match="axes of the kernel"):
            a.kernel_covariance(
                wavelength,
                a.axis_pixel.x,
                a.axis_pixel.y,
                direction=np.cos(angle),
            )

    @pytest.mark.parametrize("integrate", [False, True])
    def test_expose_transposed(
        self,
        a: optika.sensors.AbstractImagingSensor,
        integrate: bool,
    ) -> None:
        """The transpose is the adjoint of the noiseless exposure."""
        a = dataclasses.replace(a, timedelta_exposure=10 * u.s)

        rate = na.random.uniform(0, 100, shape_random=self._shape(a))
        image = self._image(a, rate * u.photon / u.s)
        electrons = na.random.uniform(
            low=0,
            high=1000,
            shape_random=self._shape(a, wavelength=not integrate),
        )
        image_electrons = self._image(a, electrons * u.electron)

        forward = a.expose(image, noise=False, integrate=integrate)
        result = a.expose_transposed(image_electrons)

        assert isinstance(result, na.FunctionArray)
        assert isinstance(result.inputs, na.SpectralPositionalVectorArray)
        assert "wavelength" in na.shape(result.outputs)
        assert np.isclose(
            (forward.outputs * image_electrons.outputs).sum(),
            (image.outputs * result.outputs).sum(),
            rtol=1e-12,
        )

    def test_backproject(self, a: optika.sensors.AbstractImagingSensor) -> None:
        # use a nonzero exposure time so the default `timedelta` is invertible
        a = dataclasses.replace(a, timedelta_exposure=10 * u.s)

        rate = na.random.uniform(0, 100, shape_random=self._shape(a))
        rate = rate * u.photon / u.s
        image = self._image(a, rate)

        electrons = a.expose(image, noise=False, integrate=False)
        result = a.backproject(electrons, integrate=False)

        assert isinstance(result, na.FunctionArray)
        assert isinstance(result.inputs, na.SpectralPositionalVectorArray)
        assert result.outputs.unit.is_equivalent(u.photon / u.s)

        # without diffusion, the backprojection is the exact inverse of
        # `expose`, and with it, it maps a uniform rate back onto itself
        # in the middle of a sensor wide enough that no charge reaching the
        # middle pixel leaves it
        kernel = a.kernel(550 * u.nm, *_axis_kernel)
        if kernel.outputs.size == 1:
            assert np.allclose(result.outputs, rate)
        else:
            num = 4 * kernel.outputs.shape[_axis_kernel[0]]
            shape = {a.axis_pixel.x: num, a.axis_pixel.y: num}
            uniform = na.FunctionArray(
                inputs=na.SpectralPositionalVectorArray(
                    wavelength=self._image(a, 0).inputs.wavelength,
                    position=na.Cartesian2dVectorArray(
                        x=na.arange(0, num, axis=a.axis_pixel.x) * u.pix,
                        y=na.arange(0, num, axis=a.axis_pixel.y) * u.pix,
                    ),
                ),
                outputs=na.broadcast_to(50 * u.photon / u.s, shape),
            )
            electrons = a.expose(uniform, noise=False, integrate=False)
            result = a.backproject(electrons, integrate=False)
            middle = {a.axis_pixel.x: num // 2, a.axis_pixel.y: num // 2}
            assert np.allclose(result.outputs[middle], 50 * u.photon / u.s, rtol=1e-5)

        # an integrated readout is spread back over the wavelength bins
        integrated = self._image(
            a,
            outputs=na.random.uniform(
                low=0,
                high=1000,
                shape_random=self._shape(a, wavelength=False),
            )
            * u.electron,
        )
        result = a.backproject(integrated, integrate=True)
        assert result.outputs.unit.is_equivalent(u.photon / u.s)
        assert "wavelength" in na.shape(result.outputs)
        assert np.all(np.isfinite(result.outputs.to_value(u.photon / u.s)))

    @staticmethod
    def _cases_uniform(
        a: optika.sensors.AbstractImagingSensor,
    ) -> list[tuple[Callable, u.Quantity, dict[str, bool]]]:
        """
        The maps of a sensor between the photons and the electrons in each
        pixel, a value for every pixel of the image each is given,
        and the arguments which keep its wavelength bins apart.
        """
        return [
            (a.expose, 100 * u.photon / u.s, dict(noise=False, integrate=False)),
            (a.expose_transposed, 100 * u.electron, dict()),
            (a.backproject, 100 * u.electron, dict(integrate=False)),
        ]

    @pytest.mark.parametrize("single", [False, True])
    @pytest.mark.parametrize("components", ["x", "y", "xy"])
    def test_uniform_image(
        self,
        a: optika.sensors.AbstractImagingSensor,
        components: str,
        single: bool,
    ) -> None:
        """
        An image which does not vary along an axis of the pixel grid,
        given without the axis or with a single element along it,
        is exposed, transposed and backprojected into an image of its own
        shape: that of the pixels in the middle of the same image given along
        the axis, which no charge reaches from past the edges along it,
        with the edges along the other axis where they were.
        """
        a = dataclasses.replace(a, timedelta_exposure=10 * u.s)
        shape = self._shape(a, wavelength=False)
        axis_uniform = [getattr(a.axis_pixel, component) for component in components]
        shape_image = {
            axis: num for axis, num in shape.items() if axis not in axis_uniform
        }
        ramp = na.random.uniform(1, 2, shape_random=shape_image) if shape_image else 1
        if single:
            shape_image = shape_image | {axis: 1 for axis in axis_uniform}
        index_middle = {
            axis: (
                slice(shape[axis] // 2, shape[axis] // 2 + 1)
                if single
                else shape[axis] // 2
            )
            for axis in axis_uniform
        }

        for method, value, kwargs in self._cases_uniform(a):
            uniform = value * ramp
            if shape_image:
                uniform = na.broadcast_to(uniform, shape_image)
            result = method(self._image(a, uniform), **kwargs).outputs
            everywhere = self._image(a, na.broadcast_to(value * ramp, shape))
            expected = method(everywhere, **kwargs).outputs[index_middle]
            shape_result = na.shape(result)
            assert shape_result == na.shape(expected)
            assert {axis: shape_result[axis] for axis in shape_image} == shape_image
            assert not set(shape_result) - set(shape_image) - {"wavelength"}
            assert np.allclose(result, expected, rtol=1e-10)

    def test_uniform_image_direction(
        self,
        a: optika.sensors.AbstractImagingSensor,
    ) -> None:
        """
        An image which does not vary along the axes of the pixel grid,
        with a direction which does, is exposed, transposed and backprojected
        as the same image given in every pixel of the direction.
        """
        a = dataclasses.replace(a, timedelta_exposure=10 * u.s)
        shape = self._shape(a, wavelength=False)
        direction = na.random.uniform(0.8, 1, shape_random=shape)

        for method, value, kwargs in self._cases_uniform(a):
            kwargs = kwargs | dict(direction=direction)
            everywhere = self._image(a, na.broadcast_to(value, shape))
            expected = method(everywhere, **kwargs).outputs
            for uniform in (value, na.broadcast_to(value, {axis: 1 for axis in shape})):
                result = method(self._image(a, uniform), **kwargs).outputs
                result = na.broadcast_to(result, na.shape(expected))
                assert np.allclose(result, expected, rtol=1e-10)

    def test_uniform_image_whole_sensor(
        self,
        a: optika.sensors.AbstractImagingSensor,
    ) -> None:
        """
        An image with a single element along an axis which the sensor has a
        single pixel along covers the whole sensor,
        so the charge which diffuses past that pixel is lost:
        it is exposed, transposed and backprojected as the one lit column
        of the same image among dark ones.
        """
        num_pixel = na.Cartesian2dVectorArray(1, 10)
        a = dataclasses.replace(a, num_pixel=num_pixel, timedelta_exposure=10 * u.s)
        shape = self._shape(a, wavelength=False)
        axis_x, axis_y = a.axis_pixel.x, a.axis_pixel.y
        ramp = na.random.uniform(1, 2, shape_random={axis_y: shape[axis_y]})
        middle = shape[axis_x] // 2
        lit = na.arange(0, shape[axis_x], axis=axis_x) == middle

        for method, value, kwargs in self._cases_uniform(a):
            column = na.broadcast_to(value * ramp, {axis_x: 1} | na.shape(ramp))
            result = method(self._image(a, column), **kwargs).outputs
            columns = self._image(a, na.broadcast_to(value * ramp * lit, shape))
            expected = method(columns, **kwargs).outputs
            expected = expected[{axis_x: slice(middle, middle + 1)}]
            assert na.shape(result) == na.shape(expected)
            assert np.allclose(result, expected, rtol=1e-10)

    def test_uniform_image_noise(
        self,
        a: optika.sensors.AbstractImagingSensor,
    ) -> None:
        """
        If charge diffuses between the pixels, the noise of each pixel is
        drawn together with that of the pixels around it, so an image which
        does not vary along an axis of the pixel grid is refused;
        otherwise it is exposed pixel by pixel into an image of its own shape.
        """
        a = dataclasses.replace(a, timedelta_exposure=10 * u.s)
        shape = self._shape(a, wavelength=False)
        diffuses = a.kernel(550 * u.nm, *_axis_kernel).outputs.size > 1
        value = 100 * u.photon / u.s

        for shape_image in (dict(), {axis: 1 for axis in shape}):
            uniform = na.broadcast_to(value, shape_image) if shape_image else value
            image = self._image(a, uniform)
            if diffuses:
                with pytest.raises(ValueError, match="both axes"):
                    a.expose(image, integrate=False)
            else:
                result = a.expose(image, integrate=False).outputs
                shape_result = na.shape(result)
                assert {axis: shape_result[axis] for axis in shape_image} == shape_image
                assert not set(shape_result) - set(shape_image) - {"wavelength"}
                assert result.unit.is_equivalent(u.electron)

    def test_num_pixel_unset(self, a: optika.sensors.AbstractImagingSensor) -> None:
        """
        A sensor whose number of pixels is not set exposes, transposes and
        backprojects every image as one whose number of pixels is set does,
        whether or not the image varies along the axes of the pixel grid.
        """
        b = dataclasses.replace(a, timedelta_exposure=10 * u.s)
        a = dataclasses.replace(b, num_pixel=None)
        shape = self._shape(a, wavelength=False)
        shape_single = {axis: 1 for axis in shape}

        cases = zip(self._cases_uniform(a), self._cases_uniform(b))
        for (method, value, kwargs), (method_b, _, _) in cases:
            values = [
                na.broadcast_to(value, shape),
                na.broadcast_to(value, shape_single),
                value,
            ]
            for outputs in values:
                image = self._image(a, outputs)
                result = method(image, **kwargs)
                expected = method_b(image, **kwargs)
                assert np.all(result.outputs == expected.outputs)

    def test_uncertainty(self, a: optika.sensors.AbstractImagingSensor) -> None:
        electrons = na.random.uniform(0, 1000, shape_random=self._shape(a))
        image = self._image(a, electrons * u.electron)

        # integrated over wavelength (the default), with read noise once
        result = a._uncertainty(image)

        assert isinstance(result, na.FunctionArray)
        assert isinstance(result.inputs, na.SpectralPositionalVectorArray)
        assert result.outputs.unit.is_equivalent(u.electron)
        assert "wavelength" not in na.shape(result.outputs)
        # the total noise is at least the read noise (added in quadrature)
        assert np.all(result.outputs >= a.read_noise)

        # per wavelength (no integration, no read noise)
        result = a._uncertainty(image, integrate=False)
        assert result.outputs.unit.is_equivalent(u.electron)
        assert "wavelength" in na.shape(result.outputs)
        assert np.all(result.outputs >= 0 * u.electron)

    def test_readout(self, a: optika.sensors.AbstractImagingSensor):
        shape = {a.axis_pixel.x: 64, a.axis_pixel.y: 64}
        electrons = na.random.uniform(0, 1000, shape_random=shape) * u.electron

        # without noise, the readout is the electrons themselves
        assert np.all(a.readout(electrons, noise=False) == electrons)

        # the read noise of 64 by 64 pixels measures its width to about 1
        # percent
        noise = a.readout(electrons) - electrons
        assert np.isclose(noise.std(), a.read_noise, rtol=0.1)

        # the read noise is added in quadrature to the width of an uncertain
        # readout, which keeps its number of samples and their seed
        width = 3 * u.electron
        uncertain = na.NormalUncertainScalarArray(
            nominal=electrons,
            width=width,
            num_distribution=7,
            seed=3,
        )
        result = a.readout(uncertain, noise=False)
        assert isinstance(result, na.NormalUncertainScalarArray)
        assert np.all(result.nominal == electrons)
        assert np.allclose(result.width, np.sqrt(width**2 + a.read_noise**2))
        assert result.num_distribution == 7
        assert result.seed == 3

    @pytest.mark.parametrize("noise", [False, True])
    def test_readout_distribution(
        self,
        a: optika.sensors.AbstractImagingSensor,
        noise: bool,
    ):
        # an uncertain readout which is not normal, such as a sum of normal
        # ones, keeps its own samples, which move with the draw added to its
        # nominal value and are each widened by the read noise
        shape = {a.axis_pixel.x: 64, a.axis_pixel.y: 64}
        electrons = na.random.uniform(0, 1000, shape_random=shape) * u.electron
        width = 3 * u.electron
        axis = na.UncertainScalarArray.axis_distribution
        samples = na.random.normal(
            loc=0 * u.electron,
            scale=width,
            shape_random=shape | {axis: 100},
        )
        uncertain = na.UncertainScalarArray(
            nominal=electrons,
            distribution=electrons + samples,
        )
        result = a.readout(uncertain, noise=noise)

        assert isinstance(result, na.UncertainScalarArray)
        if noise:
            draw = result.nominal - electrons
            assert np.isclose(draw.std(), a.read_noise, rtol=0.1)
        else:
            assert np.all(result.nominal == electrons)

        # 64 by 64 pixels of 100 samples measure the spread to about 0.1
        # percent, and its center to about 0.02 electrons
        spread = result.distribution - result.nominal
        assert np.isclose(spread.std(), np.sqrt(width**2 + a.read_noise**2), rtol=0.01)
        assert np.abs(spread.mean()) < 0.1 * u.electron

    @pytest.mark.parametrize(
        argnames="material",
        argvalues=[None, optika.sensors.materials.e2v_ccd97()],
    )
    def test_uncertainty_constant_wavelength(
        self,
        a: optika.sensors.AbstractImagingSensor,
        material: None | optika.sensors.materials.AbstractSensorMaterial,
    ):
        # electrons which are the same in every wavelength bin need not vary
        # along the wavelength axis, and have the uncertainty of every bin
        if material is not None:
            a = dataclasses.replace(a, material=material)
        shape = {a.axis_pixel.x: 5, a.axis_pixel.y: 5}
        electrons = na.random.uniform(0, 1000, shape_random=shape) * u.electron
        image = na.FunctionArray(
            inputs=na.SpectralPositionalVectorArray(
                wavelength=na.linspace(500, 600, axis="wavelength", num=4) * u.nm,
                position=na.Cartesian2dVectorArray(
                    x=na.arange(0, 5, axis=a.axis_pixel.x) * u.pix,
                    y=na.arange(0, 5, axis=a.axis_pixel.y) * u.pix,
                ),
            ),
            outputs=electrons,
        )
        broadcast = na.broadcast_to(electrons, shape | {"wavelength": 3})
        result = a._uncertainty(image)
        expected = a._uncertainty(image.replace(outputs=broadcast))
        assert np.allclose(result.outputs, expected.outputs)

    def test_spread_readout(self, a: optika.sensors.AbstractImagingSensor):
        # each wavelength bin gets an equal share of the readout, so the bins
        # sum back to it
        shape = {a.axis_pixel.x: 5, a.axis_pixel.y: 5}
        electrons = na.random.uniform(0, 1000, shape_random=shape) * u.electron
        result = a.spread_readout(electrons, num_wavelength=3)
        assert np.allclose(3 * result, electrons)

    @pytest.mark.parametrize("uncertainty", [False, True])
    def test_expose_readout(
        self,
        a: optika.sensors.AbstractImagingSensor,
        monkeypatch: pytest.MonkeyPatch,
        uncertainty: bool,
    ):
        # an exposure integrated over wavelength is read out by `readout`, so
        # a sensor which overrides it changes the readout of every exposure
        image = na.FunctionArray(
            inputs=na.SpectralPositionalVectorArray(
                wavelength=na.linspace(500, 600, axis="wavelength", num=4) * u.nm,
                position=na.Cartesian2dVectorArray(
                    x=na.arange(0, 5, axis=a.axis_pixel.x) * u.pix,
                    y=na.arange(0, 5, axis=a.axis_pixel.y) * u.pix,
                ),
            ),
            outputs=na.random.uniform(
                low=0,
                high=100,
                shape_random={"wavelength": 3, a.axis_pixel.x: 5, a.axis_pixel.y: 5},
            )
            * u.photon
            / u.s,
        )
        kwargs = dict(noise=False, uncertainty=uncertainty)
        expected = a.expose(image, **kwargs)
        _double_readout(monkeypatch, a)
        result = a.expose(image, **kwargs)
        _assert_doubled(result.outputs, expected.outputs)

    def test_expose_uncertainty(self, a: optika.sensors.AbstractImagingSensor) -> None:
        """
        The width of the noise of an exposure is that of the noise model at the
        expected electrons, which the kernel spreads over the pixels.
        """
        a = dataclasses.replace(a, timedelta_exposure=10 * u.s)
        rate = na.random.uniform(0, 100, shape_random=self._shape(a))
        image = self._image(a, rate * u.photon / u.s)

        result = a.expose(image, noise=False, uncertainty=True)
        expected = a.expose(image, noise=False, integrate=False)
        width = a._uncertainty(expected)

        assert isinstance(result.outputs, na.NormalUncertainScalarArray)
        assert np.allclose(result.outputs.width, width.outputs)


def _double_readout(
    monkeypatch: pytest.MonkeyPatch,
    sensor: optika.sensors.AbstractImagingSensor,
) -> None:
    """
    Patch the class of `sensor` so that its :meth:`readout` has a gain of two,
    to check that an exposure is read out through it.
    """
    readout = type(sensor).readout

    def doubled(
        self: optika.sensors.AbstractImagingSensor,
        electrons: na.AbstractScalar,
        noise: bool = True,
    ) -> na.AbstractScalar:
        result = readout(self, electrons, noise)
        if isinstance(result, na.NormalUncertainScalarArray):
            return na.NormalUncertainScalarArray(
                nominal=2 * result.nominal,
                width=2 * result.width,
            )
        return 2 * result

    monkeypatch.setattr(type(sensor), "readout", doubled)


def _assert_doubled(
    result: na.AbstractScalar,
    expected: na.AbstractScalar,
) -> None:
    """Assert that `result` is twice `expected`, and so is its width."""
    if isinstance(expected, na.NormalUncertainScalarArray):
        assert isinstance(result, na.NormalUncertainScalarArray)
        assert np.allclose(result.nominal, 2 * expected.nominal)
        assert np.allclose(result.width, 2 * expected.width)
    else:
        assert np.allclose(result, 2 * expected)


def _sensor(clip_rays: bool = True) -> optika.sensors.ImagingSensor:
    """A small sensor, 2048 by 1024 pixels of 15 microns."""
    return optika.sensors.ImagingSensor(
        name="test sensor",
        width_pixel=15 * u.um,
        axis_pixel=na.Cartesian2dVectorArray("detector_x", "detector_y"),
        num_pixel=na.Cartesian2dVectorArray(2048, 1024),
        read_noise=4 * u.electron,
        clip_rays=clip_rays,
        transformation=na.transformations.Cartesian3dTranslation(x=1 * u.mm),
    )


def _sensor_ccd97() -> optika.sensors.ImagingSensor:
    """A sensor of e2v CCD97 silicon, over whose 16-micron pixels charge diffuses."""
    return dataclasses.replace(
        _sensor(),
        width_pixel=16 * u.um,
        material=optika.sensors.materials.e2v_ccd97(),
    )


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        _sensor(),
        _sensor(clip_rays=False),
        _sensor_ccd97(),
    ],
)
class TestImagingSensor(
    AbstractTestAbstractImagingSensor,
):
    pass


def test_clip_rays_is_keyword_only():
    """
    `clip_rays` came after the other fields, so it takes no place among the
    positional arguments of an imaging sensor.
    """
    positional = [
        field.name
        for field in dataclasses.fields(optika.sensors.ImagingSensor)
        if not field.kw_only
    ]
    assert "clip_rays" not in positional


def test_clip_rays_off_passes_the_rays_which_miss_the_sensor():
    """
    A sensor which does not clip lets the rays which miss its pixels through
    unvignetted, lands every ray where it would have, and keeps the same
    pixels.
    """
    rays = optika.rays.RayVectorArray(
        wavelength=500 * u.nm,
        position=na.Cartesian3dVectorArray(
            # the sensor is 30.72 mm wide, so the outer two miss it
            x=na.linspace(-20, 20, axis="x", num=5) * u.mm,
            y=0 * u.mm,
            z=-10 * u.mm,
        ),
        direction=na.Cartesian3dVectorArray(0, 0, 1),
    )

    clipped = _sensor().propagate_rays(rays)
    unclipped = _sensor(clip_rays=False).propagate_rays(rays)

    assert not np.all(clipped.unvignetted)
    assert np.all(unclipped.unvignetted)
    assert np.allclose(unclipped.position, clipped.position)

    # the aperture keeps its shape, which the pixels are measured from
    assert np.allclose(
        _sensor(clip_rays=False).aperture.wire(),
        _sensor().aperture.wire(),
    )
    position = na.Cartesian2dVectorArray(3, -2) * u.mm
    assert np.allclose(
        _sensor(clip_rays=False).pixels(position),
        _sensor().pixels(position),
    )
