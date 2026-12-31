"""
Models of light sensors that can be used in optical systems.
"""

from typing import TypeVar, Sequence
import abc
import dataclasses
import numpy as np
import astropy.units as u
import named_arrays as na
import optika
from .diffusion._models import _pixel_vector
from .materials import AbstractSensorMaterial, IdealSensorMaterial

__all__ = [
    "AbstractImagingSensor",
    "ImagingSensor",
]


MaterialT = TypeVar("MaterialT", bound=AbstractSensorMaterial)


def _collapse_wavelength(
    inputs: na.SpectralPositionalVectorArray,
    axis_wavelength: str,
) -> na.SpectralPositionalVectorArray:
    """
    Replace the edges of the wavelength bins of `inputs` with the two edges of
    the whole band, the wavelength coordinates of a readout summed over
    wavelength.

    Parameters
    ----------
    inputs
        The coordinates of an image, with the edges of its wavelength bins.
    axis_wavelength
        The logical axis of the wavelength bins.
    """
    wavelength = inputs.wavelength
    return inputs.replace(
        wavelength=na.stack(
            arrays=[
                wavelength.min(axis_wavelength),
                wavelength.max(axis_wavelength),
            ],
            axis=axis_wavelength,
        )
    )


@dataclasses.dataclass(eq=False, repr=False)
class AbstractImagingSensor(
    optika.surfaces.AbstractSurface[
        None,
        MaterialT,
        optika.apertures.RectangularAperture,
        optika.apertures.RectangularAperture,
        None,
    ],
):
    """
    An interface describing an imaging sensor that can be used as the last
    surface in an optical system.
    """

    @property
    def sag(self) -> optika.sags.AbstractSag:
        return optika.sags.NoSag()

    @property
    def rulings(self) -> None:
        return None

    @property
    @abc.abstractmethod
    def width_pixel(self) -> u.Quantity | na.AbstractCartesian2dVectorArray:
        """
        The physical size of each pixel on the sensor.
        """

    @property
    @abc.abstractmethod
    def axis_pixel(self) -> na.Cartesian2dVectorArray[str, str]:
        """
        The names of the logical axes corresponding to the rows and
        columns of the pixel grid.
        """

    @property
    @abc.abstractmethod
    def num_pixel(self) -> na.Cartesian2dVectorArray[int, int]:
        """
        The number of pixels along each axis of the sensor.
        """

    @property
    @abc.abstractmethod
    def timedelta_exposure(self) -> u.Quantity | na.AbstractScalar:
        """
        The exposure time of the sensor.
        """

    @property
    @abc.abstractmethod
    def read_noise(self) -> u.Quantity | na.AbstractScalar:
        """
        The standard deviation of the Gaussian read noise added to each pixel
        during readout, in electrons.
        """

    @property
    @abc.abstractmethod
    def clip_rays(self) -> bool:
        """
        Whether :attr:`aperture` vignettes the rays which miss the
        light-sensitive area.

        If :obj:`False`, rays which miss it leave the sensor as unvignetted
        as they arrived, and land where they would have.  The light-sensitive
        area is the same either way: :meth:`pixels` and :meth:`collect` still
        bin onto it, and a ray which misses it still falls in no pixel.
        """

    @property
    def aperture(self):
        """
        The light-sensitive aperture of the sensor.

        It is derived from the pixels, so it cannot be replaced or removed
        like the aperture of another surface; it vignettes the rays which
        miss it only if :attr:`clip_rays` is set.
        """
        return optika.apertures.RectangularAperture(
            half_width=self.width_pixel * self.num_pixel / 2,
            active=self.clip_rays,
        )

    def pixels(
        self,
        position: na.AbstractCartesian2dVectorArray,
    ) -> na.AbstractCartesian2dVectorArray:
        """
        Convert an in-plane position on the sensor plane into fractional pixel
        coordinates.

        Pixel ``0`` is the lower edge of the light-sensitive area (the same grid
        that :meth:`collect` bins onto), so an integer value lands on a pixel
        boundary and a half-integer on a pixel center.

        Parameters
        ----------
        position
            The in-plane (``xy``) position on the sensor plane, in physical
            units.
        """
        lower = self.aperture.bound_lower.xy
        return (position - lower) / self.width_pixel * u.pix << u.pix

    def collect(
        self,
        rays: optika.rays.RayVectorArray,
        wavelength: na.AbstractScalar,
        axis: None | str | Sequence[str] = None,
        where: bool | na.AbstractScalar = True,
    ) -> tuple[
        na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar],
        na.AbstractScalar,
    ]:
        """
        Bin a cloud of rays onto the pixel grid.

        Returns the per-pixel photon image (the binned ray intensity) and the
        flux-weighted mean cosine of the *refracted* angle inside the
        light-sensitive region in each pixel: the two quantities :meth:`expose`
        needs. Refracting each ray here (with its own ambient index of
        refraction) and binning the result is what lets :meth:`expose` and the
        material's :meth:`~optika.sensors.materials.AbstractSensorMaterial.signal`
        model be shared with systems that have no rays,
        without threading a separate ambient-index argument through them.

        Parameters
        ----------
        rays
            A set of incident rays in local coordinates to bin.
        wavelength
            The edges of the wavelength bins to sample.
        axis
            The logical axes along which to collect photons.
        where
            A boolean mask used to indicate which rays should be considered.
        """
        where = where & rays.unvignetted

        normal = self.sag.normal(rays.position)

        # Cosine of the refracted angle inside the light-sensitive region,
        # folding in each ray's ambient index of refraction. This is generally
        # complex, so its real and imaginary parts are binned separately below.
        direction = self.material.direction_refracted(
            wavelength=rays.wavelength,
            direction=rays.direction,
            n=rays.n,
            normal=normal,
        )

        flux = rays.intensity * where

        bins = na.SpectralPositionalVectorArray(
            wavelength=wavelength,
            position=na.Cartesian2dVectorLinearSpace(
                start=self.aperture.bound_lower.xy,
                stop=self.aperture.bound_upper.xy,
                axis=self.axis_pixel,
                num=self.num_pixel + 1,
            ),
        )
        a = na.SpectralPositionalVectorArray(
            wavelength=rays.wavelength,
            position=rays.position.xy,
        )

        image = na.histogram(a, bins=bins, axis=axis, weights=flux)
        moment_real = na.histogram(
            a, bins=bins, axis=axis, weights=flux * np.real(direction)
        )
        moment_imag = na.histogram(
            a, bins=bins, axis=axis, weights=flux * np.imag(direction)
        )

        # flux-weighted mean refracted cosine; empty pixels carry no flux, so
        # assume normal incidence (cosine of 1).
        nonempty = image.outputs > 0
        with np.errstate(invalid="ignore", divide="ignore"):
            direction_real = np.where(nonempty, moment_real.outputs / image.outputs, 1)
            direction_imag = np.where(nonempty, moment_imag.outputs / image.outputs, 0)
        direction = direction_real + direction_imag * 1j

        return image, direction

    def readout(
        self,
        electrons: na.AbstractScalar,
        noise: bool = True,
    ) -> na.AbstractScalar:
        """
        Read out the electrons collected in each pixel during an exposure.

        A real imaging sensor reads out the electrons of every wavelength at
        once, so `electrons` is already summed over wavelength, and the read
        noise is added once.

        This is the one readout of every exposure: :meth:`expose` calls it,
        for the electrons and for their uncertainty, when it integrates over
        wavelength, and
        an optical system which exposes the sensor a few wavelengths at a
        time, such as :meth:`optika.systems.LinearSystem.image` or
        :meth:`optika.systems.SequentialSystem.image` with a `chunk_size`, sums
        the electrons of every chunk and reads them out once with it.
        A sensor which models more of its readout, such as a gain or an
        analog-to-digital converter, does so by overriding this method, and
        :meth:`spread_readout`, which undoes it.

        Parameters
        ----------
        electrons
            The electrons collected in each pixel, summed over wavelength.
            If it is uncertain, the read noise is also added to its
            uncertainty: in quadrature to the width of a
            :class:`~named_arrays.NormalUncertainScalarArray`, and as a draw
            of its own to each sample of any other distribution.
        noise
            Whether to add a draw of the Gaussian read noise,
            :attr:`read_noise`, to the electrons.
        """
        uncertain = isinstance(electrons, na.AbstractUncertainScalarArray)
        normal = isinstance(electrons, na.NormalUncertainScalarArray)

        if uncertain and not normal:
            # an implicit distribution is drawn once, so that its nominal
            # value and its samples come from the same draw
            electrons = electrons.explicit

        nominal = electrons.nominal if uncertain else electrons
        if noise:
            nominal = na.random.normal(loc=nominal, scale=self.read_noise)

        if not uncertain:
            return nominal

        if normal:
            return dataclasses.replace(
                electrons,
                nominal=nominal,
                width=np.sqrt(np.square(electrons.width) + np.square(self.read_noise)),
            )

        # any other distribution moves with the draw added to its nominal
        # value, and each of its samples takes a draw of its own on top, which
        # widens it by the read noise
        distribution = electrons.distribution + (nominal - electrons.nominal)
        return dataclasses.replace(
            electrons,
            nominal=nominal,
            distribution=na.random.normal(loc=distribution, scale=self.read_noise),
        )

    def spread_readout(
        self,
        electrons: na.AbstractScalar,
        num_wavelength: int,
    ) -> na.AbstractScalar:
        """
        Spread the electrons read out of each pixel evenly across
        `num_wavelength` wavelength bins, undoing the sum over wavelength of
        :meth:`readout`, though not its noise.

        The bins sum back to the readout.
        :meth:`backproject` and :meth:`optika.systems.LinearSystem.backproject`
        use it to backproject an exposure integrated over wavelength.

        Parameters
        ----------
        electrons
            The electrons read out of each pixel, summed over wavelength.
        num_wavelength
            The number of wavelength bins to spread them across.
        """
        return electrons / num_wavelength

    def _integrate(
        self,
        image: na.FunctionArray[
            na.SpectralPositionalVectorArray,
            na.AbstractScalar,
        ],
        axis_wavelength: str,
        noise: bool,
    ) -> na.FunctionArray[
        na.SpectralPositionalVectorArray,
        na.AbstractScalar,
    ]:
        """Sum electrons over wavelength into one readout, adding read noise."""
        electrons = self.readout(image.outputs.sum(axis_wavelength), noise)
        inputs = _collapse_wavelength(image.inputs, axis_wavelength)
        return dataclasses.replace(image, inputs=inputs, outputs=electrons)

    @staticmethod
    def _axis_wavelength(
        image: na.FunctionArray[
            na.SpectralPositionalVectorArray,
            na.AbstractScalar,
        ],
        axis_wavelength: None | str,
    ) -> str:
        """
        The logical axis of an image corresponding to changing wavelength,
        the only axis of its wavelengths if `axis_wavelength` is :obj:`None`.
        """
        if axis_wavelength is None:
            shape_wavelength = na.shape(image.inputs.wavelength)
            if len(shape_wavelength) != 1:  # pragma: nocover
                raise ValueError(
                    f"if `axis_wavelength` is `None`, `image.inputs.wavelength` "
                    f"must have exactly one logical axis, got {shape_wavelength}."
                )
            (axis_wavelength,) = shape_wavelength
        return axis_wavelength

    def _pixels_uniform(
        self,
        image: na.AbstractScalar | u.Quantity,
    ) -> tuple[na.AbstractScalar | u.Quantity, tuple[str, ...]]:
        """
        An image without the axes of the pixel grid, :attr:`axis_pixel`,
        which it has a single element along, and the names of those axes.

        An image with a single element along an axis of the pixel grid does
        not vary along it, like an image which lacks the axis,
        and the :attr:`material` takes an image which lacks an axis to be the
        same in every pixel along it, without end.
        An axis which the sensor itself has a single pixel along is kept,
        since an image along it covers the whole sensor.

        Parameters
        ----------
        image
            The values of an image in each pixel.
        """
        shape = na.shape(image)
        num_pixel = self.num_pixel
        num = (None, None) if num_pixel is None else (num_pixel.x, num_pixel.y)
        axis_uniform = tuple(
            axis
            for axis, num_axis in zip((self.axis_pixel.x, self.axis_pixel.y), num)
            if shape.get(axis) == 1 and num_axis != 1
        )
        if axis_uniform:
            image = image[{axis: 0 for axis in axis_uniform}]
        return image, axis_uniform

    @staticmethod
    def _pixels_restored(
        image: na.AbstractScalar,
        axis_uniform: tuple[str, ...],
    ) -> na.AbstractScalar:
        """
        An image with a single element along each of the axes which
        :meth:`_pixels_uniform` took from it, after its other axes,
        unless it varies along one of them after all,
        as it does if `direction` does.

        Parameters
        ----------
        image
            The values of an image in each pixel.
        axis_uniform
            The names of the axes given by :meth:`_pixels_uniform`.
        """
        shape = na.shape(image)
        axis_missing = tuple(axis for axis in axis_uniform if axis not in shape)
        if axis_missing:
            image = na.as_named_array(image).add_axes(axis_missing)
            image = image.transpose(tuple(shape) + axis_missing)
        return image

    def _check_axis_kernel(
        self,
        axis_x: str,
        axis_y: str,
        **arrays: float | u.Quantity | na.AbstractScalar,
    ) -> None:
        """
        Raise a :class:`ValueError` if an axis of the kernel is also an axis
        of one of its arguments, such as a direction which varies over the
        pixel grid.

        Parameters
        ----------
        axis_x
            The name of the horizontal axis of the kernel.
        axis_y
            The name of the vertical axis of the kernel.
        arrays
            The arguments the kernel varies along, by name.
        """
        for name, array in arrays.items():
            for axis in (axis_x, axis_y):
                if axis in na.shape(array):
                    raise ValueError(
                        f"The axes of the kernel, {(axis_x, axis_y)}, must not be "
                        f"axes of `{name}`, which has the shape {na.shape(array)}."
                    )

    def kernel(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        axis_x: str,
        axis_y: str,
        direction: float | na.AbstractScalar = 1,
        num: None | int = None,
    ) -> na.FunctionArray[na.Cartesian2dVectorArray, na.AbstractScalar]:
        """
        The expected number of electrons measured in the pixel a photon is
        absorbed in and in each of the pixels around it, per absorbed photon,
        using the
        :meth:`~optika.sensors.materials.AbstractSensorMaterial.kernel`
        of :attr:`material`.

        :meth:`expose` without noise spreads the photons absorbed in each pixel
        with this kernel, so it is the point-spread function of the sensor.
        It is centered on its middle pixel.
        A `direction` which varies over the pixel grid, as produced by
        :meth:`collect`, gives each pixel a kernel of its own,
        so the axes of the kernel must be named differently from the axes of
        the pixel grid, :attr:`axis_pixel`.

        Parameters
        ----------
        wavelength
            The vacuum wavelength of the absorbed photons.
        axis_x
            The name of the axis of the kernel along the horizontal axis of
            the pixel grid.
        axis_y
            The name of the axis of the kernel along the vertical axis of the
            pixel grid.
        direction
            The cosine of the refracted angle inside the light-sensitive
            region, as produced by :meth:`collect`.
        num
            The number of pixels along each axis of the kernel,
            which must be odd so that the kernel is centered on the pixel the
            photon was absorbed in.
            If :obj:`None` (the default), the kernel is made just large enough
            to leave out no more than one part in a million of the charge,
            or is a single pixel if charge does not diffuse,
            and a :class:`ValueError` is raised if that takes more than 101
            pixels, which usually means that a width is in the wrong unit.
        """
        self._check_axis_kernel(
            axis_x=axis_x,
            axis_y=axis_y,
            wavelength=wavelength,
            direction=direction,
        )

        return self.material.kernel(
            wavelength=wavelength,
            axis_x=axis_x,
            axis_y=axis_y,
            direction=direction,
            width_pixel=self.width_pixel,
            num=num,
        )

    def mtf(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        frequency: na.AbstractCartesian2dVectorArray,
        direction: float | na.AbstractScalar = 1,
    ) -> na.AbstractScalar:
        r"""
        The modulation transfer function of this sensor, before the image is
        sampled by its pixels.

        This is the
        :meth:`~optika.sensors.materials.AbstractSensorMaterial.mtf` of the
        charge diffusion of :attr:`material` times the transfer function of
        a pixel :math:`p_x` by :math:`p_y` wide,
        :math:`|\mathrm{sinc}(f_x p_x) \, \mathrm{sinc}(f_y p_y)|`,
        with :math:`\mathrm{sinc}(x) = \sin(\pi x) / \pi x`.
        It is the transform of the point-spread function of the sensor,
        :meth:`kernel`, before the pixels sample it,
        so the transform of the kernel itself is this summed over the
        frequencies which the pixels fold onto each other,
        times the transfer function of a pixel once more for the position of
        each photon within its pixel, which the kernel averages over.
        Multiplied by the MTF of the optics,
        such as :func:`optika.wavefields.mtf`,
        it gives the MTF of the system.

        Parameters
        ----------
        wavelength
            The vacuum wavelength of the absorbed photons.
        frequency
            The spatial frequencies along each axis, in cycles per unit length.
        direction
            The cosine of the refracted angle inside the light-sensitive
            region, as produced by :meth:`collect`.
        """
        width = _pixel_vector(self.width_pixel)

        def sinc(x: na.AbstractScalar) -> na.AbstractScalar:
            """The transfer function of a pixel, for cycles per pixel."""
            x = np.pi * x.to(u.dimensionless_unscaled).value
            zero = x == 0
            x_safe = np.where(zero, 1, x)
            return np.where(zero, 1, np.sin(x_safe) / x_safe)

        pixel = np.abs(sinc(frequency.x * width.x) * sinc(frequency.y * width.y))

        diffusion = self.material.mtf(
            wavelength=wavelength,
            frequency=frequency,
            direction=direction,
        )

        return pixel * diffusion

    def kernel_variance(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        axis_x: str,
        axis_y: str,
        direction: float | na.AbstractScalar = 1,
        num: None | int = None,
    ) -> na.FunctionArray[na.Cartesian2dVectorArray, na.AbstractScalar]:
        """
        The variance of the electrons measured in the pixel a photon is
        absorbed in and in each of the pixels around it, per absorbed photon.

        This is the :meth:`kernel` times the variance-to-mean ratio of the
        measured electrons given by the
        :meth:`~optika.sensors.materials.AbstractSensorMaterial.uncertainty`
        of :attr:`material`,
        so spreading the photons absorbed in each pixel with it gives the
        variance of the noise in each pixel that :meth:`expose` reports with
        `uncertainty`, without the read noise.

        This is not the covariance between pixels, :meth:`kernel_covariance`,
        though under uniform illumination its sum is the center of
        :meth:`kernel_covariance`, the variance of a single pixel.

        Parameters
        ----------
        wavelength
            The vacuum wavelength of the absorbed photons.
        axis_x
            The name of the axis of the kernel along the horizontal axis of
            the pixel grid, as in :meth:`kernel`.
        axis_y
            The name of the axis of the kernel along the vertical axis of the
            pixel grid, as in :meth:`kernel`.
        direction
            The cosine of the refracted angle inside the light-sensitive
            region, as produced by :meth:`collect`.
        num
            The number of pixels along each axis of the kernel,
            as in :meth:`kernel`.
        """
        kernel = self.kernel(
            wavelength=wavelength,
            axis_x=axis_x,
            axis_y=axis_y,
            direction=direction,
            num=num,
        )

        electron = 1 * u.electron
        uncertainty = self.material.uncertainty(
            electrons=electron,
            wavelength=wavelength,
            direction=direction,
            width_pixel=self.width_pixel,
        )
        vmr = np.square(uncertainty) / electron

        return kernel.replace(outputs=vmr * kernel.outputs)

    def kernel_covariance(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        axis_x: str,
        axis_y: str,
        direction: float | na.AbstractScalar = 1,
        num: None | int = None,
    ) -> na.FunctionArray[na.Cartesian2dVectorArray, na.AbstractScalar]:
        """
        The covariance between the electrons measured in a pixel and in each
        of the pixels around it under uniform illumination,
        per absorbed photon,
        using the
        :meth:`~optika.sensors.materials.AbstractSensorMaterial.kernel_covariance`
        of :attr:`material`.

        Charge diffusion spreads the electrons of each photon over several
        pixels, which correlates the noise of neighboring pixels.
        Multiplying this kernel by the number of photons absorbed in each
        pixel gives the covariance of the noise of a uniformly illuminated
        image, without the read noise,
        and dividing it by its center gives the correlation coefficient.
        It is centered on zero offset,
        and its axes must be named differently from the axes of the pixel
        grid, as in :meth:`kernel`.

        Parameters
        ----------
        wavelength
            The vacuum wavelength of the absorbed photons.
        axis_x
            The name of the axis of the kernel along the horizontal axis of
            the pixel grid, as in :meth:`kernel`.
        axis_y
            The name of the axis of the kernel along the vertical axis of the
            pixel grid, as in :meth:`kernel`.
        direction
            The cosine of the refracted angle inside the light-sensitive
            region, as produced by :meth:`collect`.
        num
            The number of pixels along each axis of the kernel,
            which must be odd so that the kernel is centered on zero offset.
            If :obj:`None` (the default), the kernel is made just large enough
            to leave out no more than one part in a million of the pairs of
            electrons of a photon,
            or is a single pixel if charge does not diffuse,
            and a :class:`ValueError` is raised if that takes more than 101
            pixels, which usually means that a width is in the wrong unit.
        """
        self._check_axis_kernel(
            axis_x=axis_x,
            axis_y=axis_y,
            wavelength=wavelength,
            direction=direction,
        )

        return self.material.kernel_covariance(
            wavelength=wavelength,
            axis_x=axis_x,
            axis_y=axis_y,
            direction=direction,
            width_pixel=self.width_pixel,
            num=num,
        )

    def expose(
        self,
        image: na.FunctionArray[
            na.SpectralPositionalVectorArray,
            na.AbstractScalar,
        ],
        direction: float | na.AbstractScalar = 1,
        axis_wavelength: None | str = None,
        timedelta: None | u.Quantity | na.AbstractScalar = None,
        noise: bool = True,
        integrate: bool = True,
        uncertainty: bool = False,
    ) -> na.FunctionArray[
        na.SpectralPositionalVectorArray,
        na.AbstractScalar,
    ]:
        """
        Convert a per-pixel photon image into the electrons measured by the sensor.

        This is the detector-physics step shared by every optical system: it
        operates on a pixel grid (a photon image plus a refracted-cosine map),
        so it can be driven by :meth:`collect` for a ray-traced system, or by
        any model that produces a per-pixel photon image directly.

        The photon flux is multiplied by the exposure time and converted to
        electrons using
        :meth:`~optika.sensors.materials.AbstractSensorMaterial.signal`, which
        applies the quantum efficiency and the shot, Fano, and charge-diffusion
        noise per wavelength. If `integrate` is :obj:`True`, the electrons are
        then summed over wavelength into a single :meth:`readout`, which adds
        the sensor's :attr:`read_noise` once.

        Without noise, the result is the expected number of electrons in each
        pixel, the photons absorbed in each pixel spread over the pixels
        around it with the :meth:`kernel`,
        and the charge which diffuses past the edge of the sensor is lost.
        This is a linear map of the image,
        whose transpose is :meth:`expose_transposed`.

        Parameters
        ----------
        image
            The expected photon flux incident on each pixel, as a function of
            wavelength and pixel position.
            The wavelength inputs (``image.inputs.wavelength``) must be the
            bin *edges*, not the centers.
            An image which does not vary along an axis of the pixel grid,
            such as a flat field, may be given without that axis,
            or with a single element along it,
            unless the sensor has a single pixel along that axis.
            It is then the same in every pixel along that axis, without end,
            so no charge is lost past an edge of the sensor along it,
            and the result has the shape of the image.
            Noise cannot be added to such an image if charge diffuses between
            the pixels, since the noise of each pixel is drawn together with
            that of the pixels around it.
        direction
            The cosine of the refracted angle inside the light-sensitive region
            in each pixel, as produced by :meth:`collect`.
        axis_wavelength
            The logical axis of `image` corresponding to changing wavelength.
            If :obj:`None` (the default), ``image.inputs.wavelength`` must have
            only one logical axis.
        timedelta
            The exposure time of the measurement.
            If :obj:`None` (the default), the value in :attr:`timedelta_exposure`
            will be used.
        noise
            Whether to add shot, Fano, and charge-diffusion noise per wavelength
            and (if `integrate`) read noise once per readout.
        integrate
            Whether to integrate the electrons over wavelength into a single
            readout, applying :attr:`read_noise` once.
            A real imaging sensor cannot resolve the individual wavelengths, so
            this defaults to :obj:`True`; :obj:`False` keeps the wavelengths
            separate for demonstration.
        uncertainty
            Whether to attach the standard deviation of the measurement noise to
            the result as a
            :class:`~named_arrays.NormalUncertainScalarArray`.
            This uses the analytic noise model of the material,
            :meth:`~optika.sensors.materials.AbstractSensorMaterial.uncertainty`,
            evaluated at the *expected* electrons,
            and, if `integrate`, sums the variances over wavelength and adds
            the variance of the :attr:`read_noise` once.
            The noiseless signal model is only re-evaluated when `noise` is
            also :obj:`True`.
        """
        axis_wavelength = self._axis_wavelength(image, axis_wavelength)

        if timedelta is None:
            timedelta = self.timedelta_exposure

        photons, axis_uniform = self._pixels_uniform(image.outputs * timedelta)
        wavelength = image.inputs.wavelength.cell_centers(axis_wavelength)

        def signal(noise: bool) -> na.AbstractScalar:
            return self.material.signal(
                photons=photons,
                wavelength=wavelength,
                direction=direction,
                width_pixel=self.width_pixel,
                axis_xy=(self.axis_pixel.x, self.axis_pixel.y),
                noise=noise,
            )

        result = dataclasses.replace(image, outputs=signal(noise))

        if uncertainty:
            # the width uses the expected electrons, which are the same as the
            # nominal result unless `noise` added a realization
            expected = result if not noise else image.replace(outputs=signal(False))
            width = self._uncertainty(
                expected,
                direction=direction,
                axis_wavelength=axis_wavelength,
                integrate=integrate,
            )

        if integrate:
            # a real sensor reads out all wavelengths at once
            result = self._integrate(result, axis_wavelength, noise)

        outputs = self._pixels_restored(result.outputs, axis_uniform)

        if uncertainty:
            outputs = na.NormalUncertainScalarArray(
                nominal=outputs,
                width=self._pixels_restored(width.outputs, axis_uniform),
            )

        return result.replace(outputs=outputs)

    def expose_transposed(
        self,
        image: na.FunctionArray[
            na.SpectralPositionalVectorArray,
            na.AbstractScalar,
        ],
        direction: float | na.AbstractScalar = 1,
        axis_wavelength: None | str = None,
        timedelta: None | u.Quantity | na.AbstractScalar = None,
    ) -> na.FunctionArray[
        na.SpectralPositionalVectorArray,
        na.AbstractScalar,
    ]:
        """
        The transpose of :meth:`expose` without noise,
        which is a linear map from the photon flux incident on each pixel to
        the electrons measured in each pixel.

        This is the exact adjoint of :meth:`expose` for a photon flux,
        so it gives the gradient of a function of the measured electrons,
        such as the misfit of a model to a measurement,
        with respect to the photon flux.
        It does not invert :meth:`expose`; see :meth:`backproject`.

        The transpose of the sum over wavelength of a single readout, as
        produced by :meth:`expose` with ``integrate=True``, gives every
        wavelength bin the whole readout, so an image without a wavelength axis
        is treated as such a readout.

        Parameters
        ----------
        image
            The electrons measured in each pixel, as a function of wavelength
            and pixel position, or of pixel position alone for a single
            readout.
            The wavelength inputs (``image.inputs.wavelength``) must be the
            bin *edges* the result is computed on, not the centers,
            even for a single readout.
            An image which does not vary along an axis of the pixel grid,
            such as a flat field, may be given without that axis,
            or with a single element along it,
            unless the sensor has a single pixel along that axis.
            It is then the same in every pixel along that axis, without end,
            so no charge is lost past an edge of the sensor along it,
            and the result has the shape of the image.
        direction
            The cosine of the refracted angle inside the light-sensitive region,
            matching the value passed to :meth:`expose`.
        axis_wavelength
            The logical axis of `image` corresponding to changing wavelength.
            If :obj:`None` (the default), ``image.inputs.wavelength`` must have
            only one logical axis.
        timedelta
            The exposure time of the measurement.
            If :obj:`None` (the default), the value in :attr:`timedelta_exposure`
            will be used.
        """
        axis_wavelength = self._axis_wavelength(image, axis_wavelength)

        if timedelta is None:
            timedelta = self.timedelta_exposure

        wavelength = image.inputs.wavelength.cell_centers(axis_wavelength)
        electrons, axis_uniform = self._pixels_uniform(image.outputs)

        result = self.material.signal_transposed(
            electrons=electrons,
            wavelength=wavelength,
            direction=direction,
            width_pixel=self.width_pixel,
            axis_xy=(self.axis_pixel.x, self.axis_pixel.y),
        )

        # every wavelength bin gets a value, even from a material which does
        # not depend on wavelength
        result = na.broadcast_to(
            result,
            na.broadcast_shapes(na.shape(result), na.shape(wavelength)),
        )
        result = self._pixels_restored(result, axis_uniform)

        # the transpose of multiplying the flux by the exposure time
        return dataclasses.replace(image, outputs=result * timedelta)

    def backproject(
        self,
        image: na.FunctionArray[
            na.SpectralPositionalVectorArray,
            na.AbstractScalar,
        ],
        direction: float | na.AbstractScalar = 1,
        axis_wavelength: None | str = None,
        timedelta: None | u.Quantity | na.AbstractScalar = None,
        integrate: bool = True,
    ) -> na.FunctionArray[
        na.SpectralPositionalVectorArray,
        na.AbstractScalar,
    ]:
        """
        Map the electrons measured in each pixel back onto the photon flux
        absorbed by the light-sensitive region of each pixel.

        This uses the
        :meth:`~optika.sensors.materials.AbstractSensorMaterial.backproject`
        of :attr:`material`, which divides out the quantum yield and the
        charge collection efficiency, and spreads the electrons back over the
        pixels they could have come from.
        Without diffusion it is the inverse of :meth:`expose` without noise.

        The absorbance is *not* restored, since :meth:`expose` runs the
        detector with an absorbance of one (the absorbance is usually accounted
        for elsewhere, such as in the effective area of an optical system),
        and the sensor noise is not undone.

        Parameters
        ----------
        image
            The electrons measured in each pixel, as a function of wavelength
            and pixel position.
            The wavelength inputs (``image.inputs.wavelength``) must be the
            bin *edges* the result is computed on, not the centers,
            even if `integrate` is :obj:`True`.
            An image which does not vary along an axis of the pixel grid,
            such as a flat field, may be given without that axis,
            or with a single element along it,
            unless the sensor has a single pixel along that axis.
            It is then the same in every pixel along that axis, without end,
            so no charge is lost past an edge of the sensor along it,
            and the result has the shape of the image.
        direction
            The cosine of the refracted angle inside the light-sensitive region,
            matching the value passed to :meth:`expose`.
        axis_wavelength
            The logical axis of `image` corresponding to changing wavelength.
            If :obj:`None` (the default), ``image.inputs.wavelength`` must have
            only one logical axis.
        timedelta
            The exposure time of the measurement.
            If :obj:`None` (the default), the value in :attr:`timedelta_exposure`
            will be used.
        integrate
            Whether `image` is a single wavelength-integrated readout (as
            produced by :meth:`expose` with ``integrate=True``).
            If :obj:`True` (the default), the readout is spread evenly across
            the wavelength bins with :meth:`spread_readout` before the
            per-wavelength backprojection, mirroring the integration performed
            by :meth:`expose`.
        """
        axis_wavelength = self._axis_wavelength(image, axis_wavelength)

        if timedelta is None:
            timedelta = self.timedelta_exposure

        electrons, axis_uniform = self._pixels_uniform(image.outputs)

        if integrate:
            # spread the integrated readout uniformly across the wavelength bins
            num_wavelength = na.shape(image.inputs.wavelength)[axis_wavelength] - 1
            electrons = self.spread_readout(electrons, num_wavelength)

        wavelength = image.inputs.wavelength.cell_centers(axis_wavelength)

        photons = self.material.backproject(
            electrons=electrons,
            wavelength=wavelength,
            direction=direction,
            width_pixel=self.width_pixel,
            axis_xy=(self.axis_pixel.x, self.axis_pixel.y),
        )

        # every wavelength bin gets a value, even from a material which does
        # not depend on wavelength
        photons = na.broadcast_to(
            photons,
            na.broadcast_shapes(na.shape(photons), na.shape(wavelength)),
        )
        photons = self._pixels_restored(photons, axis_uniform)

        return dataclasses.replace(image, outputs=photons / timedelta)

    def _uncertainty(
        self,
        image: na.FunctionArray[
            na.SpectralPositionalVectorArray,
            na.AbstractScalar,
        ],
        direction: float | na.AbstractScalar = 1,
        axis_wavelength: None | str = None,
        integrate: bool = True,
    ) -> na.FunctionArray[
        na.SpectralPositionalVectorArray,
        na.AbstractScalar,
    ]:
        """
        Compute the standard deviation of the noise in an image of electrons
        measured by the sensor, for :meth:`expose`.

        This uses the material's analytic per-wavelength noise model
        (:meth:`~optika.sensors.materials.AbstractSensorMaterial.uncertainty`),
        which accounts for shot, Fano, and partial-charge-collection noise,
        and the noise reduction from charge diffusion using
        :attr:`width_pixel`. If
        `integrate` is :obj:`True`, the per-wavelength variances are summed in
        quadrature and the sensor's :attr:`read_noise` is added once, giving the
        deterministic counterpart of the noise added by :meth:`expose`.

        Parameters
        ----------
        image
            The expected electrons in each pixel, as a function of wavelength
            and pixel position.
            The wavelength inputs (``image.inputs.wavelength``) must be the
            bin *edges*, not the centers.
        direction
            The cosine of the refracted angle inside the light-sensitive region,
            matching the value passed to :meth:`expose`.
        axis_wavelength
            The logical axis of `image` corresponding to changing wavelength.
            If :obj:`None` (the default), ``image.inputs.wavelength`` must have
            only one logical axis.
        integrate
            Whether to integrate the noise over wavelength into a single
            readout: the per-wavelength variances are summed in quadrature and
            :attr:`read_noise` is added once.
            Defaults to :obj:`True`, matching :meth:`expose`.
        """
        axis_wavelength = self._axis_wavelength(image, axis_wavelength)

        uncertainty = self.material.uncertainty(
            electrons=image.outputs,
            wavelength=image.inputs.wavelength.cell_centers(axis_wavelength),
            direction=direction,
            width_pixel=self.width_pixel,
        )

        inputs = image.inputs

        if integrate:
            # sum the per-wavelength variances, and read out the sum, which
            # adds the read noise once.  The electrons, or their uncertainty,
            # need not vary along `axis_wavelength` if they are the same in
            # every bin, so both are broadcast against every bin first.
            shape = na.broadcast_shapes(
                na.shape(image.outputs),
                na.shape(uncertainty),
                {axis_wavelength: image.inputs.wavelength.shape[axis_wavelength] - 1},
            )
            electrons = na.broadcast_to(image.outputs, shape)
            variance = na.broadcast_to(np.square(uncertainty), shape)
            readout = self.readout(
                na.NormalUncertainScalarArray(
                    nominal=electrons.sum(axis_wavelength),
                    width=np.sqrt(variance.sum(axis_wavelength)),
                ),
                noise=False,
            )
            uncertainty = readout.width
            inputs = _collapse_wavelength(inputs, axis_wavelength)

        return dataclasses.replace(image, inputs=inputs, outputs=uncertainty)

    def measure(
        self,
        rays: optika.rays.RayVectorArray,
        wavelength: na.AbstractScalar,
        axis: None | str | Sequence[str] = None,
        axis_wavelength: None | str = None,
        where: bool | na.AbstractScalar = True,
        timedelta: None | u.Quantity | na.AbstractScalar = None,
        noise: bool = True,
        integrate: bool = True,
    ) -> na.FunctionArray[
        na.SpectralPositionalVectorArray,
        na.AbstractScalar,
    ]:
        """
        Bin a set of rays onto the pixel grid and convert them to the electrons
        measured by the sensor.

        This composes :meth:`collect` (gather rays into the pixel grid) with
        :meth:`expose` (apply the detector physics).

        Parameters
        ----------
        rays
            A set of incident rays in local coordinates to measure.
        wavelength
            The edges of the wavelength bins to sample.
        axis
            The logical axes along which to collect photons.
        axis_wavelength
            The logical axis of `wavelength` corresponding to changing
            wavelength coordinate, forwarded to :meth:`expose`.
            If :obj:`None` (the default), `wavelength` must have only one
            logical axis.
        where
            A boolean mask used to indicate which rays should be considered.
        timedelta
            The exposure time of the measurement.
            If :obj:`None` (the default), the value in :attr:`timedelta_exposure`
            will be used.
        noise
            Whether to add shot noise and intrinsic sensor noise to the result.
        """
        image, direction = self.collect(
            rays=rays,
            wavelength=wavelength,
            axis=axis,
            where=where,
        )
        return self.expose(
            image,
            direction=direction,
            axis_wavelength=axis_wavelength,
            timedelta=timedelta,
            noise=noise,
            integrate=integrate,
        )


@dataclasses.dataclass(eq=False, repr=False)
class ImagingSensor(
    AbstractImagingSensor,
):
    """
    An arbitrary imaging sensor described by a pixel grid and a light-sensitive
    material.
    """

    name: None | str = None
    """The human-readable name of this sensor."""

    width_pixel: u.Quantity | na.AbstractCartesian2dVectorArray = 0 * u.um
    """The physical size of each pixel on the sensor."""

    axis_pixel: na.Cartesian2dVectorArray[str, str] = None
    """
    The names of the logical axes corresponding to the rows and 
    columns of the pixel grid.
    """

    num_pixel: na.Cartesian2dVectorArray[int, int] = None
    """The number of pixels along each axis of the sensor."""

    timedelta_exposure: u.Quantity | na.AbstractScalar = 0 * u.s
    """The exposure time of the sensor."""

    read_noise: u.Quantity | na.AbstractScalar = 0 * u.electron
    """
    The standard deviation of the Gaussian read noise added to each pixel
    during readout, in electrons.
    """

    material: AbstractSensorMaterial = None
    """
    A model of the light-sensitive material composing this sensor.
    
    If :obj:`None` (the default), :class:`optika.sensors.IdealImagingSensor`
    will be used.
    """

    aperture_mechanical: optika.apertures.RectangularAperture = None
    """The shape of the physical substrate supporting the sensor."""

    clip_rays: bool = dataclasses.field(default=True, kw_only=True)
    """
    Whether :attr:`aperture` vignettes the rays which miss the
    light-sensitive area.
    """

    is_field_stop: bool = False
    """A flag controlling whether this sensor is the field stop for the system."""

    is_pupil_stop: bool = False
    """A flag controlling whether this sensor is the pupil stop for the system."""

    transformation: None | na.transformations.AbstractTransformation = None
    """The position and orientation of the sensor in the global coordinate system."""

    kwargs_plot: None | dict = None
    """Extra keyword arguments to pass to :meth:`plot`"""

    def __post_init__(self) -> None:
        if self.material is None:
            self.material = IdealSensorMaterial()

    @property
    def shape(self) -> dict[str, int]:
        return na.broadcast_shapes(
            optika.shape(self.name),
            optika.shape(self.width_pixel),
            optika.shape(self.num_pixel),
            optika.shape(self.timedelta_exposure),
            optika.shape(self.read_noise),
            optika.shape(self.transformation),
        )
