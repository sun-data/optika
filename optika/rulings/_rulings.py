import abc
import dataclasses
from dataclasses import MISSING
import numpy as np
import scipy.special
import astropy.units as u
import named_arrays as na
import optika
from . import AbstractRulingSpacing

__all__ = [
    "incident_effective",
    "AbstractRulings",
    "Rulings",
    "MeasuredRulings",
    "SinusoidalRulings",
    "SquareRulings",
    "SawtoothRulings",
    "TriangularRulings",
    "BlazedRulings",
    "RectangularRulings",
]


def incident_effective(
    wavelength: u.Quantity | na.AbstractScalar,
    direction: na.AbstractCartesian3dVectorArray,
    index_refraction: float | na.AbstractScalar,
    normal: na.AbstractCartesian3dVectorArray,
    diffraction_order: int,
    spacing_rulings: u.Quantity | na.AbstractScalar,
    normal_rulings: na.AbstractCartesian3dVectorArray,
) -> na.Cartesian3dVectorArray:
    r"""
    The effective propagation direction of some rays incident on a diffraction
    grating.

    Parameters
    ----------
    wavelength
        The wavelength of the incident light in vacuum.
    direction
        The propagation direction of the incident light.
    index_refraction
        The index of refraction of the current medium.
    normal
        A unit vector perpendicular to the surface on which the rulings are
        inscribed.
    diffraction_order
        The diffraction order of the reflected or transmitted rays.
    spacing_rulings
        The distance between the parallel planes defining the rulings.
    normal_rulings
        A unit vector perpendicular to the parallel planes defining the rulings.

    Notes
    -----

    Our goal is to find the effective propagation direction of a light ray
    incident on a diffraction grating.
    This effective, incident ray can be used in Snell's law to find the
    direction of the diffracted rays.
    To start, consider the Dirichlet boundary conditions given in
    Equation :eq:`boundary-condition` of the :func:`~optika.materials.snells_law`
    notes.

    .. math::

        A_1 \exp\left[i \mathbf{k}_1 \cdot (x \hat{\mathbf{x}} + y \hat{\mathbf{y}}) \right]
        = A_2 \exp\left[i \mathbf{k}_2 \cdot (x \hat{\mathbf{x}} + y \hat{\mathbf{y}}) \right]

    To include the ruling pattern, we model it as a phase shift of the wave at the interface,

    .. math::
        :label: phase-shift

        \phi(x, y) = i \boldsymbol{\kappa} \cdot (x \hat{\mathbf{x}} + y \hat{\mathbf{y}})

    where

    .. math::

        \boldsymbol{\kappa} = -\frac{2 \pi m}{d} \hat{\boldsymbol{\kappa}},

    :math:`m` is the diffraction order,
    :math:`d` is the groove spacing,
    and :math:`\hat{\boldsymbol{\kappa}}` is a unit vector normal to the
    planes of the rulings.

    With the inclusion of Equation :eq:`phase-shift`, Equation :eq:`boundary-condition` becomes:

    .. math::
        :label: boundary-condition-shifted

         A_1 \exp\left[i (\mathbf{k}_1 + \boldsymbol{\kappa}) \cdot (x \hat{\mathbf{x}} + y \hat{\mathbf{y}}) \right]
        = A_2 \exp\left[i \mathbf{k}_2 \cdot (x \hat{\mathbf{x}} + y \hat{\mathbf{y}}) \right].

    By following a similar procedure to the one described in the notes of
    :func:`~optika.materials.snells_law`,
    we find that everything is exactly the same if we replace every instance
    of :math:`\mathbf{k}_1` with an effective incident wavevector:

    .. math::

        \boxed{\mathbf{k}_\text{e} = \hat{\mathbf{k}}_1 + \boldsymbol{\kappa} / k_1}.
    """

    unit = spacing_rulings.unit

    w = wavelength.to(unit).value  # noqa: F841
    a = direction  # noqa: F841
    n = index_refraction  # noqa: F841
    m = diffraction_order  # noqa: F841
    d = spacing_rulings.value  # noqa: F841
    g = normal_rulings  # noqa: F841

    ax = a.x  # noqa: F841
    ay = a.y  # noqa: F841
    az = a.z  # noqa: F841

    ux = normal.x  # noqa: F841
    uy = normal.y  # noqa: F841
    uz = normal.z  # noqa: F841

    result = na.numexpr.evaluate(
        "a + sign(ax * ux + ay * uy + az * uz) * m * w * g / (n * d)"
    )

    return result


def _sinc(x: na.ScalarLike) -> na.ScalarLike:
    """
    The normalized sinc function, :math:`\\sin(\\pi x) / (\\pi x)`, which is
    one at zero.
    """
    x_safe = np.where(x == 0, 1, x)
    return np.where(
        x == 0,
        1,
        np.sin(np.pi * x_safe * u.rad) / (np.pi * x_safe),
    )


@dataclasses.dataclass(eq=False, repr=False)
class AbstractRulings(
    optika.mixins.Printable,
    optika.mixins.Replaceable,
    optika.mixins.Shaped,
):
    """
    Interface for the interaction of a ruled surface with incident light
    """

    @property
    @abc.abstractmethod
    def diffraction_order(self) -> int | na.AbstractScalar:
        """
        the diffraction order to simulate
        """

    @property
    @abc.abstractmethod
    def spacing(
        self,
    ) -> u.Quantity | na.AbstractScalar | AbstractRulingSpacing:
        """
        Spacing between adjacent rulings at the given position.
        """

    @property
    def spacing_(self) -> AbstractRulingSpacing:
        """
        A normalized version of :attr:`spacing` that is guaranteed to be
        an instance of :class:`optika.rulings.AbstractRulingSpacing`.
        """
        spacing = self.spacing
        if not isinstance(spacing, optika.rulings.AbstractRulingSpacing):
            spacing = optika.rulings.ConstantRulingSpacing(
                constant=spacing,
                normal=na.Cartesian3dVectorArray(1, 0, 0),
            )
        return spacing

    def incident_effective(
        self,
        rays: optika.rays.RayVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
    ) -> optika.rays.RayVectorArray:
        """
        Compute the effective propagation direction of the given rays
        using :func:`~optika.rulings.incident_effective`.

        Parameters
        ----------
        rays
            The light rays incident on the rulings
        normal
            The vector normal to the surface on which the rulings are placed.
        index_refraction_new
            The index of refraction of the medium the diffracted light
            propagates in. Ignored.
        is_mirror
            Whether the rulings are on a reflective surface. Ignored.
        """

        kappa = self.spacing_(
            position=rays.position,
            normal=normal,
        )

        spacing = kappa.length

        direction = incident_effective(
            wavelength=rays.wavelength,
            direction=rays.direction,
            index_refraction=rays.index_refraction,
            normal=normal,
            diffraction_order=self.diffraction_order,
            spacing_rulings=spacing,
            normal_rulings=kappa / spacing,
        )

        return rays.replace(direction=direction)

    def optical_path(
        self,
        rays: optika.rays.RayVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
    ) -> na.AbstractScalar:
        r"""
        The optical path length these rulings add to the given rays, the phase
        that changes their direction in :meth:`incident_effective`, expressed
        as a length.

        Parameters
        ----------
        rays
            The light rays incident on the rulings.
        normal
            The vector normal to the surface on which the rulings are placed.

        Notes
        -----
        The phase is :math:`2 \pi m N(\mathbf{r})`, where :math:`m` is the
        diffraction order and :math:`N(\mathbf{r})` is the number of rulings
        between the origin and the position of the ray,
        :meth:`optika.rulings.AbstractRulingSpacing.count`.
        Its gradient along the surface is the change in the tangential
        component of the wavevector that :func:`incident_effective` applies,
        with the same orientation, so this optical path is

        .. math::

            \Delta = \operatorname{sgn}(\hat{\mathbf{a}} \cdot \hat{\mathbf{n}})
                \, m \lambda N(\mathbf{r}),

        where :math:`\hat{\mathbf{a}}` is the direction of the incident ray,
        :math:`\hat{\mathbf{n}}` is the normal to the surface,
        and :math:`\lambda` is the vacuum wavelength.
        """
        count = self.spacing_.count(rays.position, normal)
        sign = np.sign(rays.direction @ normal)
        return sign * self.diffraction_order * rays.wavelength * count

    @abc.abstractmethod
    def efficiency(
        self,
        rays: optika.rays.RayVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
        index_refraction_new: None | float | na.AbstractScalar = None,
        is_mirror: bool | na.AbstractScalar = True,
    ) -> float | na.AbstractScalar:
        r"""
        The fraction of light that is diffracted into a given order.

        Parameters
        ----------
        rays
            The light rays incident on the rulings, before diffraction.
        normal
            The vector normal to the surface on which the rulings are placed.
        index_refraction_new
            The index of refraction of the medium the diffracted light
            propagates in. If :obj:`None`, it is taken to be the same as
            that of the incident light. Ignored if ``is_mirror`` is true.
        is_mirror
            Whether the rulings are on a reflective surface, in which case
            the diffracted light propagates back into the incident medium.

        Notes
        -----
        The thin-grating efficiencies implemented by the subclasses of this
        class are taken from :cite:t:`Magnusson1978`, who consider a
        *volume* phase grating: a slab of thickness :math:`d` whose index
        of refraction is modulated by :math:`n_1 f(x)`, so that a ray
        crossing it at angle :math:`\theta` accumulates a phase
        proportional to :math:`n_1 d / \cos \theta`, the more the more
        obliquely it crosses.

        The rulings here are instead a *relief* on a surface, a groove
        profile of height :math:`h(x)` between a medium of index
        :math:`n_1` and one of index :math:`n_2`. Under the scalar
        (Kirchhoff) approximation, the phase a ray picks up from the
        relief is the path difference across the height of the profile,

        .. math::

            \phi(x) = \frac{2 \pi}{\lambda} h(x) (n_1 \cos \alpha - n_2 \cos \beta),

        where :math:`\alpha` and :math:`\beta` are the angles of incidence
        and diffraction and :math:`\lambda` is the free-space wavelength.
        A reflection grating is the case :math:`n_2 = -n_1`, for which the
        factor becomes :math:`n_1 (\cos \alpha + \cos \beta)`, twice the
        height times the cosine at normal incidence, and which falls with
        obliquity rather than rising. A transmission relief grating at
        normal incidence has the factor :math:`n_1 - n_2`, the index
        contrast.

        So the formulas of :cite:t:`Magnusson1978` are used with their
        normalized amplitude :math:`\gamma` replaced by

        .. math::

            \gamma = \frac{\pi h_1}{\lambda}
                \frac{n_1 \cos \alpha - n_2 \cos \beta}{2},

        where :math:`h_1` is the amplitude of the fundamental Fourier
        component of the groove profile, which each profile relates to its
        :attr:`depth`. Orders which are evanescent, for which no real
        :math:`\beta` exists, have zero efficiency.

        The angles are measured from the normal on the side the light
        arrives from, whichever way the normal points, which is also the side
        :func:`incident_effective` counts the diffraction orders from.
        Light arriving from the back of the surface sees the profile upside
        down, which the orders being counted from its side account for.
        :math:`\gamma` has the sign of :math:`h_1` for a mirror, and the
        opposite sign for transmission into a medium for which
        :math:`n_2 \cos \beta > n_1 \cos \alpha`, as for the orders near the
        normal of light entering a denser medium.
        Its sign does not matter for a symmetric profile, but for an
        asymmetric one it decides which orders are blazed, since a facet
        that reflects light one way refracts the light entering a denser
        medium the other way.
        """

    def _gamma(
        self,
        depth: u.Quantity | na.AbstractScalar,
        rays: optika.rays.RayVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
        index_refraction_new: None | float | na.AbstractScalar,
        is_mirror: bool | na.AbstractScalar,
    ) -> na.AbstractScalar:
        r"""
        The normalized amplitude of the phase modulation,
        :math:`\gamma = \pi h_1 (n_1 \cos \alpha - n_2 \cos \beta) / 2 \lambda`,
        as defined in the notes of :meth:`efficiency`.

        Has the sign of :math:`h_1` for a mirror, and the opposite sign for
        transmission into a medium for which
        :math:`n_2 \cos \beta > n_1 \cos \alpha`.
        :obj:`numpy.nan` for orders which are evanescent.

        Parameters
        ----------
        depth
            The amplitude of the fundamental Fourier component of the
            groove profile, :math:`h_1`.
        rays
            The light rays incident on the rulings, before diffraction.
        normal
            The vector normal to the surface on which the rulings are placed.
        index_refraction_new
            The index of refraction of the medium the diffracted light
            propagates in, or :obj:`None` for that of the incident light.
        is_mirror
            Whether the rulings are on a reflective surface.
        """
        n1 = rays.index_refraction
        if index_refraction_new is None:
            n2 = n1
        else:
            n2 = index_refraction_new

        # the diffracted light of a mirror goes back into the incident
        # medium, which is the same as transmitting into its negative
        n2 = np.where(is_mirror, -n1, n2)

        # The angles are measured from the normal on the side the light
        # arrives from, whichever way the normal points, just as
        # incident_effective counts the diffraction orders from that side.
        direction = rays.direction
        cos_alpha = np.abs(direction @ normal)

        # the sine of the diffracted angle, in the incident medium, is the
        # in-plane component of the effective incident direction
        direction_effective = self.incident_effective(rays, normal).direction
        sin_beta_1 = direction_effective - (direction_effective @ normal) * normal
        sin_beta_1 = sin_beta_1.length

        # Snell's law carries it into the diffracted medium
        cos_beta_squared = 1 - np.square(n1 * sin_beta_1 / n2)
        cos_beta = np.sqrt(np.where(cos_beta_squared < 0, np.nan, cos_beta_squared))

        # The sign is kept, since it decides which orders an asymmetric
        # profile blazes: a facet that reflects light one way refracts the
        # light entering a denser medium the other way.
        obliquity = (n1 * cos_alpha - n2 * cos_beta) / 2

        result = np.pi * depth * obliquity / rays.wavelength
        result = na.as_named_array(result).to(u.dimensionless_unscaled)

        return result


@dataclasses.dataclass(eq=False, repr=False)
class Rulings(
    AbstractRulings,
):
    """
    An idealized set of rulings which have perfect efficiency in all diffraction
    orders.
    """

    spacing: u.Quantity | na.AbstractScalar | AbstractRulingSpacing = MISSING
    """Spacing between adjacent rulings at the given position."""

    diffraction_order: int | na.AbstractScalar = MISSING
    """The diffraction order to simulate."""

    @property
    def shape(self) -> dict[str, int]:
        return na.broadcast_shapes(
            optika.shape(self.spacing),
            optika.shape(self.diffraction_order),
        )

    def efficiency(
        self,
        rays: optika.rays.RayVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
        index_refraction_new: None | float | na.AbstractScalar = None,
        is_mirror: bool | na.AbstractScalar = True,
    ) -> float:
        return 1


@dataclasses.dataclass(eq=False, repr=False)
class MeasuredRulings(
    AbstractRulings,
):
    """
    A set of rulings where the efficiency has been measured or calculated
    by an independent source.

    Examples
    --------

    Define rulings whose efficiency was calculated at three angles of
    incidence, and interpolate it between them.

    .. jupyter-execute::

        import numpy as np
        import matplotlib.pyplot as plt
        import astropy.units as u
        import astropy.visualization
        import named_arrays as na
        import optika

        # The wavelengths and angles of incidence of the calculation
        wavelength = na.linspace(120, 190, axis="wavelength", num=8) * u.nm
        angle = na.ScalarArray([10, 14, 18] * u.deg, axes="angle")

        # An efficiency which falls with wavelength and rises with angle
        efficiency = (
            0.35
            - 0.001 * (wavelength.to(u.nm).value - 120)
            + 0.002 * (angle.to(u.deg).value - 10)
        )

        # Define the rulings
        rulings = optika.rulings.MeasuredRulings(
            spacing=1 / (2200 / u.mm),
            diffraction_order=1,
            efficiency_measured=na.FunctionArray(
                inputs=na.SpectralDirectionalVectorArray(
                    wavelength=wavelength,
                    direction=angle,
                ),
                outputs=efficiency,
            ),
            axis_angle="angle",
        )

        # Evaluate the efficiency at 150 nm over a range of angles of incidence
        angle_rays = na.linspace(5, 23, axis="angle_rays", num=91) * u.deg
        rays = optika.rays.RayVectorArray(
            wavelength=150 * u.nm,
            direction=na.Cartesian3dVectorArray(
                x=np.sin(angle_rays),
                y=0,
                z=np.cos(angle_rays),
            ),
        )
        efficiency_rays = rulings.efficiency(
            rays=rays,
            normal=na.Cartesian3dVectorArray(0, 0, -1),
        )

        # Plot the interpolated efficiency against the calculation
        with astropy.visualization.quantity_support():
            fig, ax = plt.subplots(constrained_layout=True)
            na.plt.plot(angle_rays, efficiency_rays, ax=ax, label="interpolated");
            na.plt.scatter(
                angle,
                efficiency[dict(wavelength=3)],
                ax=ax,
                label="calculated",
            );
            ax.set_xlabel(f"angle of incidence ({ax.get_xlabel()})");
            ax.set_ylabel("efficiency at 150 nm");
            ax.legend();
    """

    spacing: u.Quantity | na.AbstractScalar | AbstractRulingSpacing = MISSING
    """Spacing between adjacent rulings at the given position."""

    diffraction_order: int | na.AbstractScalar = MISSING
    """The diffraction order to simulate."""

    efficiency_measured: na.FunctionArray[
        na.SpectralDirectionalVectorArray,
        na.AbstractScalar,
    ] = MISSING
    """
    A function array that maps wavelengths and incidence angles to the
    measured efficiency.

    See :attr:`axis_angle` for measurements at more than one angle of
    incidence.
    """

    axis_angle: None | str = None
    """
    The logical axis of :attr:`efficiency_measured` along which the angle
    of incidence varies.

    If :obj:`None`, the efficiency was measured at a single angle and is
    used at every angle of incidence.
    The direction may be repeated along any axis, as it is when
    measurements at the same angle are stacked, but it must be the same
    everywhere. The wavelengths of a stack vary along the stacking axis too,
    so a stack also needs :attr:`axis_wavelength`.
    Otherwise, the directions of :attr:`efficiency_measured` must be angles
    of incidence, measured from the surface normal and increasing along
    this axis, and the efficiency is interpolated linearly in both
    wavelength and angle of incidence, holding the nearest measurement
    outside the measured range.
    Each angle may have its own wavelength samples.
    """

    axis_wavelength: None | str = dataclasses.field(default=None, kw_only=True)
    """
    The logical axis of :attr:`efficiency_measured` along which the
    wavelength varies.

    If :obj:`None`, the wavelengths must vary along a single axis besides
    :attr:`axis_angle`, which is the one interpolated over.
    Otherwise the efficiency is interpolated along this axis, and the
    wavelengths may vary along other axes too, such as one set of samples
    for each of several measurements, which broadcast against the rays and
    are part of :attr:`shape`.
    """

    @property
    def shape(self) -> dict[str, int]:
        return na.broadcast_shapes(
            optika.shape(self.spacing),
            optika.shape(self.diffraction_order),
            optika._util._shape_efficiency_measured(
                measurement=self.efficiency_measured,
                axis_angle=self.axis_angle,
                axis_wavelength=self.axis_wavelength,
            ),
        )

    def efficiency(
        self,
        rays: optika.rays.RayVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
        index_refraction_new: None | float | na.AbstractScalar = None,
        is_mirror: bool | na.AbstractScalar = True,
    ) -> na.AbstractScalar:

        return optika._util._interp_efficiency_measured(
            measurement=self.efficiency_measured,
            rays=rays,
            normal=normal,
            axis_angle=self.axis_angle,
            axis_wavelength=self.axis_wavelength,
        )


@dataclasses.dataclass(eq=False, repr=False)
class SinusoidalRulings(
    AbstractRulings,
):
    r"""
    A ruling profile described by a sinusoidal wave.

    Examples
    --------

    Compute the 1st-order groove efficiency of sinusoidal rulings with a groove
    density of 2500 grooves/mm and a groove depth of 15 nm.

    .. jupyter-execute::

        import numpy as np
        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na
        import optika

        # Define the groove density
        density = 2500 / u.mm

        # Define the groove depth
        depth = 15 * u.nm

        # Define ruling model
        rulings = optika.rulings.SinusoidalRulings(
            spacing=1 / density,
            depth=depth,
            diffraction_order=1,
        )

        # Define the wavelengths at which to sample the groove efficiency
        wavelength = na.geomspace(100, 1000, axis="wavelength", num=1001) * u.AA

        # Define the incidence angles at which to sample the groove efficiency
        angle = na.linspace(0, 30, num=3, axis="angle") * u.deg

        # Define the light rays incident on the grooves
        rays = optika.rays.RayVectorArray(
            wavelength=wavelength,
            direction=na.Cartesian3dVectorArray(
                x=np.sin(angle),
                y=0,
                z=np.cos(angle),
            ),
        )

        # Compute the efficiency of the grooves for the given wavelength
        efficiency = rulings.efficiency(
            rays=rays,
            normal=na.Cartesian3dVectorArray(0, 0, -1),
        )

        # Plot the groove efficiency as a function of wavelength
        fig, ax = plt.subplots()
        angle_str = angle.value.astype(str).astype(object)
        na.plt.plot(
            wavelength,
            efficiency,
            ax=ax,
            axis="wavelength",
            label=r"$\theta$ = " + angle_str + f"{angle.unit:latex_inline}",
        );
        ax.set_xlabel(f"wavelength ({wavelength.unit:latex_inline})");
        ax.set_ylabel(f"efficiency");
        ax.legend();
    """

    spacing: u.Quantity | na.AbstractScalar | AbstractRulingSpacing = MISSING
    """Spacing between adjacent rulings at the given position."""

    depth: u.Quantity | na.AbstractScalar = MISSING
    """Depth of the ruling pattern."""

    diffraction_order: int | na.AbstractScalar = MISSING
    """The diffraction order to simulate."""

    @property
    def shape(self) -> dict[str, int]:
        return na.broadcast_shapes(
            optika.shape(self.spacing),
            optika.shape(self.depth),
            optika.shape(self.diffraction_order),
        )

    def efficiency(
        self,
        rays: optika.rays.RayVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
        index_refraction_new: None | float | na.AbstractScalar = None,
        is_mirror: bool | na.AbstractScalar = True,
    ) -> float | na.AbstractScalar:
        r"""
        The fraction of light diffracted into a given order.

        Calculated using the expression given in Table 1 of :cite:t:`Magnusson1978`.

        Parameters
        ----------
        rays
            The light rays incident on the rulings
        normal
            The vector normal to the surface on which the rulings are placed.
        index_refraction_new
            The index of refraction of the medium the diffracted light
            propagates in. If :obj:`None`, it is taken to be the same as
            that of the incident light. Ignored if ``is_mirror`` is true.
        is_mirror
            Whether the rulings are on a reflective surface.

        Notes
        -----

        The theoretical efficiency of thin (wavelength much smaller than
        the groove spacing), sinusoidal rulings is given by Table 1 of
        :cite:t:`Magnusson1978`,

        .. math::

            \eta_i = J_i^2(2 \gamma)

        where :math:`\eta_i` is the groove efficiency for diffraction order
        :math:`i`, :math:`J_i(x)` is a Bessel function of the first kind,
        :math:`\gamma = \pi h_1 (n_1 \cos \alpha - n_2 \cos \beta) / 2 \lambda`
        is the normalized amplitude of the phase modulation, in which
        :math:`h_1` is the amplitude of the fundamental Fourier component
        of the groove profile, :math:`\lambda` is the free-space
        wavelength, :math:`n_1` and :math:`n_2` are the indices of
        refraction of the incident and diffracted media, and :math:`\alpha`
        and :math:`\beta` are the angles of incidence and diffraction.
        See the notes of :meth:`AbstractRulings.efficiency` for where this
        factor comes from.
        The profile is symmetric, so the efficiency depends only on the
        magnitude of :math:`\gamma`, not on its sign.
        """

        d = self.depth
        i = self.diffraction_order

        gamma = self._gamma(
            depth=d,
            rays=rays,
            normal=normal,
            index_refraction_new=index_refraction_new,
            is_mirror=is_mirror,
        )

        result = np.square(scipy.special.jv(i, 2 * gamma))

        # orders which are evanescent carry no light
        result = np.where(np.isfinite(gamma), result, 0)

        return result


@dataclasses.dataclass(eq=False, repr=False)
class SquareRulings(
    AbstractRulings,
):
    r"""
    A ruling profile described by a square wave with a 50% duty cycle.

    Examples
    --------

    Compute the 1st-order groove efficiency of square rulings with a groove
    density of 2500 grooves/mm and a groove depth of 15 nm.

    .. jupyter-execute::

        import numpy as np
        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na
        import optika

        # Define the groove density
        density = 2500 / u.mm

        # Define the groove depth
        depth = 15 * u.nm

        # Define ruling model
        rulings = optika.rulings.SquareRulings(
            spacing=1 / density,
            depth=depth,
            diffraction_order=1,
        )

        # Define the wavelengths at which to sample the groove efficiency
        wavelength = na.geomspace(100, 1000, axis="wavelength", num=1001) * u.AA

        # Define the incidence angles at which to sample the groove efficiency
        angle = na.linspace(0, 30, num=3, axis="angle") * u.deg

        # Define the light rays incident on the grooves
        rays = optika.rays.RayVectorArray(
            wavelength=wavelength,
            direction=na.Cartesian3dVectorArray(
                x=np.sin(angle),
                y=0,
                z=np.cos(angle),
            ),
        )

        # Compute the efficiency of the grooves for the given wavelength
        efficiency = rulings.efficiency(
            rays=rays,
            normal=na.Cartesian3dVectorArray(0, 0, -1),
        )

        # Plot the groove efficiency as a function of wavelength
        fig, ax = plt.subplots()
        angle_str = angle.value.astype(str).astype(object)
        na.plt.plot(
            wavelength,
            efficiency,
            ax=ax,
            axis="wavelength",
            label=r"$\theta$ = " + angle_str + f"{angle.unit:latex_inline}",
        );
        ax.set_xlabel(f"wavelength ({wavelength.unit:latex_inline})");
        ax.set_ylabel(f"efficiency");
        ax.legend();
    """

    spacing: u.Quantity | na.AbstractScalar | AbstractRulingSpacing = MISSING
    """Spacing between adjacent rulings at the given position."""

    depth: u.Quantity | na.AbstractScalar = MISSING
    """Depth of the ruling pattern."""

    diffraction_order: int | na.AbstractScalar = MISSING
    """The diffraction order to simulate."""

    @property
    def shape(self) -> dict[str, int]:
        return na.broadcast_shapes(
            optika.shape(self.spacing),
            optika.shape(self.depth),
            optika.shape(self.diffraction_order),
        )

    def efficiency(
        self,
        rays: optika.rays.RayVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
        index_refraction_new: None | float | na.AbstractScalar = None,
        is_mirror: bool | na.AbstractScalar = True,
    ) -> float | na.AbstractScalar:
        r"""
        The fraction of light diffracted into a given order.

        Calculated using the expression given in Table 1 of :cite:t:`Magnusson1978`.

        Parameters
        ----------
        rays
            The light rays incident on the rulings
        normal
            The vector normal to the surface on which the rulings are placed.
        index_refraction_new
            The index of refraction of the medium the diffracted light
            propagates in. If :obj:`None`, it is taken to be the same as
            that of the incident light. Ignored if ``is_mirror`` is true.
        is_mirror
            Whether the rulings are on a reflective surface.

        Notes
        -----

        The theoretical efficiency of thin (wavelength much smaller than
        the groove spacing), square rulings is given by Table 1 of
        :cite:t:`Magnusson1978`,

        .. math::

            \eta_i = \begin{cases}
                \cos^2(\pi \gamma / 2) & i = 0 \\
                0 & i = \text{even} \\
                (2 / i \pi)^2 \sin^2 (\pi \gamma / 2) & i = \text{odd}, \\
            \end{cases}

        where :math:`\eta_i` is the groove efficiency for diffraction order
        :math:`i`, :math:`\gamma = \pi h_1 (n_1 \cos \alpha - n_2 \cos \beta) / 2 \lambda`
        is the normalized amplitude of the phase modulation, in which
        :math:`h_1` is the amplitude of the fundamental Fourier component
        of the groove profile, :math:`\lambda` is the free-space
        wavelength, :math:`n_1` and :math:`n_2` are the indices of
        refraction of the incident and diffracted media, and :math:`\alpha`
        and :math:`\beta` are the angles of incidence and diffraction.
        See the notes of :meth:`AbstractRulings.efficiency` for where this
        factor comes from.
        The profile is symmetric, so the efficiency depends only on the
        magnitude of :math:`\gamma`, not on its sign.
        """

        amplitude = np.pi / 4
        d = self.depth / amplitude
        i = self.diffraction_order

        gamma = self._gamma(
            depth=d,
            rays=rays,
            normal=normal,
            index_refraction_new=index_refraction_new,
            is_mirror=is_mirror,
        )

        result = np.where(
            i % 2 == 0,
            0,
            np.square(2 * np.sin(np.pi * gamma / 2 * u.rad) / (i * np.pi)),
        )
        result = np.where(
            i == 0,
            np.square(np.cos(np.pi * gamma / 2 * u.rad)),
            result,
        )

        # orders which are evanescent carry no light
        result = np.where(np.isfinite(gamma), result, 0)

        return result


@dataclasses.dataclass(eq=False, repr=False)
class SawtoothRulings(
    AbstractRulings,
):
    r"""
    A ruling profile described by a sawtooth wave.

    Examples
    --------

    Compute the 1st-order groove efficiency of sawtooth rulings with a groove
    density of 2500 grooves/mm and a groove depth of 15 nm.

    .. jupyter-execute::

        import numpy as np
        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na
        import optika

        # Define the groove density
        density = 2500 / u.mm

        # Define the groove depth
        depth = 15 * u.nm

        # Define ruling model
        rulings = optika.rulings.SawtoothRulings(
            spacing=1 / density,
            depth=depth,
            diffraction_order=-1,
        )

        # Define the wavelengths at which to sample the groove efficiency
        wavelength = na.geomspace(100, 1000, axis="wavelength", num=1001) * u.AA

        # Define the incidence angles at which to sample the groove efficiency
        angle = na.linspace(0, 30, num=3, axis="angle") * u.deg

        # Define the light rays incident on the grooves
        rays = optika.rays.RayVectorArray(
            wavelength=wavelength,
            direction=na.Cartesian3dVectorArray(
                x=np.sin(angle),
                y=0,
                z=np.cos(angle),
            ),
        )

        # Compute the efficiency of the grooves for the given wavelength
        efficiency = rulings.efficiency(
            rays=rays,
            normal=na.Cartesian3dVectorArray(0, 0, -1),
        )

        # Plot the groove efficiency as a function of wavelength
        fig, ax = plt.subplots()
        angle_str = angle.value.astype(str).astype(object)
        na.plt.plot(
            wavelength,
            efficiency,
            ax=ax,
            axis="wavelength",
            label=r"$\theta$ = " + angle_str + f"{angle.unit:latex_inline}",
        );
        ax.set_xlabel(f"wavelength ({wavelength.unit:latex_inline})");
        ax.set_ylabel(f"efficiency");
        ax.legend();
    """

    spacing: u.Quantity | na.AbstractScalar | AbstractRulingSpacing = MISSING
    """Spacing between adjacent rulings at the given position."""

    depth: u.Quantity | na.AbstractScalar = MISSING
    """Depth of the ruling pattern."""

    diffraction_order: int | na.AbstractScalar = MISSING
    """The diffraction order to simulate."""

    @property
    def shape(self) -> dict[str, int]:
        return na.broadcast_shapes(
            optika.shape(self.spacing),
            optika.shape(self.depth),
            optika.shape(self.diffraction_order),
        )

    def efficiency(
        self,
        rays: optika.rays.RayVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
        index_refraction_new: None | float | na.AbstractScalar = None,
        is_mirror: bool | na.AbstractScalar = True,
    ) -> float | na.AbstractScalar:
        r"""
        The fraction of light diffracted into a given order.

        Calculated using the expression given in Table 1 of :cite:t:`Magnusson1978`.

        Parameters
        ----------
        rays
            The light rays incident on the rulings
        normal
            The vector normal to the surface on which the rulings are placed.
        index_refraction_new
            The index of refraction of the medium the diffracted light
            propagates in. If :obj:`None`, it is taken to be the same as
            that of the incident light. Ignored if ``is_mirror`` is true.
        is_mirror
            Whether the rulings are on a reflective surface.

        Notes
        -----

        The theoretical efficiency of thin (wavelength much smaller than
        the groove spacing), sawtooth rulings is given by Table 1 of
        :cite:t:`Magnusson1978`,

        .. math::

            \eta_i = [\pi (\gamma + i)]^{-2} \sin^2(\pi \gamma)

        where :math:`\eta_i` is the groove efficiency for diffraction order
        :math:`i`, :math:`\gamma = \pi h_1 (n_1 \cos \alpha - n_2 \cos \beta) / 2 \lambda`
        is the normalized amplitude of the phase modulation, in which
        :math:`h_1` is the amplitude of the fundamental Fourier component
        of the groove profile, :math:`\lambda` is the free-space
        wavelength, :math:`n_1` and :math:`n_2` are the indices of
        refraction of the incident and diffracted media, and :math:`\alpha`
        and :math:`\beta` are the angles of incidence and diffraction.
        See the notes of :meth:`AbstractRulings.efficiency` for where this
        factor comes from.

        The efficiency peaks at :math:`i = -\gamma`, so a positive depth
        blazes the negative orders of a mirror, where :math:`\gamma > 0`,
        and the positive orders of transmission into a medium for which
        :math:`n_2 \cos \beta > n_1 \cos \alpha`, where :math:`\gamma < 0`,
        as for the orders near the normal of light entering a denser medium.
        A negative depth mirrors the profile and the orders it blazes.
        """

        amplitude = np.pi / 2
        d = self.depth / amplitude
        i = self.diffraction_order

        gamma = self._gamma(
            depth=d,
            rays=rays,
            normal=normal,
            index_refraction_new=index_refraction_new,
            is_mirror=is_mirror,
        )

        # Since sin(pi gamma) = (-1)^i sin(pi (gamma + i)), this is the
        # squared sinc of gamma + i, which is finite when the profile is
        # a whole number of waves deep and the formula above is 0 / 0.
        result = np.square(_sinc(gamma + i))

        # orders which are evanescent carry no light
        result = np.where(np.isfinite(gamma), result, 0)

        return result


@dataclasses.dataclass(eq=False, repr=False)
class TriangularRulings(
    AbstractRulings,
):
    r"""
    A ruling profile described by a triangle wave.

    Examples
    --------

    Compute the 1st-order groove efficiency of triangular rulings with a groove
    density of 2500 grooves/mm and a groove depth of 15 nm.

    .. jupyter-execute::

        import numpy as np
        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na
        import optika

        # Define the groove density
        density = 2500 / u.mm

        # Define the groove depth
        depth = 15 * u.nm

        # Define ruling model
        rulings = optika.rulings.TriangularRulings(
            spacing=1 / density,
            depth=depth,
            diffraction_order=1,
        )

        # Define the wavelengths at which to sample the groove efficiency
        wavelength = na.geomspace(100, 1000, axis="wavelength", num=1001) * u.AA

        # Define the incidence angles at which to sample the groove efficiency
        angle = na.linspace(0, 30, num=3, axis="angle") * u.deg

        # Define the light rays incident on the grooves
        rays = optika.rays.RayVectorArray(
            wavelength=wavelength,
            direction=na.Cartesian3dVectorArray(
                x=np.sin(angle),
                y=0,
                z=np.cos(angle),
            ),
        )

        # Compute the efficiency of the grooves for the given wavelength
        efficiency = rulings.efficiency(
            rays=rays,
            normal=na.Cartesian3dVectorArray(0, 0, -1),
        )

        # Plot the groove efficiency as a function of wavelength
        fig, ax = plt.subplots()
        angle_str = angle.value.astype(str).astype(object)
        na.plt.plot(
            wavelength,
            efficiency,
            ax=ax,
            axis="wavelength",
            label=r"$\theta$ = " + angle_str + f"{angle.unit:latex_inline}",
        );
        ax.set_xlabel(f"wavelength ({wavelength.unit:latex_inline})");
        ax.set_ylabel(f"efficiency");
        ax.legend();
    """

    spacing: u.Quantity | na.AbstractScalar | AbstractRulingSpacing = MISSING
    """Spacing between adjacent rulings at the given position."""

    depth: u.Quantity | na.AbstractScalar = MISSING
    """Depth of the ruling pattern."""

    diffraction_order: int | na.AbstractScalar = MISSING
    """The diffraction order to simulate."""

    @property
    def shape(self) -> dict[str, int]:
        return na.broadcast_shapes(
            optika.shape(self.spacing),
            optika.shape(self.depth),
            optika.shape(self.diffraction_order),
        )

    def efficiency(
        self,
        rays: optika.rays.RayVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
        index_refraction_new: None | float | na.AbstractScalar = None,
        is_mirror: bool | na.AbstractScalar = True,
    ) -> float | na.AbstractScalar:
        r"""
        The fraction of light diffracted into a given order.

        Calculated using the expression given in Table 1 of :cite:t:`Magnusson1978`.

        Parameters
        ----------
        rays
            The light rays incident on the rulings
        normal
            The vector normal to the surface on which the rulings are placed.
        index_refraction_new
            The index of refraction of the medium the diffracted light
            propagates in. If :obj:`None`, it is taken to be the same as
            that of the incident light. Ignored if ``is_mirror`` is true.
        is_mirror
            Whether the rulings are on a reflective surface.

        Notes
        -----

        The theoretical efficiency of thin (wavelength much smaller than
        the groove spacing), triangular rulings is given by Table 1 of
        :cite:t:`Magnusson1978`,

        .. math::

            \eta_i = \begin{cases}
                \{\gamma / [(\pi \gamma / 2)^2 - i^2]\}^2 \sin^2 (\pi^2 \gamma / 4) & i = \text{even} \\
                \{\gamma / [(\pi \gamma / 2)^2 - i^2]\}^2 \cos^2 (\pi^2 \gamma / 4) & i = \text{odd}, \\
            \end{cases}

        where :math:`\eta_i` is the groove efficiency for diffraction order
        :math:`i`, :math:`\gamma = \pi h_1 (n_1 \cos \alpha - n_2 \cos \beta) / 2 \lambda`
        is the normalized amplitude of the phase modulation, in which
        :math:`h_1` is the amplitude of the fundamental Fourier component
        of the groove profile, :math:`\lambda` is the free-space
        wavelength, :math:`n_1` and :math:`n_2` are the indices of
        refraction of the incident and diffracted media, and :math:`\alpha`
        and :math:`\beta` are the angles of incidence and diffraction.
        See the notes of :meth:`AbstractRulings.efficiency` for where this
        factor comes from.
        The profile is symmetric, so the efficiency depends only on the
        magnitude of :math:`\gamma`, not on its sign.
        """

        amplitude = np.square(np.pi) / 8
        d = self.depth / amplitude
        i = self.diffraction_order

        # The profile is symmetric, so the efficiency depends only on the
        # magnitude of gamma, and the form below assumes it is not negative.
        gamma = self._gamma(
            depth=d,
            rays=rays,
            normal=normal,
            index_refraction_new=index_refraction_new,
            is_mirror=is_mirror,
        )
        gamma = np.abs(gamma)

        # Writing beta = pi gamma / 2 and k = |i|, the trigonometric factor
        # for either parity is sin(pi (beta - k) / 2) up to sign, so the
        # formula above is the squared sinc of (beta - k) / 2 divided by
        # beta + k, which is finite when the profile is a whole number of
        # waves deep and the formula above is 0 / 0.
        beta = np.pi * gamma / 2
        k = np.abs(i)
        denominator = beta + k
        denominator_safe = np.where(denominator == 0, 1, denominator)

        result = np.pi * gamma * _sinc((beta - k) / 2) / (2 * denominator_safe)
        result = np.square(result)

        # zero depth in the zeroth order, where the limit is one
        result = np.where(denominator == 0, 1, result)

        # orders which are evanescent carry no light
        result = np.where(np.isfinite(gamma), result, 0)

        return result


@dataclasses.dataclass(eq=False, repr=False)
class BlazedRulings(
    AbstractRulings,
):
    r"""
    A blazed ruling profile, a triangle wave with two facets of any angles.

    Each groove has a blaze facet, which rises from the bottom of the groove
    to its top at :attr:`angle_blaze` from the surface, and an antiblaze
    facet, which falls back to the bottom at :attr:`angle_antiblaze`.
    A vertical antiblaze facet makes the profile of
    :class:`~optika.rulings.SawtoothRulings`, and facets of the same angle
    make the profile of :class:`~optika.rulings.TriangularRulings`.

    The angles are measured from the surface at each point, so the facets
    follow the curvature of the surface, and the depth of the grooves follows
    the local period of the rulings along the surface, so the facets keep
    their angles where the spacing varies.

    The blaze facets face the direction of the ruling vector,
    the direction in which :meth:`AbstractRulingSpacing.count` increases,
    so that they reflect light toward that direction, which is the direction
    of the negative diffraction orders.
    So, like :class:`~optika.rulings.SawtoothRulings` with a positive depth,
    a shallow blaze facet blazes the negative orders of a mirror,
    and, near the normal, the positive orders of light entering a denser
    medium, which the facet refracts the other way.
    Negative angles mirror the groove, so that the blaze facets face away
    from the ruling vector and blaze the opposite orders,
    like :class:`~optika.rulings.SawtoothRulings` with a negative depth.

    Examples
    --------

    Compute the 1st-order groove efficiency of blazed rulings with a groove
    density of 2500 grooves/mm and a blaze angle of 3 degrees, for antiblaze
    facets from vertical to as steep as the blaze facet.

    .. jupyter-execute::

        import numpy as np
        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na
        import optika

        # Define the groove density
        density = 2500 / u.mm

        # Define the angle of the blaze facets
        angle_blaze = 3 * u.deg

        # Define the angles of the antiblaze facets
        angle_antiblaze = na.ScalarArray([90, 12, 6, 3] * u.deg, axes="antiblaze")

        # Define ruling model
        rulings = optika.rulings.BlazedRulings(
            spacing=1 / density,
            angle_blaze=angle_blaze,
            angle_antiblaze=angle_antiblaze,
            diffraction_order=-1,
        )

        # Define the wavelengths at which to sample the groove efficiency
        wavelength = na.geomspace(100, 1000, axis="wavelength", num=1001) * u.AA

        # Define the light rays incident on the grooves
        rays = optika.rays.RayVectorArray(
            wavelength=wavelength,
            direction=na.Cartesian3dVectorArray(0, 0, 1),
        )

        # Compute the efficiency of the grooves for the given wavelength
        efficiency = rulings.efficiency(
            rays=rays,
            normal=na.Cartesian3dVectorArray(0, 0, -1),
        )

        # Plot the groove efficiency as a function of wavelength
        fig, ax = plt.subplots()
        angle_str = angle_antiblaze.value.astype(str).astype(object)
        na.plt.plot(
            wavelength,
            efficiency,
            ax=ax,
            axis="wavelength",
            label="antiblaze " + angle_str + f"{angle_antiblaze.unit:latex_inline}",
        );
        ax.set_xlabel(f"wavelength ({wavelength.unit:latex_inline})");
        ax.set_ylabel(f"efficiency");
        ax.legend();
    """

    spacing: u.Quantity | na.AbstractScalar | AbstractRulingSpacing = MISSING
    """Spacing between adjacent rulings at the given position."""

    angle_blaze: u.Quantity | na.AbstractScalar = MISSING
    """
    The angle between the surface and the blaze facet of each groove,
    greater than 0 and at most 90 degrees, or negative to mirror the groove.
    Plain numbers are in radians.
    """

    angle_antiblaze: u.Quantity | na.AbstractScalar = MISSING
    """
    The angle between the surface and the antiblaze facet of each groove,
    greater than 0 and at most 90 degrees, where 90 degrees is a vertical
    facet, or negative to mirror the groove, with the same sign as
    :attr:`angle_blaze`.
    The two facets cannot both be vertical.
    Plain numbers are in radians.
    """

    diffraction_order: int | na.AbstractScalar = MISSING
    """The diffraction order to simulate."""

    @property
    def shape(self) -> dict[str, int]:
        return na.broadcast_shapes(
            optika.shape(self.spacing),
            optika.shape(self.angle_blaze),
            optika.shape(self.angle_antiblaze),
            optika.shape(self.diffraction_order),
        )

    def _angles(self) -> tuple[na.AbstractScalar, na.AbstractScalar]:
        """
        :attr:`angle_blaze` and :attr:`angle_antiblaze` in radians, after
        checking that they describe a groove.
        """
        angle_blaze = na.as_named_array(self.angle_blaze)
        angle_blaze = angle_blaze.to(u.rad, u.dimensionless_angles())

        angle_antiblaze = na.as_named_array(self.angle_antiblaze)
        angle_antiblaze = angle_antiblaze.to(u.rad, u.dimensionless_angles())

        angle_right = 90 * u.deg
        magnitude_blaze = np.abs(angle_blaze)
        magnitude_antiblaze = np.abs(angle_antiblaze)

        valid = (magnitude_blaze > 0 * u.deg) & (magnitude_blaze <= angle_right)
        valid = valid & (magnitude_antiblaze > 0 * u.deg)
        valid = valid & (magnitude_antiblaze <= angle_right)
        valid = valid & (np.sign(angle_blaze) == np.sign(angle_antiblaze))
        valid = valid & (magnitude_blaze + magnitude_antiblaze < 2 * angle_right)

        if not np.all(valid):
            raise ValueError(
                "the facet angles must both be greater than 0 and at most 90 "
                "degrees, or both less than 0 and at least -90 degrees, "
                "and cannot both be vertical, got "
                f"angle_blaze={self.angle_blaze} and "
                f"angle_antiblaze={self.angle_antiblaze}"
            )

        return angle_blaze, angle_antiblaze

    def efficiency(
        self,
        rays: optika.rays.RayVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
        index_refraction_new: None | float | na.AbstractScalar = None,
        is_mirror: bool | na.AbstractScalar = True,
    ) -> float | na.AbstractScalar:
        r"""
        The fraction of light diffracted into a given order.

        Parameters
        ----------
        rays
            The light rays incident on the rulings
        normal
            The vector normal to the surface on which the rulings are placed.
        index_refraction_new
            The index of refraction of the medium the diffracted light
            propagates in. If :obj:`None`, it is taken to be the same as
            that of the incident light. Ignored if ``is_mirror`` is true.
        is_mirror
            Whether the rulings are on a reflective surface.

        Notes
        -----

        A groove whose period along the surface is :math:`d`,
        whose blaze facet rises at angle
        :math:`\theta_\text{b}` and whose antiblaze facet falls at angle
        :math:`\theta_\text{a}` is

        .. math::

            H = d \frac{\sin \theta_\text{b} \sin \theta_\text{a}}
                {\sin (\theta_\text{b} + \theta_\text{a})}

        deep, and its blaze facet covers a fraction

        .. math::

            f = \frac{\sin \theta_\text{a} \cos \theta_\text{b}}
                {\sin (\theta_\text{b} + \theta_\text{a})}

        of the period.
        Writing :math:`0 \le u < 1` for the position across one period, as a
        fraction of the period, the height of the profile is
        :math:`h = H u / f` on the blaze facet, :math:`u < f`, and
        :math:`h = H (1 - u) / (1 - f)` on the antiblaze facet.

        Under the scalar (Kirchhoff) approximation of the notes of
        :meth:`AbstractRulings.efficiency`, the efficiency of order
        :math:`i` is

        .. math::

            \eta_i = \left| \int_0^1
                \exp \left[ 2 \pi j \left( \gamma \frac{h}{H} + i u \right) \right]
                du \right|^2,

        where :math:`j` is the imaginary unit and

        .. math::

            \gamma = \frac{H (n_1 \cos \alpha - n_2 \cos \beta)}{\lambda}

        is the difference in phase across the depth of the profile, in
        waves, the same :math:`\gamma` as that of
        :class:`~optika.rulings.SawtoothRulings`,
        with the sign of :math:`H` for a mirror and the opposite sign for
        transmission into a medium for which
        :math:`n_2 \cos \beta > n_1 \cos \alpha`.
        The phase is linear in :math:`u` on each facet, so each facet adds
        a sinc function, and

        .. math::

            \eta_i = \left[
                f \, \text{sinc}(\gamma + i f)
                + (-1)^i (1 - f) \, \text{sinc}(\gamma - i (1 - f))
            \right]^2,

        where :math:`\text{sinc}(x) = \sin(\pi x) / (\pi x)`.
        A vertical antiblaze facet, :math:`f = 1`, gives
        :math:`\text{sinc}^2(\gamma + i)`, the efficiency of
        :class:`~optika.rulings.SawtoothRulings`, which peaks at
        :math:`i = -\gamma`, and facets of the same angle, :math:`f = 1 / 2`,
        give the efficiency of :class:`~optika.rulings.TriangularRulings`.
        Negative angles make :math:`H`, and so :math:`\gamma`, negative,
        which mirrors the efficiency of order :math:`i` into order
        :math:`-i`.
        """

        spacing = self.spacing_(
            position=rays.position,
            normal=normal,
        )

        # The period of the grooves along the surface, which is longer than
        # the distance between the planes of the rulings where those planes
        # are not perpendicular to the surface.
        spacing_tangential = spacing - (spacing @ normal) * normal
        period = np.square(spacing.length) / spacing_tangential.length

        angle_blaze, angle_antiblaze = self._angles()

        sin_sum = np.sin(angle_blaze + angle_antiblaze)
        depth = period * np.sin(angle_blaze) * np.sin(angle_antiblaze) / sin_sum
        ratio = np.sin(angle_antiblaze) * np.cos(angle_blaze) / sin_sum

        i = self.diffraction_order

        # The normalized amplitude is pi h (n1 cos(alpha) - n2 cos(beta)) / 2
        # lambda for the height h it is given, so giving it 2 / pi times the
        # depth makes it the difference in phase across the depth, in waves.
        gamma = self._gamma(
            depth=2 * depth / np.pi,
            rays=rays,
            normal=normal,
            index_refraction_new=index_refraction_new,
            is_mirror=is_mirror,
        )

        # the light from the antiblaze facet is half a wave out of phase
        # with that from the blaze facet in the odd orders
        sign = 1 - 2 * (i % 2)

        result = ratio * _sinc(gamma + i * ratio)
        result = result + sign * (1 - ratio) * _sinc(gamma - i * (1 - ratio))
        result = np.square(result)

        # orders which are evanescent carry no light
        result = np.where(np.isfinite(gamma), result, 0)

        return result


@dataclasses.dataclass(eq=False, repr=False)
class RectangularRulings(
    AbstractRulings,
):
    r"""
    A ruling profile described by a rectangular wave.

    Examples
    --------

    Compute the 1st-order groove efficiency of rectangular rulings with a groove
    density of 2500 grooves/mm, a groove depth of 15 nm, and a duty cycle of
    30 percent.

    .. jupyter-execute::

        import numpy as np
        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na
        import optika

        # Define the groove density
        density = 2500 / u.mm

        # Define the groove depth
        depth = 15 * u.nm

        # Define ruling model
        rulings = optika.rulings.RectangularRulings(
            spacing=1 / density,
            depth=depth,
            ratio_duty=0.3,
            diffraction_order=1,
        )

        # Define the wavelengths at which to sample the groove efficiency
        wavelength = na.geomspace(100, 1000, axis="wavelength", num=1001) * u.AA

        # Define the incidence angles at which to sample the groove efficiency
        angle = na.linspace(0, 30, num=3, axis="angle") * u.deg

        # Define the light rays incident on the grooves
        rays = optika.rays.RayVectorArray(
            wavelength=wavelength,
            direction=na.Cartesian3dVectorArray(
                x=np.sin(angle),
                y=0,
                z=np.cos(angle),
            ),
        )

        # Compute the efficiency of the grooves for the given wavelength
        efficiency = rulings.efficiency(
            rays=rays,
            normal=na.Cartesian3dVectorArray(0, 0, -1),
        )

        # Plot the groove efficiency as a function of wavelength
        fig, ax = plt.subplots()
        angle_str = angle.value.astype(str).astype(object)
        na.plt.plot(
            wavelength,
            efficiency,
            ax=ax,
            axis="wavelength",
            label=r"$\theta$ = " + angle_str + f"{angle.unit:latex_inline}",
        );
        ax.set_xlabel(f"wavelength ({wavelength.unit:latex_inline})");
        ax.set_ylabel(f"efficiency");
        ax.legend();
    """

    spacing: u.Quantity | na.AbstractScalar | AbstractRulingSpacing = MISSING
    """Spacing between adjacent rulings at the given position."""

    depth: u.Quantity | na.AbstractScalar = MISSING
    """Depth of the ruling pattern."""

    ratio_duty: u.Quantity | na.AbstractScalar = MISSING
    """The duty cycle of the ruling pattern."""

    diffraction_order: int | na.AbstractScalar = MISSING
    """The diffraction order to simulate."""

    @property
    def shape(self) -> dict[str, int]:
        return na.broadcast_shapes(
            optika.shape(self.spacing),
            optika.shape(self.depth),
            optika.shape(self.ratio_duty),
            optika.shape(self.diffraction_order),
        )

    def efficiency(
        self,
        rays: optika.rays.RayVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
        index_refraction_new: None | float | na.AbstractScalar = None,
        is_mirror: bool | na.AbstractScalar = True,
    ) -> float | na.AbstractScalar:
        r"""
        The fraction of light diffracted into a given order.

        Calculated using the expression given in Table 1 of :cite:t:`Magnusson1978`.

        Parameters
        ----------
        rays
            The light rays incident on the rulings
        normal
            The vector normal to the surface on which the rulings are placed.
        index_refraction_new
            The index of refraction of the medium the diffracted light
            propagates in. If :obj:`None`, it is taken to be the same as
            that of the incident light. Ignored if ``is_mirror`` is true.
        is_mirror
            Whether the rulings are on a reflective surface.

        Notes
        -----

        The theoretical efficiency of thin (wavelength much smaller than
        the groove spacing), rectangular rulings is given by Table 1 of
        :cite:t:`Magnusson1978`,

        .. math::

            \eta_i = \begin{cases}
                1 - [(2 a / \pi) - (a / \pi)^2] \sin^2 \left\{ \pi \gamma / [2 (1 - \cos a)]^{1/2} \right\} & i = 0 \\
                [2 / (i \pi)^2](1 - \cos i a) \sin^2 \left\{ \pi \gamma / [2 (1 - \cos a)]^{1/2} \right\} & i \ne 0, \\
            \end{cases}

        where :math:`\eta_i` is the groove efficiency for diffraction order :math:`i`,
        :math:`a` :math:`(0 < a < 2 \pi)` is the duty cycle of the rectangular wave,
        :math:`\gamma = \pi h_1 (n_1 \cos \alpha - n_2 \cos \beta) / 2 \lambda`
        is the normalized amplitude of the phase modulation, in which
        :math:`h_1` is the amplitude of the fundamental Fourier component
        of the groove profile, :math:`\lambda` is the free-space
        wavelength, :math:`n_1` and :math:`n_2` are the indices of
        refraction of the incident and diffracted media, and :math:`\alpha`
        and :math:`\beta` are the angles of incidence and diffraction.
        See the notes of :meth:`AbstractRulings.efficiency` for where this
        factor comes from.
        The profile is symmetric, so the efficiency depends only on the
        magnitude of :math:`\gamma`, not on its sign.
        """

        a = 2 * np.pi * self.ratio_duty
        amplitude = np.pi / (2 * np.sqrt(2 * (1 - np.cos(a))))
        d = self.depth / amplitude
        i = self.diffraction_order

        gamma = self._gamma(
            depth=d,
            rays=rays,
            normal=normal,
            index_refraction_new=index_refraction_new,
            is_mirror=is_mirror,
        )

        b = np.sin(np.pi * gamma / np.sqrt(2 * (1 - np.cos(a * u.rad))) * u.rad)
        b = np.square(b)

        result = np.where(
            i == 0,
            1 - ((2 * a / np.pi) - np.square(a / np.pi)) * b,
            (2 / np.square(i * np.pi)) * (1 - np.cos(i * a * u.rad)) * b,
        )

        # orders which are evanescent carry no light
        result = np.where(np.isfinite(gamma), result, 0)

        return result
