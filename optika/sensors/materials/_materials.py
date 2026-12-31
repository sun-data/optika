from typing import Any, Callable, Literal
from typing_extensions import Self
import abc
import functools
import dataclasses
import math
import numpy as np
import scipy.optimize
import astropy.units as u
import astropy.constants
import named_arrays as na
import optika
from ._stern_1994 import (
    _thickness_oxide,
    _thickness_implant,
    _thickness_substrate,
    _cce_backsurface,
)
from ._ramanathan_2020 import (
    energy_bandgap,
    energy_pair,
    energy_pair_inf,
    quantum_yield_ideal,
    fano_factor,
    fano_factor_inf,
    electrons_measured,
)
from ..diffusion import AbstractDiffusionModel
from ..diffusion._models import (
    _check_diffusion,
    _spreads,
    _check_num,
    _indices_kernel,
)
from ._blur import _blur, _axis_interpolation

__all__ = [
    "energy_bandgap",
    "energy_pair",
    "energy_pair_inf",
    "quantum_yield_ideal",
    "fano_factor",
    "fano_factor_inf",
    "absorption_effective",
    "transmittance",
    "absorbance",
    "charge_collection_efficiency",
    "quantum_efficiency_effective",
    "probability_measurement",
    "electrons_measured",
    "electrons_measured_approx",
    "signal",
    "vmr_signal",
    "kernel_signal",
    "covariance_signal",
    "AbstractSensorMaterial",
    "IdealSensorMaterial",
    "AbstractSiliconSensorMaterial",
    "AbstractBackIlluminatedSiliconSensorMaterial",
    "BackIlluminatedSiliconSensorMaterial",
]

_chemical_oxide = "SiO2_llnl_cxro_rodriguez"
"""
The default oxide on the illuminated surface of a silicon sensor, for both the
functions in this module and the sensor models: amorphous silicon dioxide from
the e-beam films of Rodríguez-de Marcos et al. (2016).
"""


def absorption_effective(
    wavelength: u.Quantity | na.AbstractScalar,
    n_substrate: complex | na.AbstractScalar,
    direction_substrate: complex | na.AbstractScalar,
) -> na.AbstractScalar:
    r"""
    The absorption coefficient per unit perpendicular depth for a wave
    refracted into the (absorbing) light-sensitive region at oblique incidence.

    This is the rigorous generalization of :math:`4 \pi \, \text{Im}(n) / \lambda`
    to oblique incidence: it uses the complex refracted cosine
    ``direction_substrate`` so that the geometric :math:`\sec\theta` path-length
    factor is no longer needed downstream. Reduces to the normal-incidence
    coefficient when ``direction_substrate`` is 1.

    Parameters
    ----------
    wavelength
        The wavelength of the incident light in vacuum.
    n_substrate
        The complex index of refraction of the light-sensitive region.
    direction_substrate
        The (generally complex) cosine of the refracted angle inside the
        light-sensitive region, e.g. from :func:`optika.materials.snells_law_scalar`.

    Notes
    -----
    For a wave refracted from a transparent ambient medium into an absorbing
    medium, the planes of constant amplitude remain parallel to the interface,
    so the intensity attenuates along the surface normal with coefficient

    .. math::

        \alpha_\perp = \frac{4 \pi}{\lambda} \, \text{Im}(n_2 \cos\theta_2),

    where :math:`n_2` is the complex index of the light-sensitive region and
    :math:`\cos\theta_2` is its (complex) refracted cosine.
    """
    return 4 * np.pi * np.imag(n_substrate * direction_substrate) / wavelength


def transmittance(
    wavelength: u.Quantity | na.AbstractScalar,
    direction: float | na.AbstractScalar = 1,
    n: complex | na.AbstractScalar = 1,
    thickness_oxide: u.Quantity | na.AbstractScalar = _thickness_oxide,
    thickness_substrate: u.Quantity | na.AbstractScalar = _thickness_substrate,
    chemical_oxide: str | optika.chemicals.AbstractChemical = _chemical_oxide,
    chemical_substrate: str | optika.chemicals.AbstractChemical = "Si",
    roughness_oxide: u.Quantity | na.AbstractScalar = 0 * u.nm,
    roughness_substrate: u.Quantity | na.AbstractScalar = 0 * u.nm,
    num_interpolation: None | int = None,
) -> optika.vectors.PolarizationVectorArray:
    """
    The fraction of incident energy transmitted through the oxide layer into
    the light-sensitive material.

    Parameters
    ----------
    wavelength
        The wavelength of the incident light in vacuum.
    direction
        The cosine of the incidence angle.
        Default is normal incidence.
    n
        The complex index of refraction in the ambient medium.
    thickness_oxide
        The thickness of the oxide layer on the illuminated surface of the sensor.
        Default is the value given in :cite:t:`Stern1994`.
    thickness_substrate
        The thickness of the light-sensitive substrate layer.
        Default is the value given in :cite:t:`Stern1994`.
    chemical_oxide
        The chemical formula of the oxide layer on the illuminated surface of the sensor.
        Default is ``"SiO2_llnl_cxro_rodriguez"``, the amorphous silicon
        dioxide that the sensor models use.
    chemical_substrate
        The chemical formula of the light-sensitive portion of the sensor.
        Default is silicon.
    roughness_oxide
        The RMS roughness the oxide layer surface.
    roughness_substrate
        The RMS roughness of the substrate surface.
    num_interpolation
        The number of nodes used to interpolate the response of the oxide and
        substrate over the angle of incidence, or :obj:`None` (the default)
        to solve it for every element of `direction`.
        See :func:`optika.materials.multilayer_efficiency`.

    Examples
    --------

    Plot the transmittance as a function of wavelength.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na
        import optika

        # Define a grid of wavelengths
        wavelength = na.geomspace(10, 10000, axis="wavelength", num=1001) * u.AA

        # Compute the transmittance vs wavelength
        transmittance = optika.sensors.transmittance(
            wavelength=wavelength,
        )

        # Plot the average transmittance vs. wavelength
        fig, ax = plt.subplots(constrained_layout=True)
        na.plt.plot(
            wavelength,
            transmittance.average,
            ax=ax,
        );
        ax.set_xscale("log");
        ax.set_xlabel(f"wavelength ({wavelength.unit:latex_inline})");
        ax.set_ylabel("incident energy fraction");
    """

    if not isinstance(chemical_oxide, optika.chemicals.AbstractChemical):
        chemical_oxide = optika.chemicals.Chemical(chemical_oxide)

    if not isinstance(chemical_substrate, optika.chemicals.AbstractChemical):
        chemical_substrate = optika.chemicals.Chemical(chemical_substrate)

    reflection, transmission = optika.materials.multilayer_efficiency(
        wavelength=wavelength,
        direction=direction,
        n=n,
        layers=[
            optika.materials.Layer(
                chemical=chemical_oxide,
                thickness=thickness_oxide,
                interface=optika.materials.profiles.ErfInterfaceProfile(
                    width=roughness_oxide,
                ),
            ),
        ],
        substrate=optika.materials.Layer(
            chemical=chemical_substrate,
            thickness=thickness_substrate,
            interface=optika.materials.profiles.ErfInterfaceProfile(
                width=roughness_substrate,
            ),
        ),
        num_interpolation=num_interpolation,
    )

    return transmission


def absorbance(
    wavelength: u.Quantity | na.AbstractScalar,
    direction: float | na.AbstractScalar = 1,
    n: complex | na.AbstractScalar = 1,
    thickness_oxide: u.Quantity | na.AbstractScalar = _thickness_oxide,
    thickness_substrate: u.Quantity | na.AbstractScalar = _thickness_substrate,
    chemical_oxide: str | optika.chemicals.AbstractChemical = _chemical_oxide,
    chemical_substrate: str | optika.chemicals.AbstractChemical = "Si",
    roughness_oxide: u.Quantity | na.AbstractScalar = 0 * u.nm,
    roughness_substrate: u.Quantity | na.AbstractScalar = 0 * u.nm,
    method: Literal["exact", "Beer-Lambert"] = "Beer-Lambert",
    num_interpolation: None | int = None,
) -> optika.vectors.PolarizationVectorArray:
    """
    The fraction of incident energy absorbed by the light-sensitive
    region of the sensor

    Parameters
    ----------
    wavelength
        The wavelength of the incident light in vacuum.
    direction
        The cosine of the incidence angle.
        Default is normal incidence.
    n
        The complex index of refraction in the ambient medium.
    thickness_oxide
        The thickness of the oxide layer on the illuminated surface of the sensor.
        Default is the value given in :cite:t:`Stern1994`.
    thickness_substrate
        The thickness of the light-sensitive substrate layer.
        Default is the value given in :cite:t:`Stern1994`.
    chemical_oxide
        The chemical formula of the oxide layer on the illuminated surface of the sensor.
        Default is ``"SiO2_llnl_cxro_rodriguez"``, the amorphous silicon
        dioxide that the sensor models use.
    chemical_substrate
        The chemical formula of the light-sensitive portion of the sensor.
        Default is silicon.
    roughness_oxide
        The RMS roughness the oxide layer surface.
    roughness_substrate
        The RMS roughness of the substrate surface.
    method
        The method to use to compute the absorbance.
        If ``exact``, this method allows thin-film interference effects
        inside the light-sensitive region.
        If ``Beer-Lambert``, this method assumes no interference effects.
        These methods only differ in the infrared, where the wavelength is
        commensurate with the thickness of the light-sensitive region.
    num_interpolation
        The number of nodes used to interpolate the response of the oxide and
        substrate over the angle of incidence, or :obj:`None` (the default)
        to solve it for every element of `direction`.
        See :func:`optika.materials.multilayer_efficiency`.

    Examples
    --------

    Plot the absorbance as a function of wavelength and compare it to the
    transmittance.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na
        import optika

        # Define a grid of wavelengths
        wavelength = na.geomspace(10, 10000, axis="wavelength", num=1001) * u.AA

        # Compute the transmittance vs wavelength
        transmittance = optika.sensors.transmittance(
            wavelength=wavelength,
        )

        # Compute the absorbance vs wavelength
        absorbance_exact = optika.sensors.absorbance(
            wavelength=wavelength,
            method="exact",
        )

        absorbance_beer = optika.sensors.absorbance(
            wavelength=wavelength,
            method="Beer-Lambert",
        )

        # Plot the average absorbance vs. wavelength
        fig, ax = plt.subplots(constrained_layout=True)
        na.plt.plot(
            wavelength,
            transmittance.average,
            ax=ax,
            label="transmittance",
        );
        na.plt.plot(
            wavelength,
            absorbance_exact.average,
            ax=ax,
            label="exact absorbance",
        );
        na.plt.plot(
            wavelength,
            absorbance_beer.average,
            ax=ax,
            label="Beer-Lambert absorbance",
        );
        ax.set_xscale("log");
        ax.set_xlabel(f"wavelength ({wavelength.unit:latex_inline})");
        ax.set_ylabel("incident energy fraction");
        ax.legend();
    """
    if not isinstance(chemical_oxide, optika.chemicals.AbstractChemical):
        chemical_oxide = optika.chemicals.Chemical(chemical_oxide)

    if not isinstance(chemical_substrate, optika.chemicals.AbstractChemical):
        chemical_substrate = optika.chemicals.Chemical(chemical_substrate)

    if method == "exact":

        result = optika.materials.layer_absorbance(
            index=1,
            wavelength=wavelength,
            direction=direction,
            n=n,
            layers=[
                optika.materials.Layer(
                    chemical=chemical_oxide,
                    thickness=thickness_oxide,
                    interface=optika.materials.profiles.ErfInterfaceProfile(
                        width=roughness_oxide,
                    ),
                ),
                optika.materials.Layer(
                    chemical=chemical_substrate,
                    thickness=thickness_substrate,
                    interface=optika.materials.profiles.ErfInterfaceProfile(
                        width=roughness_substrate,
                    ),
                ),
            ],
            num_interpolation=num_interpolation,
        )

    elif method == "Beer-Lambert":

        _transmittance = transmittance(
            wavelength=wavelength,
            direction=direction,
            n=n,
            thickness_oxide=thickness_oxide,
            thickness_substrate=thickness_substrate,
            chemical_oxide=chemical_oxide,
            chemical_substrate=chemical_substrate,
            roughness_oxide=roughness_oxide,
            roughness_substrate=roughness_substrate,
            num_interpolation=num_interpolation,
        )

        n_substrate = chemical_substrate.n(wavelength)

        direction_substrate = optika.materials.snells_law_scalar(
            cos_incidence=direction,
            index_refraction=n,
            index_refraction_new=n_substrate,
        )

        absorption = absorption_effective(
            wavelength=wavelength,
            n_substrate=n_substrate,
            direction_substrate=direction_substrate,
        )

        _transmittance_total = _transmittance * np.exp(
            -absorption * thickness_substrate
        )

        result = _transmittance - _transmittance_total

    else:  # pragma: nocover
        raise ValueError(f"Method {method} not implemented")

    return np.real(result)


def charge_collection_efficiency(
    absorption: u.Quantity | na.AbstractScalar,
    thickness_implant: u.Quantity | na.AbstractScalar = _thickness_implant,
    cce_backsurface: u.Quantity | na.AbstractScalar = _cce_backsurface,
) -> na.AbstractScalar:
    r"""
    Compute the average charge collection efficiency using the differential
    charge collection efficiency profile described in :cite:t:`Stern1994`.

    Parameters
    ----------
    absorption
        The absorption coefficient of the light-sensitive material per unit
        perpendicular depth.
        For oblique incidence, supply the effective coefficient from
        :func:`absorption_effective`, which folds in the refracted angle, so no
        separate angle argument is needed.
    thickness_implant
        The thickness of the implant layer, the layer where recombination can
        occur.
        Default is the value given in :cite:t:`Stern1994`.
    cce_backsurface
        The differential charge collection efficiency on the back surface
        of the sensor.
        Default is the value given in :cite:t:`Stern1994`.

    Examples
    --------

    Plot the charge collection efficiency as a function of wavelength.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na
        import optika

        # Define a grid of wavelengths
        wavelength = na.geomspace(10, 10000, axis="wavelength", num=1001) * u.AA

        # Compute the absorption coefficient for silicon
        absorption = optika.chemicals.Chemical("Si").absorption(wavelength)

        # Compute the CCE vs wavelength
        cce = optika.sensors.charge_collection_efficiency(
            absorption=absorption,
        )

        # Plot the effective and maximum quantum efficiency
        fig, ax = plt.subplots(constrained_layout=True)
        na.plt.plot(
            wavelength,
            cce,
            ax=ax,
        );
        ax.set_xscale("log");
        ax.set_xlabel(f"wavelength ({wavelength.unit:latex_inline})");
        ax.set_ylabel("charge collection efficiency");

    Notes
    -----

    The charge collection efficiency is the fraction of photoelectrons that
    are measured by the sensor :cite:p:`Janesick2001`,
    and is an important component of the quantum efficiency of the sensor

    In :cite:t:`Stern1994`, the authors define a differential charge collection
    efficiency, :math:`\eta(z)`, which is the probability that a photoelectron
    resulting from a photon absorbed at a depth :math:`z` will be measured by
    the sensor.
    In principle, :math:`\eta(z)` depends on the exact implant profile on the
    backsurface of the sensor, however :cite:t:`Stern1994` and :cite:t:`Boerner2012`
    have shown that a piecewise-linear approximation of :math:`\eta(z)`,

    .. math::
        :label: differential-cce

        \eta(z) = \begin{cases}
            \eta_0 + (1 - \eta_0) z / W, & 0 < z < W \\
            1, & W < z < D,
        \end{cases}

    is sufficient, given the uncertainties in the optical constants involved.

    The total charge collection efficiency is then the average value of
    :math:`\eta(z)` weighted by the probability of absorbing a photon at a
    depth :math:`z`,

    .. math::
        :label: cce-definition

        \text{CCE}(\lambda) = \frac{\int_0^\infty \eta(z) e^{-\alpha z} \, dz}
                               {\int_0^\infty e^{-\alpha z} \, dz}.

    Plugging Equation :eq:`differential-cce` into Equation :eq:`cce-definition`
    and integrating yields

    .. math::
        :label: cce

        \text{CCE}(\lambda) = \eta_0 + \left( \frac{1 - \eta_0}{\alpha W} \right)(1 - e^{-\alpha W}).

    Equation :eq:`cce` is equivalent to the term in curly braces of Equation 11 in :cite:t:`Stern1994`,
    with the addition of an :math:`e^{-\alpha W}` term which represents photons
    absorbed inside the epitaxial layer but outside the implant layer.

    In Equation :eq:`cce`, :math:`\alpha` and :math:`z` are measured along the
    surface normal. Oblique incidence is therefore handled entirely by the
    absorption coefficient: passing the perpendicular-depth coefficient
    :math:`\alpha_\perp` from :func:`absorption_effective` (which folds in the
    refracted angle, and reduces to :math:`\alpha` at normal incidence) makes
    Equation :eq:`cce` valid at any incidence angle without further modification.
    """
    # the negative of the optical depth of the implant layer, which is kept
    # away from zero so that the ratio below is one, its limit, for a sensor
    # without an implant layer or one which does not absorb
    x = (absorption * -thickness_implant).to(u.dimensionless_unscaled).value
    x = np.minimum(x, -np.finfo(float).tiny)

    # the ratio in parentheses of the last equation above
    fraction = np.expm1(x) / x

    result = cce_backsurface + (1 - cce_backsurface) * fraction

    return result << u.dimensionless_unscaled


def quantum_efficiency_effective(
    wavelength: u.Quantity | na.AbstractScalar,
    direction: float | na.AbstractScalar = 1,
    n: complex | na.AbstractScalar = 1,
    thickness_oxide: u.Quantity | na.AbstractScalar = _thickness_oxide,
    thickness_implant: u.Quantity | na.AbstractScalar = _thickness_implant,
    thickness_substrate: u.Quantity | na.AbstractScalar = _thickness_substrate,
    cce_backsurface: u.Quantity | na.AbstractScalar = _cce_backsurface,
    chemical_oxide: str | optika.chemicals.AbstractChemical = _chemical_oxide,
    chemical_substrate: str | optika.chemicals.AbstractChemical = "Si",
    roughness_oxide: u.Quantity | na.AbstractScalar = 0 * u.nm,
    roughness_substrate: u.Quantity | na.AbstractScalar = 0 * u.nm,
) -> na.AbstractScalar:
    r"""
    Calculate the effective quantum efficiency of a backilluminated detector.

    Parameters
    ----------
    wavelength
        The wavelength of the incident light in vacuum.
    direction
        The cosine of the incidence angle.
        Default is normal incidence.
    n
        The complex index of refraction of the ambient medium.
    thickness_oxide
        The thickness of the oxide layer on the back surface of the sensor.
        Default is the value given in :cite:t:`Stern1994`.
    thickness_implant
        The thickness of the implant layer.
        Default is the value given in :cite:t:`Stern1994`.
    thickness_substrate
        The thickness of the silicon substrate.
        Default is the value given in :cite:t:`Stern1994`.
    cce_backsurface
        The differential charge collection efficiency on the back surface
        of the sensor.
        Default is the value given in :cite:t:`Stern1994`.
    chemical_oxide
        The chemical composition of the oxide layer.
        Default is ``"SiO2_llnl_cxro_rodriguez"``, the amorphous silicon
        dioxide that the sensor models use.
    chemical_substrate
        Optional complex refractive index of the implant region and substrate.
        The default is to assume the substrate is made from silicon.
    roughness_oxide
        The RMS roughness the oxide layer surface.
    roughness_substrate
        The RMS roughness of the substrate surface.

    Examples
    --------
    Reproduce Figure 12 from :cite:t:`Stern1994`, the modeled quantum efficiency
    of a Tektronix TK512CB :math:`512 \times 512` pixel backilluminated CCD.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import numpy as np
        import astropy.units as u
        import named_arrays as na
        import optika

        # Define an array of wavelengths with which to sample the EQE
        wavelength = na.geomspace(10, 10000, axis="wavelength", num=1001) * u.AA

        # Compute the effective quantum efficiency
        eqe = optika.sensors.quantum_efficiency_effective(
            wavelength=wavelength,
        )

        # Compute the maximum theoretical quantum efficiency
        eqe_max = optika.sensors.quantum_efficiency_effective(
            wavelength=wavelength,
            cce_backsurface=1,
        )

        # Plot the effective and maximum quantum efficiency
        fig, ax = plt.subplots(constrained_layout=True)
        na.plt.plot(
            wavelength,
            eqe,
            ax=ax,
            label="effective quantum efficiency",
        );
        na.plt.plot(
            wavelength,
            eqe_max,
            ax=ax,
            label="maximum quantum efficiency",
        );
        ax.set_xscale("log");
        ax.set_xlabel(f"wavelength ({wavelength.unit:latex_inline})");
        ax.set_ylabel("efficiency");
        ax.legend();

    Plot the EQE as a function of wavelength for normal and oblique incidence

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import numpy as np
        import astropy.units as u
        import named_arrays as na
        import optika

        # Define an array of wavelengths with which to sample the EQE
        wavelength = na.geomspace(10, 10000, axis="wavelength", num=1001) * u.AA

        # Define the cosines of the incidence angles
        angle = na.linspace(0, 30, axis="angle", num=2) * u.deg
        direction = np.cos(angle)

        eqe = optika.sensors.quantum_efficiency_effective(
            wavelength=wavelength,
            direction=direction,
        )

        # Plot the results
        fig, ax = plt.subplots(constrained_layout=True)
        angle_str = angle.value.astype(str).astype(object)
        na.plt.plot(
            wavelength,
            eqe,
            ax=ax,
            axis="wavelength",
            label=r"$\theta$ = " + angle_str + f"{angle.unit:latex_inline}",
        );
        ax.set_xscale("log");
        ax.set_xlabel(f"wavelength ({wavelength.unit:latex_inline})");
        ax.set_ylabel("efficiency");
        ax.legend();

    Notes
    -----
    :cite:t:`Stern1994` defines the effective quantum efficiency as

    .. math::
        :label: eqe

        \text{EQE}(\lambda) = A(\lambda) \times \text{CCE}(\lambda),

    where :math:`A(\lambda)` is the absorbtivity of the epitaxial silicon layer
    for a given wavelength :math:`\lambda`,
    and :math:`\text{CCE}(\lambda)` is the charge collection efficiency
    (computed by :func:`charge_collection_efficiency`).
    """

    if not isinstance(chemical_oxide, optika.chemicals.AbstractChemical):
        chemical_oxide = optika.chemicals.Chemical(chemical_oxide)

    if not isinstance(chemical_substrate, optika.chemicals.AbstractChemical):
        chemical_substrate = optika.chemicals.Chemical(chemical_substrate)

    absorbance_substrate = absorbance(
        wavelength=wavelength,
        direction=direction,
        n=n,
        thickness_oxide=thickness_oxide,
        thickness_substrate=thickness_substrate,
        chemical_oxide=chemical_oxide,
        chemical_substrate=chemical_substrate,
        roughness_oxide=roughness_oxide,
        roughness_substrate=roughness_substrate,
    )

    n_substrate = chemical_substrate.n(wavelength)

    direction_substrate = optika.materials.snells_law_scalar(
        cos_incidence=direction,
        index_refraction=n,
        index_refraction_new=n_substrate,
    )

    absorption_substrate = absorption_effective(
        wavelength=wavelength,
        n_substrate=n_substrate,
        direction_substrate=direction_substrate,
    )

    cce = charge_collection_efficiency(
        absorption=absorption_substrate,
        thickness_implant=thickness_implant,
        cce_backsurface=cce_backsurface,
    )

    result = absorbance_substrate.average * cce

    return result


def probability_measurement(
    iqy: u.Quantity | na.AbstractScalar = 1 * u.electron / u.photon,
    cce: float | na.AbstractScalar = 1,
) -> na.AbstractScalar:
    r"""
    The probability that a photon absorbed in the epitaxial silicon layer results
    in at least one photoelectron measured by the sensor.

    For most of the electromagnetic spectrum, this quantity is nearly unity,
    but in the ultraviolet, there is a significant chance that all the
    photoelectrons associated with a photon recombine before being measured.

    Parameters
    ----------
    iqy
        The ideal quantum yield of the sensor in electrons per photon,
        calculated by :func:`quantum_yield_ideal`.
    cce
        The charge collection efficiency of the detector computed using
        :func:`charge_collection_efficiency`.

    Examples
    --------

    Plot the probability of measuring an absorbed photon vs the charge collection
    efficiency

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import astropy.visualization
        import named_arrays as na
        import optika

        # Define a grid of wavelengths
        wavelength = na.geomspace(10, 10000, axis="wavelength", num=1001) * u.AA

        # Compute the ideal quantum yield of silicon for these wavelengths
        iqy = optika.sensors.quantum_yield_ideal(wavelength)

        # Compute the charge collection efficiency for each wavelength
        cce = optika.sensors.charge_collection_efficiency(
            absorption=optika.chemicals.Chemical("Si").absorption(wavelength),
        )

        # Compute the probability of measuring an absorbed photon
        # vs the charge collection efficiency
        p_m = optika.sensors.probability_measurement(iqy, cce)

        # Plot the results
        with astropy.visualization.quantity_support():
            fig, ax = plt.subplots(constrained_layout=True)
            na.plt.plot(
                wavelength,
                cce,
                ax=ax,
                label="charge collection efficiency",
            )
            na.plt.plot(
                wavelength,
                p_m,
                ax=ax,
                label="probability of measurement",
            )
            ax.set_xscale("log");
            ax.set_xlabel(f"wavelength ({ax.get_xlabel()})");
            ax.set_ylabel("probability");
            ax.legend();

    Notes
    -----

    The probability that `all` the electrons recombine before
    being measured is

    .. math::

        P_r = (1 - \text{CCE})^\text{IQY}

    Where :math:`\text{CCE}` is the charge collection efficiency,
    and :math:`\text{IQY}` is the ideal quantum yield of the sensor.
    So then the probability of a photon being measured is just the compliment
    of :math:`P_r`,

    .. math::

        P_m = 1 - P_r.
    """
    iqy = iqy.to(u.electron / u.photon).value
    p_r = (1 - cce) ** iqy
    p_m = 1 - p_r
    return p_m


def _discrete_gamma(
    mean: float | na.ScalarArray,
    vmr: float | na.ScalarArray,
    shape_random: None | dict[str, int] = None,
) -> na.ScalarArray:
    x = na.random.gamma(
        shape=mean / vmr,
        scale=vmr,
        shape_random=shape_random,
    )

    x = np.where(
        vmr != 0,
        x,
        mean,
    )

    unit_x = x.unit
    if unit_x is not None:
        x = x.value

    x_frac, x_int = np.modf(x)
    x_frac = na.random.binomial(
        n=1,
        p=x_frac,
        shape_random=shape_random,
    )
    x = x_int + x_frac

    if unit_x is not None:
        x = x << unit_x

    return x


_fano_factor = fano_factor


def electrons_measured_approx(
    photons_absorbed: u.Quantity | na.AbstractScalar,
    wavelength: u.Quantity | na.ScalarArray,
    absorption: None | u.Quantity | na.AbstractScalar = None,
    thickness_implant: u.Quantity | na.AbstractScalar = _thickness_implant,
    thickness_substrate: u.Quantity | na.AbstractScalar = _thickness_substrate,
    cce_backsurface: u.Quantity | na.AbstractScalar = _cce_backsurface,
    temperature: u.Quantity | na.ScalarArray = 300 * u.K,
    iqy: None | u.Quantity | na.AbstractScalar = None,
    fano_factor: None | u.Quantity | na.AbstractScalar = None,
    shape_random: None | dict[str, int] = None,
) -> na.AbstractScalar:
    r"""
    A random sample from an approximate distribution of measured electrons
    given the number of photons absorbed by the light-sensitive layer
    of the sensor.

    This function accounts for both Fano noise and recombination noise due to
    partial-charge collection.

    Parameters
    ----------
    photons_absorbed
        The number of photons absorbed by the light-sensitive layer
        of the sensor.
    wavelength
        The vacuum wavelength of the absorbed photons.
    absorption
        The absorption coefficient of silicon per unit perpendicular depth.
        For oblique incidence, supply the effective coefficient from
        :func:`optika.sensors.absorption_effective`, which folds in the
        refracted angle, so no separate angle argument is needed.
    thickness_implant
        The thickness of the implant layer, where partial-charge collection occurs.
    thickness_substrate
        The thickness of the entire light-sensitive region of the device.
        The absorbed photons are distributed within this region, which sets
        the fraction that land in the implant layer.
    cce_backsurface
        The differential charge collection efficiency on the back surface
        of the sensor.
    temperature
        The temperature of the silicon detector.
        Default is room temperature.
    iqy
        The ideal quantum yield of the sensor in electrons per photon.
        If :obj:`None` (the default), the result of :func:`quantum_yield_ideal`
        is used.
    fano_factor
        The `Fano factor <https://en.wikipedia.org/wiki/Fano_factor>`_
        (ratio of the variance to the mean) of the Fano noise for this
        sensor material in units of electrons per photon.
        If :obj:`None` (the default), the result of :func:`fano_factor`
        is used.
    shape_random
        Additional shape used to specify the number of samples to draw.

    Examples
    --------

    Plot the energy spectrum of twenty 6 keV photons emitted from an Fe-55
    radioactive source and compare it to the exact spectrum

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import astropy.visualization
        import named_arrays as na
        import optika

        # Define the number of experiments to perform
        num_experiments = 100000

        # Define the expected number of photons
        # for each experiment
        photons_absorbed = (20 * u.photon).astype(int)

        # Define the wavelength at which to sample the distribution
        wavelength = 5.9 * u.keV
        wavelength = wavelength.to(u.AA, equivalencies=u.spectral())

        # Compute the actual number of electrons measured for each experiment
        electrons_exact = optika.sensors.electrons_measured(
            photons_absorbed=photons_absorbed,
            wavelength=wavelength,
            shape_random=dict(experiment=num_experiments),
        )

        # Compute the approximate number of electrons measured for each experiment
        electrons_approx = optika.sensors.electrons_measured_approx(
            photons_absorbed=photons_absorbed,
            wavelength=wavelength,
            shape_random=dict(experiment=num_experiments),
        )

        # Define the histogram bins
        step = 10
        bins = na.arange(
            electrons_exact.value.min()-step/2,
            electrons_exact.value.max()+step/2,
            step=step,
            axis="bin",
        ) * u.electron

        # Compute a histogram of exact energy spectrum
        hist_exact = na.histogram(
            electrons_exact,
            bins=bins,
            axis="experiment",
        )

        # Compute a histogram of approximate energy spectrum
        hist_approx = na.histogram(
            electrons_approx,
            bins=bins,
            axis="experiment",
        )

        # Plot the histogram
        with astropy.visualization.quantity_support():
            fig, ax = plt.subplots()
            na.plt.stairs(
                hist_exact.inputs,
                hist_exact.outputs,
                ax=ax,
                label="exact",
            );
            na.plt.stairs(
                hist_approx.inputs,
                hist_approx.outputs,
                ax=ax,
                label="approx",
            );
            ax.legend();
    """

    if absorption is None:
        absorption = optika.chemicals.Chemical("Si").absorption(wavelength)

    if iqy is None:
        iqy = quantum_yield_ideal(wavelength, temperature)

    if fano_factor is None:
        fano_factor = _fano_factor(wavelength, temperature)

    if shape_random is None:
        shape_random = dict()

    shape = na.shape_broadcasted(
        photons_absorbed,
        absorption,
        iqy,
        thickness_implant,
        thickness_substrate,
        cce_backsurface,
        fano_factor,
    )
    shape = na.broadcast_shapes(shape, shape_random)

    f = fano_factor

    a = absorption
    W = thickness_implant
    D = thickness_substrate
    n0 = cce_backsurface
    aW = (a * W).to(u.dimensionless_unscaled).value
    aD = (a * D).to(u.dimensionless_unscaled).value

    # The absorbed photons are distributed within the substrate `[0, D)`, so the
    # depth follows an exponential truncated to that region (matching the exact
    # `electrons_measured` kernel). Conditioned on absorption within the
    # substrate, a photon lands in the implant region (partial charge collection)
    # with probability (1 - exp(-alpha * W)) / (1 - exp(-alpha * D)); otherwise
    # it is absorbed deeper in the substrate (complete charge collection).
    fraction_partial = (1 - np.exp(-aW)) / (1 - np.exp(-aD))
    photons_absorbed_partial = na.random.binomial(
        n=photons_absorbed,
        p=fraction_partial,
        shape_random=shape,
    )
    photons_absorbed_complete = photons_absorbed - photons_absorbed_partial

    mean_p = n0 + (1 - n0) / (aW) + (1 - n0) / (1 - np.exp(aW))
    var_p = np.square(n0 - 1) * (4 / np.square(aW) - 1 / np.square(np.sinh(aW / 2))) / 4

    mean_n = iqy
    var_n = f * mean_n

    mean_p2 = np.square(mean_p)
    mean_n2 = np.square(mean_n)
    mean_i = mean_n * mean_p
    var_exp = (var_n * var_p) + (var_n * mean_p2) + (var_p * mean_n2)
    exp_var = mean_n * (mean_p - (var_p + mean_p2)) * u.electron / u.photon
    var_i = var_exp + exp_var

    mean_partial = photons_absorbed_partial * mean_i
    vmr_partial = var_i / mean_i * u.photon

    electrons_partial = _discrete_gamma(
        mean=mean_partial,
        vmr=np.maximum(vmr_partial - 1 / (6 * mean_partial) * u.electron**2, f * u.ph),
        shape_random=shape,
    )
    electrons_complete = _discrete_gamma(
        mean=photons_absorbed_complete * iqy,
        vmr=f * u.photon,
        shape_random=shape,
    )
    result = electrons_complete + electrons_partial

    return result


_transmittance = transmittance
_absorbance = absorbance


def signal(
    photons_expected: u.Quantity | na.AbstractScalar,
    wavelength: u.Quantity | na.ScalarArray,
    *,
    direction: float | na.AbstractScalar = 1,
    n: complex | na.AbstractScalar = 1,
    n_substrate: None | complex | na.AbstractScalar = None,
    absorbance: None | float | na.AbstractScalar = None,
    thickness_implant: u.Quantity | na.AbstractScalar = _thickness_implant,
    thickness_substrate: None | u.Quantity | na.AbstractScalar = None,
    diffusion: None | AbstractDiffusionModel = None,
    width_pixel: (
        None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
    ) = None,
    cce_backsurface: u.Quantity | na.AbstractScalar = _cce_backsurface,
    temperature: u.Quantity | na.ScalarArray = 300 * u.K,
    method: Literal["monte-carlo", "expected"] = "monte-carlo",
    axis_xy: None | tuple[str, str] = None,
    wrap: bool = False,
    shape_random: None | dict[str, int] = None,
) -> na.AbstractScalar:
    r"""
    A random sample from the distribution of measured electrons
    given the expected number of photons incident on the front surface of
    the sensor.

    This function adds shot noise to the expected number of photons,
    and then adds Fano noise and recombination noise using
    :func:`electrons_measured`.

    Parameters
    ----------
    photons_expected
        The `expected` number of photons incident on the detector surface.
    wavelength
        The vacuum wavelength of the absorbed photons.
    direction
        The cosine of the incidence angle.
    n
        The complex index of refraction of the ambient medium.
    n_substrate
        The complex index of refraction of the light-sensitive material
        If :obj:`None` (the default), the result of
        :meth:`optika.chemicals.Chemical.n` for silicon will be used.
    absorbance
        The fraction of incident energy absorbed by the light-sensitive region
        of the detector.
        If :obj:`None` (the default), the result of :func:`absorbance`
        called with default values will be used.
    thickness_implant
        The thickness of the implant layer.
        Default is the value given in :cite:t:`Stern1994`.
    thickness_substrate
        The thickness of the entire light-sensitive region of the device.
        Required if `diffusion` is given, since the thickness of the
        field-free region, and so how far the charge spreads, depends on it.
        Otherwise, if :obj:`None` (the default), the value given in
        :cite:t:`Stern1994` is used.
    diffusion
        A model of the lateral diffusion of charge in the sensor.
        If :obj:`None` (the default), charge does not diffuse.
        The electrons of each photon spread over pixels of width
        `width_pixel`, which must be given with it, along the pixel grid
        given by `axis_xy`, which must be given with it too unless the
        pixels have zero width.
    width_pixel
        The size of a single pixel on the sensor.
        A scalar gives square pixels; a
        :class:`named_arrays.AbstractCartesian2dVectorArray` gives
        rectangular pixels.
        Only used, and then required, if `diffusion` is given.
        A pixel of zero width turns off the effect of diffusion.
    cce_backsurface
        The differential charge collection efficiency on the back surface
        of the sensor.
        Default is the value given in :cite:t:`Stern1994`.
    temperature
        The temperature of the light-sensitive silicon layer.
    method
        The method used to generate samples of measured electrons.
        The `monte-carlo` method draws a random sample by simulating every
        photon using :func:`electrons_measured`, including shot, Fano, and
        recombination noise as well as charge diffusion.
        The `expected` method adds no noise and just returns the expected
        number of electrons in each pixel.
        With `diffusion`, the electrons of the photons absorbed in each pixel
        are spread over the pixels around it with :func:`kernel_signal`,
        with the same boundary as the `monte-carlo` method, given by `wrap`.
    axis_xy
        The two logical axes corresponding to the pixel grid of the sensor
        along which electrons diffuse.
        Only used if `diffusion` is given, and then required unless the
        pixels have zero width.
        Photons which lack one of these axes, as `wavelength` and `absorption`
        do, are the same in every pixel along it, without end.
        The `expected` method then loses no charge past an edge along that
        axis, and its result lacks the axis too.
        The `monte-carlo` method refuses them if charge diffuses between
        pixels, since it draws the electrons measured in each pixel together
        with those of the pixels around it.
    wrap
        Controls how diffused charge is treated at the edges of the pixel grid.
        If :obj:`False` (the default), charge that diffuses past the edge of the
        grid is lost, as it would be at the physical edge of a sensor.
        If :obj:`True`, the grid is treated as periodic and the charge re-enters
        the opposite edge (a toroidal boundary).
    shape_random
        Additional shape used to specify the number of samples to draw.

    Examples
    --------

    Plot the variance-to-mean ratio of the number of electrons measured by the sensor
    as a function of wavelength.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na
        import optika

        # Define the number of experiments to perform
        num_experiments = 1000

        # Define the expected number of photons
        # for each experiment
        photons_expected = 100 * u.photon

        # Define a grid of wavelengths
        wavelength = na.geomspace(10, 10000, axis="wavelength", num=1001) * u.AA

        # Compute the actual number of electrons measured for each experiment
        electrons = optika.sensors.signal(
            photons_expected=photons_expected,
            wavelength=wavelength,
            shape_random=dict(experiment=num_experiments),
        )

        # Plot the variance-to-mean ratio of the result
        # as a function of wavelength.
        fig, ax = plt.subplots(constrained_layout=True)
        na.plt.plot(
            wavelength,
            electrons.vmr("experiment"),
            ax=ax,
        );
        ax.set_xscale("log");
        ax.set_yscale("log");
        ax.set_xlabel(f"wavelength ({wavelength.unit:latex_inline})");
        ax.set_ylabel(f"variance-to-mean ratio ({electrons.unit:latex_inline})");
    """

    _check_diffusion(diffusion, thickness_substrate, width_pixel)

    if thickness_substrate is None:
        thickness_substrate = _thickness_substrate

    if absorbance is None:
        absorbance = _absorbance(
            wavelength=wavelength,
            direction=direction,
            n=n,
            thickness_substrate=thickness_substrate,
        ).average

    if n_substrate is None:
        n_substrate = optika.chemicals.Chemical("Si").n(wavelength)

    direction_substrate = optika.materials.snells_law_scalar(
        cos_incidence=direction,
        index_refraction=n,
        index_refraction_new=n_substrate,
    )

    absorption = absorption_effective(
        wavelength=wavelength,
        n_substrate=n_substrate,
        direction_substrate=direction_substrate,
    )

    if method == "expected":
        return _spread(
            values=absorbance * photons_expected.to(u.ph),
            wavelength=wavelength,
            absorption=absorption,
            thickness_implant=thickness_implant,
            thickness_substrate=thickness_substrate,
            diffusion=diffusion,
            width_pixel=width_pixel,
            cce_backsurface=cce_backsurface,
            temperature=temperature,
            axis_xy=axis_xy,
            wrap=wrap,
            transpose=False,
        )

    elif method == "monte-carlo":

        photons = na.random.poisson(
            lam=absorbance * photons_expected.to(u.ph),
            shape_random=shape_random,
        ).astype(int)

        return electrons_measured(
            photons_absorbed=photons,
            wavelength=wavelength,
            absorption=absorption,
            thickness_implant=thickness_implant,
            thickness_substrate=thickness_substrate,
            diffusion=diffusion,
            width_pixel=width_pixel,
            cce_backsurface=cce_backsurface,
            temperature=temperature,
            axis_xy=axis_xy,
            wrap=wrap,
            shape_random=shape_random,
        )

    else:  # pragma: nocover
        raise ValueError(f"Unrecognized method: {method}")


def vmr_signal(
    wavelength: u.Quantity | na.ScalarArray,
    *,
    direction: float | na.AbstractScalar = 1,
    n: complex | na.AbstractScalar = 1,
    n_substrate: None | complex | na.AbstractScalar = None,
    thickness_implant: u.Quantity | na.AbstractScalar = _thickness_implant,
    thickness_substrate: None | u.Quantity | na.AbstractScalar = None,
    diffusion: None | AbstractDiffusionModel = None,
    width_pixel: (
        None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
    ) = None,
    cce_backsurface: u.Quantity | na.AbstractScalar = _cce_backsurface,
    temperature: u.Quantity | na.ScalarArray = 300 * u.K,
    shot: bool = True,
    fano: bool = True,
    pcc: bool = True,
) -> na.ScalarArray:
    r"""
    Compute the variance-to-mean ratio (VMR) of the number of electrons measured by
    the sensor using an analytic expression.

    Parameters
    ----------
    wavelength
        The vacuum wavelength of the absorbed photons.
    direction
        The cosine of the incidence angle.
    n
        The complex index of refraction of the ambient medium.
    n_substrate
        The complex index of refraction of the light-sensitive material.
        If :obj:`None` (the default), the result of
        :meth:`optika.chemicals.Chemical.n` for silicon will be used.
    thickness_implant
        The thickness of the implant layer.
        Default is the value given in :cite:t:`Stern1994`.
    thickness_substrate
        The thickness of the entire light-sensitive region of the device.
        Required if `diffusion` is given, since the thickness of the
        field-free region, and so how far the charge spreads, depends on it.
        Otherwise, if :obj:`None` (the default), the value given in
        :cite:t:`Stern1994` is used.
    diffusion
        A model of the lateral diffusion of charge in the sensor.
        If :obj:`None` (the default), charge does not diffuse.
        Diffusion reduces the noise of an image by sharing the electrons of
        each photon among pixels.
    width_pixel
        The size of a single pixel on the sensor.
        Only used, and then required, if `diffusion` is given.
        A scalar gives square pixels; a
        :class:`named_arrays.AbstractCartesian2dVectorArray`
        gives rectangular pixels.
        A pixel of zero width turns off the effect of diffusion.
    cce_backsurface
        The differential charge collection efficiency on the back surface
        of the sensor.
        Default is the value given in :cite:t:`Stern1994`.
    temperature
        The temperature of the light-sensitive silicon layer.
    shot
        Whether to include shot noise in the result.
    fano
        Whether to include the Fano noise in the result.
    pcc
        Whether to include noise due to partial charge collection in the result.

    Examples
    --------

    Compute the VMR of the signal analytically and compare to a Monte Carlo approximation

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na
        import optika

        # Define the number of experiments to perform
        num_experiments = 1000

        # Define the expected number of photons
        # for each experiment
        photons_expected = 100 * u.photon

        # Define a grid of wavelengths
        wavelength = na.geomspace(10, 10000, axis="wavelength", num=1001) * u.AA

        # Compute the variance-to-mean ratio of the signal analytically
        vmr_signal = optika.sensors.vmr_signal(wavelength)

        # Compute the actual number of electrons measured for each experiment
        signal = optika.sensors.signal(
            photons_expected=photons_expected,
            wavelength=wavelength,
            shape_random=dict(experiment=num_experiments),
        )

        # Plot the variance-to-mean ratio of the result
        # as a function of wavelength.
        fig, ax = plt.subplots(constrained_layout=True)
        na.plt.plot(
            wavelength,
            signal.vmr("experiment"),
            ax=ax,
            label="Monte Carlo",
        );
        na.plt.plot(
            wavelength,
            vmr_signal,
            ax=ax,
            label="analytic"
        );
        ax.set_xscale("log");
        ax.set_yscale("log");
        ax.set_xlabel(f"wavelength ({wavelength.unit:latex_inline})");
        ax.set_ylabel(f"variance-to-mean ratio ({signal.unit:latex_inline})");
        ax.legend();

    Compare the analytic VMR to a Monte Carlo approximation for a sensor with
    a field-free region, where charge diffusion is significant.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import numpy as np
        import astropy.units as u
        import named_arrays as na
        import optika

        # Define the thickness of the light-sensitive substrate
        thickness_substrate = 7 * u.um

        # Define a model of charge diffusion whose depletion region
        # is thinner than the substrate,
        # so that there is a field-free region where charge diffuses
        diffusion = optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=2 * u.um,
        )

        # Define the width of a pixel
        width_pixel = 27 * u.um

        # Define the logical axes of the pixel grid
        axis_xy = ("detector_x", "detector_y")

        # Define the expected number of photons incident on each pixel.
        # The VMR is independent of the illumination level, so a modest
        # number of photons keeps the Monte Carlo inexpensive.
        photons_expected = na.broadcast_to(
            25 * u.photon,
            shape=dict(detector_x=16, detector_y=16),
        )

        # Define a grid of wavelengths
        wavelength = na.geomspace(10, 10000, axis="wavelength", num=101) * u.AA

        # Compute the actual number of electrons measured for each experiment
        signal = optika.sensors.signal(
            photons_expected=photons_expected,
            wavelength=wavelength,
            thickness_substrate=thickness_substrate,
            diffusion=diffusion,
            width_pixel=width_pixel,
            axis_xy=axis_xy,
            wrap=True,
            shape_random=dict(experiment=200),
        )

        # Estimate the VMR of the measured signal by averaging
        # over both experiments and pixels
        vmr_measured = signal.vmr(("experiment",) + axis_xy)

        # Compute the VMR analytically with and without charge diffusion
        vmr_diffusion = optika.sensors.vmr_signal(
            wavelength=wavelength,
            thickness_substrate=thickness_substrate,
            diffusion=diffusion,
            width_pixel=width_pixel,
        )
        vmr_no_diffusion = optika.sensors.vmr_signal(
            wavelength=wavelength,
            thickness_substrate=thickness_substrate,
        )

        # Plot the measured and analytic VMRs as a function of wavelength
        fig, ax = plt.subplots(constrained_layout=True)
        na.plt.scatter(wavelength, vmr_measured, ax=ax, label="Monte Carlo");
        na.plt.plot(wavelength, vmr_diffusion, ax=ax, label="analytic");
        na.plt.plot(wavelength, vmr_no_diffusion, ax=ax, label="analytic (no diffusion)");
        ax.set_xscale("log");
        ax.set_yscale("log");
        ax.set_xlabel(f"wavelength ({wavelength.unit:latex_inline})");
        ax.set_ylabel(f"variance-to-mean ratio ({signal.unit:latex_inline})");
        ax.legend();

    Notes
    -----
    The VMR of the measured electrons is given by

    .. math::

        F(N_e'') = 1 - \overline{\eta} - F(\eta) + \overline{n} \, \overline{\eta} + \overline{\eta} \mathcal{F} + \overline{n} F(\eta) + \mathcal{F} F(\eta)

    where :math:`N_e''` is the number of measured electrons,
    :math:`\overline{\eta}` is the average charge-collection efficiency,
    :math:`\overline{n}` is the average quantum yield,
    and :math:`\mathcal{F}` is the Fano factor.
    The VMR of the charge-collection efficiency (CCE) is

    .. math::

        F(\eta) = \frac{2 e^{-\alpha W}}{\overline{\eta}} \left( \frac{1 - \eta_0}{\alpha W} \right)^2 \bigl( \sinh(\alpha W) - \alpha W \bigr)

    where :math:`\alpha` is the absorption coefficient,
    :math:`W` is the thickness of the implant region,
    and :math:`\eta_0` is the CCE at the back surface.

    The expression for :math:`F(N_e'')` above can be written compactly as

    .. math::
        :label: vmr-compact

        F(N_e'') = 1 + \left( \overline{n} + \mathcal{F} - 1 \right)
            \frac{\left\langle \eta^2(z) \right\rangle}{\left\langle \eta(z) \right\rangle},

    where :math:`\left\langle \cdot \right\rangle` denotes an average over the
    exponentially-distributed absorption depth :math:`z`,
    since :math:`\left\langle \eta^2 \right\rangle / \left\langle \eta \right\rangle
    = \overline{\eta} + F(\eta)`.
    The constant term is the uncorrelated (Poisson) component of the noise,
    and the second term is the photon-correlated component,
    which arises because the :math:`\sim \overline{n}` electrons produced by a
    single photon are measured together in the same pixel.

    Charge diffusion weakens exactly this correlation:
    two electrons produced by the same photon at depth :math:`z`
    land in the same pixel only with probability

    .. math::

        D(z) = d \left( \frac{w(z)}{p_x} \right) d \left( \frac{w(z)}{p_y} \right),

    where :math:`p_x` and :math:`p_y` are the pixel widths,
    :math:`w(z)` is the standard deviation of the
    Gaussian charge diffusion kernel,
    which is :math:`w(z) = z_f \sqrt{1 - z / z_f}` in the field-free region
    for the model of :cite:t:`Janesick2001`,
    :math:`z_f` is the thickness of the field-free region
    (the difference between the substrate thickness and the depletion
    thickness),
    and

    .. math::

        d(\sigma) = \text{erf} \left( \frac{1}{2 \sigma} \right)
            - \frac{2 \sigma}{\sqrt{\pi}} \left( 1 - e^{-1 / 4 \sigma^2} \right)

    is the probability that two electrons displaced independently by
    :math:`\mathcal{N}(0, \sigma^2)` from the same uniformly-distributed
    sub-pixel starting position fall into the same column of pixels.
    In general :math:`D(z)` is given by
    :meth:`optika.sensors.diffusion.AbstractDiffusionModel.probability_same_pixel`
    of `diffusion`.
    Weighting the photon-correlated component of Equation :eq:`vmr-compact`
    by :math:`D(z)` yields the VMR with charge diffusion,

    .. math::
        :label: vmr-diffusion

        F(N_e'') = 1 + \left( \overline{n} + \mathcal{F} - 1 \right)
            \frac{\left\langle D(z) \, \eta^2(z) \right\rangle}{\left\langle \eta(z) \right\rangle}.

    Note that the uncorrelated term is unchanged since diffusion only moves
    electrons between pixels, which preserves Poisson statistics.
    This function evaluates Equation :eq:`vmr-diffusion` by subtracting the
    correction

    .. math::

        F_\text{diffusion} = - \left( \overline{n} + \mathcal{F} - 1 \right)
            \frac{\left\langle \left[ 1 - D(z) \right] \eta^2(z) \right\rangle}{\left\langle \eta(z) \right\rangle}

    from Equation :eq:`vmr-compact`.
    The integrand vanishes where the charge does not spread,
    since :math:`D = 1` there.

    The average has no closed form.
    The obstruction is :math:`D`, which contains
    :math:`\text{erf}(1 / 2 \sigma)` with :math:`\sigma \propto \sqrt{z_f - z}`,
    and squaring it to cover the two axes of the sensor produces a product of
    two error functions integrated against the exponential absorption profile.
    It is therefore evaluated by the same quadrature over depth as the
    averages of the model of diffusion,
    which is described in the notes of
    :class:`optika.sensors.diffusion.AbstractDiffusionModel`,
    so that it is accurate to about one part in :math:`10^6` over the
    optical depths of silicon between 1 and 10000 angstroms.
    The integrand is smooth apart from the point where the implant ends and
    :math:`\eta` saturates, so the quadrature is also split there.

    This result assumes uniform illumination and a periodic pixel grid,
    so it corresponds to ``wrap=True`` in :func:`signal`,
    and is a good approximation away from the edges of a sensor
    with ``wrap=False``.
    """

    _check_diffusion(diffusion, thickness_substrate, width_pixel)

    if thickness_substrate is None:
        thickness_substrate = _thickness_substrate

    if n_substrate is None:
        n_substrate = optika.chemicals.Chemical("Si").n(wavelength)

    direction_substrate = optika.materials.snells_law_scalar(
        cos_incidence=direction,
        index_refraction=n,
        index_refraction_new=n_substrate,
    )

    absorption = absorption_effective(
        wavelength=wavelength,
        n_substrate=n_substrate,
        direction_substrate=direction_substrate,
    )

    return _vmr_signal(
        wavelength=wavelength,
        absorption=absorption,
        thickness_implant=thickness_implant,
        thickness_substrate=thickness_substrate,
        diffusion=diffusion,
        width_pixel=width_pixel,
        cce_backsurface=cce_backsurface,
        temperature=temperature,
        shot=shot,
        fano=fano,
        pcc=pcc,
    )


def _vmr_signal(
    wavelength: u.Quantity | na.AbstractScalar,
    absorption: u.Quantity | na.AbstractScalar,
    thickness_implant: u.Quantity | na.AbstractScalar,
    thickness_substrate: u.Quantity | na.AbstractScalar,
    diffusion: None | AbstractDiffusionModel,
    width_pixel: (
        None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
    ),
    cce_backsurface: u.Quantity | na.AbstractScalar,
    temperature: u.Quantity | na.AbstractScalar,
    shot: bool = True,
    fano: bool = True,
    pcc: bool = True,
) -> na.AbstractScalar:
    """
    The body of :func:`vmr_signal`,
    given the absorption coefficient per unit perpendicular depth.

    Parameters
    ----------
    wavelength
        The vacuum wavelength of the absorbed photons.
    absorption
        The absorption coefficient of the light-sensitive region,
        per unit perpendicular depth.
    thickness_implant
        The thickness of the implant layer.
    thickness_substrate
        The thickness of the entire light-sensitive region of the device.
    diffusion
        A model of the lateral diffusion of charge in the sensor,
        or :obj:`None` if charge does not diffuse.
    width_pixel
        The size of a single pixel on the sensor,
        required if `diffusion` is given.
    cce_backsurface
        The differential charge collection efficiency on the back surface
        of the sensor.
    temperature
        The temperature of the light-sensitive silicon layer.
    shot
        Whether to include shot noise in the result.
    fano
        Whether to include the Fano noise in the result.
    pcc
        Whether to include noise due to partial charge collection in the result.
    """
    iqy = quantum_yield_ideal(
        wavelength=wavelength,
        temperature=temperature,
    )

    cce = charge_collection_efficiency(
        absorption=absorption,
        thickness_implant=thickness_implant,
        cce_backsurface=cce_backsurface,
    )

    F = fano_factor(wavelength, temperature)

    result = 0

    if shot:
        F_shot = iqy * cce

        result = result + F_shot

    if fano:
        F_fano = cce * F

        result = result + F_fano

    if pcc:
        n0 = cce_backsurface
        aW = absorption * thickness_implant
        aW = aW.to(u.dimensionless_unscaled).value

        # the VMR of the CCE divides by the optical depth of the implant
        # layer, and vanishes with it
        nonzero = aW != 0
        aW = np.where(nonzero, aW, 1)
        F_cce = 2 * np.exp(-aW) * np.square((n0 - 1) / aW) * (np.sinh(aW) - aW) / cce
        F_cce = np.where(nonzero, F_cce, 0)

        unit = u.electron / u.photon

        F_pcc = 1 * unit - cce * unit - F_cce * unit + iqy * F_cce + F * F_cce

        result = result + F_pcc

    if _spreads(diffusion, width_pixel):
        n0 = cce_backsurface

        def integrand(depth: u.Quantity | na.AbstractScalar) -> na.AbstractScalar:
            # the differential CCE, which is one at every depth if there is
            # no implant layer
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = depth / thickness_implant
                ratio = ratio.to(u.dimensionless_unscaled).value
                eta = np.minimum(n0 + (1 - n0) * ratio, 1)
            eta = np.where(thickness_implant > 0, eta, 1)
            D = diffusion.probability_same_pixel(
                depth=depth,
                thickness_substrate=thickness_substrate,
                width_pixel=width_pixel,
            )
            return (1 - D) * np.square(eta)

        # The integrand is smooth except where the implant ends and the
        # differential CCE saturates, so the average is split there.
        #
        # The kink is inherited from the piecewise-linear differential CCE of
        # `charge_collection_efficiency`, which follows :cite:t:`Stern1994`.
        # A smooth profile would need no split and half as many nodes, but the
        # piecewise-linear form is kept deliberately so that the fitted implant
        # thickness and back-surface CCE remain comparable with the values
        # published by :cite:t:`Stern1994` and :cite:t:`Boerner2012`.  Do not
        # trade that away for the quadrature.
        integral = diffusion.average_depth(
            function=integrand,
            absorption=absorption,
            thickness_substrate=thickness_substrate,
            depth_break=thickness_implant,
        )

        unit = u.electron / u.photon

        F_diffusion = -(iqy + F - 1 * unit) * integral / cce

        result = result + F_diffusion

    return result * u.photon


def kernel_signal(
    wavelength: u.Quantity | na.ScalarArray,
    *,
    axis_x: str,
    axis_y: str,
    direction: float | na.AbstractScalar = 1,
    n: complex | na.AbstractScalar = 1,
    n_substrate: None | complex | na.AbstractScalar = None,
    thickness_implant: u.Quantity | na.AbstractScalar = _thickness_implant,
    thickness_substrate: None | u.Quantity | na.AbstractScalar = None,
    diffusion: None | AbstractDiffusionModel = None,
    width_pixel: (
        None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
    ) = None,
    cce_backsurface: u.Quantity | na.AbstractScalar = _cce_backsurface,
    temperature: u.Quantity | na.ScalarArray = 300 * u.K,
    num: None | int = None,
) -> na.FunctionArray[na.Cartesian2dVectorArray, na.AbstractScalar]:
    r"""
    The expected number of electrons measured in the pixel a photon is
    absorbed in and in each of the pixels around it, per absorbed photon,
    averaged over the position of the photon within its pixel and over the
    depth at which it is absorbed.

    This is the kernel the ``"expected"`` method of :func:`signal` spreads the
    photons absorbed in each pixel with,
    and the mean of the electrons the ``"monte-carlo"`` method measures
    around each one.
    Its sum is the expected number of electrons measured per absorbed photon,
    the quantum yield times the charge collection efficiency,
    except for the electrons which land beyond the kernel.

    Parameters
    ----------
    wavelength
        The vacuum wavelength of the absorbed photons.
    axis_x
        The name of the horizontal axis of the kernel.
    axis_y
        The name of the vertical axis of the kernel.
    direction
        The cosine of the incidence angle.
    n
        The complex index of refraction of the ambient medium.
    n_substrate
        The complex index of refraction of the light-sensitive material.
        If :obj:`None` (the default), the result of
        :meth:`optika.chemicals.Chemical.n` for silicon will be used.
    thickness_implant
        The thickness of the implant layer.
        Default is the value given in :cite:t:`Stern1994`.
    thickness_substrate
        The thickness of the entire light-sensitive region of the device.
        Required if `diffusion` is given, since the thickness of the
        field-free region, and so how far the charge spreads, depends on it.
        Otherwise, if :obj:`None` (the default), the value given in
        :cite:t:`Stern1994` is used.
    diffusion
        A model of the lateral diffusion of charge in the sensor.
        If :obj:`None` (the default), charge does not diffuse,
        so all of it is measured in the pixel the photon was absorbed in.
    width_pixel
        The size of a single pixel on the sensor.
        Only used, and then required, if `diffusion` is given.
        A scalar gives square pixels; a
        :class:`named_arrays.AbstractCartesian2dVectorArray`
        gives rectangular pixels.
        A pixel of zero width turns off the effect of diffusion.
    cce_backsurface
        The differential charge collection efficiency on the back surface
        of the sensor.
        Default is the value given in :cite:t:`Stern1994`.
    temperature
        The temperature of the light-sensitive silicon layer.
    num
        The number of pixels along each axis of the kernel,
        which must be odd so that the kernel is centered on the pixel the
        photon was absorbed in.
        If :obj:`None` (the default), the kernel is made just large enough
        to leave out no more than one part in a million of the charge
        created at any depth, or is a single pixel if charge does not
        diffuse,
        and a :class:`ValueError` is raised if that takes more than 101
        pixels, which usually means that a width is in the wrong unit.

    Examples
    --------

    Plot the middle row of the kernel of an e2v CCD97 with 16-micron pixels
    for photons of two wavelengths, one absorbed near the back surface and one
    absorbed throughout the substrate.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na
        import optika

        # Define the light-sensitive material of the sensor
        material = optika.sensors.materials.e2v_ccd97()

        # Define the wavelengths of the incident photons
        wavelength = na.ScalarArray([304, 6000] * u.AA, axes="wavelength")

        # Compute the kernel for each wavelength
        kernel = optika.sensors.kernel_signal(
            wavelength=wavelength,
            axis_x="x",
            axis_y="y",
            thickness_implant=material.thickness_implant,
            thickness_substrate=material.thickness_substrate,
            diffusion=material.diffusion,
            width_pixel=16 * u.um,
            cce_backsurface=material.cce_backsurface,
        )

        # Select the middle row of the kernel
        row = kernel.outputs[dict(y=kernel.outputs.shape["y"] // 2)]

        # Plot the middle row of the kernel for each wavelength
        fig, ax = plt.subplots(constrained_layout=True)
        na.plt.plot(
            kernel.inputs.x,
            row.to(u.electron / u.photon).value,
            axis="x",
            ax=ax,
            label=wavelength.to_string_array(),
        );
        ax.set_yscale("log");
        ax.set_xlabel("pixel offset");
        ax.set_ylabel("electrons per photon");
        ax.legend();

    The sum of the kernel is the expected number of electrons measured per
    absorbed photon,

    .. jupyter-execute::

        kernel.outputs.sum(("x", "y"))

    Notes
    -----

    A photon absorbed at a depth :math:`z` creates :math:`\overline{n}`
    electrons on average, where :math:`\overline{n}` is the quantum yield,
    of which a fraction :math:`\eta(z)` survive the implant layer,
    where :math:`\eta` is the differential charge collection efficiency of
    :func:`charge_collection_efficiency`.
    The survivors are collected in the pixel :math:`k` pixels from the one the
    photon was absorbed in with probability :math:`K_k(z)`,
    the kernel of
    :meth:`optika.sensors.diffusion.AbstractDiffusionModel.kernel`
    of `diffusion` at that depth.
    The kernel of the signal is then

    .. math::

        \mathcal{K}_k = \overline{n} \left\langle \eta(z) \, K_k(z) \right\rangle,

    where :math:`\left\langle \cdot \right\rangle` is the average over the
    depth at which photons are absorbed in the light-sensitive region,
    :meth:`optika.sensors.diffusion.AbstractDiffusionModel.average_depth`.
    The integrand has a kink where the implant ends, so the average is split
    there, as in :func:`vmr_signal`.

    Since the average is over the photons absorbed in the light-sensitive
    region, as in the Monte Carlo simulation of :func:`electrons_measured`,
    the sum of the kernel with `diffusion` differs from the result of
    :func:`charge_collection_efficiency`, which assumes a substrate of
    infinite thickness, for photons which the substrate absorbs weakly.
    For a substrate 14 microns thick the difference is less than one part in
    :math:`10^7` between 20 and 5000 angstroms,
    and grows to a few tenths of a percent at 1 angstrom and at 1 micron.
    """
    _check_diffusion(diffusion, thickness_substrate, width_pixel)

    if thickness_substrate is None:
        thickness_substrate = _thickness_substrate

    if n_substrate is None:
        n_substrate = optika.chemicals.Chemical("Si").n(wavelength)

    direction_substrate = optika.materials.snells_law_scalar(
        cos_incidence=direction,
        index_refraction=n,
        index_refraction_new=n_substrate,
    )

    absorption = absorption_effective(
        wavelength=wavelength,
        n_substrate=n_substrate,
        direction_substrate=direction_substrate,
    )

    return _kernel_signal(
        wavelength=wavelength,
        absorption=absorption,
        thickness_implant=thickness_implant,
        thickness_substrate=thickness_substrate,
        diffusion=diffusion,
        width_pixel=width_pixel,
        cce_backsurface=cce_backsurface,
        temperature=temperature,
        axis_x=axis_x,
        axis_y=axis_y,
        num=num,
    )


def _kernel_signal(
    wavelength: u.Quantity | na.AbstractScalar,
    absorption: u.Quantity | na.AbstractScalar,
    thickness_implant: u.Quantity | na.AbstractScalar,
    thickness_substrate: u.Quantity | na.AbstractScalar,
    diffusion: None | AbstractDiffusionModel,
    width_pixel: (
        None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
    ),
    cce_backsurface: u.Quantity | na.AbstractScalar,
    temperature: u.Quantity | na.AbstractScalar,
    axis_x: str,
    axis_y: str,
    num: None | int = None,
) -> na.FunctionArray[na.Cartesian2dVectorArray, na.AbstractScalar]:
    """
    The body of :func:`kernel_signal`,
    given the absorption coefficient per unit perpendicular depth.

    Parameters
    ----------
    wavelength
        The vacuum wavelength of the absorbed photons.
    absorption
        The absorption coefficient of the light-sensitive region,
        per unit perpendicular depth.
    thickness_implant
        The thickness of the implant layer.
    thickness_substrate
        The thickness of the entire light-sensitive region of the device.
    diffusion
        A model of the lateral diffusion of charge in the sensor,
        or :obj:`None` if charge does not diffuse.
    width_pixel
        The size of a single pixel on the sensor,
        required if `diffusion` is given.
    cce_backsurface
        The differential charge collection efficiency on the back surface
        of the sensor.
    temperature
        The temperature of the light-sensitive silicon layer.
    axis_x
        The name of the horizontal axis of the kernel.
    axis_y
        The name of the vertical axis of the kernel.
    num
        The number of pixels along each axis of the kernel,
        or :obj:`None` for the default of :func:`kernel_signal`.
    """
    iqy = quantum_yield_ideal(
        wavelength=wavelength,
        temperature=temperature,
    )

    if not _spreads(diffusion, width_pixel):
        num = 1 if num is None else _check_num(num)
        inputs = _indices_kernel(num, axis_x, axis_y)
        cce = charge_collection_efficiency(
            absorption=absorption,
            thickness_implant=thickness_implant,
            cce_backsurface=cce_backsurface,
        )
        center = (inputs.x == 0) & (inputs.y == 0)
        return na.FunctionArray(
            inputs=inputs,
            outputs=iqy * cce * center,
        )

    num = diffusion._num_kernel(num, thickness_substrate, width_pixel)

    collection = _kernel_collection(
        absorption=absorption,
        thickness_implant=thickness_implant,
        thickness_substrate=thickness_substrate,
        diffusion=diffusion,
        width_pixel=width_pixel,
        cce_backsurface=cce_backsurface,
        axis_x=axis_x,
        axis_y=axis_y,
        num=num,
    )

    return na.FunctionArray(
        inputs=_indices_kernel(num, axis_x, axis_y),
        outputs=iqy * collection,
    )


def _kernel_collection(
    absorption: u.Quantity | na.AbstractScalar,
    thickness_implant: u.Quantity | na.AbstractScalar,
    thickness_substrate: u.Quantity | na.AbstractScalar,
    diffusion: AbstractDiffusionModel,
    width_pixel: u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray,
    cce_backsurface: u.Quantity | na.AbstractScalar,
    axis_x: str,
    axis_y: str,
    num: int,
) -> na.AbstractScalar:
    """
    The fraction of the electrons created by an absorbed photon which is
    collected by the pixel it is absorbed in and by each of the pixels
    around it: the kernel of :func:`kernel_signal` without the quantum yield.

    It depends on the wavelength of the photon and on its angle of incidence
    only through the absorption coefficient.

    Parameters
    ----------
    absorption
        The absorption coefficient of the light-sensitive region,
        per unit perpendicular depth.
    thickness_implant
        The thickness of the implant layer.
    thickness_substrate
        The thickness of the entire light-sensitive region of the device.
    diffusion
        A model of the lateral diffusion of charge in the sensor.
    width_pixel
        The size of a single pixel on the sensor.
    cce_backsurface
        The differential charge collection efficiency on the back surface
        of the sensor.
    axis_x
        The name of the horizontal axis of the kernel.
    axis_y
        The name of the vertical axis of the kernel.
    num
        The number of pixels along each axis of the kernel.
    """

    def integrand(depth: u.Quantity | na.AbstractScalar) -> na.AbstractScalar:
        eta = _cce_differential(
            depth=depth,
            thickness_implant=thickness_implant,
            cce_backsurface=cce_backsurface,
        )
        kernel = diffusion.kernel(
            depth=depth,
            thickness_substrate=thickness_substrate,
            width_pixel=width_pixel,
            axis_x=axis_x,
            axis_y=axis_y,
            num=num,
        )
        return eta * kernel.outputs

    # The integrand has a kink where the implant ends and the differential
    # CCE saturates, so the average is split there, as in `vmr_signal`.
    return diffusion.average_depth(
        function=integrand,
        absorption=absorption,
        thickness_substrate=thickness_substrate,
        depth_break=thickness_implant,
    )


def _mtf_signal(
    frequency: na.AbstractCartesian2dVectorArray,
    absorption: u.Quantity | na.AbstractScalar,
    thickness_implant: u.Quantity | na.AbstractScalar,
    thickness_substrate: u.Quantity | na.AbstractScalar,
    diffusion: None | AbstractDiffusionModel,
    cce_backsurface: u.Quantity | na.AbstractScalar,
) -> na.AbstractScalar:
    r"""
    The modulation transfer function of the kernel of :func:`kernel_signal`
    before the pixels integrate it.

    The kernel of the signal weights the charge cloud created at each depth
    :math:`z` by the fraction :math:`\eta(z)` of it which survives the
    implant layer, so its transform, normalized to one at zero frequency, is

    .. math::

        \frac{\left\langle \eta(z) \, M(z, f) \right\rangle}
        {\left\langle \eta(z) \right\rangle},

    where :math:`M(z, f)` is the
    :meth:`~optika.sensors.diffusion.AbstractDiffusionModel.mtf`
    of `diffusion` at that depth, and the averages are split where the
    implant ends, as in :func:`kernel_signal`.

    Parameters
    ----------
    frequency
        The spatial frequencies along each axis, in cycles per unit length.
    absorption
        The absorption coefficient of the light-sensitive region,
        per unit perpendicular depth.
    thickness_implant
        The thickness of the implant layer.
    thickness_substrate
        The thickness of the entire light-sensitive region of the device.
    diffusion
        A model of the lateral diffusion of charge in the sensor,
        or :obj:`None` if charge does not diffuse.
    cce_backsurface
        The differential charge collection efficiency on the back surface
        of the sensor.
    """
    if diffusion is None:
        shape = na.shape_broadcasted(frequency, absorption)
        return na.broadcast_to(na.ScalarArray(1.0), shape)

    def eta(depth: u.Quantity | na.AbstractScalar) -> na.AbstractScalar:
        return _cce_differential(
            depth=depth,
            thickness_implant=thickness_implant,
            cce_backsurface=cce_backsurface,
        )

    def integrand(depth: u.Quantity | na.AbstractScalar) -> na.AbstractScalar:
        mtf = diffusion.mtf(depth, thickness_substrate, frequency)
        return eta(depth) * mtf

    kwargs = dict(
        absorption=absorption,
        thickness_substrate=thickness_substrate,
        depth_break=thickness_implant,
    )
    return diffusion.average_depth(integrand, **kwargs) / diffusion.average_depth(
        eta, **kwargs
    )


def covariance_signal(
    wavelength: u.Quantity | na.ScalarArray,
    *,
    axis_x: str,
    axis_y: str,
    direction: float | na.AbstractScalar = 1,
    n: complex | na.AbstractScalar = 1,
    n_substrate: None | complex | na.AbstractScalar = None,
    thickness_implant: u.Quantity | na.AbstractScalar = _thickness_implant,
    thickness_substrate: None | u.Quantity | na.AbstractScalar = None,
    diffusion: None | AbstractDiffusionModel = None,
    width_pixel: (
        None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
    ) = None,
    cce_backsurface: u.Quantity | na.AbstractScalar = _cce_backsurface,
    temperature: u.Quantity | na.ScalarArray = 300 * u.K,
    num: None | int = None,
) -> na.FunctionArray[na.Cartesian2dVectorArray, na.AbstractScalar]:
    r"""
    The covariance between the electrons measured in a pixel and in each of
    the pixels around it under uniform illumination, per absorbed photon.

    Charge diffusion spreads the electrons of each photon over several pixels,
    which correlates the noise of neighboring pixels.
    Under uniform illumination the covariance depends only on the offset
    between the two pixels, and it is proportional to the number of photons
    absorbed in each pixel.
    The center of the result is the variance of a single pixel,
    the result of :func:`vmr_signal` times the expected number of electrons
    measured per absorbed photon,
    and its sum is the variance without diffusion, since diffusion moves
    variance between pixels without creating or destroying any,
    except for the variance which lands beyond the kernel.
    Dividing the result by its center gives the correlation coefficient of
    the noise of two pixels.

    Parameters
    ----------
    wavelength
        The vacuum wavelength of the absorbed photons.
    axis_x
        The name of the horizontal axis of the kernel.
    axis_y
        The name of the vertical axis of the kernel.
    direction
        The cosine of the incidence angle.
    n
        The complex index of refraction of the ambient medium.
    n_substrate
        The complex index of refraction of the light-sensitive material.
        If :obj:`None` (the default), the result of
        :meth:`optika.chemicals.Chemical.n` for silicon will be used.
    thickness_implant
        The thickness of the implant layer.
        Default is the value given in :cite:t:`Stern1994`.
    thickness_substrate
        The thickness of the entire light-sensitive region of the device.
        Required if `diffusion` is given, since the thickness of the
        field-free region, and so how far the charge spreads, depends on it.
        Otherwise, if :obj:`None` (the default), the value given in
        :cite:t:`Stern1994` is used.
    diffusion
        A model of the lateral diffusion of charge in the sensor.
        If :obj:`None` (the default), charge does not diffuse,
        so the noise of different pixels is not correlated.
    width_pixel
        The size of a single pixel on the sensor.
        Only used, and then required, if `diffusion` is given.
        A scalar gives square pixels; a
        :class:`named_arrays.AbstractCartesian2dVectorArray`
        gives rectangular pixels.
        A pixel of zero width turns off the effect of diffusion.
    cce_backsurface
        The differential charge collection efficiency on the back surface
        of the sensor.
        Default is the value given in :cite:t:`Stern1994`.
    temperature
        The temperature of the light-sensitive silicon layer.
    num
        The number of pixels along each axis of the kernel,
        which must be odd so that the kernel is centered on zero offset.
        If :obj:`None` (the default), the kernel is made just large enough
        to leave out no more than one part in a million of the pairs of
        electrons created at any depth, or is a single pixel if charge does
        not diffuse,
        and a :class:`ValueError` is raised if that takes more than 101
        pixels, which usually means that a width is in the wrong unit.

    Examples
    --------

    Plot the correlation coefficient between the noise of a pixel and its
    neighbors for an e2v CCD97 with 16-micron pixels
    and photons of 304 angstroms.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na
        import optika

        # Define the light-sensitive material of the sensor
        material = optika.sensors.materials.e2v_ccd97()

        # Compute the covariance between the central pixel and its neighbors
        covariance = optika.sensors.covariance_signal(
            wavelength=304 * u.AA,
            axis_x="x",
            axis_y="y",
            thickness_implant=material.thickness_implant,
            thickness_substrate=material.thickness_substrate,
            diffusion=material.diffusion,
            width_pixel=16 * u.um,
            cce_backsurface=material.cce_backsurface,
            num=3,
        )

        # Divide by the variance of a single pixel
        variance = covariance.outputs[dict(x=1, y=1)]
        correlation = (covariance.outputs / variance).to(u.dimensionless_unscaled)

        # Plot the correlation coefficients
        fig, ax = plt.subplots(figsize=(3, 3), constrained_layout=True)
        na.plt.pcolormesh(
            covariance.inputs.x,
            covariance.inputs.y,
            C=correlation.value,
            facecolors="None",
            edgecolors="black",
        )
        na.plt.text(
            x=covariance.inputs.x,
            y=covariance.inputs.y,
            s=correlation.value.to_string_array(format_value="%.3f"),
            color="black",
            ha="center",
            va="center",
        )
        ax.set_xlabel("pixel offset $x$");
        ax.set_ylabel("pixel offset $y$");
        ax.set_aspect("equal");
        ax.set_xticks([-1, 0, 1]);
        ax.set_yticks([-1, 0, 1]);

    Notes
    -----

    Under uniform illumination the number of photons absorbed in each pixel is
    Poisson distributed with mean :math:`\lambda`,
    so the covariance between the electrons :math:`X_j` and :math:`X_k`
    measured in pixels :math:`j` and :math:`k` is :math:`\lambda` times the
    expected value of :math:`X_j X_k` for a single photon,
    summed over the pixels it could be absorbed in.

    A photon absorbed at a depth :math:`z` creates :math:`n` electrons,
    with mean :math:`\overline{n}` and Fano factor :math:`\mathcal{F}`.
    Each survives the implant layer with probability :math:`\eta(z)`,
    the differential charge collection efficiency of
    :func:`charge_collection_efficiency`,
    and each survivor is collected in pixel :math:`j` with probability
    :math:`q_j`, independently of the others.
    So the :math:`m` survivors deliver

    .. math::

        E[X_j X_k] = E[m] \, q_j \, \delta_{jk} + E[m (m - 1)] \, q_j q_k,

    where :math:`E[m] = \overline{n} \eta`
    and :math:`E[m (m - 1)] = \overline{n} (\overline{n} + \mathcal{F} - 1) \eta^2`.
    Summing over the pixel the photon is absorbed in,
    and averaging over its position within that pixel and over the depth at
    which it is absorbed,
    gives the covariance per absorbed photon between pixels :math:`\Delta`
    apart,

    .. math::

        C_\Delta = \overline{n} \left\langle \eta(z) \right\rangle \delta_{\Delta 0}
            + \overline{n} (\overline{n} + \mathcal{F} - 1)
            \left\langle P_\Delta(z) \, \eta^2(z) \right\rangle,

    where :math:`P_\Delta(z)` is the probability that two electrons created at
    depth :math:`z` are collected :math:`\Delta` pixels apart,
    :meth:`optika.sensors.diffusion.AbstractDiffusionModel.kernel_pair`,
    and :math:`\langle \cdot \rangle` is the average over the depth at which
    photons are absorbed in the light-sensitive region,
    :meth:`optika.sensors.diffusion.AbstractDiffusionModel.average_depth`.
    :math:`P_0` is the probability that the two electrons share a pixel,
    so the center of :math:`C_\Delta` is the result of :func:`vmr_signal`
    times :math:`\overline{n} \langle \eta \rangle`,
    and since :math:`P_\Delta` sums to one,
    the sum of :math:`C_\Delta` is the variance without diffusion.

    :func:`vmr_signal` evaluates the variance without diffusion in closed
    form for a substrate of infinite thickness,
    so to keep both of these exact, this function evaluates

    .. math::

        C_\Delta = \sigma_0^2 \, \delta_{\Delta 0}
            + \overline{n} (\overline{n} + \mathcal{F} - 1)
            \left\langle \left[ P_\Delta(z) - \delta_{\Delta 0} \right] \eta^2(z) \right\rangle,

    where :math:`\sigma_0^2` is the variance per absorbed photon without
    diffusion,
    the result of :func:`vmr_signal` without diffusion times
    the quantum yield and the result of :func:`charge_collection_efficiency`.
    The second term only moves variance between pixels, and its sum is zero.
    Its integrand has a kink where the implant ends, so the average is split
    there, as in :func:`vmr_signal`.

    Under illumination which is not uniform, the covariance also depends on
    where the two pixels are, and it is not given by this function.
    """
    _check_diffusion(diffusion, thickness_substrate, width_pixel)

    if thickness_substrate is None:
        thickness_substrate = _thickness_substrate

    if n_substrate is None:
        n_substrate = optika.chemicals.Chemical("Si").n(wavelength)

    direction_substrate = optika.materials.snells_law_scalar(
        cos_incidence=direction,
        index_refraction=n,
        index_refraction_new=n_substrate,
    )

    absorption = absorption_effective(
        wavelength=wavelength,
        n_substrate=n_substrate,
        direction_substrate=direction_substrate,
    )

    return _covariance_signal(
        wavelength=wavelength,
        absorption=absorption,
        thickness_implant=thickness_implant,
        thickness_substrate=thickness_substrate,
        diffusion=diffusion,
        width_pixel=width_pixel,
        cce_backsurface=cce_backsurface,
        temperature=temperature,
        axis_x=axis_x,
        axis_y=axis_y,
        num=num,
    )


def _covariance_signal(
    wavelength: u.Quantity | na.AbstractScalar,
    absorption: u.Quantity | na.AbstractScalar,
    thickness_implant: u.Quantity | na.AbstractScalar,
    thickness_substrate: u.Quantity | na.AbstractScalar,
    diffusion: None | AbstractDiffusionModel,
    width_pixel: (
        None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
    ),
    cce_backsurface: u.Quantity | na.AbstractScalar,
    temperature: u.Quantity | na.AbstractScalar,
    axis_x: str,
    axis_y: str,
    num: None | int = None,
) -> na.FunctionArray[na.Cartesian2dVectorArray, na.AbstractScalar]:
    """
    The body of :func:`covariance_signal`,
    given the absorption coefficient per unit perpendicular depth.

    Parameters
    ----------
    wavelength
        The vacuum wavelength of the absorbed photons.
    absorption
        The absorption coefficient of the light-sensitive region,
        per unit perpendicular depth.
    thickness_implant
        The thickness of the implant layer.
    thickness_substrate
        The thickness of the entire light-sensitive region of the device.
    diffusion
        A model of the lateral diffusion of charge in the sensor,
        or :obj:`None` if charge does not diffuse.
    width_pixel
        The size of a single pixel on the sensor,
        required if `diffusion` is given.
    cce_backsurface
        The differential charge collection efficiency on the back surface
        of the sensor.
    temperature
        The temperature of the light-sensitive silicon layer.
    axis_x
        The name of the horizontal axis of the kernel.
    axis_y
        The name of the vertical axis of the kernel.
    num
        The number of pixels along each axis of the kernel,
        or :obj:`None` for the default of :func:`covariance_signal`.
    """
    vmr = _vmr_signal(
        wavelength=wavelength,
        absorption=absorption,
        thickness_implant=thickness_implant,
        thickness_substrate=thickness_substrate,
        diffusion=None,
        width_pixel=None,
        cce_backsurface=cce_backsurface,
        temperature=temperature,
    )

    iqy = quantum_yield_ideal(
        wavelength=wavelength,
        temperature=temperature,
    )

    cce = charge_collection_efficiency(
        absorption=absorption,
        thickness_implant=thickness_implant,
        cce_backsurface=cce_backsurface,
    )

    # the variance of a pixel without diffusion, per absorbed photon
    variance = vmr * iqy * cce

    if not _spreads(diffusion, width_pixel):
        num = 1 if num is None else _check_num(num)
        inputs = _indices_kernel(num, axis_x, axis_y)
        center = (inputs.x == 0) & (inputs.y == 0)
        return na.FunctionArray(
            inputs=inputs,
            outputs=variance * center,
        )

    num = diffusion._num_kernel(num, thickness_substrate, width_pixel, pair=True)
    inputs = _indices_kernel(num, axis_x, axis_y)
    center = (inputs.x == 0) & (inputs.y == 0)

    def integrand(depth: u.Quantity | na.AbstractScalar) -> na.AbstractScalar:
        eta = _cce_differential(
            depth=depth,
            thickness_implant=thickness_implant,
            cce_backsurface=cce_backsurface,
        )
        pair = diffusion.kernel_pair(
            depth=depth,
            thickness_substrate=thickness_substrate,
            width_pixel=width_pixel,
            axis_x=axis_x,
            axis_y=axis_y,
            num=num,
        )
        return np.square(eta) * (pair.outputs - center)

    # the variance diffusion moves from the center to the other pixels
    moved = diffusion.average_depth(
        function=integrand,
        absorption=absorption,
        thickness_substrate=thickness_substrate,
        depth_break=thickness_implant,
    )

    F = fano_factor(wavelength, temperature)
    unit = u.electron / u.photon

    return na.FunctionArray(
        inputs=inputs,
        outputs=variance * center + iqy * (iqy + F - 1 * unit) * moved * u.photon,
    )


def _cce_differential(
    depth: u.Quantity | na.AbstractScalar,
    thickness_implant: u.Quantity | na.AbstractScalar,
    cce_backsurface: u.Quantity | na.AbstractScalar,
) -> na.AbstractScalar:
    """
    The differential charge collection efficiency,
    the fraction of the electrons created at a given depth which survive the
    implant layer, as in :func:`charge_collection_efficiency`.

    It rises linearly from `cce_backsurface` on the back surface to one
    where the implant layer ends, and is one everywhere if there is no
    implant layer.

    Parameters
    ----------
    depth
        The distance from the back surface of the sensor at which the
        electrons were created.
    thickness_implant
        The thickness of the implant layer.
    cce_backsurface
        The differential charge collection efficiency on the back surface
        of the sensor.
    """
    n0 = cce_backsurface
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (depth / thickness_implant).to(u.dimensionless_unscaled).value
        result = np.minimum(n0 + (1 - n0) * ratio, 1)
    # without an implant layer, every depth is past it
    return np.where(thickness_implant > 0, result, 1)


_optical_depth_gain_min = 1e-7
"""
The smallest optical depth of the light-sensitive region at which
:func:`_gain` evaluates the average over depth of the differential charge
collection efficiency, and :func:`_spread` the kernel which sums to it.
"""


def _gain(
    wavelength: u.Quantity | na.AbstractScalar,
    absorption: u.Quantity | na.AbstractScalar,
    thickness_implant: u.Quantity | na.AbstractScalar,
    thickness_substrate: u.Quantity | na.AbstractScalar,
    diffusion: None | AbstractDiffusionModel,
    width_pixel: (
        None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
    ),
    cce_backsurface: u.Quantity | na.AbstractScalar,
    temperature: u.Quantity | na.AbstractScalar,
) -> na.AbstractScalar:
    r"""
    The expected number of electrons measured per absorbed photon,
    the sum of the kernel of :func:`kernel_signal`.

    If charge does not diffuse between pixels, this is the quantum yield
    times the result of :func:`charge_collection_efficiency`,
    which is for a light-sensitive region of unlimited thickness.

    If it does, the differential charge collection efficiency of that
    function, :math:`\eta(z)`, is averaged over the depths at which photons
    are absorbed within the light-sensitive region instead, as the kernel is:

    .. math::

        \bar{\eta} = 1 - (1 - \eta_0) \frac{
            1 - e^{-x} - \left[ 1 - (1 + x) e^{-x} \right] / \alpha W
        }{
            1 - e^{-\alpha T}
        },
        \qquad x = \alpha \min(W, T),

    where :math:`\alpha` is the absorption coefficient,
    :math:`W` is the thickness of the implant,
    :math:`T` is the thickness of the light-sensitive region,
    and :math:`\eta_0` is the differential charge collection efficiency on
    the back surface.

    This expression loses precision as the optical depth :math:`\alpha T`
    vanishes, where the average has all but reached its limit for photons
    absorbed uniformly in depth, which it differs from by less than a quarter
    of the optical depth.
    So it is evaluated at an optical depth of no less than
    :obj:`_optical_depth_gain_min`.

    A sensor without an implant, :math:`W = 0`, collects all of the charge.

    Parameters
    ----------
    wavelength
        The vacuum wavelength of the absorbed photons.
    absorption
        The absorption coefficient of the light-sensitive region,
        per unit perpendicular depth.
    thickness_implant
        The thickness of the implant layer.
    thickness_substrate
        The thickness of the entire light-sensitive region of the device.
    diffusion
        A model of the lateral diffusion of charge in the sensor,
        or :obj:`None` if charge does not diffuse.
    width_pixel
        The size of a single pixel on the sensor,
        or :obj:`None` if the sensor is not resolved into pixels.
    cce_backsurface
        The differential charge collection efficiency on the back surface
        of the sensor.
    temperature
        The temperature of the light-sensitive silicon layer.
    """
    iqy = quantum_yield_ideal(
        wavelength=wavelength,
        temperature=temperature,
    )

    if not _spreads(diffusion, width_pixel):
        cce = charge_collection_efficiency(
            absorption=absorption,
            thickness_implant=thickness_implant,
            cce_backsurface=cce_backsurface,
        )
        return iqy * cce

    absorption = np.maximum(
        absorption,
        _optical_depth_gain_min / thickness_substrate,
    )
    depth = np.minimum(thickness_implant, thickness_substrate)
    x = (absorption * depth).to(u.dimensionless_unscaled).value
    aW = (absorption * thickness_implant).to(u.dimensionless_unscaled).value
    aT = (absorption * thickness_substrate).to(u.dimensionless_unscaled).value

    # without an implant the term in brackets is zero, as is `x`
    lost = (np.expm1(-x) + x * np.exp(-x)) / np.where(aW > 0, aW, 1)
    lost = (1 - cce_backsurface) * (lost - np.expm1(-x)) / -np.expm1(-aT)

    return iqy * (1 - lost)


_num_interpolation_kernel = 9
"""
The number of evenly spaced nodes the kernel of :func:`_kernel_collection` is
first interpolated between when the absorption coefficient varies from pixel
to pixel, see :func:`_interpolate_kernel`.
"""

_num_interpolation_kernel_max = 2**13 + 1
"""The most nodes that :func:`_interpolate_kernel` interpolates between."""

_tolerance_interpolation_kernel = 1e-6
"""
The largest error of the interpolated kernel of :func:`_kernel_collection`,
relative to the largest value of the kernel, see :func:`_interpolate_kernel`.
"""

_size_kernel_max = 2**17
"""
The most elements of the kernel of :func:`_kernel_collection` that
:func:`_interpolate_kernel` evaluates at once after its first evaluation,
unless a single node has more.
The average over depth holds each of them at every one of its nodes.
"""


def _interpolate_kernel(
    kernel: Callable[[na.AbstractScalar], na.AbstractScalar],
    axis_kernel: tuple[str, str],
) -> na.AbstractScalar:
    """
    A kernel at nodes evenly spaced along :obj:`_axis_interpolation`,
    close enough together that interpolating linearly between them gives the
    kernel to within :obj:`_tolerance_interpolation_kernel` of its largest
    value.

    Interpolating linearly between nodes is off by at most an eighth of the
    second difference of the values at the nodes,
    so the kernel is first evaluated at :obj:`_num_interpolation_kernel`
    nodes, and while that estimate of the error is above the tolerance for
    any element, it is evaluated again at more nodes.
    The estimate falls as the square of the spacing of the nodes,
    so the number of intervals between the nodes is multiplied by the square
    root of the estimate relative to the tolerance, and by a tenth more,
    which usually leaves a single further evaluation.
    The table never has more than :obj:`_num_interpolation_kernel_max` nodes.

    Every element of the kernel has the same nodes,
    so the further evaluations are made a few nodes at a time,
    of no more than :obj:`_size_kernel_max` elements together.
    An element which is not finite, such as one of a kernel for an absorption
    coefficient which is not a number, does not count toward the estimate.

    Parameters
    ----------
    kernel
        A function which evaluates the kernel at the given fractions of the
        way from the first node, at zero, to the last, at one.
        The fractions vary along :obj:`_axis_interpolation`.
    axis_kernel
        The two logical axes of the kernel.
    """
    axis = _axis_interpolation
    num = step = _num_interpolation_kernel

    while True:
        fraction = na.linspace(0, 1, axis=axis, num=num)
        table = na.concatenate(
            [
                kernel(fraction[{axis: slice(start, start + step)}])
                for start in range(0, num, step)
            ],
            axis=axis,
        )

        bend = table[{axis: slice(2, None)}] + table[{axis: slice(None, -2)}]
        bend = np.abs(bend - 2 * table[{axis: slice(1, -1)}])

        # the largest value of the kernel of each element
        peak = np.abs(table).max((axis,) + axis_kernel)

        error = bend / (8 * _tolerance_interpolation_kernel * peak)
        error = np.where(np.isfinite(error), error, 0)
        error = max(
            float(na.as_named_array(function(error)).max().ndarray)
            for function in (na.nominal, optika._util._distribution)
        )

        if error <= 1 or num >= _num_interpolation_kernel_max:
            return table

        size_node = optika._util._distribution(table).size // num
        step = max(1, _size_kernel_max // size_node)

        num = math.ceil(1.1 * (num - 1) * math.sqrt(error)) + 1
        num = min(num, _num_interpolation_kernel_max)


def _spread(
    values: na.AbstractScalar,
    wavelength: u.Quantity | na.AbstractScalar,
    absorption: u.Quantity | na.AbstractScalar,
    thickness_implant: u.Quantity | na.AbstractScalar,
    thickness_substrate: u.Quantity | na.AbstractScalar,
    diffusion: None | AbstractDiffusionModel,
    width_pixel: (
        None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
    ),
    cce_backsurface: u.Quantity | na.AbstractScalar,
    temperature: u.Quantity | na.AbstractScalar,
    axis_xy: None | tuple[str, str],
    wrap: bool,
    transpose: bool,
) -> na.AbstractScalar:
    """
    The expected electrons measured in each pixel of a grid,
    given the photons absorbed in each pixel, or the transpose of this map.

    If charge does not diffuse between pixels, each pixel keeps the electrons
    of its own photons, and the map multiplies each value by the result of
    :func:`_gain`, as its transpose does.

    Otherwise the electrons of each photon are spread with the kernel of
    :func:`kernel_signal`, which is the quantum yield of the photon times the
    kernel of :func:`_kernel_collection` for its absorption coefficient.
    So the quantum yield multiplies the photons in each pixel,
    and the kernel of each pixel is the one for the absorption coefficient of
    the photons absorbed in it.
    Computing a kernel for every pixel would cost as much as the number of
    pixels in the kernel times the number of nodes of the average over depth,
    so if the absorption coefficient varies along the axes of the pixel grid,
    as it does when the angle of incidence or the wavelength varies across the
    sensor,
    the kernel is instead computed at nodes evenly spaced in the logarithm of
    the absorption coefficient, placed by :func:`_interpolate_kernel`,
    and interpolated linearly in that logarithm for each pixel.

    The kernel is evaluated at an optical depth of the light-sensitive region
    of no less than :obj:`_optical_depth_gain_min`, as :func:`_gain` is,
    where it has all but reached its limit for photons absorbed uniformly in
    depth, so that a pixel which absorbs nothing does not stretch the nodes
    over absorption coefficients at which the kernel no longer changes.
    A pixel whose absorption coefficient is not finite, such as one whose
    angle of incidence is not a number, has no kernel:
    the electrons it spreads over the pixels around it are not a number,
    as is what the transpose collects in it,
    and it takes no part in placing the nodes.

    Values which lack an axis of the pixel grid, as the absorption coefficient
    does, are the same in every pixel along it, without end.
    Each pixel then receives from the pixels around it along that axis what it
    loses to them, so the kernel is summed along that axis,
    no charge is lost past an edge along it,
    and the result lacks the axis too.

    Parameters
    ----------
    values
        The photons absorbed in each pixel, or, for the transpose,
        the electrons measured in each pixel.
    wavelength
        The vacuum wavelength of the absorbed photons.
    absorption
        The absorption coefficient of the light-sensitive region,
        per unit perpendicular depth.
    thickness_implant
        The thickness of the implant layer.
    thickness_substrate
        The thickness of the entire light-sensitive region of the device.
    diffusion
        A model of the lateral diffusion of charge in the sensor,
        or :obj:`None` if charge does not diffuse.
    width_pixel
        The size of a single pixel on the sensor,
        or :obj:`None` if the sensor is not resolved into pixels.
    cce_backsurface
        The differential charge collection efficiency on the back surface
        of the sensor.
    temperature
        The temperature of the light-sensitive silicon layer.
    axis_xy
        The two logical axes of the pixel grid, required if charge diffuses
        between pixels.
        The thicknesses, the model of diffusion, the size of a pixel, and
        the charge collection efficiency on the back surface must not vary
        along them.
    wrap
        If :obj:`False`, the charge which diffuses past the edge of the grid
        is lost.
        If :obj:`True`, the grid is periodic, and it re-enters the opposite
        edge.
    transpose
        Whether to apply the transpose of the map instead.
    """
    sensor = dict(
        thickness_implant=thickness_implant,
        thickness_substrate=thickness_substrate,
        diffusion=diffusion,
        width_pixel=width_pixel,
        cce_backsurface=cce_backsurface,
    )

    shape = na.broadcast_shapes(na.shape(values), na.shape(absorption))

    if not _spreads(diffusion, width_pixel) or 0 in shape.values():
        # each pixel keeps its own electrons, or there are none to spread,
        # as in an exposure without a wavelength bin
        gain = _gain(
            wavelength=wavelength,
            absorption=absorption,
            temperature=temperature,
            **sensor,
        )
        return gain * values

    if axis_xy is None:
        raise ValueError("`axis_xy` must be given with `diffusion`.")

    for name, value in sensor.items():
        if set(axis_xy) & set(optika.shape(value)):
            raise ValueError(
                f"`{name}` must not vary along the axes of the pixel grid, "
                f"{axis_xy}, got {optika.shape(value)}."
            )

    # the values are the same in every pixel along an axis of the grid which
    # nothing varies along, and vary along the others as the grid does
    axis_uniform = tuple(axis for axis in axis_xy if axis not in shape)
    shape_values = na.shape(values)
    shape_grid = {axis: shape.get(axis, 1) for axis in axis_xy}
    if any(shape_values.get(axis) != shape_grid[axis] for axis in axis_xy):
        values = na.broadcast_to(values, shape_values | shape_grid)

    axis_kernel = ("_kernel_x", "_kernel_y")
    num = diffusion._num_kernel(None, thickness_substrate, width_pixel)

    def kernel(absorption: u.Quantity | na.AbstractScalar) -> na.AbstractScalar:
        """The kernel of :func:`_kernel_collection` for an absorption coefficient."""
        return _kernel_collection(
            absorption=absorption,
            axis_x=axis_kernel[0],
            axis_y=axis_kernel[1],
            num=num,
            **sensor,
        )

    absorption = np.maximum(
        absorption,
        _optical_depth_gain_min / thickness_substrate,
    )
    axis = tuple(a for a in axis_xy if a in na.shape(absorption))

    if not axis:
        table = kernel(absorption)
        position = None
    else:
        position = np.log(absorption.value)
        lower = position.min(axis)
        upper = position.max(axis)

        finite = np.isfinite(lower + upper)
        if not all(
            np.all(function(finite))
            for function in (na.nominal, optika._util._distribution)
        ):
            # the nodes span the coefficients which are finite,
            # and a grid without one has no nodes
            finite = np.isfinite(position)
            position = np.where(finite, position, np.nan)
            lower = np.where(finite, position, np.inf).min(axis)
            upper = np.where(finite, position, -np.inf).max(axis)
            lower = np.where(lower <= upper, lower, np.nan)

        width = upper - lower

        def kernel_fraction(fraction: na.AbstractScalar) -> na.AbstractScalar:
            """
            The kernel a fraction of the way from the smallest logarithm of
            the absorption coefficient to the largest.
            """
            return kernel(np.exp(lower + width * fraction) * absorption.unit)

        table = _interpolate_kernel(kernel_fraction, axis_kernel)
        position = (position - lower) / np.where(width > 0, width, 1)

    for axis_grid, axis_offset in zip(axis_xy, axis_kernel):
        if axis_grid in axis_uniform:
            # each pixel receives what the pixels around it along this axis lose
            table = np.sum(table, axis=axis_offset, keepdims=True)

    iqy = quantum_yield_ideal(
        wavelength=wavelength,
        temperature=temperature,
    )

    result = _blur(
        values=values if transpose else iqy * values,
        kernel=table,
        axis_xy=axis_xy,
        axis_kernel=axis_kernel,
        wrap=wrap,
        transpose=transpose,
        position=position,
    )
    if axis_uniform:
        result = result[{axis: 0 for axis in axis_uniform}]

    return iqy * result if transpose else result


@dataclasses.dataclass(eq=False, repr=False)
class AbstractSensorMaterial(
    optika.materials.AbstractMaterial,
):
    """
    An interface representing the light-sensitive material of an imaging sensor.
    """

    @abc.abstractmethod
    def signal(
        self,
        photons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: float | na.AbstractScalar = 1,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ) = None,
        axis_xy: None | tuple[str, str] = None,
        noise: bool = True,
        wrap: bool = False,
    ) -> na.AbstractScalar:
        """
        Given the photons incident on each pixel, compute the number of
        electrons measured by the sensor using :func:`signal`.

        Parameters
        ----------
        photons
            The number of photons incident on each pixel.
        wavelength
            An assumed grid of wavelengths for the incident photons.
        direction
            The cosine of the refracted angle inside the light-sensitive region,
            as produced by :meth:`direction_refracted`.
        width_pixel
            The physical size of each pixel.
            If given, charge diffuses over the pixel grid according to the
            model of charge diffusion of the material, if it has one,
            as in :meth:`uncertainty`.
            If :obj:`None` (the default), the sensor is not resolved into
            pixels and charge does not diffuse.
        axis_xy
            The two logical axes corresponding to the pixel grid of the sensor,
            along which charge diffuses.
            Required with `width_pixel` if the material has a model of charge
            diffusion, unless the pixels have zero width.
            Photons which lack one of these axes, as `wavelength` and
            `direction` do, are the same in every pixel along it, without end,
            so no charge is lost past an edge along it,
            and the result lacks the axis too.
            Noise cannot be added to them if charge diffuses between pixels,
            since the noise of each pixel is drawn together with that of the
            pixels around it.
        noise
            Whether to add noise to the result.
        wrap
            Controls how diffused charge is treated at the edges of the pixel grid.
            If :obj:`False` (the default), charge that diffuses past the edge of
            the grid is lost, as it would be at the physical edge of a sensor.
            If :obj:`True`, the grid is treated as periodic and the charge
            re-enters the opposite edge (a toroidal boundary).
        """

    @abc.abstractmethod
    def direction_refracted(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: None | na.AbstractCartesian3dVectorArray = None,
        n: complex | na.AbstractScalar = 1,
        normal: None | na.AbstractCartesian3dVectorArray = None,
    ) -> complex | na.AbstractScalar:
        """
        The cosine of the refracted propagation angle inside the light-sensitive
        region of the sensor.

        This is the quantity :meth:`signal` expects as its ``direction``
        argument. Performing the refraction here lets the sensor's ``collect``
        method fold the ambient index of refraction into the per-pixel cosine,
        so :meth:`signal` does not need a separate ambient-index argument.

        Parameters
        ----------
        wavelength
            The wavelength of the incident light in vacuum.
        direction
            The propagation direction of the incident light in the ambient medium.
            If :obj:`None` (default), normal incidence (:math:`\\hat{z}`) is assumed.
        n
            The complex index of refraction of the ambient medium.
        normal
            The vector perpendicular to the surface of the sensor.
        """

    @abc.abstractmethod
    def photons_incident(
        self,
        electrons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: na.AbstractCartesian3dVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
    ) -> na.AbstractScalar:
        """
        Given the number of electrons measured by the sensor,
        and a grid of wavelengths, compute the expected number of
        photons incident on the sensor.

        Parameters
        ----------
        electrons
            The number of electrons measured by each pixel.
        wavelength
            An assumed grid of wavelengths for the incident photons.
        direction
            An assumed propagation direction for the incident photons.
        normal
            The vector perpendicular to the surface of the sensor.
        """

    @abc.abstractmethod
    def kernel(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        axis_x: str,
        axis_y: str,
        direction: float | na.AbstractScalar = 1,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ) = None,
        num: None | int = None,
    ) -> na.FunctionArray[na.Cartesian2dVectorArray, na.AbstractScalar]:
        """
        The expected number of electrons measured in the pixel a photon is
        absorbed in and in each of the pixels around it, per absorbed photon,
        using :func:`kernel_signal`.

        This is the kernel :meth:`signal` spreads the photons absorbed in
        each pixel with if `noise` is :obj:`False`.

        Parameters
        ----------
        wavelength
            The vacuum wavelength of the absorbed photons.
        axis_x
            The name of the horizontal axis of the kernel.
        axis_y
            The name of the vertical axis of the kernel.
        direction
            The cosine of the refracted angle inside the light-sensitive region,
            as produced by :meth:`direction_refracted`.
        width_pixel
            The physical size of each pixel.
            If given, charge diffuses over the pixel grid according to the
            model of charge diffusion of the material, if it has one,
            as in :meth:`signal`.
            If :obj:`None` (the default), the sensor is not resolved into
            pixels and charge does not diffuse.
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

    @abc.abstractmethod
    def mtf(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        frequency: na.AbstractCartesian2dVectorArray,
        direction: float | na.AbstractScalar = 1,
    ) -> na.AbstractScalar:
        """
        The modulation transfer function of the charge diffusion of this
        material: the Fourier transform of the charge each absorbed photon
        leaves to be measured, normalized to one at zero frequency,
        before the pixels integrate it.

        This is the transform of the kernel of :meth:`kernel`, without the
        pixels, so it is one everywhere if charge does not diffuse.

        Parameters
        ----------
        wavelength
            The vacuum wavelength of the absorbed photons.
        frequency
            The spatial frequencies along each axis, in cycles per unit length.
        direction
            The cosine of the refracted angle inside the light-sensitive region,
            as produced by :meth:`direction_refracted`.
        """

    @abc.abstractmethod
    def kernel_covariance(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        axis_x: str,
        axis_y: str,
        direction: float | na.AbstractScalar = 1,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ) = None,
        num: None | int = None,
    ) -> na.FunctionArray[na.Cartesian2dVectorArray, na.AbstractScalar]:
        """
        The covariance between the electrons measured in a pixel and in each
        of the pixels around it under uniform illumination,
        per absorbed photon, using :func:`covariance_signal`.

        Its center is the variance of the electrons measured in a pixel per
        absorbed photon, the variance :meth:`uncertainty` gives,
        and the rest is the covariance charge diffusion gives neighboring
        pixels by spreading the electrons of each photon over them.

        Parameters
        ----------
        wavelength
            The vacuum wavelength of the absorbed photons.
        axis_x
            The name of the horizontal axis of the kernel.
        axis_y
            The name of the vertical axis of the kernel.
        direction
            The cosine of the refracted angle inside the light-sensitive region,
            as produced by :meth:`direction_refracted`.
        width_pixel
            The physical size of each pixel.
            If given, charge diffuses over the pixel grid according to the
            model of charge diffusion of the material, if it has one,
            as in :meth:`signal`.
            If :obj:`None` (the default), the sensor is not resolved into
            pixels and charge does not diffuse.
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

    @abc.abstractmethod
    def signal_transposed(
        self,
        electrons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: float | na.AbstractScalar = 1,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ) = None,
        axis_xy: None | tuple[str, str] = None,
        wrap: bool = False,
    ) -> na.AbstractScalar:
        """
        The transpose of :meth:`signal` without noise,
        which is a linear map from the photons absorbed in each pixel to the
        electrons measured in each pixel.

        The transpose maps the electrons measured in each pixel to a value in
        each pixel the photons could have been absorbed in,
        collecting the electrons with the :meth:`kernel` of that pixel.
        It is the exact adjoint of :meth:`signal`, so it gives the gradient of
        a function of the measured electrons with respect to the photons,
        but it does not invert :meth:`signal`; see :meth:`backproject`.

        Parameters
        ----------
        electrons
            The number of electrons measured by each pixel.
        wavelength
            The vacuum wavelength of the absorbed photons.
        direction
            The cosine of the refracted angle inside the light-sensitive region,
            as produced by :meth:`direction_refracted`.
        width_pixel
            The physical size of each pixel, as passed to :meth:`signal`.
        axis_xy
            The two logical axes corresponding to the pixel grid of the sensor,
            as passed to :meth:`signal`.
        wrap
            Controls how diffused charge is treated at the edges of the pixel
            grid, as passed to :meth:`signal`.
        """

    @abc.abstractmethod
    def backproject(
        self,
        electrons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: float | na.AbstractScalar = 1,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ) = None,
        axis_xy: None | tuple[str, str] = None,
        wrap: bool = False,
    ) -> na.AbstractScalar:
        r"""
        Map the electrons measured in each pixel back onto the photons
        absorbed in each pixel by the light-sensitive region.

        This is :meth:`signal_transposed` divided by the square of the gain,
        :math:`g`, the expected number of electrons measured per absorbed
        photon, which is the sum of the :meth:`kernel`,

        .. math::

            p_j = \frac{1}{g_j^2} \sum_k K_k(j) \, e_{j + k}.

        Without diffusion this is the inverse of :meth:`signal`,
        :math:`p_j = e_j / g_j`,
        and with it, it is the backprojection that spreads each measured
        electron back over the pixels it could have come from,
        in proportion to how likely it is to have come from each,
        so that an image which varies slowly across the kernel is mapped to
        the photons that produced it.

        The absorbance is not divided out, since it is usually accounted for
        elsewhere, for example in the effective area of an optical system.

        Parameters
        ----------
        electrons
            The number of electrons measured by each pixel.
        wavelength
            The vacuum wavelength of the absorbed photons.
        direction
            The cosine of the refracted angle inside the light-sensitive region,
            as produced by :meth:`direction_refracted`.
        width_pixel
            The physical size of each pixel, as passed to :meth:`signal`.
        axis_xy
            The two logical axes corresponding to the pixel grid of the sensor,
            as passed to :meth:`signal`.
        wrap
            Controls how diffused charge is treated at the edges of the pixel
            grid, as passed to :meth:`signal`.
        """

    @abc.abstractmethod
    def uncertainty(
        self,
        electrons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: float | na.AbstractScalar = 1,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ) = None,
    ) -> na.AbstractScalar:
        """
        Given the number of electrons measured by the sensor, compute the
        standard deviation of the measurement noise, in electrons.

        Parameters
        ----------
        electrons
            The number of electrons measured by each pixel.
        wavelength
            The vacuum wavelength of the absorbed photons.
        direction
            The cosine of the refracted angle inside the light-sensitive region,
            as produced by :meth:`direction_refracted`.
        width_pixel
            The physical size of each pixel, used by the model of charge
            diffusion of the material, if it has one.
            Should match the value passed to :meth:`signal`.
            If :obj:`None` (the default), the sensor is not resolved into
            pixels and the noise does not include the effect of diffusion.
        """


@dataclasses.dataclass(eq=False, repr=False)
class IdealSensorMaterial(
    optika.materials.Vacuum,
    AbstractSensorMaterial,
):
    """
    An idealized sensor material with a quantum efficiency of unity,
    no charge diffusion, and a noise model which consists of only shot noise.
    """

    def signal(
        self,
        photons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: float | na.AbstractScalar = 1,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ) = None,
        axis_xy: None | tuple[str, str] = None,
        noise: bool = True,
        wrap: bool = False,
    ) -> na.AbstractScalar:

        if not photons.unit.is_equivalent(u.photon):
            h = astropy.constants.h
            c = astropy.constants.c
            photons = photons / (h * c / wavelength) * u.photon

        if noise:
            photons = na.random.poisson(photons.to(u.ph)).astype(int)

        electrons = photons * u.electron / u.photon
        electrons = electrons.to(u.electron)

        return electrons

    def direction_refracted(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: None | na.AbstractCartesian3dVectorArray = None,
        n: complex | na.AbstractScalar = 1,
        normal: None | na.AbstractCartesian3dVectorArray = None,
    ) -> complex | na.AbstractScalar:
        # An ideal material does not refract, so the refracted cosine is just
        # the cosine of the incidence angle.
        if direction is None:
            direction = na.Cartesian3dVectorArray(0, 0, 1)
        if normal is None:
            normal = na.Cartesian3dVectorArray(0, 0, -1)
        return -direction @ normal

    def photons_incident(
        self,
        electrons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: na.AbstractCartesian3dVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
    ) -> na.AbstractScalar:
        return electrons * u.photon / u.electron

    def kernel(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        axis_x: str,
        axis_y: str,
        direction: float | na.AbstractScalar = 1,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ) = None,
        num: None | int = None,
    ) -> na.FunctionArray[na.Cartesian2dVectorArray, na.AbstractScalar]:
        # an ideal sensor measures one electron for every photon, in the pixel
        # it was absorbed in
        num = 1 if num is None else _check_num(num)
        inputs = _indices_kernel(num, axis_x, axis_y)
        center = (inputs.x == 0) & (inputs.y == 0)
        return na.FunctionArray(
            inputs=inputs,
            outputs=center * u.electron / u.photon,
        )

    def mtf(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        frequency: na.AbstractCartesian2dVectorArray,
        direction: float | na.AbstractScalar = 1,
    ) -> na.AbstractScalar:
        # the charge of an ideal sensor does not diffuse
        shape = na.shape_broadcasted(frequency, wavelength)
        return na.broadcast_to(na.ScalarArray(1.0), shape)

    def kernel_covariance(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        axis_x: str,
        axis_y: str,
        direction: float | na.AbstractScalar = 1,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ) = None,
        num: None | int = None,
    ) -> na.FunctionArray[na.Cartesian2dVectorArray, na.AbstractScalar]:
        # an ideal sensor measures each photon as one electron in the pixel it
        # was absorbed in, so the electrons are Poisson distributed and the
        # noise of different pixels is not correlated
        num = 1 if num is None else _check_num(num)
        inputs = _indices_kernel(num, axis_x, axis_y)
        center = (inputs.x == 0) & (inputs.y == 0)
        return na.FunctionArray(
            inputs=inputs,
            outputs=center * u.electron**2 / u.photon,
        )

    def signal_transposed(
        self,
        electrons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: float | na.AbstractScalar = 1,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ) = None,
        axis_xy: None | tuple[str, str] = None,
        wrap: bool = False,
    ) -> na.AbstractScalar:
        return electrons * u.electron / u.photon

    def backproject(
        self,
        electrons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: float | na.AbstractScalar = 1,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ) = None,
        axis_xy: None | tuple[str, str] = None,
        wrap: bool = False,
    ) -> na.AbstractScalar:
        return electrons * u.photon / u.electron

    def uncertainty(
        self,
        electrons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: float | na.AbstractScalar = 1,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ) = None,
    ) -> na.AbstractScalar:
        # an ideal sensor has only shot noise, so the electrons are
        # Poisson-distributed and the variance equals the mean.
        # `width_pixel` is unused since charge diffusion preserves
        # Poisson statistics.
        return np.sqrt(electrons * u.electron)


@dataclasses.dataclass(eq=False, repr=False)
class AbstractSiliconSensorMaterial(
    AbstractSensorMaterial,
):
    """
    An interface representing the light-sensitive material of a silicon sensor.
    """

    temperature: u.Quantity | na.AbstractScalar = 300 * u.K
    """The temperature of this sensor."""

    @property
    def transformation(self) -> None:
        return None

    @functools.cached_property
    def _chemical(self) -> optika.chemicals.Chemical:
        return optika.chemicals.Chemical("Si")

    @functools.cached_property
    def _chemical_oxide(self) -> optika.chemicals.Chemical:
        return optika.chemicals.Chemical(_chemical_oxide)

    def quantum_yield_ideal(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
    ) -> u.Quantity | na.AbstractScalar:
        """
        Compute the ideal quantum yield of this CCD sensor material using
        :func:`optika.sensors.quantum_yield_ideal`.

        Parameters
        ----------
        wavelength
            The wavelength of the incident light
        """
        return quantum_yield_ideal(
            wavelength=wavelength,
            temperature=self.temperature,
        )

    def fano_factor(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
    ) -> na.ScalarArray:
        """
        The `Fano factor <https://en.wikipedia.org/wiki/Fano_factor>`_
        (ratio of the variance to the mean) of the Fano noise for this
        sensor material.

        The method uses the equivalent function, :func:`optika.sensors.fano_factor,
        along with the :attr:`temperature` attribute to compute the Fano factor
        for this material
        """
        return fano_factor(
            wavelength=wavelength,
            temperature=self.temperature,
        )

    def index_refraction(
        self,
        rays: optika.rays.AbstractRayVectorArray,
    ) -> na.ScalarLike:
        return rays.index_refraction

    def attenuation(
        self,
        rays: optika.rays.AbstractRayVectorArray,
    ) -> na.ScalarLike:
        return rays.attenuation

    @property
    def is_mirror(self) -> bool:
        return False


@dataclasses.dataclass(eq=False, repr=False)
class AbstractBackIlluminatedSiliconSensorMaterial(
    AbstractSiliconSensorMaterial,
):
    """
    An interface representing the light-sensitive material of a backilluminated
    silicon sensor.
    """

    @property
    @abc.abstractmethod
    def thickness_oxide(self) -> u.Quantity | na.AbstractScalar:
        """
        The thickness of the oxide layer on the illuminated side of the sensor.
        """

    @property
    @abc.abstractmethod
    def thickness_implant(self) -> u.Quantity | na.AbstractScalar:
        """The thickness of the ion implant layer."""

    @property
    @abc.abstractmethod
    def thickness_substrate(self) -> u.Quantity | na.AbstractScalar:
        """The thickness of the light-sensitive silicon substrate."""

    @property
    @abc.abstractmethod
    def roughness_oxide(self):
        """The RMS roughness of the oxide layer surface."""

    @property
    @abc.abstractmethod
    def roughness_substrate(self):
        """The RMS roughness of the silicon substrate surface."""

    @property
    @abc.abstractmethod
    def num_interpolation(self) -> None | int:
        """
        The number of nodes used to interpolate the absorbance of this sensor
        over the angle of incidence, or :obj:`None` to compute it for every
        direction.

        The absorbance is the response of a stack of layers, the oxide over
        the substrate, and costs as much to compute as any other stack; see
        :func:`optika.materials.multilayer_efficiency`.
        """

    @property
    @abc.abstractmethod
    def cce_backsurface(self) -> float | na.AbstractScalar:
        """
        The charge collection efficiency on the illuminated surface of the sensor.
        """

    @property
    @abc.abstractmethod
    def diffusion(self) -> None | AbstractDiffusionModel:
        """
        A model of the lateral diffusion of charge in this sensor,
        or :obj:`None` if charge does not diffuse.
        """

    def width_charge_diffusion(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
    ) -> na.AbstractScalar:
        """
        The standard deviation of the charge diffusion kernel for this sensor,
        averaged over the depth at which photons are absorbed,
        using :meth:`optika.sensors.diffusion.AbstractDiffusionModel.width_average`
        of :attr:`diffusion`.
        Zero if the sensor has no model of diffusion.

        Parameters
        ----------
        wavelength
            The wavelength of the incident light in vacuum.
        """
        absorption = self._chemical.absorption(wavelength)
        if self.diffusion is None:
            return 0 * absorption.value * u.um
        return self.diffusion.width_average(
            absorption=absorption,
            thickness_substrate=self.thickness_substrate,
        )

    def transmittance(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: None | na.AbstractCartesian3dVectorArray = None,
        n: complex | na.AbstractScalar = 1,
        normal: None | na.AbstractCartesian3dVectorArray = None,
    ) -> optika.vectors.PolarizationVectorArray:
        r"""
        Compute the fraction of energy transmitted to the light-sensitive region
        of the sensor.

        Parameters
        ----------
        wavelength
            The wavelength of the incident light in vacuum.
        direction
            The propagation direction of the incident light in the ambient medium.
            If :obj:`None` (default), normal incidence (:math:`\hat{z}`) is assumed.
        n
            The complex index of refraction of the ambient medium.
        normal
            The vector perpendicular to the surface of the CCD sensor.
        """
        if direction is None:
            direction = na.Cartesian3dVectorArray(0, 0, 1)

        if normal is None:
            normal = na.Cartesian3dVectorArray(0, 0, -1)

        return transmittance(
            wavelength=wavelength,
            direction=-direction @ normal,
            n=n,
            thickness_oxide=self.thickness_oxide,
            thickness_substrate=self.thickness_substrate,
            chemical_oxide=self._chemical_oxide,
            chemical_substrate=self._chemical,
            roughness_oxide=self.roughness_oxide,
            roughness_substrate=self.roughness_substrate,
        )

    def absorbance(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: None | na.AbstractCartesian3dVectorArray = None,
        n: complex | na.AbstractScalar = 1,
        normal: None | na.AbstractCartesian3dVectorArray = None,
    ) -> optika.vectors.PolarizationVectorArray:
        r"""
        Compute the fraction of energy absorbed by the light-sensitive region
        of the sensor.

        Parameters
        ----------
        wavelength
            The wavelength of the incident light in vacuum.
        direction
            The propagation direction of the incident light in the ambient medium.
            If :obj:`None` (default), normal incidence (:math:`\hat{z}`) is assumed.
        n
            The complex index of refraction of the ambient medium.
        normal
            The vector perpendicular to the surface of the CCD sensor.
        """
        if direction is None:
            direction = na.Cartesian3dVectorArray(0, 0, 1)

        if normal is None:
            normal = na.Cartesian3dVectorArray(0, 0, -1)

        return absorbance(
            wavelength=wavelength,
            direction=-direction @ normal,
            n=n,
            thickness_oxide=self.thickness_oxide,
            thickness_substrate=self.thickness_substrate,
            chemical_oxide=self._chemical_oxide,
            chemical_substrate=self._chemical,
            roughness_oxide=self.roughness_oxide,
            roughness_substrate=self.roughness_substrate,
            num_interpolation=self.num_interpolation,
        )

    def charge_collection_efficiency(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: None | na.AbstractCartesian3dVectorArray = None,
        n: complex | na.AbstractScalar = 1,
        normal: None | na.AbstractCartesian3dVectorArray = None,
    ) -> na.AbstractScalar:
        r"""
        Compute the charge collection efficiency of this CCD sensor material
        using :func:`charge_collection_efficiency`.

        Parameters
        ----------
        wavelength
            The wavelength of the incident light in vacuum.
        direction
            The propagation direction of the incident light in the ambient medium.
            If :obj:`None` (default), normal incidence (:math:`\hat{z}`) is assumed.
        n
            The complex index of refraction of the ambient medium.
        normal
            The vector perpendicular to the surface of the CCD sensor.
        """

        if direction is None:
            direction = na.Cartesian3dVectorArray(0, 0, 1)

        if normal is None:
            normal = na.Cartesian3dVectorArray(0, 0, -1)

        direction = -direction @ normal

        n_substrate = self._chemical.n(wavelength)

        direction_substrate = optika.materials.snells_law_scalar(
            cos_incidence=direction,
            index_refraction=n,
            index_refraction_new=n_substrate,
        )

        return charge_collection_efficiency(
            absorption=absorption_effective(
                wavelength=wavelength,
                n_substrate=n_substrate,
                direction_substrate=direction_substrate,
            ),
            thickness_implant=self.thickness_implant,
            cce_backsurface=self.cce_backsurface,
        )

    def quantum_efficiency_effective(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: None | na.AbstractCartesian3dVectorArray = None,
        n: complex | na.AbstractScalar = 1,
        normal: None | na.AbstractCartesian3dVectorArray = None,
    ) -> na.AbstractScalar:
        r"""
        Compute the effective quantum efficiency of this CCD material using
        :func:`quantum_efficiency_effective`.

        Parameters
        ----------
        wavelength
            The wavelength of the incident light in vacuum.
        direction
            The propagation direction of the incident light in the ambient medium.
            If :obj:`None` (default), normal incidence (:math:`\hat{z}`) is assumed.
        n
            The complex index of refraction of the ambient medium.
        normal
            The vector perpendicular to the surface of the CCD.
        """
        if direction is None:
            direction = na.Cartesian3dVectorArray(0, 0, 1)

        if normal is None:
            normal = na.Cartesian3dVectorArray(0, 0, -1)

        direction = -direction @ normal

        return quantum_efficiency_effective(
            wavelength=wavelength,
            direction=direction,
            n=n,
            thickness_oxide=self.thickness_oxide,
            thickness_implant=self.thickness_implant,
            thickness_substrate=self.thickness_substrate,
            cce_backsurface=self.cce_backsurface,
            chemical_oxide=self._chemical_oxide,
            chemical_substrate=self._chemical,
            roughness_oxide=self.roughness_oxide,
            roughness_substrate=self.roughness_substrate,
        )

    def quantum_efficiency(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: None | na.AbstractCartesian3dVectorArray = None,
        n: complex | na.AbstractScalar = 1,
        normal: None | na.AbstractCartesian3dVectorArray = None,
    ) -> na.AbstractScalar:
        r"""
        Compute the quantum efficiency of this CCD material using
        :meth:`quantum_efficiency_effective` and
        :meth:`quantum_yield_ideal`.

        Parameters
        ----------
        wavelength
            The wavelength of the incident light in vacuum.
        direction
            The propagation direction of the incident light in the ambient medium.
            If :obj:`None` (default), normal incidence (:math:`\hat{z}`) is assumed.
        n
            The complex index of refraction of the ambient medium.
        normal
            The vector perpendicular to the surface of the CCD.
        """
        iqy = self.quantum_yield_ideal(wavelength)
        eqe = self.quantum_efficiency_effective(
            wavelength=wavelength,
            direction=direction,
            n=n,
            normal=normal,
        )
        return iqy * eqe

    def probability_measurement(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: None | na.AbstractCartesian3dVectorArray = None,
        normal: None | na.AbstractCartesian3dVectorArray = None,
    ) -> na.AbstractScalar:
        r"""
        Compute the probability of measuring an absorbed photon for this sensor
        using :func:`probability_measurement`.

        Parameters
        ----------
        wavelength
            The wavelength of the incident light in vacuum.
        direction
            The propagation direction of the incident light in the ambient medium.
            If :obj:`None` (default), normal incidence (:math:`\hat{z}`) is assumed.
        normal
            The vector perpendicular to the surface of the CCD.
        """
        return probability_measurement(
            iqy=self.quantum_yield_ideal(wavelength),
            cce=self.charge_collection_efficiency(
                wavelength=wavelength,
                direction=direction,
                normal=normal,
            ),
        )

    def direction_refracted(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: None | na.AbstractCartesian3dVectorArray = None,
        n: complex | na.AbstractScalar = 1,
        normal: None | na.AbstractCartesian3dVectorArray = None,
    ) -> complex | na.AbstractScalar:
        if direction is None:
            direction = na.Cartesian3dVectorArray(0, 0, 1)

        if normal is None:
            normal = na.Cartesian3dVectorArray(0, 0, -1)

        return optika.materials.snells_law_scalar(
            cos_incidence=-direction @ normal,
            index_refraction=n,
            index_refraction_new=self._chemical.n(wavelength),
        )

    def electrons_measured(
        self,
        photons_absorbed: na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: None | na.AbstractCartesian3dVectorArray = None,
        n: complex | na.AbstractScalar = 1,
        normal: None | na.AbstractCartesian3dVectorArray = None,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ) = None,
        axis_xy: None | tuple[str, str] = None,
        wrap: bool = False,
    ) -> na.AbstractScalar:
        """
        Randomly sample the number of measured electrons given the number of
        absorbed photons using :func:`electrons_measured`.
        """

        direction_substrate = self.direction_refracted(
            wavelength=wavelength,
            direction=direction,
            n=n,
            normal=normal,
        )

        return electrons_measured(
            photons_absorbed=photons_absorbed,
            wavelength=wavelength,
            absorption=absorption_effective(
                wavelength=wavelength,
                n_substrate=self._chemical.n(wavelength),
                direction_substrate=direction_substrate,
            ),
            thickness_implant=self.thickness_implant,
            thickness_substrate=self.thickness_substrate,
            diffusion=self.diffusion if width_pixel is not None else None,
            width_pixel=width_pixel,
            cce_backsurface=self.cce_backsurface,
            axis_xy=axis_xy,
            wrap=wrap,
            temperature=self.temperature,
        )

    def signal(
        self,
        photons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: float | na.AbstractScalar = 1,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ) = None,
        axis_xy: None | tuple[str, str] = None,
        noise: bool = True,
        wrap: bool = False,
    ) -> na.AbstractScalar:

        if not photons.unit.is_equivalent(u.photon):
            h = astropy.constants.h
            c = astropy.constants.c
            photons = photons / (h * c / wavelength) * u.photon

        photons = photons.to(u.ph)
        arguments = self._arguments(wavelength, direction, width_pixel)

        if noise:
            return electrons_measured(
                photons_absorbed=na.random.poisson(photons).astype(int),
                axis_xy=axis_xy,
                wrap=wrap,
                **arguments,
            )

        return _spread(
            values=photons,
            axis_xy=axis_xy,
            wrap=wrap,
            transpose=False,
            **arguments,
        )

    def photons_incident(
        self,
        electrons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: None | na.AbstractCartesian3dVectorArray = None,
        n: complex | na.AbstractScalar = 1,
        normal: None | na.AbstractCartesian3dVectorArray = None,
    ) -> na.AbstractScalar:
        """
        Compute the expected number of incident photons for a given number
        of electrons.

        Parameters
        ----------
        electrons
            The energy collected by the sensor in units of electrons.
        wavelength
            The assumed wavelength of the incident photons.
        direction
            The assumed direction of the incident photons.
        n
            The complex index of refraction of the ambient medium.
        normal
            The vector perpendicular to the surface of the sensor.
        """

        qe = self.quantum_efficiency(
            wavelength=wavelength,
            direction=direction,
            n=n,
            normal=normal,
        )

        return electrons / qe

    def kernel(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        axis_x: str,
        axis_y: str,
        direction: float | na.AbstractScalar = 1,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ) = None,
        num: None | int = None,
    ) -> na.FunctionArray[na.Cartesian2dVectorArray, na.AbstractScalar]:
        return _kernel_signal(
            axis_x=axis_x,
            axis_y=axis_y,
            num=num,
            **self._arguments(wavelength, direction, width_pixel),
        )

    def mtf(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        frequency: na.AbstractCartesian2dVectorArray,
        direction: float | na.AbstractScalar = 1,
    ) -> na.AbstractScalar:
        # the cloud is transformed before the pixels integrate it, so it
        # takes the model of diffusion whatever the width of a pixel
        arguments = self._arguments(wavelength, direction, width_pixel=None)
        return _mtf_signal(
            frequency=frequency,
            absorption=arguments["absorption"],
            thickness_implant=arguments["thickness_implant"],
            thickness_substrate=arguments["thickness_substrate"],
            diffusion=self.diffusion,
            cce_backsurface=arguments["cce_backsurface"],
        )

    def kernel_covariance(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        axis_x: str,
        axis_y: str,
        direction: float | na.AbstractScalar = 1,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ) = None,
        num: None | int = None,
    ) -> na.FunctionArray[na.Cartesian2dVectorArray, na.AbstractScalar]:
        return _covariance_signal(
            axis_x=axis_x,
            axis_y=axis_y,
            num=num,
            **self._arguments(wavelength, direction, width_pixel),
        )

    def _arguments(
        self,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: float | na.AbstractScalar,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ),
    ) -> dict[str, Any]:
        """
        The arguments which describe this material to the functions of this
        module that are given the absorption coefficient,
        such as :func:`_kernel_signal`.

        The absorption coefficient follows from the cosine of the refracted
        angle inside the light-sensitive region as it is,
        so nothing is refracted again.

        Parameters
        ----------
        wavelength
            The vacuum wavelength of the absorbed photons.
        direction
            The cosine of the refracted angle inside the light-sensitive region.
        width_pixel
            The physical size of each pixel,
            or :obj:`None` if the sensor is not resolved into pixels,
            in which case charge does not diffuse.
        """
        diffusion = self.diffusion if width_pixel is not None else None
        _check_diffusion(diffusion, self.thickness_substrate, width_pixel)

        return dict(
            wavelength=wavelength,
            absorption=absorption_effective(
                wavelength=wavelength,
                n_substrate=self._chemical.n(wavelength),
                direction_substrate=direction,
            ),
            thickness_implant=self.thickness_implant,
            thickness_substrate=self.thickness_substrate,
            diffusion=diffusion,
            width_pixel=width_pixel,
            cce_backsurface=self.cce_backsurface,
            temperature=self.temperature,
        )

    def signal_transposed(
        self,
        electrons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: float | na.AbstractScalar = 1,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ) = None,
        axis_xy: None | tuple[str, str] = None,
        wrap: bool = False,
    ) -> na.AbstractScalar:
        return _spread(
            values=electrons,
            axis_xy=axis_xy,
            wrap=wrap,
            transpose=True,
            **self._arguments(wavelength, direction, width_pixel),
        )

    def backproject(
        self,
        electrons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: float | na.AbstractScalar = 1,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ) = None,
        axis_xy: None | tuple[str, str] = None,
        wrap: bool = False,
    ) -> na.AbstractScalar:
        arguments = self._arguments(wavelength, direction, width_pixel)
        gain = _gain(**arguments)

        if not _spreads(arguments["diffusion"], width_pixel):
            # each pixel keeps its own electrons, so the transpose multiplies
            # them by the gain, which leaves one division
            return electrons / gain

        transposed = _spread(
            values=electrons,
            axis_xy=axis_xy,
            wrap=wrap,
            transpose=True,
            **arguments,
        )

        return transposed / np.square(gain)

    def uncertainty(
        self,
        electrons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: float | na.AbstractScalar = 1,
        width_pixel: (
            None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
        ) = None,
    ) -> na.AbstractScalar:
        # the variance-to-mean ratio gives the variance per measured electron
        vmr = _vmr_signal(**self._arguments(wavelength, direction, width_pixel))
        return np.sqrt(vmr * electrons)

    def efficiency(
        self,
        rays: optika.rays.AbstractRayVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
    ) -> na.ScalarLike:
        result = self.absorbance(
            wavelength=rays.wavelength,
            direction=rays.direction,
            n=rays.n,
            normal=normal,
        )

        return result.average


@dataclasses.dataclass(eq=False, repr=False)
class BackIlluminatedSiliconSensorMaterial(
    AbstractBackIlluminatedSiliconSensorMaterial,
):
    """
    A back-illuminated silicon sensor material which uses the method
    described in :cite:t:`Stern1994` to compute the quantum efficiency.
    """

    thickness_oxide: u.Quantity = 0 * u.nm
    """The thickness of the oxide layer on the illuminated side of the sensor."""

    thickness_implant: u.Quantity = 0 * u.nm
    """The thickness of the ion implant layer."""

    thickness_substrate: u.Quantity | na.AbstractScalar = 0 * u.um
    """The thickness of the light-sensitive silicon substrate."""

    roughness_oxide: u.Quantity = 0 * u.nm
    """The RMS roughness of the oxide layer on the illuminated side of the sensor."""

    roughness_substrate: u.Quantity = 0 * u.um
    """The RMS roughness of the silicon substrate."""

    cce_backsurface: u.Quantity = 0
    """The charge-collection efficiency of the back surface of the sensor."""

    diffusion: None | AbstractDiffusionModel = None
    """
    A model of the lateral diffusion of charge in this sensor,
    or :obj:`None` (the default) if charge does not diffuse.
    """

    eqe_measured: None | na.FunctionArray = None
    """An optional measurement of the effective quantum efficiency."""

    num_interpolation: None | int = None
    """
    The number of nodes used to interpolate the absorbance over the angle of
    incidence, or :obj:`None` to compute it for every direction.
    See :func:`optika.materials.multilayer_efficiency`.
    """

    @property
    def shape(self) -> dict[str, int]:
        return dict()

    @classmethod
    def fit_eqe(
        cls,
        thickness_substrate: u.Quantity | na.AbstractScalar,
        diffusion: None | AbstractDiffusionModel,
        eqe_measured: na.FunctionArray,
        temperature: u.Quantity | na.AbstractScalar = 300 * u.K,
    ) -> Self:
        """
        Fit the parameters of this sensor to a given effective quantum efficiency.

        The fit evaluates :meth:`quantum_efficiency_effective` of the sensor
        itself, so it uses the same oxide and substrate as the fitted sensor.

        Parameters
        ---------
        temperature
            The temperature of the light-sensitive silicon substrate.
        thickness_substrate
            The thickness of the light-sensitive silicon substrate.
        diffusion
            A model of the lateral diffusion of charge in this sensor,
            which the fit does not use.
        eqe_measured
            The measured quantum efficiency that will be fit by
            :meth:`quantum_efficiency_effective` at normal incidence.
        """
        unit_thickness_oxide = u.AA
        unit_thickness_implant = u.AA
        unit_roughness = u.nm
        unit_cce_backsurface = u.dimensionless_unscaled

        material = cls(
            temperature=temperature,
            thickness_substrate=thickness_substrate,
            roughness_oxide=0 * unit_roughness,
            diffusion=diffusion,
            eqe_measured=eqe_measured,
        )

        def trial(x: tuple[float, float, float, float]) -> Self:
            """
            The sensor with the given parameters.

            Parameters
            ----------
            x
                The thickness of the oxide and of the implant layer, the
                roughness of the substrate, and the charge-collection
                efficiency of the back surface.
            """
            (
                thickness_oxide,
                thickness_implant,
                roughness_substrate,
                cce_backsurface,
            ) = x
            return material.replace(
                thickness_oxide=thickness_oxide << unit_thickness_oxide,
                thickness_implant=thickness_implant << unit_thickness_implant,
                roughness_substrate=roughness_substrate << unit_roughness,
                cce_backsurface=cce_backsurface << unit_cce_backsurface,
            )

        def eqe_rms_difference(x: tuple[float, float, float, float]) -> float:
            """
            The RMS difference between the measured effective quantum
            efficiency and that of the sensor with the given parameters.

            Parameters
            ----------
            x
                The parameters of :func:`trial`.
            """
            qe_fit = trial(x).quantum_efficiency_effective(eqe_measured.inputs)

            return np.sqrt(np.mean(np.square(eqe_measured.outputs - qe_fit))).ndarray

        thickness_oxide_guess = 50 * u.AA
        thickness_implant_guess = 2317 * u.AA
        roughness_substrate_guess = 5 * u.nm
        cce_backsurface_guess = 0.21 * u.dimensionless_unscaled

        fit = scipy.optimize.minimize(
            fun=eqe_rms_difference,
            x0=[
                thickness_oxide_guess.to_value(unit_thickness_oxide),
                thickness_implant_guess.to_value(unit_thickness_implant),
                roughness_substrate_guess.to_value(unit_roughness),
                cce_backsurface_guess.to_value(unit_cce_backsurface),
            ],
            bounds=[
                (0, None),
                (0, None),
                (0, None),
                (0, 1),
            ],
            method="nelder-mead",
        )

        if not fit.success:
            raise RuntimeError(
                f"The fit of the effective quantum efficiency did not converge: {fit.message}"
            )

        return trial(fit.x)
