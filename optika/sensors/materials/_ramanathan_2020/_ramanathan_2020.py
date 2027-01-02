import functools
import pathlib
import math
import random
import numpy as np
import numba
import astropy.units as u
import named_arrays as na
import optika
from .._stern_1994 import (
    _thickness_implant,
    _thickness_substrate,
    _cce_backsurface,
)
from ...diffusion._models import (
    _check_diffusion,
    _spreads,
    _pixel_vector,
    _monte_carlo_gaussian,
    _monte_carlo_slab,
)
from ...diffusion import _slab

__all__ = [
    "energy_bandgap",
    "energy_pair",
    "energy_pair_inf",
    "quantum_yield_ideal",
    "fano_factor",
    "fano_factor_inf",
    "electrons_measured",
]


def _probability_of_n_pairs_from_file(
    path: pathlib.Path,
) -> na.FunctionArray[na.CartesianNdVectorArray, na.ScalarArray]:

    a = np.loadtxt(path)
    a = na.ScalarArray(a, axes=("wavelength", "num_electron"))
    energy = a[dict(num_electron=0)] << u.eV
    pn = a[dict(num_electron=slice(1, None))]
    n = na.arange(1, pn.shape["num_electron"] + 1, axis="num_electron")

    return na.FunctionArray(
        inputs=na.CartesianNdVectorArray(
            components=dict(
                n=n,
                energy=energy,
            ),
        ),
        outputs=pn,
    )


@functools.cache
def _probability_of_n_pairs_ramanathan() -> na.FunctionArray[
    na.CartesianNdVectorArray,
    na.ScalarArray,
]:
    """
    Load the tabulated pair-creation PMF of :cite:t:`Ramanathan2020`.

    The result is cached and shared between calls, so it should be treated
    as read-only.
    """

    directory = pathlib.Path(__file__).parent
    pn_000K = _probability_of_n_pairs_from_file(directory / "p0K.dat")
    pn_100K = _probability_of_n_pairs_from_file(directory / "p100K.dat")
    pn_300K = _probability_of_n_pairs_from_file(directory / "p300K.dat")

    probability = na.stack(
        arrays=[
            pn_000K.outputs,
            pn_100K.outputs,
            pn_300K.outputs,
        ],
        axis="temperature",
    )

    n = pn_000K.inputs.components["n"]
    energy = pn_000K.inputs.components["energy"]

    temperature = na.ScalarArray(
        ndarray=[0, 100, 300] * u.K,
        axes="temperature",
    )

    return na.FunctionArray(
        inputs=na.CartesianNdVectorArray(
            components=dict(
                energy=energy,
                temperature=temperature,
                n=n,
            )
        ),
        outputs=probability,
    )


def _any(a: bool | na.AbstractScalar) -> bool:
    """
    Whether any element of an array is true, in its nominal value or in any
    sample of its distribution if it is uncertain.

    The truth value of an uncertain array is that of its nominal value and of
    every sample at once, which is not what a test for any element needs.

    Parameters
    ----------
    a
        The array to test.
    """
    if isinstance(a, na.AbstractUncertainScalarArray):
        return bool(np.any(a.nominal)) or bool(np.any(a.distribution))
    return bool(np.any(a))


def energy_bandgap(
    temperature: u.Quantity | na.ScalarArray = 300 * u.K,
) -> na.ScalarArray:
    r"""
    Bandgap energy in silicon given by :cite:t:`Ramanathan2020`.

    Parameters
    ----------
    temperature
        The temperature of the silicon.

    Examples
    --------

    Reproduce Figure 2 of :cite:t:`Ramanathan2020`, and plot the bandgap
    energy as a function of temperature.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import astropy.visualization
        import named_arrays as na
        import optika

        T = na.linspace(0, 350, axis="temperature", num=101) * u.K
        energy_gap = optika.sensors.energy_bandgap(T)

        with astropy.visualization.quantity_support():
            fig, ax = plt.subplots()
            na.plt.plot(
                T,
                energy_gap
            )
            ax.set_xlabel(f"temperature ({ax.get_xlabel()})")
            ax.set_ylabel(f"bandgap energy ({ax.get_ylabel()})")

    Notes
    -----

    :cite:t:`Ramanathan2020` gives the bandgap energy as

    .. math::

        E_g(T) = E_g(0) - \frac{a T^2}{T + b}

    where :math:`T` is the temperature of the silicon,
    :math:`E_g(0) = 1.192 \, \text{eV}`,
    :math:`a = 4.9 \times 10^{-4} \, \text{eV / K}`,
    and :math:`b = 655 \, \text{K}`.

    """
    T = temperature.to(u.K, equivalencies=u.temperature())
    energy_gap_0 = 1.1692 * u.eV
    a = 4.9e-4 * u.eV / u.K
    b = 655 * u.K

    return energy_gap_0 - a * np.square(T) / (T + b)


def energy_pair(
    wavelength: u.Quantity | na.ScalarArray,
    temperature: u.Quantity | na.ScalarArray = 300 * u.K,
) -> na.ScalarArray:
    """
    Calculate the average pair-production energy in silicon given by
    :cite:t:`Ramanathan2020`.

    Parameters
    ----------
     wavelength
        The vacuum wavelength of the incident photons.
    temperature
        The temperature of the silicon.

    Examples
    --------

    Compute the pair-production energy as a function of incident photon energy.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import astropy.visualization
        import named_arrays as na
        import optika

        energy = na.geomspace(1, 100, axis="energy", num=1001) * u.eV
        energy_pair = optika.sensors.energy_pair(energy)

        with astropy.visualization.quantity_support():
            fig, ax = plt.subplots()
            na.plt.plot(
                energy,
                energy_pair,
            )
            ax.set_xscale("log")
            ax.set_xlabel(f"incident photon energy ({ax.get_xlabel()})")
            ax.set_ylabel(f"pair-production energy ({ax.get_ylabel()})")

    Notes
    -----
    The pair energy is interpolated between the energies and the temperatures
    of the table of :cite:t:`Ramanathan2020`, which lists the probability of
    each number of pairs, and whose rows below the band gap are empty.
    Between the last energy of the table at which no pairs are made and the
    first at which they are, a fraction of the photons makes a pair.
    That fraction is interpolated between the two rows, as the Monte Carlo
    simulation of :func:`electrons_measured` does, and the pair energy is the
    energy of the photon divided by it.
    Below the table no pairs are made and the pair energy is infinite.
    """
    energy = wavelength.to(u.eV, equivalencies=u.spectral())
    temperature = temperature.to(u.K, equivalencies=u.temperature())

    pn = _probability_of_n_pairs_ramanathan()

    _n = pn.inputs.components["n"]
    _energy = pn.inputs.components["energy"]
    _temperature = pn.inputs.components["temperature"]
    _probability = pn.outputs

    _iqy = (_n * _probability).sum("num_electron")

    # Below the band gap no pairs are made, so the mean number of pairs is
    # zero at the lowest energies of the table, and the energy per pair there
    # is infinite, as it should be.
    with np.errstate(divide="ignore"):
        _energy_pair = _energy / _iqy

    _energy_pair_inf = energy_pair_inf(temperature)

    energy_pair = na.interp(
        x=temperature,
        xp=_temperature,
        fp=_energy_pair,
    )

    energy_pair = na.interp(
        x=energy,
        xp=_energy,
        fp=energy_pair,
        right=_energy_pair_inf.value,
    )

    # Between the last energy of the table at which no pairs are made and the
    # first at which they are, the pair energy interpolated above is infinite,
    # though a fraction of the photons there make a pair according to
    # `probability_of_n_pairs`, which the Monte Carlo simulation samples.
    # So the pair energy there is the energy of the photon over the mean of
    # that distribution, which is still infinite below the table.
    gap = np.isinf(energy_pair)
    if _any(gap):
        pn = probability_of_n_pairs(wavelength, temperature)
        mean = (pn.inputs * pn.outputs).sum("num_electron")
        with np.errstate(divide="ignore", invalid="ignore"):
            energy_pair_gap = energy / mean
        energy_pair_gap = np.where(mean > 0, energy_pair_gap, np.inf * u.eV)
        energy_pair = np.where(gap, energy_pair_gap, energy_pair)

    return energy_pair


def energy_pair_inf(
    temperature: u.Quantity | na.ScalarArray = 300 * u.K,
) -> na.ScalarArray:
    r"""
    The asymptotic electron-hole pair production energy in silicon
    given by :cite:t:`Ramanathan2020`.

    Parameters
    ----------
    temperature
        The temperature of the silicon.

    Notes
    -----

    :cite:t:`Ramanathan2020` gives the mean pair production energy as

    .. math::

        \epsilon_{eh} = 1.7 E_g + 0.084 A + 1.3,

    where :math:`E_g` is the bandgap energy of silicon calculated using
    :func:`energy_bandgap` and
    :math:`A = 5.2 \, \text{eV}^2`.

    """

    A = 5.2 * u.eV**2

    E_g = energy_bandgap(temperature)

    result = 1.7 * E_g + 0.084 * A / u.eV + 1.3 * u.eV

    return result


def quantum_yield_ideal(
    wavelength: u.Quantity | na.ScalarArray,
    temperature: u.Quantity | na.ScalarArray = 300 * u.K,
) -> na.ScalarArray:
    r"""
    Calculate the ideal quantum yield of a silicon detector for a given
    wavelength and temperature using the model given in :cite:t:`Ramanathan2020`.

    Parameters
    ----------
    wavelength
        The vacuum wavelength of the incident photons.
    temperature
        The temperature of the silicon detector.

    Examples
    --------

    Plot the ideal quantum yield vs wavelength

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na
        import optika

        # Define an array of wavelengths
        wavelength = na.geomspace(100, 100000, axis="wavelength", num=1001) << u.AA

        # Compute the quantum yield
        iqy = optika.sensors.quantum_yield_ideal(wavelength)

        # Plot the quantum yield vs wavelength
        fig, ax = plt.subplots()
        na.plt.plot(wavelength, iqy, ax=ax);
        ax.set_xscale("log");
        ax.set_xlabel(f"wavelength ({wavelength.unit:latex_inline})");
        ax.set_ylabel(f"quantum yield ({iqy.unit:latex_inline})");
    """

    energy = wavelength.to(u.eV, equivalencies=u.spectral())

    W = energy_pair(
        wavelength=wavelength,
        temperature=temperature,
    )

    iqy = energy / W

    return iqy * u.electron / u.photon


def fano_factor(
    wavelength: u.Quantity | na.ScalarArray,
    temperature: u.Quantity | na.ScalarArray = 300 * u.K,
) -> na.ScalarArray:
    r"""
    Calculate the Fano factor of a silicon detector for a given
    wavelength and temperature using the model given in :cite:t:`Ramanathan2020`.

    Parameters
    ----------
    wavelength
        The vacuum wavelength of the incident photons.
    temperature
        The temperature of the silicon detector.

    Examples
    --------

    Plot the Fano factor vs wavelength

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na
        import optika

        # Define an array of wavelengths
        wavelength = na.geomspace(100, 100000, axis="wavelength", num=1001) << u.AA

        # Compute the Fano factor
        f = optika.sensors.fano_factor(wavelength)

        # Plot the Fano factor vs wavelength
        fig, ax = plt.subplots()
        na.plt.plot(wavelength, f, ax=ax);
        ax.set_xscale("log");
        ax.set_xlabel(f"wavelength ({wavelength.unit:latex_inline})");
        ax.set_ylabel(f"Fano factor ({f.unit:latex_inline})");

    Notes
    -----
    The Fano factor is interpolated between the energies and the temperatures
    of the table of :cite:t:`Ramanathan2020`, which lists the probability of
    each number of pairs, and whose rows below the band gap are empty.
    Between the last energy of the table at which no pairs are made and the
    first at which they are, a photon makes one pair with a probability
    :math:`p`, which is interpolated between the two rows as the Monte Carlo
    simulation of :func:`electrons_measured` does,
    so the Fano factor is :math:`1 - p`.
    Below the table no pairs are made, nothing varies,
    and the Fano factor is zero.
    """

    energy = wavelength.to(u.eV, equivalencies=u.spectral())
    temperature = temperature.to(u.K, equivalencies=u.temperature())

    pn = _probability_of_n_pairs_ramanathan()

    _n = pn.inputs.components["n"]
    _energy = pn.inputs.components["energy"]
    _temperature = pn.inputs.components["temperature"]
    _probability = pn.outputs

    _iqy = (_n * _probability).sum("num_electron")

    _v = (np.square(_n) * _probability).sum("num_electron")

    # Below the band gap no pairs are made, so both the variance and the mean
    # number of pairs are zero at the lowest energies of the table, where the
    # Fano factor is undefined.
    with np.errstate(invalid="ignore"):
        _fano_factor = (_v - np.square(_iqy)) / _iqy

    _fano_factor_inf = fano_factor_inf(_temperature)

    fano_factor = na.interp(
        x=energy,
        xp=_energy,
        fp=_fano_factor,
        right=_fano_factor_inf.value,
    )

    fano_factor = na.interp(
        x=temperature,
        xp=_temperature,
        fp=fano_factor,
    )

    # Between the last energy of the table at which no pairs are made and the
    # first at which they are, and below the table, the Fano factor
    # interpolated above is undefined.
    # There it is that of `probability_of_n_pairs`, which the Monte Carlo
    # simulation samples, and zero where no pairs are made at all,
    # since nothing varies there.
    gap = np.isnan(fano_factor)
    if _any(gap):
        pn = probability_of_n_pairs(wavelength, temperature)
        mean = (pn.inputs * pn.outputs).sum("num_electron")
        mean_square = (np.square(pn.inputs) * pn.outputs).sum("num_electron")
        with np.errstate(invalid="ignore"):
            fano_gap = (mean_square - np.square(mean)) / mean
        fano_gap = np.where(mean == 0, 0, fano_gap)
        fano_factor = np.where(gap, fano_gap, fano_factor)

    return fano_factor * u.electron / u.photon


def fano_factor_inf(
    temperature: u.Quantity | na.ScalarArray = 300 * u.K,
) -> na.ScalarArray:
    r"""
    The asymptotic Fano factor in silicon given by :cite:t:`Ramanathan2020`.

    Parameters
    ----------
    temperature
        The temperature of the silicon.

    Notes
    -----

    :cite:t:`Ramanathan2020` gives the mean Fano factor as

    .. math::

        \epsilon_{eh} = -0.028 E_g + 0.0015 A + 0.14,

    where :math:`E_g` is the bandgap energy of silicon calculated using
    :func:`energy_bandgap` and
    :math:`A = 5.2 \, \text{eV}^2`.
    """

    temperature = temperature.to(u.K, equivalencies=u.temperature())

    A = 5.2 * u.eV**2

    E_g = energy_bandgap(temperature)

    result = -0.028 * E_g + 0.0015 * A / u.eV + 0.14 * u.eV

    result = result * u.electron / u.photon / u.eV

    return result


def probability_of_n_pairs(
    wavelength: u.Quantity | na.ScalarArray,
    temperature: u.Quantity | na.ScalarArray = 300 * u.K,
) -> na.FunctionArray[na.ScalarArray, na.ScalarArray]:
    r"""
    Calculate the PMF of the number of electron-hole pairs generated in a
    silicon detector for a given wavelength and temperature using the model
    given in :cite:t:`Ramanathan2020`.

    Parameters
    ----------
    wavelength
        The vacuum wavelength of the incident photons.
    temperature
        The temperature of the silicon detector.

    Notes
    -----
    The table of :cite:t:`Ramanathan2020` lists the probabilities of 1 to 20
    pairs, and its rows below the band gap are empty.
    So between the last energy of the table at which no pairs are made and
    the first at which they are, the interpolated probabilities add up to
    less than one, and to zero below the table.
    The rest is the probability that the photon makes no pair.
    """

    energy = wavelength.to(u.eV, equivalencies=u.spectral())
    temperature = temperature.to(u.K, equivalencies=u.temperature())

    pn = _probability_of_n_pairs_ramanathan()

    _n = pn.inputs.components["n"]
    _energy = pn.inputs.components["energy"]
    _temperature = pn.inputs.components["temperature"]
    _probability = pn.outputs

    # Interpolate over temperature by gathering the two bracketing samples
    # and blending them, rather than with `na.interp`, which loops over the
    # ~20,000 elements of the non-interpolated axes in Python.
    # Rename the tabulated temperature axis so that it cannot collide with
    # an axis of the same name on the `temperature` argument.
    axis = "_temperature_interp"
    _temperature = na.ScalarArray(_temperature.ndarray, axes=axis)
    _probability = na.ScalarArray(
        ndarray=_probability.ndarray,
        axes=tuple(axis if ax == "temperature" else ax for ax in _probability.axes),
    )

    num_temperature = _temperature.shape[axis]
    index_upper = np.clip(
        (temperature > _temperature).sum(axis),
        a_min=1,
        a_max=num_temperature - 1,
    )
    index_lower = index_upper - 1
    t_lower = _temperature[{axis: index_lower}]
    t_upper = _temperature[{axis: index_upper}]
    weight = np.clip(
        (temperature - t_lower) / (t_upper - t_lower),
        a_min=0,
        a_max=1,
    )
    p_lower = _probability[{axis: index_lower}]
    p_upper = _probability[{axis: index_upper}]
    probability = p_lower + weight * (p_upper - p_lower)

    probability = na.interp(
        x=energy,
        xp=_energy,
        fp=probability,
    )

    result = na.FunctionArray(
        inputs=_n,
        outputs=probability,
    )

    return result


def electrons_measured(
    photons_absorbed: u.Quantity | na.AbstractScalar,
    wavelength: u.Quantity | na.ScalarArray,
    *,
    absorption: None | u.Quantity | na.AbstractScalar = None,
    thickness_implant: u.Quantity | na.AbstractScalar = _thickness_implant,
    thickness_substrate: None | u.Quantity | na.AbstractScalar = None,
    diffusion: "None | optika.sensors.diffusion.AbstractDiffusionModel" = None,
    width_pixel: (
        None | u.Quantity | na.AbstractScalar | na.AbstractCartesian2dVectorArray
    ) = None,
    cce_backsurface: u.Quantity | na.AbstractScalar = _cce_backsurface,
    temperature: u.Quantity | na.ScalarArray = 300 * u.K,
    axis_xy: None | tuple[str, str] = None,
    wrap: bool = False,
    shape_random: None | dict[str, int] = None,
) -> na.AbstractScalar:
    r"""
    A random sample from the distribution of measured electrons
    given the number of photons absorbed by the light-sensitive layer of the
    sensor.

    This function accounts for both Fano noise and recombination noise due to
    partial-charge collection.

    If any of the values are uncertain, the nominal sample is drawn with
    their nominal values, and each sample of the distribution with that
    sample of every value, as the random samples of :mod:`named_arrays`
    are.

    Parameters
    ----------
    photons_absorbed
        The number of photons absorbed by the light-sensitive layer of the
        sensor.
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
        Required if `diffusion` is given, since the thickness of the
        field-free region, and so how far the charge spreads, depends on it.
        Otherwise, if :obj:`None` (the default), the value given in
        :cite:t:`Stern1994` is used.
    diffusion
        A model of the lateral diffusion of charge in the sensor.
        If :obj:`None` (the default), charge does not diffuse.
        Otherwise, the electrons liberated by each photon spread over the
        pixel grid given by `axis_xy`, as a cloud whose width depends on the
        depth at which the photon was absorbed,
        so `width_pixel` must be given with it, and `axis_xy` too unless
        the pixels have zero width.
    width_pixel
        The size of a single pixel on the sensor.
        A scalar gives square pixels; a
        :class:`named_arrays.AbstractCartesian2dVectorArray` whose ``x``/``y``
        components are the pixel widths along ``axis_xy[0]``/``axis_xy[1]``
        gives rectangular pixels.
        Only used, and then required, if `diffusion` is given.
        A pixel of zero width turns off the effect of diffusion.
    cce_backsurface
        The differential charge collection efficiency on the back surface
        of the sensor.
    temperature
        The temperature of the silicon detector.
        Default is room temperature.
    axis_xy
        The two logical axes corresponding to the pixel grid of the sensor
        along which electrons diffuse.
        Only used if `diffusion` is given, and then required unless the
        pixels have zero width.
        The photons must then vary along both of them,
        since the electrons measured in each pixel are drawn together with
        those of the pixels around it.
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

    Plot the energy spectrum of twenty 6 keV photons emitted from an Fe-55
    radioactive source.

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
        electrons = optika.sensors.electrons_measured(
            photons_absorbed=photons_absorbed,
            wavelength=wavelength,
            shape_random=dict(experiment=num_experiments),
        )

        # Define the histogram bins
        step = 10
        bins = na.arange(
            electrons.value.min()-step/2,
            electrons.value.max()+step/2,
            step=step,
            axis="bin",
        ) * u.electron

        # Compute a histogram of resulting energy spectrum
        hist = na.histogram(
            electrons,
            bins=bins,
            axis="experiment",
        )

        # Plot the histogram
        with astropy.visualization.quantity_support():
            fig, ax = plt.subplots()
            line = na.plt.stairs(
              hist.inputs,
              hist.outputs,
              ax=ax,
            )
    """
    temperature = temperature.to(u.K, equivalencies=u.temperature())

    if absorption is None:
        absorption = optika.chemicals.Chemical("Si").absorption(wavelength)

    _check_diffusion(diffusion, thickness_substrate, width_pixel)

    if thickness_substrate is None:
        thickness_substrate = _thickness_substrate

    spreads = _spreads(diffusion, width_pixel)

    if spreads:
        if axis_xy is None:
            raise ValueError("`axis_xy` must be given with `diffusion`.")
        parameters = diffusion._parameters_monte_carlo(thickness_substrate)
        thickness_depletion = parameters["thickness_depletion"]
        width_backsurface = parameters["width_backsurface"]
        width_depletion = parameters["width_depletion"]
        kind_diffusion = diffusion._kind_monte_carlo
    else:
        # no model, or pixels of zero width,
        # so the electrons stay in the pixel the photon was absorbed in
        thickness_depletion = thickness_substrate
        width_backsurface = width_depletion = 0 * u.um
        width_pixel = 0 * u.um
        kind_diffusion = _monte_carlo_gaussian

    table_transit = _table_transit(kind_diffusion)

    if shape_random is None:
        shape_random = dict()

    width_pixel = _pixel_vector(width_pixel)

    arrays = dict(
        photons_absorbed=photons_absorbed,
        wavelength=wavelength,
        absorption=absorption,
        thickness_implant=thickness_implant,
        thickness_depletion=thickness_depletion,
        thickness_substrate=thickness_substrate,
        width_backsurface=width_backsurface,
        width_depletion=width_depletion,
        width_pixel_x=width_pixel.x,
        width_pixel_y=width_pixel.y,
        cce_backsurface=cce_backsurface,
        temperature=temperature,
    )

    shape = na.broadcast_shapes(*map(na.shape, arrays.values()), shape_random)
    if axis_xy is not None and not set(axis_xy) <= set(shape):
        if spreads:
            raise ValueError(
                f"`photons_absorbed` must vary along both axes of the pixel "
                f"grid, {axis_xy}, if charge diffuses between pixels, "
                f"since the electrons measured in each pixel are drawn "
                f"together with those of the pixels around it, "
                f"got a shape of {shape}."
            )
        # the electrons stay in the pixel of their photon, which needs no grid
        axis_xy = None

    options = dict(
        axis_xy=axis_xy,
        wrap=wrap,
        shape_random=shape_random,
        kind_diffusion=kind_diffusion,
        table_transit=table_transit,
    )

    # The simulation cannot carry uncertain values through it the way
    # arithmetic does, so, as with the random samples of `named_arrays`,
    # the nominal sample is drawn with the nominal values, and each sample of
    # the distribution with that sample of every value.
    if any(isinstance(a, na.AbstractUncertainScalarArray) for a in arrays.values()):
        nominal = {k: na.nominal(a) for k, a in arrays.items()}
        distribution = {k: optika._util._distribution(a) for k, a in arrays.items()}
        return na.UncertainScalarArray(
            nominal=_electrons_measured(**nominal, **options),
            distribution=_electrons_measured(**distribution, **options),
        )

    return _electrons_measured(**arrays, **options)


def _table_transit(kind_diffusion: int) -> np.ndarray:
    """
    The table of the widths, the weights and the reaches of the mixture of
    Gaussians the charge created in the field-free region spreads with,
    or a placeholder if the model of diffusion has no table.

    The placeholder is read-only like the table of the slab model,
    so that Numba compiles one specialization of
    :func:`_electrons_measured_numba` for every model of diffusion.

    Parameters
    ----------
    kind_diffusion
        The kind of the model of diffusion in the Monte Carlo kernel.
    """
    if kind_diffusion == _monte_carlo_slab:
        return _slab._table()
    result = np.zeros((2, 3, 1))
    result.flags.writeable = False
    return result


def _electrons_measured(
    photons_absorbed: u.Quantity | na.AbstractScalar,
    wavelength: u.Quantity | na.AbstractScalar,
    absorption: u.Quantity | na.AbstractScalar,
    thickness_implant: u.Quantity | na.AbstractScalar,
    thickness_depletion: u.Quantity | na.AbstractScalar,
    thickness_substrate: u.Quantity | na.AbstractScalar,
    width_backsurface: u.Quantity | na.AbstractScalar,
    width_depletion: u.Quantity | na.AbstractScalar,
    width_pixel_x: u.Quantity | na.AbstractScalar,
    width_pixel_y: u.Quantity | na.AbstractScalar,
    cce_backsurface: u.Quantity | na.AbstractScalar,
    temperature: u.Quantity | na.AbstractScalar,
    axis_xy: None | tuple[str, str],
    wrap: bool,
    shape_random: dict[str, int],
    kind_diffusion: int,
    table_transit: np.ndarray,
) -> na.ScalarArray:
    """
    The body of :func:`electrons_measured`, given values which are not
    uncertain and the parameters of the charge cloud of the Monte Carlo
    simulation.

    Parameters
    ----------
    photons_absorbed
        The number of photons absorbed by the light-sensitive layer of the
        sensor.
    wavelength
        The vacuum wavelength of the absorbed photons.
    absorption
        The absorption coefficient of silicon per unit perpendicular depth.
    thickness_implant
        The thickness of the implant layer.
    thickness_depletion
        The thickness of the depletion region.
    thickness_substrate
        The thickness of the entire light-sensitive region of the device.
    width_backsurface
        The standard deviation of the charge cloud of a photon absorbed at
        the back surface, before it crosses the depletion region.
    width_depletion
        The standard deviation acquired by charge drifting across the full
        thickness of the depletion region.
    width_pixel_x
        The width of a pixel along the first axis of `axis_xy`.
    width_pixel_y
        The width of a pixel along the second axis of `axis_xy`.
    cce_backsurface
        The differential charge collection efficiency on the back surface
        of the sensor.
    temperature
        The temperature of the silicon detector.
    axis_xy
        The two logical axes of the pixel grid,
        or :obj:`None` if the electrons do not spread over it.
    wrap
        Whether charge diffusing off the grid re-enters the opposite edge.
    shape_random
        Additional shape used to specify the number of samples to draw.
    kind_diffusion
        How the simulation spreads the charge:
        :obj:`~optika.sensors.diffusion._models._monte_carlo_gaussian` or
        :obj:`~optika.sensors.diffusion._models._monte_carlo_slab`.
    table_transit
        The table of the widths, the weights and the reaches of the mixture
        of Gaussians which the charge created in the field-free region
        spreads with, used only if `kind_diffusion` is
        :obj:`~optika.sensors.diffusion._models._monte_carlo_slab`.
    """
    shape = na.broadcast_shapes(
        na.shape(photons_absorbed),
        na.shape(wavelength),
        na.shape(absorption),
        na.shape(thickness_implant),
        na.shape(thickness_depletion),
        na.shape(thickness_substrate),
        na.shape(width_backsurface),
        na.shape(width_depletion),
        na.shape(width_pixel_x),
        na.shape(width_pixel_y),
        na.shape(cce_backsurface),
        na.shape(temperature),
        shape_random,
    )

    if axis_xy is not None:
        axis_x, axis_y = axis_xy
        shape[axis_x] = shape.pop(axis_x)
        shape[axis_y] = shape.pop(axis_y)
    else:
        axis_x = "__dummy_x__"
        axis_y = "__dummy_y__"
        shape[axis_x] = 1
        shape[axis_y] = 1

    photons_absorbed = na.broadcast_to(photons_absorbed, shape)
    absorption = na.broadcast_to(absorption, shape)
    thickness_implant = na.broadcast_to(thickness_implant, shape)
    thickness_depletion = na.broadcast_to(thickness_depletion, shape)
    thickness_substrate = na.broadcast_to(thickness_substrate, shape)
    width_backsurface = na.broadcast_to(width_backsurface, shape)
    width_depletion = na.broadcast_to(width_depletion, shape)
    width_pixel_x = na.broadcast_to(width_pixel_x, shape)
    width_pixel_y = na.broadcast_to(width_pixel_y, shape)
    cce_backsurface = na.broadcast_to(cce_backsurface, shape)

    if not isinstance(cce_backsurface, u.Quantity):
        cce_backsurface = cce_backsurface << u.dimensionless_unscaled

    pmf_pair = probability_of_n_pairs(wavelength, temperature)
    p_n = pmf_pair.outputs
    n = pmf_pair.inputs

    shape_n = na.broadcast_shapes(shape, n.shape)

    p_n = p_n.broadcast_to(shape_n)
    n = n.broadcast_to(shape_n)

    energy_inf = 1 * u.keV
    energy_pair_inf = energy_inf / quantum_yield_ideal(energy_inf, temperature).value
    fano_inf = fano_factor(energy_inf, temperature)

    wavelength = na.broadcast_to(wavelength, shape)
    energy_pair_inf = energy_pair_inf.broadcast_to(shape)
    fano_inf = fano_inf.broadcast_to(shape)

    result = _electrons_measured_quantity(
        photons_absorbed=photons_absorbed.ndarray,
        wavelength=wavelength.ndarray,
        absorption=absorption.ndarray,
        thickness_implant=thickness_implant.ndarray,
        thickness_depletion=thickness_depletion.ndarray,
        thickness_substrate=thickness_substrate.ndarray,
        width_backsurface=width_backsurface.ndarray,
        width_depletion=width_depletion.ndarray,
        width_pixel_x=width_pixel_x.ndarray,
        width_pixel_y=width_pixel_y.ndarray,
        cce_backsurface=cce_backsurface.ndarray,
        p_n=p_n.ndarray,
        n=n.ndarray,
        energy_pair_inf=energy_pair_inf.ndarray,
        fano_inf=fano_inf.ndarray,
        wrap=wrap,
        kind_diffusion=kind_diffusion,
        table_transit=table_transit,
    )

    result = na.ScalarArray(
        ndarray=result,
        axes=tuple(shape),
    )

    if axis_xy is None:
        result = result[{axis_x: 0, axis_y: 0}]

    return result


def _electrons_measured_quantity(
    photons_absorbed: u.Quantity,
    wavelength: u.Quantity,
    absorption: u.Quantity,
    thickness_implant: u.Quantity,
    thickness_depletion: u.Quantity,
    thickness_substrate: u.Quantity,
    width_backsurface: u.Quantity,
    width_depletion: u.Quantity,
    width_pixel_x: u.Quantity,
    width_pixel_y: u.Quantity,
    cce_backsurface: u.Quantity,
    p_n: np.ndarray,
    n: np.ndarray,
    energy_pair_inf: u.Quantity,
    fano_inf: u.Quantity,
    wrap: bool,
    kind_diffusion: int,
    table_transit: np.ndarray,
) -> u.Quantity:

    shape = np.broadcast_shapes(
        photons_absorbed.shape,
        absorption.shape,
        thickness_implant.shape,
        thickness_depletion.shape,
        thickness_substrate.shape,
        width_backsurface.shape,
        width_depletion.shape,
        cce_backsurface.shape,
        width_pixel_x.shape,
        width_pixel_y.shape,
    )

    num_x = shape[~1]
    num_y = shape[~0]

    unit_length = u.mm

    photons_absorbed = photons_absorbed.to_value(u.photon)
    energy = wavelength.to(u.eV, equivalencies=u.spectral())
    absorption = absorption.to_value(1 / unit_length)
    thickness_implant = thickness_implant.to_value(unit_length)
    thickness_depletion = thickness_depletion.to_value(unit_length)
    thickness_substrate = thickness_substrate.to_value(unit_length)
    width_backsurface = width_backsurface.to_value(unit_length)
    width_depletion = width_depletion.to_value(unit_length)
    width_pixel_x = width_pixel_x.to_value(unit_length)
    width_pixel_y = width_pixel_y.to_value(unit_length)
    cce_backsurface = cce_backsurface.to_value(u.dimensionless_unscaled)
    energy_pair_inf = energy_pair_inf.to_value(u.eV)
    fano_inf = fano_inf.to_value(u.electron / u.photon)

    result = _electrons_measured_numba(
        photons_absorbed=photons_absorbed.reshape(-1, num_x, num_y),
        energy=energy.reshape(-1, num_x, num_y),
        absorption=absorption.reshape(-1, num_x, num_y),
        thickness_implant=thickness_implant.reshape(-1, num_x, num_y),
        thickness_depletion=thickness_depletion.reshape(-1, num_x, num_y),
        thickness_substrate=thickness_substrate.reshape(-1, num_x, num_y),
        width_backsurface=width_backsurface.reshape(-1, num_x, num_y),
        width_depletion=width_depletion.reshape(-1, num_x, num_y),
        width_pixel_x=width_pixel_x.reshape(-1, num_x, num_y),
        width_pixel_y=width_pixel_y.reshape(-1, num_x, num_y),
        cce_backsurface=cce_backsurface.reshape(-1, num_x, num_y),
        p_n=p_n.reshape(-1, num_x, num_y, p_n.shape[~0]),
        n=n.reshape(-1, num_x, num_y, n.shape[~0]),
        energy_pair_inf=energy_pair_inf.reshape(-1, num_x, num_y),
        fano_inf=fano_inf.reshape(-1, num_x, num_y),
        wrap=wrap,
        factor_multinomial=_factor_multinomial,
        kind_diffusion=kind_diffusion,
        table_transit=table_transit,
    )

    result = result.reshape(shape)

    result = result << u.electron

    return result


_factor_multinomial = 0.25
"""
The multinomial path in :func:`_diffuse_electrons` is used when the electron
count exceeds this factor times the number of cells in the offset window.
Both paths sample the same distribution; this only selects whichever is
faster. Larger values favor the per-electron path, :obj:`math.inf` forces it,
and ``0`` forces the multinomial path.
"""

_num_window_max = 255
"""
The most integer offsets along each axis that the multinomial path of
:func:`_diffuse_electrons` holds.
Wider clouds are sampled per electron.
"""

_sqrt2 = math.sqrt(2.0)


@numba.njit(cache=True, inline="always")
def _normal_cdf(  # pragma: nocover
    edge: float,
    origin: float,
    scale: float,
) -> float:
    """
    Gaussian CDF at `edge` for mean `origin`, where ``scale = 1/(sigma*sqrt2)``,
    and a step at `origin` for zero sigma, where `scale` is infinite.
    """
    if scale == math.inf:
        return 1.0 if edge > origin else 0.0
    t = (edge - origin) * scale
    # beyond six, the error function is one to double precision
    if t > 6:
        return 1.0
    if t < -6:
        return 0.0
    return 0.5 * (1.0 + math.erf(t))


@numba.njit(cache=True)
def _mass_window(  # pragma: nocover
    out: np.ndarray,
    row: int,
    half: int,
    origin: float,
    sigma: float,
    weight: float,
) -> None:
    """
    The fraction of the charge of one Gaussian which lands at each integer
    offset of a window, times `weight`, with the charge beyond the window
    in its edge offsets.

    Parameters
    ----------
    out
        The array whose row `row` holds the fraction at each offset from
        ``-half`` to ``half`` in its first ``2 * half + 1`` elements,
        filled in place.
    row
        The row of `out` to fill.
    half
        The largest offset of the window.
    origin
        The sub-pixel origin of the charge, in ``[-0.5, 0.5]``.
    sigma
        The standard deviation of the Gaussian, in pixels.
        Zero keeps the charge at offset zero.
    weight
        The factor every fraction is multiplied by.
    """
    scale = math.inf
    if sigma > 0:
        scale = 1.0 / (sigma * _sqrt2)
    lower = 0.0
    last = 2 * half
    for a in range(last + 1):
        upper = 1.0
        if a < last:
            upper = _normal_cdf(a - half + 0.5, origin, scale)
        out[row, a] = weight * (upper - lower)
        lower = upper


@numba.njit(cache=True, inline="always")
def _offset_center_out(  # pragma: nocover
    j: int,
) -> int:
    """The `j`-th integer offset visited from zero outward: 0, 1, -1, 2, -2, ..."""
    half = (j + 1) // 2
    return half if j % 2 == 1 else -half


@numba.njit(cache=True, inline="always")
def _binomial_remaining(  # pragma: nocover
    n: int,
    mass: float,
    remaining: float,
    last: bool,
) -> int:
    """
    The number of `n` electrons which land in a bin holding `mass` of the
    `remaining` probability, every one of them in the last bin.
    """
    if last or mass >= remaining:
        return n
    if mass <= 0:
        return 0
    return np.random.binomial(n, mass / remaining)


@numba.njit(cache=True, inline="always")
def _diffuse_electrons(  # pragma: nocover
    result: np.ndarray,
    i: int,
    x: int,
    y: int,
    m: int,
    u: float,
    v: float,
    sigma_x: np.ndarray,
    sigma_y: np.ndarray,
    weight: np.ndarray,
    reach: np.ndarray,
    num_x: int,
    num_y: int,
    wrap: bool,
    factor_multinomial: float,
    scratch: np.ndarray,
) -> None:
    """
    Diffuse `m` electrons originating in pixel ``(x, y)`` of image
    ``result[i]`` and deposit the (integer) counts in place.

    The charge cloud is a mixture of Gaussians.
    Each electron is drawn from Gaussian ``k`` with probability
    ``weight[k]``, and lands at an integer offset distributed as
    ``round(gauss(u, sigma_x[k])), round(gauss(v, sigma_y[k]))``,
    so the counts are marginally multinomial and the total charge is conserved
    exactly (up to electrons diffusing off the sensor when `wrap` is
    :obj:`False`).

    For small `m` the offsets are sampled per electron. For large `m` the
    electrons are partitioned across a bounded window of integer offsets via
    conditional binomials, with per-bin probabilities given by the mixture
    integrated over each pixel (a weighted sum over the Gaussians of products
    of :func:`math.erf` differences). The two paths sample the same
    distribution, but for photons that liberate many electrons the partition
    costs ``O(window)`` rather than ``O(m)``.
    The window reaches as far as the farthest of the Gaussians reaches,
    so the charge beyond it, which is folded into its edge bins so that the
    total is still conserved exactly, is at most the fraction
    :obj:`~optika.sensors.diffusion._slab._mass_beyond_reach` of the cloud.
    Clouds too wide for the window to fit in `scratch` are sampled per
    electron.

    Parameters
    ----------
    result
        The output image stack, indexed ``result[i, x, y]``. Modified in place.
    i
        Index of the image within the stack.
    x, y
        The pixel the electrons originate from.
    m
        The number of electrons to diffuse.
    u, v
        The sub-pixel origin of the electrons within pixel ``(x, y)``, each in
        ``[-0.5, 0.5]``. Shared by all `m` electrons of one photon.
    sigma_x, sigma_y
        The standard deviation of each Gaussian along each axis, in pixels.
        Zero along an axis keeps the electrons in the column (or row) of
        pixels they originate from.
    weight
        The probability of each Gaussian, summing to one.
    reach
        The number of its own standard deviations each Gaussian reaches,
        as in :func:`optika.sensors.diffusion._slab._reach`.
    num_x, num_y
        The shape of the image.
    wrap
        Whether charge diffusing off the sensor re-enters the opposite edge.
        If :obj:`False`, it is lost.
    factor_multinomial
        See :obj:`_factor_multinomial`.
    scratch
        Working space for the multinomial path, of shape
        ``(2 * weight.size, _num_window_max)``.
    """

    if m <= 0:
        return

    num = weight.size

    # The window reaches as far as the farthest Gaussian, which from any
    # origin within the pixel is at least as far as the edges of the window.
    reach_x = 0.0
    reach_y = 0.0
    for k in range(num):
        reach_x = max(reach_x, reach[k] * sigma_x[k])
        reach_y = max(reach_y, reach[k] * sigma_y[k])
    half_x = int(math.ceil(reach_x))
    half_y = int(math.ceil(reach_y))
    num_window_x = 2 * half_x + 1
    num_window_y = 2 * half_y + 1

    # For few electrons, per-electron sampling is cheaper than partitioning
    # the window.
    per_electron = m < factor_multinomial * num_window_x * num_window_y
    if per_electron or max(num_window_x, num_window_y) > scratch.shape[1]:
        for _ in range(m):
            k = 0
            if num > 1:
                r = random.random()
                total = weight[0]
                while r >= total and k < num - 1:
                    k += 1
                    total += weight[k]
            p = 0
            q = 0
            if sigma_x[k] > 0:
                p = round(random.gauss(u, sigma_x[k]))
            if sigma_y[k] > 0:
                q = round(random.gauss(v, sigma_y[k]))
            x_e = x + p
            y_e = y + q
            if wrap:
                result[i, x_e % num_x, y_e % num_y] += 1
            elif (0 <= x_e < num_x) and (0 <= y_e < num_y):
                result[i, x_e, y_e] += 1
        return

    # Many electrons: the fraction of the charge of each Gaussian at each
    # offset along x in the first rows of `scratch`, with the weight of the
    # Gaussian folded in, and along y in the next rows.
    for k in range(num):
        _mass_window(scratch, k, half_x, u, sigma_x[k], weight[k])
        _mass_window(scratch, num + k, half_y, v, sigma_y[k], 1.0)

    # Partition the electrons across x offsets, then partition each occupied
    # column across y offsets, via conditional binomials. This samples the
    # multinomial distribution with probabilities
    # sum_k weight[k] * P_x(k_x | k) * P_y(k_y | k).
    # The offsets are visited from the center outward, so the partition
    # usually places every electron before it reaches the edges.
    rem_x = m
    remaining_x = 1.0
    for jx in range(num_window_x):
        if rem_x == 0:
            break
        kx = half_x + _offset_center_out(jx)
        mass = 0.0
        for k in range(num):
            mass += scratch[k, kx]
        n_kx = _binomial_remaining(rem_x, mass, remaining_x, jx == num_window_x - 1)
        remaining_x -= mass
        rem_x -= n_kx
        if n_kx == 0:
            continue

        x_e = x + kx - half_x
        if wrap:
            ix = x_e % num_x
        elif 0 <= x_e < num_x:
            ix = x_e
        else:
            # the whole column diffused off the sensor and is lost
            continue

        rem_y = n_kx
        remaining_y = mass
        for jy in range(num_window_y):
            if rem_y == 0:
                break
            ky = half_y + _offset_center_out(jy)
            mass_column = 0.0
            for k in range(num):
                mass_column += scratch[k, kx] * scratch[num + k, ky]
            n_ky = _binomial_remaining(
                rem_y,
                mass_column,
                remaining_y,
                jy == num_window_y - 1,
            )
            remaining_y -= mass_column
            rem_y -= n_ky
            if n_ky == 0:
                continue

            y_e = y + ky - half_y
            if wrap:
                result[i, ix, y_e % num_y] += n_ky
            elif 0 <= y_e < num_y:
                result[i, ix, y_e] += n_ky


@numba.njit(
    cache=True,
    fastmath=True,
    parallel=True,
)
def _electrons_measured_numba(  # pragma: nocover
    photons_absorbed: np.ndarray,
    energy: np.ndarray,
    absorption: np.ndarray,
    thickness_implant: np.ndarray,
    thickness_depletion: np.ndarray,
    thickness_substrate: np.ndarray,
    width_backsurface: np.ndarray,
    width_depletion: np.ndarray,
    width_pixel_x: np.ndarray,
    width_pixel_y: np.ndarray,
    cce_backsurface: np.ndarray,
    p_n: np.ndarray,
    n: np.ndarray,
    energy_pair_inf: np.ndarray,
    fano_inf: np.ndarray,
    wrap: bool,
    factor_multinomial: float,
    kind_diffusion: int,
    table_transit: np.ndarray,
) -> np.ndarray:

    num_i, num_x, num_y, num_n = p_n.shape

    result = np.zeros((num_i, num_x, num_y))

    num_gaussian = table_transit.shape[2]
    weight_one = np.ones(1)
    reach_one = np.full(1, _slab._reach(1.0, 1))

    for i in numba.prange(num_i):
        # the width each Gaussian of the mixture acquires crossing the
        # field-free region, its weight, its reach, and its total width in
        # pixels along each axis
        width_transit = np.empty(num_gaussian)
        weight_transit = np.empty(num_gaussian)
        reach_transit = np.empty(num_gaussian)
        sigma_x = np.empty(num_gaussian)
        sigma_y = np.empty(num_gaussian)
        # the width of a single Gaussian along each axis
        sigma_x_one = np.empty(1)
        sigma_y_one = np.empty(1)
        scratch = np.empty((2 * num_gaussian, _num_window_max))
        for x in range(num_x):
            for y in range(num_y):
                num_photon = int(photons_absorbed[i, x, y])
                energy_i = energy[i, x, y]
                a = absorption[i, x, y]
                W = thickness_implant[i, x, y]
                h_0 = cce_backsurface[i, x, y]
                cmf_i = np.cumsum(p_n[i, x, y])
                n_i = n[i, x, y]
                energy_pair_inf_i = energy_pair_inf[i, x, y]
                fano_inf_i = fano_inf[i, x, y]
                z_substrate = thickness_substrate[i, x, y]
                z_d = thickness_depletion[i, x, y]
                z_ff = z_substrate - z_d
                w_backsurface = width_backsurface[i, x, y]
                w_depletion = width_depletion[i, x, y]
                wp_x = width_pixel_x[i, x, y]
                wp_y = width_pixel_y[i, x, y]

                # guard against a non-absorbing medium (a == 0), where the
                # reciprocal absorption length is undefined
                d = 1 / a if a > 0 else 0.0

                # every photon is absorbed within the substrate, so sample the
                # depth from the exponential truncated to [0, z_substrate)
                fraction_absorbed = 1 - math.exp(-a * z_substrate)

                mean_inf = energy_i / energy_pair_inf_i
                std_inf = math.sqrt(fano_inf_i * mean_inf)

                low_energy = energy_i <= 50

                for j in range(num_photon):
                    if low_energy:
                        x_ij = random.uniform(0, 1)

                        # near the band gap the probabilities add up to less
                        # than one, and the rest is the probability that
                        # the photon makes no pair
                        n_ij = 0
                        for k_ij in range(num_n):
                            if cmf_i[k_ij] > x_ij:
                                n_ij = n_i[k_ij]
                                break

                    else:
                        n_ij = random.normalvariate(
                            mu=mean_inf,
                            sigma=std_inf,
                        )
                        n_ij = round(n_ij)

                    y_ij = random.uniform(0, 1)
                    if a > 0:
                        z_ij = -d * math.log(1 - y_ij * fraction_absorbed)
                    else:
                        # with no absorption the truncated-exponential depth
                        # distribution reduces to a uniform one over [0, z_substrate)
                        z_ij = y_ij * z_substrate

                    if z_ij < W:
                        h_ij = h_0 + (1 - h_0) * z_ij / W
                    else:
                        h_ij = 1

                    m_ij = np.random.binomial(n=n_ij, p=h_ij)

                    u = random.uniform(-0.5, 0.5)
                    v = random.uniform(-0.5, 0.5)

                    if kind_diffusion == _monte_carlo_slab and z_ij < z_ff:
                        # the mixture of Gaussians of
                        # `optika.sensors.diffusion.SlabDiffusionModel`
                        variance_d = 0.0
                        if w_depletion > 0:
                            g = 1.0
                            if z_d > 0:
                                g = min(max((z_substrate - z_ij) / z_d, 0.0), 1.0)
                            variance_d = w_depletion**2 * g
                        _slab._mixture(
                            delta=1 - z_ij / z_ff,
                            table=table_transit,
                            width=width_transit,
                            weight=weight_transit,
                            reach=reach_transit,
                        )
                        scale_x = z_ff / wp_x if wp_x > 0 else 0.0
                        scale_y = z_ff / wp_y if wp_y > 0 else 0.0
                        for k in range(num_gaussian):
                            w_k = width_transit[k]
                            if variance_d > 0:
                                w_k = math.sqrt(w_k * w_k + variance_d / z_ff**2)
                            sigma_x[k] = w_k * scale_x
                            sigma_y[k] = w_k * scale_y
                        sx = sigma_x
                        sy = sigma_y
                        wt = weight_transit
                        rc = reach_transit
                        spread = True
                    else:
                        # the width of the charge cloud at this depth, as in
                        # `optika.sensors.diffusion.JanesickDiffusionModel.width`
                        w_ff = 0.0
                        if z_ij < z_ff:
                            w_ff = w_backsurface * math.sqrt(1 - z_ij / z_ff)
                        w_d = 0.0
                        if w_depletion > 0:
                            g = 1.0
                            if z_d > 0:
                                g = min(max((z_substrate - z_ij) / z_d, 0.0), 1.0)
                            w_d = w_depletion * math.sqrt(g)
                        w = math.hypot(w_ff, w_d)

                        # a pixel of zero width along an axis turns off the
                        # spread along that axis, as in
                        # `optika.sensors.diffusion.AbstractDiffusionModel.kernel`
                        sigma_x_one[0] = w / wp_x if wp_x > 0 else 0.0
                        sigma_y_one[0] = w / wp_y if wp_y > 0 else 0.0
                        sx = sigma_x_one
                        sy = sigma_y_one
                        wt = weight_one
                        rc = reach_one
                        spread = sigma_x_one[0] > 0 or sigma_y_one[0] > 0

                    # both models share this one call, since Numba inlines
                    # the body of `_diffuse_electrons` at every call site,
                    # and a second copy makes the kernel much slower to compile
                    if spread:
                        _diffuse_electrons(
                            result=result,
                            i=i,
                            x=x,
                            y=y,
                            m=m_ij,
                            u=u,
                            v=v,
                            sigma_x=sx,
                            sigma_y=sy,
                            weight=wt,
                            reach=rc,
                            num_x=num_x,
                            num_y=num_y,
                            wrap=wrap,
                            factor_multinomial=factor_multinomial,
                            scratch=scratch,
                        )
                    else:
                        # no diffusion: all of the electrons stay in the
                        # pixel the photon was absorbed in
                        result[i, x, y] += m_ij

    return result
