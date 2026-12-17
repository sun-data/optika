from typing import Callable
import warnings
import pytest
import numpy as np
import numba
import astropy.units as u
import named_arrays as na
import optika
from . import _ramanathan_2020

_wavelength = [
    300 * u.nm,
    5 * u.eV,
    na.geomspace(1, 10000, axis="wavelength", num=7) << u.AA,
]

_temperture = [
    300 * u.K,
    na.linspace(0, 300, axis="temperature", num=5) << u.K,
]


@pytest.mark.parametrize("temperature", _temperture)
def test_energy_bandgap(
    temperature: u.Quantity | na.AbstractScalar,
):
    result = _ramanathan_2020.energy_bandgap(
        temperature=temperature,
    )

    assert np.all(result >= 0 * u.eV)
    assert result.shape == temperature.shape


@pytest.mark.parametrize("wavelength", _wavelength)
@pytest.mark.parametrize("temperature", _temperture)
def test_energy_pair(
    wavelength: u.Quantity | na.AbstractScalar,
    temperature: u.Quantity | na.AbstractScalar,
):
    result = _ramanathan_2020.energy_pair(
        wavelength=wavelength,
        temperature=temperature,
    )

    assert np.all(result >= 0 * u.eV)
    assert result.shape == na.shape_broadcasted(wavelength, temperature)


@pytest.mark.parametrize("temperature", _temperture)
def test_energy_pair_inf(
    temperature: u.Quantity | na.AbstractScalar,
):
    result = _ramanathan_2020.energy_pair_inf(
        temperature=temperature,
    )

    assert np.all(result >= 0 * u.eV)
    assert result.shape == temperature.shape


@pytest.mark.parametrize("wavelength", _wavelength)
@pytest.mark.parametrize("temperature", _temperture)
def test_quantum_yield_ideal(
    wavelength: u.Quantity | na.AbstractScalar,
    temperature: u.Quantity | na.AbstractScalar,
):
    result = _ramanathan_2020.quantum_yield_ideal(
        wavelength=wavelength,
        temperature=temperature,
    )

    assert np.all(result >= 0 * u.electron / u.photon)
    assert result.shape == na.shape_broadcasted(wavelength, temperature)


@pytest.mark.parametrize("wavelength", _wavelength)
@pytest.mark.parametrize("temperature", _temperture)
def test_fano_factor(
    wavelength: u.Quantity | na.AbstractScalar,
    temperature: u.Quantity | na.AbstractScalar,
):
    result = _ramanathan_2020.fano_factor(
        wavelength=wavelength,
        temperature=temperature,
    )

    assert np.all(result >= 0 * u.electron / u.photon)
    assert result.shape == na.shape_broadcasted(wavelength, temperature)


@pytest.mark.parametrize(
    argnames="function",
    argvalues=[
        _ramanathan_2020.energy_pair,
        _ramanathan_2020.fano_factor,
    ],
)
@pytest.mark.parametrize("wavelength", _wavelength)
@pytest.mark.parametrize("temperature", _temperture)
def test_below_bandgap_quiet(
    function: Callable[..., na.AbstractScalar],
    wavelength: u.Quantity | na.AbstractScalar,
    temperature: u.Quantity | na.AbstractScalar,
):
    """
    The table these are computed from includes energies below the band gap,
    where no pairs are made, and dividing by that mean of zero must not warn,
    whatever the wavelength asked for.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        function(wavelength=wavelength, temperature=temperature)


@pytest.mark.parametrize("temperature", _temperture)
def test_fano_factor_inf(
    temperature: u.Quantity | na.AbstractScalar,
):
    result = _ramanathan_2020.fano_factor_inf(
        temperature=temperature,
    )

    assert np.all(result >= 0 * u.electron / u.photon)
    assert result.shape == temperature.shape


@pytest.mark.parametrize(
    argnames="wavelength",
    argvalues=[
        5 * u.AA,
        na.geomspace(2, 5000, axis="wavelength", num=11) << u.AA,
    ],
)
@pytest.mark.parametrize(
    argnames="temperature",
    argvalues=[
        0 * u.K,
        200 * u.K,
        350 * u.K,
        na.linspace(10, 290, axis="temperature", num=5) << u.K,
    ],
)
def test_probability_of_n_pairs(
    wavelength: u.Quantity | na.ScalarArray,
    temperature: u.Quantity | na.ScalarArray,
):
    result = _ramanathan_2020.probability_of_n_pairs(
        wavelength=wavelength,
        temperature=temperature,
    )

    pn = _ramanathan_2020._probability_of_n_pairs_ramanathan()
    expected = na.interp(
        x=temperature.to(u.K, equivalencies=u.temperature()),
        xp=pn.inputs.components["temperature"],
        fp=pn.outputs,
    )
    expected = na.interp(
        x=wavelength.to(u.eV, equivalencies=u.spectral()),
        xp=pn.inputs.components["energy"],
        fp=expected,
    )

    assert np.allclose(result.outputs, expected, atol=1e-12)

    total = result.outputs.sum("num_electron")
    assert np.allclose(total, 1)


@pytest.mark.parametrize(
    argnames="photons_absorbed",
    argvalues=[
        na.broadcast_to((100 * u.photon).astype(int), dict(pixel_x=2, pixel_y=2)),
    ],
)
@pytest.mark.parametrize(
    argnames="axis_xy",
    argvalues=[
        None,
        ("pixel_x", "pixel_y"),
    ],
)
@pytest.mark.parametrize(
    argnames="wavelength,absorption",
    argvalues=[
        (
            w,
            None,
        )
        for w in _wavelength
    ],
)
@pytest.mark.parametrize(
    argnames="thickness_implant",
    argvalues=[
        2000 * u.AA,
    ],
)
@pytest.mark.parametrize(
    argnames="cce_backsurface",
    argvalues=[
        0.5,
    ],
)
@pytest.mark.parametrize(
    argnames="width_pixel",
    argvalues=[
        15 * u.um,
    ],
)
@pytest.mark.parametrize("temperature", _temperture)
def test_electrons_measured(
    photons_absorbed: u.Quantity | na.AbstractScalar,
    wavelength: u.Quantity | na.ScalarArray,
    absorption: u.Quantity | na.AbstractScalar,
    thickness_implant: u.Quantity | na.AbstractScalar,
    cce_backsurface: u.Quantity | na.AbstractScalar,
    temperature: u.Quantity | na.ScalarArray,
    width_pixel: u.Quantity | na.AbstractCartesian2dVectorArray,
    axis_xy: None | tuple[str, str],
):
    result = _ramanathan_2020.electrons_measured(
        photons_absorbed=photons_absorbed,
        wavelength=wavelength,
        absorption=absorption,
        thickness_implant=thickness_implant,
        width_pixel=width_pixel,
        cce_backsurface=cce_backsurface,
        temperature=temperature,
        axis_xy=axis_xy,
    )

    assert np.all(result >= 0 * u.electron)

    shape = na.shape_broadcasted(
        photons_absorbed,
        wavelength,
        absorption,
        thickness_implant,
        cce_backsurface,
        temperature,
    )

    assert result.shape == shape


def test_electrons_measured_diffusion() -> None:
    """
    Inject many photons into a single pixel and check that the spatial spread
    of the diffused charge matches the analytic charge-diffusion width given by
    :meth:`optika.sensors.diffusion.JanesickDiffusionModel.width_average`.
    """
    num = 41
    axis_xy = ("pixel_x", "pixel_y")

    absorption = 1 / u.um
    thickness_substrate = 14 * u.um
    thickness_depletion = 0 * u.um
    width_pixel = 3 * u.um

    # Place all of the photons in the central pixel of an otherwise empty grid.
    photons = np.zeros((num, num))
    photons[num // 2, num // 2] = 20000
    photons = na.ScalarArray(photons << u.photon, axes=axis_xy).astype(int)

    electrons = _ramanathan_2020.electrons_measured(
        photons_absorbed=photons,
        wavelength=500 * u.nm,
        absorption=absorption,
        thickness_implant=0 * u.um,
        thickness_substrate=thickness_substrate,
        diffusion=optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=thickness_depletion
        ),
        width_pixel=width_pixel,
        cce_backsurface=1,
        axis_xy=axis_xy,
    )

    # The diffused charge should spread beyond the central pixel.
    assert electrons[{axis_xy[0]: num // 2, axis_xy[1]: num // 2}] < electrons.sum(
        axis_xy
    )

    # Physical offset of each pixel from the center of the grid.
    offset_x = (na.arange(0, num, axis=axis_xy[0]) - num // 2) * width_pixel
    offset_y = (na.arange(0, num, axis=axis_xy[1]) - num // 2) * width_pixel

    total = electrons.sum(axis_xy)
    mean_x = (electrons * offset_x).sum(axis_xy) / total
    mean_y = (electrons * offset_y).sum(axis_xy) / total
    var_x = (electrons * np.square(offset_x - mean_x)).sum(axis_xy) / total
    var_y = (electrons * np.square(offset_y - mean_y)).sum(axis_xy) / total
    std_measured = np.sqrt((var_x + var_y) / 2)

    std_expected = optika.sensors.diffusion.JanesickDiffusionModel(
        thickness_depletion=thickness_depletion,
    ).width_average(absorption, thickness_substrate)

    assert np.allclose(std_measured, std_expected, rtol=0.05)


@pytest.mark.parametrize(
    argnames="diffusion",
    argvalues=[
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=8 * u.um,
            width_backsurface=4 * u.um,
        ),
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=8 * u.um,
            width_depletion=1.5 * u.um,
        ),
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=8 * u.um,
            width_backsurface=4 * u.um,
            width_depletion=1.5 * u.um,
        ),
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=14 * u.um,
            width_depletion=3 * u.um,
        ),
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=20 * u.um,
            width_depletion=3 * u.um,
        ),
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=8 * u.um,
        ),
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=8 * u.um,
            width_depletion=1.5 * u.um,
        ),
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=14 * u.um,
            width_depletion=3 * u.um,
        ),
    ],
)
@pytest.mark.parametrize(
    argnames="wavelength",
    argvalues=[
        500 * u.nm,
        20 * u.AA,
    ],
)
def test_electrons_measured_diffusion_profile(
    diffusion: optika.sensors.diffusion.AbstractDiffusionModel,
    wavelength: u.Quantity,
) -> None:
    """
    The spread of the diffused charge matches the width given by
    :meth:`~optika.sensors.diffusion.AbstractDiffusionModel.width_average`
    when the width at the back surface differs from the thickness of the
    field-free region, when the charge also spreads in the depletion region,
    including a sensor with no field-free region at all,
    and when each electron is drawn from a mixture of Gaussians,
    for photons which liberate one electron each and photons which liberate
    many, whose clouds may be too wide for the multinomial path.
    """
    # wide enough to hold the exponential tails of the slab model
    num = 161
    axis_xy = ("pixel_x", "pixel_y")

    absorption = 1 / u.um
    thickness_substrate = 14 * u.um
    width_pixel = 0.5 * u.um

    photons = np.zeros((num, num))
    photons[num // 2, num // 2] = 20000
    photons = na.ScalarArray(photons << u.photon, axes=axis_xy).astype(int)

    electrons = _ramanathan_2020.electrons_measured(
        photons_absorbed=photons,
        wavelength=wavelength,
        absorption=absorption,
        thickness_implant=0 * u.um,
        thickness_substrate=thickness_substrate,
        diffusion=diffusion,
        width_pixel=width_pixel,
        cce_backsurface=1,
        axis_xy=axis_xy,
    )

    offset_x = (na.arange(0, num, axis=axis_xy[0]) - num // 2) * width_pixel
    offset_y = (na.arange(0, num, axis=axis_xy[1]) - num // 2) * width_pixel

    total = electrons.sum(axis_xy)
    var_x = (electrons * np.square(offset_x)).sum(axis_xy) / total
    var_y = (electrons * np.square(offset_y)).sum(axis_xy) / total

    # Binning an electron into the pixel it lands in, from a sub-pixel origin
    # that is uniform over the pixel, adds a sixth of a square pixel to the
    # variance of its offset.
    std_measured = np.sqrt((var_x + var_y) / 2 - np.square(width_pixel) / 6)

    std_expected = diffusion.width_average(absorption, thickness_substrate)

    assert np.allclose(std_measured, std_expected, rtol=0.03)


@pytest.mark.parametrize(
    argnames="diffusion",
    argvalues=[
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=7.85 * u.um,
        ),
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=7.85 * u.um,
            width_backsurface=4 * u.um,
            width_depletion=1.5 * u.um,
        ),
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=7.55 * u.um,
        ),
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=7.55 * u.um,
            width_depletion=1.5 * u.um,
        ),
    ],
)
@pytest.mark.parametrize(
    argnames="absorption",
    argvalues=[
        0.05 / u.um,
        1 / u.um,
    ],
)
@pytest.mark.parametrize(
    argnames="width_pixel",
    argvalues=[
        13 * u.um,
        na.Cartesian2dVectorArray(0, 13) * u.um,
    ],
)
def test_electrons_measured_kernel(
    diffusion: optika.sensors.diffusion.AbstractDiffusionModel,
    absorption: u.Quantity,
    width_pixel: u.Quantity | na.AbstractCartesian2dVectorArray,
) -> None:
    """
    The fraction of the charge from a pixel collected in it and in each of
    its neighbors is the kernel of the model of diffusion,
    for photons absorbed throughout the sensor as well as for photons
    absorbed near the back surface,
    and for pixels of zero width along one axis, which turns off the spread
    along that axis.
    """
    num = 9
    axis_xy = ("pixel_x", "pixel_y")
    thickness_substrate = 14 * u.um

    photons = np.zeros((num, num))
    photons[num // 2, num // 2] = 200000
    photons = na.ScalarArray(photons << u.photon, axes=axis_xy).astype(int)

    electrons = _ramanathan_2020.electrons_measured(
        photons_absorbed=photons,
        wavelength=500 * u.nm,
        absorption=absorption,
        thickness_implant=0 * u.um,
        thickness_substrate=thickness_substrate,
        diffusion=diffusion,
        width_pixel=width_pixel,
        cce_backsurface=1,
        axis_xy=axis_xy,
    )
    result = electrons / electrons.sum(axis_xy)

    kernel = diffusion.kernel_average(
        absorption=absorption,
        thickness_substrate=thickness_substrate,
        width_pixel=width_pixel,
        axis_x=axis_xy[0],
        axis_y=axis_xy[1],
        num=num,
    )

    assert np.allclose(result, kernel.outputs, atol=0.004)


def test_electrons_measured_wrap() -> None:
    """
    On a grid small compared to the diffusion width, charge that diffuses off
    the grid is lost when ``wrap=False`` but retained (toroidally) when
    ``wrap=True``, so the wrapped grid holds strictly more charge.
    """
    num = 3
    axis_xy = ("pixel_x", "pixel_y")

    photons = np.zeros((num, num))
    photons[num // 2, num // 2] = 5000
    photons = na.ScalarArray(photons << u.photon, axes=axis_xy).astype(int)

    kwargs = dict(
        photons_absorbed=photons,
        wavelength=500 * u.nm,
        absorption=1 / u.um,
        thickness_implant=0 * u.um,
        thickness_substrate=14 * u.um,
        diffusion=optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=0 * u.um
        ),
        width_pixel=2 * u.um,
        cce_backsurface=1,
        axis_xy=axis_xy,
    )

    total_drop = _ramanathan_2020.electrons_measured(**kwargs, wrap=False).sum(axis_xy)
    total_wrap = _ramanathan_2020.electrons_measured(**kwargs, wrap=True).sum(axis_xy)

    assert total_wrap > total_drop


def test_electrons_measured_zero_pixels() -> None:
    """
    A pixel of zero width turns off the effect of diffusion,
    so the electrons stay in the pixel the photon was absorbed in,
    and the simulation needs no pixel grid.
    """
    num = 5
    axis_xy = ("pixel_x", "pixel_y")

    photons = np.zeros((num, num))
    photons[num // 2, num // 2] = 1000
    photons = na.ScalarArray(photons << u.photon, axes=axis_xy).astype(int)

    kwargs = dict(
        photons_absorbed=photons,
        wavelength=304 * u.AA,
        thickness_substrate=14 * u.um,
        diffusion=optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=2 * u.um,
        ),
        width_pixel=0 * u.um,
    )

    result = _ramanathan_2020.electrons_measured(**kwargs, axis_xy=axis_xy)
    center = result[{axis_xy[0]: num // 2, axis_xy[1]: num // 2}]
    assert center > 0 * u.electron
    assert np.all(result.sum(axis_xy) == center)

    result = _ramanathan_2020.electrons_measured(**kwargs)
    assert result.shape == photons.shape


def test_table_transit() -> None:
    """
    The placeholder table has the same Numba type as the table of the slab
    model, so every model of diffusion shares one compiled Monte Carlo kernel.
    """
    models = optika.sensors.diffusion._models
    slab = _ramanathan_2020._table_transit(models._monte_carlo_slab)
    gaussian = _ramanathan_2020._table_transit(models._monte_carlo_gaussian)
    assert numba.typeof(gaussian) == numba.typeof(slab)


@pytest.mark.parametrize(
    argnames="uncertain",
    argvalues=[
        "photons",
        "diffusion",
    ],
)
def test_electrons_measured_uncertain(
    uncertain: str,
) -> None:
    """
    Uncertain values give an uncertain sample, whose nominal sample is drawn
    with the nominal values, and each sample of whose distribution is drawn
    with that sample of every value.
    """
    axis_xy = ("pixel_x", "pixel_y")
    shape = dict(pixel_x=16, pixel_y=16)
    wavelength = 304 * u.AA

    photons = na.broadcast_to(100 * u.photon, shape).astype(int)
    photons_distribution = photons
    thickness_depletion = 7 * u.um
    if uncertain == "photons":
        photons_distribution = na.ScalarArray(
            ndarray=np.array([50, 100, 200]) << u.photon,
            axes="_distribution",
        )
        photons_distribution = photons_distribution + 0 * photons
        photons = na.UncertainScalarArray(photons, photons_distribution)
    else:
        thickness_depletion = na.UncertainScalarArray(
            nominal=thickness_depletion,
            distribution=na.ScalarArray([4, 7, 10] * u.um, axes="_distribution"),
        )

    result = _ramanathan_2020.electrons_measured(
        photons_absorbed=photons,
        wavelength=wavelength,
        thickness_implant=0 * u.um,
        thickness_substrate=14 * u.um,
        diffusion=optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=thickness_depletion,
        ),
        width_pixel=13 * u.um,
        cce_backsurface=1,
        axis_xy=axis_xy,
        wrap=True,
    )

    assert isinstance(result, na.UncertainScalarArray)
    assert result.nominal.shape == shape
    assert result.distribution.shape == dict(_distribution=3) | shape
    assert np.all(result >= 0 * u.electron)

    # the grid is periodic, so diffusion keeps every electron,
    # and each sample has the electrons of its own photons
    iqy = _ramanathan_2020.quantum_yield_ideal(wavelength)
    mean = result.mean(axis_xy)
    assert np.allclose(mean.nominal, 100 * u.photon * iqy, rtol=0.02)
    expected = photons_distribution.mean(axis_xy) * iqy
    assert np.allclose(mean.distribution, expected, rtol=0.02)


@pytest.mark.parametrize(
    argnames="diffusion",
    argvalues=[
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=7.85 * u.um,
        ),
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=7.55 * u.um,
        ),
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=7.55 * u.um,
            width_depletion=1.5 * u.um,
        ),
    ],
)
@pytest.mark.parametrize(
    argnames="factor_multinomial",
    argvalues=[
        0,
        np.inf,
    ],
)
def test_electrons_measured_factor_multinomial(
    diffusion: optika.sensors.diffusion.AbstractDiffusionModel,
    factor_multinomial: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The per-electron and multinomial paths of :func:`_diffuse_electrons`
    sample the same distribution, so forcing either one reproduces the
    kernel of the model of diffusion, for photons which each liberate
    hundreds of electrons.
    """
    monkeypatch.setattr(
        _ramanathan_2020,
        "_factor_multinomial",
        factor_multinomial,
    )

    num = 9
    axis_xy = ("pixel_x", "pixel_y")

    absorption = 0.3 / u.um
    thickness_substrate = 14 * u.um
    width_pixel = 13 * u.um

    photons = np.zeros((num, num))
    photons[num // 2, num // 2] = 100000
    photons = na.ScalarArray(photons << u.photon, axes=axis_xy).astype(int)

    # A short wavelength, so that each photon liberates enough electrons
    # (~680 pairs) to exercise the large-count regime of both paths.
    electrons = _ramanathan_2020.electrons_measured(
        photons_absorbed=photons,
        wavelength=5 * u.AA,
        absorption=absorption,
        thickness_implant=0 * u.um,
        thickness_substrate=thickness_substrate,
        diffusion=diffusion,
        width_pixel=width_pixel,
        cce_backsurface=1,
        axis_xy=axis_xy,
        wrap=True,
    )
    result = electrons / electrons.sum(axis_xy)

    kernel = diffusion.kernel_average(
        absorption=absorption,
        thickness_substrate=thickness_substrate,
        width_pixel=width_pixel,
        axis_x=axis_xy[0],
        axis_y=axis_xy[1],
        num=num,
    )

    assert np.allclose(result, kernel.outputs, atol=0.004)
