from typing import Callable
import dataclasses
import functools
import warnings
import pytest
import scipy.optimize
import numpy as np
import astropy.units as u
import named_arrays as na
import optika
from optika.materials._tests.test_materials import AbstractTestAbstractMaterial


@pytest.mark.parametrize(
    argnames="wavelength",
    argvalues=[
        304 * u.AA,
        na.linspace(100, 200, axis="wavelength", num=4) * u.AA,
    ],
)
@pytest.mark.parametrize(
    argnames="direction",
    argvalues=[
        1,
        0.5,
    ],
)
@pytest.mark.parametrize(
    argnames="n",
    argvalues=[
        1,
    ],
)
@pytest.mark.parametrize(
    argnames="thickness_oxide",
    argvalues=[
        10 * u.AA,
    ],
)
@pytest.mark.parametrize(
    argnames="thickness_substrate",
    argvalues=[
        10 * u.um,
    ],
)
def test_transmittance(
    wavelength: u.Quantity | na.AbstractScalar,
    direction: float | na.AbstractScalar,
    n: float | na.AbstractScalar,
    thickness_oxide: u.Quantity | na.AbstractScalar,
    thickness_substrate: u.Quantity | na.AbstractScalar,
):
    result = optika.sensors.transmittance(
        wavelength=wavelength,
        direction=direction,
        n=n,
        thickness_oxide=thickness_oxide,
        thickness_substrate=thickness_substrate,
    )

    assert np.all(result >= 0)
    assert np.all(result <= 1)


@pytest.mark.parametrize(
    argnames="wavelength",
    argvalues=[
        304 * u.AA,
        na.linspace(100, 200, axis="wavelength", num=4) * u.AA,
    ],
)
@pytest.mark.parametrize(
    argnames="direction",
    argvalues=[
        1,
        0.5,
    ],
)
@pytest.mark.parametrize(
    argnames="n",
    argvalues=[
        1,
    ],
)
@pytest.mark.parametrize(
    argnames="thickness_oxide",
    argvalues=[
        10 * u.AA,
    ],
)
@pytest.mark.parametrize(
    argnames="thickness_substrate",
    argvalues=[
        10 * u.um,
    ],
)
@pytest.mark.parametrize(
    argnames="method",
    argvalues=[
        "Beer-Lambert",
        "exact",
    ],
)
def test_absorbance(
    wavelength: u.Quantity | na.AbstractScalar,
    direction: float | na.AbstractScalar,
    n: float | na.AbstractScalar,
    thickness_oxide: u.Quantity | na.AbstractScalar,
    thickness_substrate: u.Quantity | na.AbstractScalar,
    method: str,
):
    result = optika.sensors.absorbance(
        wavelength=wavelength,
        direction=direction,
        n=n,
        thickness_oxide=thickness_oxide,
        thickness_substrate=thickness_substrate,
        method=method,
    )

    assert np.all(result >= 0)
    assert np.all(result <= 1)


@pytest.mark.parametrize(
    argnames="absorption",
    argvalues=[
        1 / u.mm,
    ],
)
@pytest.mark.parametrize(
    argnames="thickness_implant",
    argvalues=[
        1000 * u.AA,
    ],
)
@pytest.mark.parametrize(
    argnames="cce_backsurface",
    argvalues=[
        0.2,
        1,
    ],
)
def test_charge_collection_efficiency(
    absorption: u.Quantity | na.AbstractScalar,
    thickness_implant: u.Quantity | na.AbstractScalar,
    cce_backsurface: u.Quantity | na.AbstractScalar,
):
    result = optika.sensors.charge_collection_efficiency(
        absorption=absorption,
        thickness_implant=thickness_implant,
        cce_backsurface=cce_backsurface,
    )

    assert np.all(result >= 0)
    assert np.all(result <= 1)


@pytest.mark.parametrize(
    argnames="cce_backsurface",
    argvalues=[
        0,
        0.2,
        1,
    ],
)
def test_charge_collection_efficiency_thin(cce_backsurface: float) -> None:
    """
    The charge collection efficiency approaches one as the optical depth of
    the implant layer vanishes, and is one for a sensor without an implant
    layer and for one which does not absorb,
    without a division by zero.
    """
    cce = optika.sensors.charge_collection_efficiency
    kwargs = dict(cce_backsurface=cce_backsurface)
    absorption = na.ScalarArray([0, 1, np.nan] / u.um, axes="absorption")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        no_implant = cce(1 / u.um, thickness_implant=0 * u.AA, **kwargs)
        no_absorption = cce(0 / u.um, thickness_implant=1500 * u.AA, **kwargs)
        neither = cce(0 / u.um, thickness_implant=0 * u.AA, **kwargs)
        thin = cce(1e-10 / u.um, thickness_implant=1 * u.um, **kwargs)
        mixed = cce(absorption, thickness_implant=1500 * u.AA, **kwargs)

    assert no_implant == 1
    assert no_absorption == 1
    assert neither == 1

    # to first order, the implant layer loses half of its optical depth
    # times the fraction of the charge lost on the back surface
    thin_expected = 1 - (1 - cce_backsurface) * 1e-10 / 2
    assert np.isclose(thin, thin_expected, rtol=1e-14, atol=0)

    mixed = mixed.ndarray
    assert mixed[0] == 1
    assert cce_backsurface <= mixed[1] <= 1
    assert np.isnan(mixed[2])


@pytest.mark.parametrize(
    argnames="wavelength",
    argvalues=[
        304 * u.AA,
        na.linspace(100, 200, axis="wavelength", num=4) * u.AA,
    ],
)
@pytest.mark.parametrize(
    argnames="direction",
    argvalues=[
        1,
        0.5,
    ],
)
@pytest.mark.parametrize(
    argnames="thickness_oxide",
    argvalues=[
        10 * u.AA,
    ],
)
@pytest.mark.parametrize(
    argnames="thickness_implant",
    argvalues=[
        1000 * u.AA,
    ],
)
@pytest.mark.parametrize(
    argnames="thickness_substrate",
    argvalues=[
        1 * u.um,
    ],
)
@pytest.mark.parametrize(
    argnames="cce_backsurface",
    argvalues=[
        0.2,
        1,
    ],
)
def test_quantum_efficiency_effective(
    wavelength: u.Quantity | na.AbstractScalar,
    direction: float | na.AbstractScalar,
    thickness_oxide: u.Quantity | na.AbstractScalar,
    thickness_implant: u.Quantity | na.AbstractScalar,
    thickness_substrate: u.Quantity | na.AbstractScalar,
    cce_backsurface: u.Quantity | na.AbstractScalar,
):
    result = optika.sensors.quantum_efficiency_effective(
        wavelength=wavelength,
        direction=direction,
        thickness_oxide=thickness_oxide,
        thickness_implant=thickness_implant,
        thickness_substrate=thickness_substrate,
        cce_backsurface=cce_backsurface,
    )
    assert np.all(result >= 0)
    assert np.all(result <= 1)


def test_quantum_efficiency_effective_no_implant() -> None:
    """
    A sensor without an implant layer collects all of the charge,
    so its effective quantum efficiency is the fraction of the light which
    it absorbs, which is zero beyond the band gap of silicon.
    """
    kwargs = dict(
        wavelength=na.geomspace(10, 12000, axis="wavelength", num=11) * u.AA,
        thickness_substrate=14 * u.um,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = optika.sensors.quantum_efficiency_effective(
            thickness_implant=0 * u.AA,
            **kwargs,
        )

    absorbance = optika.sensors.absorbance(**kwargs).average

    assert np.all(result == absorbance)
    assert np.all(result[dict(wavelength=slice(None, ~0))] > 0)
    assert result[dict(wavelength=~0)] == 0


@pytest.mark.parametrize(
    argnames="iqy",
    argvalues=[1.61 * u.electron / u.photon],
)
@pytest.mark.parametrize(
    argnames="cce",
    argvalues=[0.9],
)
def test_probability_measurement(
    iqy: u.Quantity | na.AbstractScalar,
    cce: float | na.AbstractScalar,
):
    result = optika.sensors.probability_measurement(
        iqy=iqy,
        cce=cce,
    )
    assert np.all(result >= 0)
    assert np.all(result <= 1)


@pytest.mark.parametrize(
    argnames="photons_absorbed",
    argvalues=[
        (100 * u.photon).astype(int),
    ],
)
@pytest.mark.parametrize(
    argnames="wavelength",
    argvalues=[
        100 * u.nm,
        na.geomspace(1, 10000, axis="wavelength", num=5) * u.AA,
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
@pytest.mark.parametrize("temperature", [300 * u.K])
def test_electrons_measured_approx(
    photons_absorbed: u.Quantity | na.AbstractScalar,
    wavelength: u.Quantity | na.ScalarArray,
    thickness_implant: u.Quantity | na.AbstractScalar,
    cce_backsurface: u.Quantity | na.AbstractScalar,
    temperature: u.Quantity | na.ScalarArray,
):
    result = optika.sensors.electrons_measured_approx(
        photons_absorbed=photons_absorbed,
        wavelength=wavelength,
        thickness_implant=thickness_implant,
        cce_backsurface=cce_backsurface,
        temperature=temperature,
    )

    assert np.all(result >= 0 * u.electron)

    shape = na.shape_broadcasted(
        photons_absorbed,
        wavelength,
        thickness_implant,
        cce_backsurface,
        temperature,
    )

    assert result.shape == shape


@pytest.mark.parametrize(
    argnames="photons_expected",
    argvalues=[
        100 * u.photon,
    ],
)
@pytest.mark.parametrize(
    argnames="wavelength",
    argvalues=[
        1000 * u.AA,
        na.geomspace(1, 10000, axis="wavelength", num=9) * u.AA,
    ],
)
@pytest.mark.parametrize(
    argnames="method",
    argvalues=[
        "monte-carlo",
        "expected",
    ],
)
def test_signal(
    photons_expected: u.Quantity | na.AbstractScalar,
    wavelength: u.Quantity | na.AbstractScalar,
    method: str,
):
    result = optika.sensors.signal(
        photons_expected=photons_expected,
        wavelength=wavelength,
        method=method,
    )
    assert np.all(result >= 0 * u.electron)


@pytest.mark.parametrize(
    argnames="wavelength",
    argvalues=[
        1000 * u.AA,
        na.geomspace(1, 10000, axis="wavelength", num=9) * u.AA,
    ],
)
def test_vmr_signal(
    wavelength: u.Quantity | na.AbstractScalar,
):
    result = optika.sensors.vmr_signal(
        wavelength=wavelength,
    )
    assert np.all(result >= 0 * u.electron)


@pytest.mark.parametrize(
    argnames="width_pixel",
    argvalues=[
        27 * u.um,
        na.Cartesian2dVectorArray(0, 4) * u.um,
    ],
)
@pytest.mark.parametrize(
    argnames="model",
    argvalues=[
        optika.sensors.diffusion.JanesickDiffusionModel,
        optika.sensors.diffusion.SlabDiffusionModel,
    ],
)
def test_vmr_signal_diffusion(
    width_pixel: u.Quantity | na.AbstractCartesian2dVectorArray,
    model: type[optika.sensors.diffusion.AbstractDiffusionModel],
) -> None:
    wavelength = 304 * u.AA
    diffusion = model(thickness_depletion=2 * u.um)
    axis_xy = ("detector_x", "detector_y")

    photons_expected = na.broadcast_to(
        100 * u.photon,
        shape=dict(detector_x=16, detector_y=16),
    )

    signal = optika.sensors.signal(
        photons_expected=photons_expected,
        wavelength=wavelength,
        thickness_substrate=7 * u.um,
        diffusion=diffusion,
        width_pixel=width_pixel,
        axis_xy=axis_xy,
        wrap=True,
        shape_random=dict(experiment=500),
    )

    vmr_measured = signal.vmr(("experiment",) + axis_xy)

    result = optika.sensors.vmr_signal(
        wavelength=wavelength,
        thickness_substrate=7 * u.um,
        diffusion=diffusion,
        width_pixel=width_pixel,
    )
    result_no_diffusion = optika.sensors.vmr_signal(wavelength=wavelength)

    assert np.all(result > 0 * u.electron)
    assert np.all(result < result_no_diffusion)
    assert np.abs(vmr_measured - result) < 0.1 * result

    # a model with no field-free region and no spread in the depletion
    # region does not spread the charge, so it is the same as no model
    result_sharp = optika.sensors.vmr_signal(
        wavelength=wavelength,
        diffusion=diffusion.replace(thickness_depletion=7 * u.um),
        thickness_substrate=7 * u.um,
        width_pixel=width_pixel,
    )
    result_none = optika.sensors.vmr_signal(
        wavelength=wavelength,
        thickness_substrate=7 * u.um,
    )
    assert np.allclose(result_sharp, result_none, rtol=1e-12)


@pytest.mark.parametrize(
    argnames="wavelength",
    argvalues=[
        304 * u.AA,
        20 * u.AA,
    ],
)
def test_vmr_signal_depleted(
    wavelength: u.Quantity | na.AbstractScalar,
) -> None:
    """
    On a fully depleted sensor the only spread is acquired drifting across the
    depletion region, which the analytic VMR must reproduce, for photons
    absorbed at the back surface and for photons absorbed throughout the
    depletion region.
    """
    axis_xy = ("detector_x", "detector_y")

    model = optika.sensors.diffusion.JanesickDiffusionModel(
        thickness_depletion=14 * u.um,
        width_depletion=2 * u.um,
    )

    kwargs = dict(
        wavelength=wavelength,
        thickness_substrate=14 * u.um,
        diffusion=model,
        width_pixel=4 * u.um,
    )

    photons_expected = na.broadcast_to(
        100 * u.photon,
        shape=dict(detector_x=16, detector_y=16),
    )

    signal = optika.sensors.signal(
        photons_expected=photons_expected,
        axis_xy=axis_xy,
        wrap=True,
        shape_random=dict(experiment=200),
        **kwargs,
    )

    vmr_measured = signal.vmr(("experiment",) + axis_xy)

    result = optika.sensors.vmr_signal(**kwargs)
    result_sharp = optika.sensors.vmr_signal(
        **(kwargs | dict(diffusion=model.replace(width_depletion=None)))
    )

    assert np.all(result < result_sharp)
    assert np.abs(vmr_measured - result) < 0.05 * result


def test_diffusion_requires_pixels() -> None:
    """
    Diffusion spreads charge over pixels, so a model of diffusion needs the
    width of a pixel, and the Monte Carlo the axes of the pixel grid.
    """
    diffusion = optika.sensors.diffusion.JanesickDiffusionModel(
        thickness_depletion=2 * u.um
    )
    wavelength = 304 * u.AA
    thickness_substrate = 7 * u.um

    with pytest.raises(ValueError, match="width_pixel"):
        optika.sensors.vmr_signal(
            wavelength=wavelength,
            thickness_substrate=thickness_substrate,
            diffusion=diffusion,
        )
    with pytest.raises(ValueError, match="width_pixel"):
        optika.sensors.kernel_signal(
            wavelength=wavelength,
            axis_x="kernel_x",
            axis_y="kernel_y",
            thickness_substrate=thickness_substrate,
            diffusion=diffusion,
        )
    with pytest.raises(ValueError, match="width_pixel"):
        optika.sensors.covariance_signal(
            wavelength=wavelength,
            axis_x="kernel_x",
            axis_y="kernel_y",
            thickness_substrate=thickness_substrate,
            diffusion=diffusion,
        )

    photons_expected = na.broadcast_to(
        100 * u.photon,
        shape=dict(detector_x=4, detector_y=4),
    )
    for method in ["expected", "monte-carlo"]:
        with pytest.raises(ValueError, match="axis_xy"):
            optika.sensors.signal(
                photons_expected=photons_expected,
                wavelength=wavelength,
                thickness_substrate=thickness_substrate,
                diffusion=diffusion,
                width_pixel=27 * u.um,
                method=method,
            )
        with pytest.raises(ValueError, match="width_pixel"):
            optika.sensors.signal(
                photons_expected=photons_expected,
                wavelength=wavelength,
                thickness_substrate=thickness_substrate,
                diffusion=diffusion,
                axis_xy=("detector_x", "detector_y"),
                method=method,
            )

    # the Monte Carlo draws the electrons of each pixel together with those
    # of the pixels around it, so the photons must vary along both axes of
    # the pixel grid, while the expected signal takes photons which lack one
    # to be the same in every pixel along it
    kwargs_row = dict(
        photons_expected=photons_expected[dict(detector_y=0)],
        wavelength=wavelength,
        thickness_substrate=thickness_substrate,
        width_pixel=27 * u.um,
        axis_xy=("detector_x", "detector_y"),
    )
    with pytest.raises(ValueError, match="both axes"):
        optika.sensors.signal(diffusion=diffusion, method="monte-carlo", **kwargs_row)
    for kwargs in (dict(diffusion=diffusion, method="expected"), dict()):
        result = optika.sensors.signal(**kwargs_row, **kwargs)
        assert result.shape == dict(detector_x=4)
        assert result.unit.is_equivalent(u.electron)
    with pytest.raises(ValueError, match="width_pixel"):
        optika.sensors.electrons_measured(
            photons_expected.astype(int),
            wavelength,
            thickness_substrate=thickness_substrate,
            diffusion=diffusion,
            axis_xy=("detector_x", "detector_y"),
        )


def test_diffusion_zero_pixels() -> None:
    """
    A pixel of zero width turns off the effect of diffusion,
    so a model of diffusion with such pixels gives the noise without it,
    and needs no pixel grid.
    """
    diffusion = optika.sensors.diffusion.JanesickDiffusionModel(
        thickness_depletion=2 * u.um
    )
    wavelength = na.geomspace(10, 10000, axis="wavelength", num=11) * u.AA
    thickness_substrate = 7 * u.um

    result = optika.sensors.vmr_signal(
        wavelength=wavelength,
        thickness_substrate=thickness_substrate,
        diffusion=diffusion,
        width_pixel=0 * u.um,
    )
    expected = optika.sensors.vmr_signal(
        wavelength=wavelength,
        thickness_substrate=thickness_substrate,
    )
    assert np.all(result == expected)

    photons_expected = na.broadcast_to(
        100 * u.photon,
        shape=dict(detector_x=4, detector_y=4),
    )
    for method in ["expected", "monte-carlo"]:
        result = optika.sensors.signal(
            photons_expected,
            304 * u.AA,
            thickness_substrate=thickness_substrate,
            diffusion=diffusion,
            width_pixel=0 * u.um,
            method=method,
        )
        assert result.shape == photons_expected.shape


def test_diffusion_requires_substrate() -> None:
    """
    The depletion region of a model of diffusion is only meaningful relative
    to the substrate, so a model needs the thickness of the substrate rather
    than the default, which could silently leave no field-free region at all.
    """
    diffusion = optika.sensors.diffusion.JanesickDiffusionModel(
        thickness_depletion=8 * u.um
    )
    wavelength = 304 * u.AA
    photons_expected = na.broadcast_to(
        100 * u.photon,
        shape=dict(detector_x=4, detector_y=4),
    )
    kwargs = dict(
        diffusion=diffusion,
        width_pixel=27 * u.um,
    )
    with pytest.raises(ValueError, match="thickness_substrate"):
        optika.sensors.vmr_signal(wavelength, **kwargs)
    with pytest.raises(ValueError, match="thickness_substrate"):
        optika.sensors.kernel_signal(
            wavelength,
            axis_x="kernel_x",
            axis_y="kernel_y",
            **kwargs,
        )
    with pytest.raises(ValueError, match="thickness_substrate"):
        optika.sensors.covariance_signal(
            wavelength,
            axis_x="kernel_x",
            axis_y="kernel_y",
            **kwargs,
        )
    for method in ["expected", "monte-carlo"]:
        with pytest.raises(ValueError, match="thickness_substrate"):
            optika.sensors.signal(
                photons_expected,
                wavelength,
                method=method,
                axis_xy=("detector_x", "detector_y"),
                **kwargs,
            )
    with pytest.raises(ValueError, match="thickness_substrate"):
        optika.sensors.electrons_measured(
            photons_expected.astype(int),
            wavelength,
            axis_xy=("detector_x", "detector_y"),
            **kwargs,
        )

    # without a model, the default substrate is still that of Stern (1994)
    assert np.all(
        optika.sensors.vmr_signal(wavelength)
        == optika.sensors.vmr_signal(wavelength, thickness_substrate=7 * u.um)
    )


@pytest.mark.parametrize("diffusion", [False, True, 8 * u.um])
def test_diffusion_is_a_model(
    diffusion: object,
) -> None:
    """
    The `diffusion` argument is a model of diffusion, not a flag or a
    parameter of one.
    """
    wavelength = 304 * u.AA
    photons_expected = na.broadcast_to(
        100 * u.photon,
        shape=dict(detector_x=4, detector_y=4),
    )
    kwargs = dict(
        diffusion=diffusion,
        width_pixel=27 * u.um,
    )
    with pytest.raises(TypeError, match="AbstractDiffusionModel"):
        optika.sensors.vmr_signal(wavelength, **kwargs)
    with pytest.raises(TypeError, match="AbstractDiffusionModel"):
        optika.sensors.kernel_signal(
            wavelength,
            axis_x="kernel_x",
            axis_y="kernel_y",
            **kwargs,
        )
    with pytest.raises(TypeError, match="AbstractDiffusionModel"):
        optika.sensors.covariance_signal(
            wavelength,
            axis_x="kernel_x",
            axis_y="kernel_y",
            **kwargs,
        )
    for method in ["expected", "monte-carlo"]:
        with pytest.raises(TypeError, match="AbstractDiffusionModel"):
            optika.sensors.signal(
                photons_expected,
                wavelength,
                method=method,
                axis_xy=("detector_x", "detector_y"),
                **kwargs,
            )
    with pytest.raises(TypeError, match="AbstractDiffusionModel"):
        optika.sensors.electrons_measured(
            photons_expected.astype(int),
            wavelength,
            axis_xy=("detector_x", "detector_y"),
            **kwargs,
        )


def test_keyword_only() -> None:
    """
    Only the leading arguments are positional, so that removing or adding a
    parameter can never silently shift the meaning of the others.
    """
    wavelength = 304 * u.AA
    photons = 100 * u.photon
    with pytest.raises(TypeError, match="positional"):
        optika.sensors.vmr_signal(wavelength, 1)
    with pytest.raises(TypeError, match="positional"):
        optika.sensors.kernel_signal(wavelength, "kernel_x", "kernel_y")
    with pytest.raises(TypeError, match="positional"):
        optika.sensors.covariance_signal(wavelength, "kernel_x", "kernel_y")
    with pytest.raises(TypeError, match="positional"):
        optika.sensors.signal(photons, wavelength, 1)
    with pytest.raises(TypeError, match="positional"):
        optika.sensors.electrons_measured(photons, wavelength, 1 / u.um)


@pytest.mark.parametrize(
    argnames="width_backsurface,width_depletion",
    argvalues=[
        (None, None),
        (None, 0.8 * u.um),
        (4 * u.um, 3 * u.um),
    ],
)
def test_vmr_signal_quadrature(
    width_backsurface: None | u.Quantity | na.AbstractScalar,
    width_depletion: None | u.Quantity | na.AbstractScalar,
) -> None:
    """
    The charge-diffusion integral should be converged at the default number of
    quadrature nodes, across the full range of optical depths that silicon
    spans between 1 and 10000 angstroms, over the depletion region as well as
    the field-free region.
    """
    ccd = optika.sensors.materials.e2v_ccd97()

    kwargs = dict(
        wavelength=na.geomspace(1, 10000, axis="wavelength", num=101) * u.AA,
        thickness_implant=ccd.thickness_implant,
        thickness_substrate=ccd.thickness_substrate,
        diffusion=optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=ccd.diffusion.thickness_depletion,
            width_backsurface=width_backsurface,
            width_depletion=width_depletion,
        ),
        width_pixel=16 * u.um,
        cce_backsurface=ccd.cce_backsurface,
        temperature=ccd.temperature,
    )

    result = optika.sensors.vmr_signal(**kwargs)

    quadrature = optika.sensors.diffusion._quadrature
    num = quadrature._num_gauss_legendre
    try:
        quadrature._num_gauss_legendre = 8 * num
        expected = optika.sensors.vmr_signal(**kwargs)
    finally:
        quadrature._num_gauss_legendre = num

    assert np.all(np.abs(result / expected - 1) < 1e-5)


@pytest.mark.parametrize(
    argnames="diffusion",
    argvalues=[
        None,
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=7.85 * u.um,
        ),
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=7.55 * u.um,
            width_depletion=1.5 * u.um,
        ),
    ],
)
@pytest.mark.parametrize(
    argnames="width_pixel",
    argvalues=[
        16 * u.um,
        na.Cartesian2dVectorArray(0, 13) * u.um,
    ],
)
def test_kernel_signal(
    diffusion: None | optika.sensors.diffusion.AbstractDiffusionModel,
    width_pixel: u.Quantity | na.AbstractCartesian2dVectorArray,
) -> None:
    """
    The kernel sums to the expected number of electrons per absorbed photon,
    and with a back surface which loses no charge it is the kernel of the
    model of diffusion times the quantum yield.

    Without diffusion the sum is the charge collection efficiency of a
    substrate of infinite thickness, and with it, the efficiency for the
    photons absorbed in the substrate, which differ for the X-rays the
    substrate absorbs weakly.
    """
    axis = ("kernel_x", "kernel_y")
    wavelength = na.geomspace(10, 3000, axis="wavelength", num=11) * u.AA
    thickness_implant = 0.2 * u.um
    thickness_substrate = 14 * u.um
    cce_backsurface = 0.2
    kwargs = dict(
        thickness_implant=thickness_implant,
        thickness_substrate=thickness_substrate,
        diffusion=diffusion,
        width_pixel=width_pixel,
    )

    result = optika.sensors.kernel_signal(
        wavelength=wavelength,
        axis_x=axis[0],
        axis_y=axis[1],
        cce_backsurface=cce_backsurface,
        **kwargs,
    )
    assert isinstance(result, na.FunctionArray)
    assert result.outputs.unit.is_equivalent(u.electron / u.photon)
    assert np.all(result.outputs >= 0 * u.electron / u.photon)

    absorption = optika.chemicals.Chemical("Si").absorption(wavelength)
    iqy = optika.sensors.quantum_yield_ideal(wavelength)

    # the fraction of the electrons lost in the implant, per photon absorbed
    # in a substrate of infinite thickness
    aW = (absorption * thickness_implant).to(u.dimensionless_unscaled).value
    lost = (1 - cce_backsurface) * (aW + np.expm1(-aW)) / aW
    cce = 1 - lost
    cce_substrate = 1 - lost / -np.expm1(-absorption * thickness_substrate)

    if diffusion is None:
        assert np.allclose(result.outputs.sum(axis), iqy * cce, rtol=1e-12)
        assert na.shape(result.outputs) == dict(wavelength=11, kernel_x=1, kernel_y=1)
        result = optika.sensors.kernel_signal(
            wavelength=wavelength,
            axis_x=axis[0],
            axis_y=axis[1],
            thickness_implant=thickness_implant,
            cce_backsurface=cce_backsurface,
            num=3,
        )
        assert np.allclose(result.outputs.sum(axis), iqy * cce, rtol=1e-12)
        assert result.outputs[dict(kernel_x=0)].sum() == 0
        return

    assert np.allclose(result.outputs.sum(axis), iqy * cce_substrate, rtol=1e-5)
    assert not np.allclose(result.outputs.sum(axis), iqy * cce, rtol=1e-5)

    result = optika.sensors.kernel_signal(
        wavelength=wavelength,
        axis_x=axis[0],
        axis_y=axis[1],
        cce_backsurface=1,
        **kwargs,
    )
    kernel = diffusion.kernel_average(
        absorption=absorption,
        thickness_substrate=14 * u.um,
        width_pixel=width_pixel,
        axis_x=axis[0],
        axis_y=axis[1],
    )
    expected = iqy * kernel.outputs
    assert np.allclose(result.outputs, expected, atol=1e-6 * expected.max().ndarray)


@pytest.mark.parametrize(
    argnames="diffusion",
    argvalues=[
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=7.85 * u.um,
        ),
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=7.55 * u.um,
        ),
    ],
)
def test_kernel_signal_monte_carlo(
    diffusion: optika.sensors.diffusion.AbstractDiffusionModel,
) -> None:
    """
    The kernel is the mean of the electrons the Monte Carlo simulation
    measures around each absorbed photon,
    including the charge lost to recombination near the back surface,
    for photons absorbed within the implant layer.
    """
    num = 9
    num_photon = 100000
    axis_xy = ("pixel_x", "pixel_y")
    kwargs = dict(
        wavelength=304 * u.AA,
        thickness_implant=0.2 * u.um,
        thickness_substrate=14 * u.um,
        diffusion=diffusion,
        width_pixel=13 * u.um,
        cce_backsurface=0.2,
    )

    photons = np.zeros((num, num))
    photons[num // 2, num // 2] = num_photon
    photons = na.ScalarArray(photons << u.photon, axes=axis_xy).astype(int)

    electrons = optika.sensors.electrons_measured(
        photons_absorbed=photons,
        axis_xy=axis_xy,
        **kwargs,
    )
    result = electrons / (num_photon * u.photon)

    kernel = optika.sensors.kernel_signal(
        axis_x=axis_xy[0],
        axis_y=axis_xy[1],
        num=num,
        **kwargs,
    )

    gain = kernel.outputs.sum(axis_xy)
    assert np.allclose(result, kernel.outputs, atol=0.004 * gain.ndarray)


@pytest.mark.parametrize(
    argnames="diffusion",
    argvalues=[
        None,
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=7.85 * u.um,
        ),
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=7.55 * u.um,
            width_depletion=1.5 * u.um,
        ),
    ],
)
@pytest.mark.parametrize(
    argnames="width_pixel",
    argvalues=[
        16 * u.um,
        na.Cartesian2dVectorArray(0, 13) * u.um,
    ],
)
def test_covariance_signal(
    diffusion: None | optika.sensors.diffusion.AbstractDiffusionModel,
    width_pixel: u.Quantity | na.AbstractCartesian2dVectorArray,
) -> None:
    """
    The center of the covariance is the variance of :func:`vmr_signal`,
    and its sum is the variance without diffusion,
    at every wavelength,
    since diffusion only moves variance between pixels.
    """
    axis = ("kernel_x", "kernel_y")
    wavelength = na.geomspace(1, 7000, axis="wavelength", num=13) * u.AA
    kwargs = dict(
        thickness_implant=0.2 * u.um,
        cce_backsurface=0.2,
    )
    kwargs_diffusion = dict(
        thickness_substrate=14 * u.um,
        diffusion=diffusion,
        width_pixel=width_pixel,
    )

    result = optika.sensors.covariance_signal(
        wavelength=wavelength,
        axis_x=axis[0],
        axis_y=axis[1],
        **kwargs,
        **kwargs_diffusion,
    )
    assert isinstance(result, na.FunctionArray)
    outputs = result.outputs
    assert outputs.unit.is_equivalent(u.electron**2 / u.photon)
    num = outputs.shape[axis[0]]
    assert outputs.shape[axis[1]] == num

    absorption = optika.chemicals.Chemical("Si").absorption(wavelength)
    iqy = optika.sensors.quantum_yield_ideal(wavelength)
    cce = optika.sensors.charge_collection_efficiency(absorption, **kwargs)
    gain = iqy * cce
    undiffused = optika.sensors.vmr_signal(wavelength, **kwargs) * gain

    center = outputs[{axis[0]: num // 2, axis[1]: num // 2}]
    vmr = optika.sensors.vmr_signal(wavelength, **kwargs, **kwargs_diffusion)
    assert np.allclose(center, vmr * gain, rtol=1e-12)
    assert np.allclose(outputs.sum(axis), undiffused, rtol=1e-6)

    # the covariance is symmetric, and diffusion only correlates the noise of
    # different pixels positively
    flipped = outputs[{axis[0]: slice(None, None, -1), axis[1]: slice(None, None, -1)}]
    assert np.allclose(outputs, flipped, rtol=1e-12)
    assert np.all(outputs >= 0 * outputs.unit)

    if diffusion is None:
        assert num == 1
        result = optika.sensors.covariance_signal(
            wavelength=wavelength,
            axis_x=axis[0],
            axis_y=axis[1],
            num=3,
            **kwargs,
        )
        assert np.allclose(result.outputs.sum(axis), undiffused, rtol=1e-12)
        assert np.all(result.outputs[{axis[0]: 0}] == 0)
        return

    assert num > 1


@pytest.mark.parametrize("temperature", [150, 223, 300] * u.K)
def test_vmr_signal_temperature(temperature: u.Quantity) -> None:
    """
    If every electron is collected, the variance-to-mean ratio of the signal
    is the quantum yield plus the Fano factor,
    both at the temperature of the sensor.
    """
    wavelength = na.geomspace(100, 5000, axis="wavelength", num=11) * u.AA

    result = optika.sensors.vmr_signal(
        wavelength=wavelength,
        cce_backsurface=1,
        temperature=temperature,
    )

    iqy = optika.sensors.quantum_yield_ideal(wavelength, temperature)
    fano = optika.sensors.fano_factor(wavelength, temperature)
    assert np.allclose(result, (iqy + fano) * u.photon)


@pytest.mark.parametrize(
    argnames="cce_backsurface",
    argvalues=[
        0,
        0.5,
        1,
    ],
)
@pytest.mark.parametrize(
    argnames="diffusion",
    argvalues=[
        None,
        optika.sensors.diffusion.SlabDiffusionModel(thickness_depletion=7 * u.um),
    ],
)
def test_vmr_signal_no_implant(
    cce_backsurface: float,
    diffusion: None | optika.sensors.diffusion.AbstractDiffusionModel,
) -> None:
    """
    A sensor without an implant layer collects all of the charge whatever
    the efficiency on its back surface, so the variance-to-mean ratio of its
    signal is that of a sensor whose implant layer loses nothing,
    it is approached as the implant layer thins,
    and it is found without a division by zero.
    """
    kwargs = dict(
        wavelength=na.geomspace(1, 7000, axis="wavelength", num=13) * u.AA,
        thickness_substrate=14 * u.um,
        diffusion=diffusion,
        width_pixel=None if diffusion is None else 15 * u.um,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = optika.sensors.vmr_signal(
            thickness_implant=0 * u.AA,
            cce_backsurface=cce_backsurface,
            **kwargs,
        )

    expected = optika.sensors.vmr_signal(
        thickness_implant=1500 * u.AA,
        cce_backsurface=1,
        **kwargs,
    )
    assert np.allclose(result, expected, rtol=1e-6)

    kwargs["wavelength"] = 304 * u.AA
    thin = optika.sensors.vmr_signal(
        thickness_implant=0.1 * u.AA,
        cce_backsurface=cce_backsurface,
        **kwargs,
    )
    limit = optika.sensors.vmr_signal(
        thickness_implant=0 * u.AA,
        cce_backsurface=cce_backsurface,
        **kwargs,
    )
    assert np.isclose(thin, limit, rtol=1e-3)


@pytest.mark.parametrize("temperature", [150, 223, 300] * u.K)
def test_covariance_signal_temperature(temperature: u.Quantity) -> None:
    """
    If every electron is collected, the covariances of a pixel with itself
    and with each of the pixels around it add up to the variance of the
    electrons of a photon, the quantum yield times its sum with the Fano
    factor, both at the temperature of the sensor.
    """
    wavelength = na.geomspace(100, 5000, axis="wavelength", num=11) * u.AA
    axis_kernel = ("kernel_x", "kernel_y")

    result = optika.sensors.covariance_signal(
        wavelength=wavelength,
        axis_x=axis_kernel[0],
        axis_y=axis_kernel[1],
        thickness_substrate=14 * u.um,
        diffusion=optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=7 * u.um,
        ),
        width_pixel=15 * u.um,
        cce_backsurface=1,
        temperature=temperature,
    )

    iqy = optika.sensors.quantum_yield_ideal(wavelength, temperature)
    fano = optika.sensors.fano_factor(wavelength, temperature)
    total = result.outputs.sum(axis_kernel)
    assert np.allclose(total, iqy * (iqy + fano) * u.photon)


def test_covariance_signal_zero_pixels() -> None:
    """
    A pixel of zero width turns off the effect of diffusion,
    so the covariance is the variance of a single pixel, as without a model.
    """
    kwargs = dict(
        wavelength=na.geomspace(1, 7000, axis="wavelength", num=13) * u.AA,
        axis_x="kernel_x",
        axis_y="kernel_y",
        thickness_substrate=14 * u.um,
    )
    result = optika.sensors.covariance_signal(
        diffusion=optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=7.55 * u.um,
        ),
        width_pixel=0 * u.um,
        **kwargs,
    )
    expected = optika.sensors.covariance_signal(**kwargs)
    assert np.all(result.outputs == expected.outputs)


@pytest.mark.parametrize(
    argnames="cce_backsurface",
    argvalues=[
        0,
        0.5,
        1,
    ],
)
def test_no_implant_no_diffusion(cce_backsurface: float) -> None:
    """
    A material without an implant layer collects all of the charge whatever
    the efficiency on its back surface, so if its charge does not diffuse,
    its efficiencies, its signal, its kernel and the covariance of its noise
    are those of a material whose implant layer loses nothing,
    and none is found with a division by zero.
    """
    a = optika.sensors.materials.BackIlluminatedSiliconSensorMaterial(
        thickness_substrate=14 * u.um,
        cce_backsurface=cce_backsurface,
    )
    b = optika.sensors.materials.BackIlluminatedSiliconSensorMaterial(
        thickness_implant=1500 * u.AA,
        thickness_substrate=14 * u.um,
        cce_backsurface=1,
    )
    wavelength = na.geomspace(1, 7000, axis="wavelength", num=13) * u.AA
    photons = na.broadcast_to(50 * u.photon, dict(pixel_x=5, pixel_y=6))
    axis_kernel = dict(axis_x="kernel_x", axis_y="kernel_y")

    assert a.thickness_implant == 0

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cce = a.charge_collection_efficiency(wavelength)
        eqe = a.quantum_efficiency_effective(wavelength)
        probability = a.probability_measurement(wavelength)
        signal = a.signal(photons, wavelength, noise=False)
        kernel = a.kernel(wavelength, **axis_kernel)
        covariance = a.kernel_covariance(wavelength, **axis_kernel)

    assert np.all(cce == 1)
    assert np.all(eqe == b.quantum_efficiency_effective(wavelength))
    assert np.all(probability == b.probability_measurement(wavelength))
    assert np.all(signal == b.signal(photons, wavelength, noise=False))
    assert np.all(kernel.outputs == b.kernel(wavelength, **axis_kernel).outputs)
    assert np.allclose(
        covariance.outputs,
        b.kernel_covariance(wavelength, **axis_kernel).outputs,
        rtol=1e-12,
    )


def test_covariance_signal_uncertain() -> None:
    """
    The covariance of a model holding uncertain values is that of its
    nominal values, and each sample of its distribution is that of the
    model with that sample.
    """
    thickness_depletion = na.UncertainScalarArray(
        nominal=7.55 * u.um,
        distribution=na.ScalarArray([6, 9] * u.um, axes="_distribution"),
    )
    diffusion = optika.sensors.diffusion.SlabDiffusionModel(
        thickness_depletion=thickness_depletion,
    )

    def covariance(
        diffusion: optika.sensors.diffusion.AbstractDiffusionModel,
    ) -> na.AbstractScalar:
        """The covariance of a 5 by 5 kernel with a model of diffusion."""
        return optika.sensors.covariance_signal(
            wavelength=304 * u.AA,
            axis_x="kernel_x",
            axis_y="kernel_y",
            thickness_substrate=14 * u.um,
            diffusion=diffusion,
            width_pixel=13 * u.um,
            num=5,
        ).outputs

    result = covariance(diffusion)
    assert isinstance(result, na.UncertainScalarArray)
    nominal = covariance(diffusion.replace(thickness_depletion=7.55 * u.um))
    assert np.allclose(result.nominal, nominal, rtol=1e-12)
    for index, value in enumerate([6, 9] * u.um):
        sample = covariance(diffusion.replace(thickness_depletion=value))
        distribution = result.distribution[dict(_distribution=index)]
        assert np.allclose(distribution, sample, rtol=1e-12)


@pytest.mark.parametrize(
    argnames="diffusion",
    argvalues=[
        optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=7.85 * u.um,
        ),
        optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=7.55 * u.um,
            width_depletion=1.5 * u.um,
        ),
    ],
)
def test_covariance_signal_monte_carlo(
    diffusion: optika.sensors.diffusion.AbstractDiffusionModel,
) -> None:
    """
    The covariance is that of the noise of flat fields simulated by the Monte
    Carlo on a periodic grid,
    in the same pixel, side by side, diagonally, and two pixels apart,
    to six times its standard error estimated from the scatter between the
    frames,
    including the charge lost to recombination near the back surface.
    """
    num_frame = 64
    num_pixel = 64
    photons = 20 * u.photon
    axis_xy = ("pixel_x", "pixel_y")
    kwargs = dict(
        wavelength=304 * u.AA,
        thickness_implant=0.2 * u.um,
        thickness_substrate=14 * u.um,
        diffusion=diffusion,
        width_pixel=13 * u.um,
        cce_backsurface=0.2,
    )

    frames = optika.sensors.signal(
        photons_expected=na.broadcast_to(
            photons,
            shape={axis_xy[0]: num_pixel, axis_xy[1]: num_pixel},
        ),
        absorbance=1,
        axis_xy=axis_xy,
        wrap=True,
        shape_random=dict(frame=num_frame),
        **kwargs,
    )
    frames = frames - frames.mean(axis_xy)

    expected = optika.sensors.covariance_signal(
        axis_x=axis_xy[0],
        axis_y=axis_xy[1],
        num=5,
        **kwargs,
    ).outputs

    for offset in [(0, 0), (1, 0), (1, 1), (2, 0)]:
        shifted = np.roll(frames, offset, axis=axis_xy)
        result = (frames * shifted).mean(axis_xy) / photons
        mean = result.mean("frame")
        error = result.std("frame") / np.sqrt(num_frame)
        index = {axis_xy[0]: 2 + offset[0], axis_xy[1]: 2 + offset[1]}
        assert np.abs(mean - expected[index]) < 6 * error


@pytest.mark.parametrize(
    argnames="wrap",
    argvalues=[False, True],
)
def test_signal_expected_diffusion(
    wrap: bool,
) -> None:
    """
    Without noise, the electrons of the photons absorbed in each pixel are
    spread over the pixels around it with the kernel,
    and the charge which leaves the grid is lost unless it wraps around.
    """
    axis_xy = ("pixel_x", "pixel_y")
    num_x, num_y = 7, 6
    i_x, i_y = 1, 3
    num_photon = 1000

    kwargs = dict(
        wavelength=304 * u.AA,
        thickness_substrate=14 * u.um,
        diffusion=optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=7.55 * u.um,
        ),
        width_pixel=8 * u.um,
    )

    photons = np.zeros((num_x, num_y))
    photons[i_x, i_y] = num_photon
    photons = na.ScalarArray(photons << u.photon, axes=axis_xy)

    result = optika.sensors.signal(
        photons_expected=photons,
        absorbance=1,
        method="expected",
        axis_xy=axis_xy,
        wrap=wrap,
        **kwargs,
    )

    kernel = optika.sensors.kernel_signal(
        axis_x="kernel_x",
        axis_y="kernel_y",
        **kwargs,
    )
    kernel = kernel.outputs.ndarray_aligned(("kernel_x", "kernel_y"))
    half_x, half_y = kernel.shape[0] // 2, kernel.shape[1] // 2

    expected = np.zeros((num_x, num_y)) * u.electron
    for k_x in range(kernel.shape[0]):
        for k_y in range(kernel.shape[1]):
            j_x = i_x + k_x - half_x
            j_y = i_y + k_y - half_y
            if wrap:
                j_x, j_y = j_x % num_x, j_y % num_y
            elif not (0 <= j_x < num_x and 0 <= j_y < num_y):
                continue
            expected[j_x, j_y] += num_photon * u.photon * kernel[k_x, k_y]

    assert np.allclose(result.ndarray_aligned(axis_xy), expected)
    if wrap:
        total = num_photon * u.photon * kernel.sum()
        assert np.isclose(result.sum(axis_xy).ndarray, total)


@pytest.mark.parametrize(
    argnames="direction",
    argvalues=[
        1,
        np.cos(na.linspace(0, 30, axis="pixel_x", num=6) * u.deg),
    ],
)
def test_signal_expected_uncertain(
    direction: float | na.AbstractScalar,
) -> None:
    """
    The expected signal of a model holding uncertain values is that of its
    nominal values, and each sample of its distribution is that of the
    model with that sample.
    Where the kernel is interpolated over the pixel grid,
    the nominal values and the samples share their nodes,
    so they agree to within the tolerance of the interpolation instead.
    """
    axis_xy = ("pixel_x", "pixel_y")
    photons = na.random.uniform(0, 100, shape_random=dict(pixel_x=6, pixel_y=5))
    photons = photons * u.photon
    thickness_depletion = na.UncertainScalarArray(
        nominal=7.55 * u.um,
        distribution=na.ScalarArray([6, 9] * u.um, axes="_distribution"),
    )
    diffusion = optika.sensors.diffusion.SlabDiffusionModel(
        thickness_depletion=thickness_depletion,
    )

    def signal(
        diffusion: optika.sensors.diffusion.AbstractDiffusionModel,
    ) -> na.AbstractScalar:
        """The expected signal of the photons with a model of diffusion."""
        return optika.sensors.signal(
            photons_expected=photons,
            wavelength=304 * u.AA,
            direction=direction,
            absorbance=1,
            thickness_substrate=14 * u.um,
            diffusion=diffusion,
            width_pixel=8 * u.um,
            method="expected",
            axis_xy=axis_xy,
        )

    result = signal(diffusion)
    assert isinstance(result, na.UncertainScalarArray)
    nominal = signal(diffusion.replace(thickness_depletion=7.55 * u.um))
    if na.shape(direction):
        tolerance = dict(atol=1e-6 * nominal.max().ndarray)
    else:
        tolerance = dict(rtol=1e-12)
    assert np.allclose(result.nominal, nominal, **tolerance)
    for index, value in enumerate([6, 9] * u.um):
        sample = signal(diffusion.replace(thickness_depletion=value))
        distribution = result.distribution[dict(_distribution=index)]
        assert np.allclose(distribution, sample, **tolerance)


@pytest.mark.parametrize(
    argnames="wavelength,angle_max",
    argvalues=[
        (304 * u.AA, 30 * u.deg),
        (304 * u.AA, 70 * u.deg),
        (na.linspace(300, 310, axis="pixel_y", num=4) * u.AA, 30 * u.deg),
    ],
)
def test_signal_expected_direction(
    wavelength: u.Quantity | na.AbstractScalar,
    angle_max: u.Quantity,
) -> None:
    """
    A direction which varies over the pixel grid gives the photons absorbed
    in each pixel the kernel of their own absorption coefficient,
    interpolated to one part in a million of the largest signal,
    including past the critical angle of silicon at 304 angstroms,
    where the absorption length shrinks sixteen-fold,
    and with a wavelength which varies along the other axis of the grid.
    """
    axis_xy = ("pixel_x", "pixel_y")
    shape = dict(pixel_x=5, pixel_y=4)
    angle = na.linspace(0 * u.deg, angle_max, axis="pixel_x", num=5)
    angle = angle + na.linspace(0, 5, axis="pixel_y", num=4) * u.deg
    direction = np.cos(angle)
    photons = na.random.uniform(0, 100, shape_random=shape) * u.photon
    wavelength = na.as_named_array(wavelength)

    kwargs = dict(
        thickness_substrate=14 * u.um,
        diffusion=optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=7.55 * u.um,
        ),
        width_pixel=8 * u.um,
    )

    result = optika.sensors.signal(
        photons_expected=photons,
        wavelength=wavelength,
        direction=direction,
        absorbance=1,
        method="expected",
        axis_xy=axis_xy,
        **kwargs,
    )

    # the electrons of each pixel spread with the kernel of its own direction
    # and wavelength
    expected = 0 * u.electron
    for i_x in range(shape["pixel_x"]):
        for i_y in range(shape["pixel_y"]):
            index = dict(pixel_x=i_x, pixel_y=i_y)
            source = np.zeros(tuple(shape.values())) * u.photon
            source[i_x, i_y] = photons[index].ndarray
            expected = expected + optika.sensors.signal(
                photons_expected=na.ScalarArray(source, axes=axis_xy),
                wavelength=wavelength[index],
                direction=direction[index],
                absorbance=1,
                method="expected",
                axis_xy=axis_xy,
                **kwargs,
            )

    assert np.allclose(result, expected, atol=1e-6 * expected.max().ndarray)


@pytest.mark.parametrize(
    argnames="name",
    argvalues=[
        "thickness_implant",
        "thickness_substrate",
        "diffusion",
        "width_pixel",
        "cce_backsurface",
    ],
)
def test_signal_expected_sensor_varies(name: str) -> None:
    """
    The expected signal with diffusion needs a sensor which is the same in
    every pixel, since only the absorption coefficient of the photons is
    interpolated across the pixel grid.
    """
    ramp = na.linspace(1, 1.1, axis="pixel_x", num=5)
    kwargs = dict(
        thickness_implant=1000 * u.AA,
        thickness_substrate=14 * u.um,
        diffusion=optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=7 * u.um,
        ),
        width_pixel=8 * u.um,
        cce_backsurface=0.2,
    )
    if name == "diffusion":
        kwargs[name] = optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=7 * u.um * ramp,
        )
    else:
        kwargs[name] = kwargs[name] * ramp

    with pytest.raises(ValueError, match=f"`{name}` must not vary"):
        optika.sensors.signal(
            photons_expected=na.random.uniform(
                low=0,
                high=100,
                shape_random=dict(pixel_x=5, pixel_y=4),
            )
            * u.photon,
            wavelength=304 * u.AA,
            absorbance=1,
            method="expected",
            axis_xy=("pixel_x", "pixel_y"),
            **kwargs,
        )


def _material_diffusing() -> (
    optika.sensors.materials.AbstractBackIlluminatedSiliconSensorMaterial
):
    """A material in which charge diffuses between pixels of 16 microns."""
    return optika.sensors.materials.e2v_ccd97()


def _direction_ramp(shape: dict[str, int]) -> na.ScalarArray:
    """
    The cosine of an angle which grows from 0 to 30 degrees along the first
    axis of a pixel grid, in every pixel of the grid.

    Parameters
    ----------
    shape
        The shape of the pixel grid.
    """
    num_x, num_y = shape.values()
    cosine = np.cos(np.deg2rad(np.linspace(0, 30, num_x)))
    return na.ScalarArray(
        ndarray=cosine[:, np.newaxis] * np.ones((num_x, num_y)),
        axes=tuple(shape),
    )


def test_signal_expected_nan() -> None:
    """
    A pixel whose direction is not a number spreads electrons which are not
    a number over the pixels its kernel reaches,
    and collects such a number in the transpose,
    while every other pixel is what it is without that pixel's photons;
    and a wavelength which is not a number takes only its own electrons
    with it.
    """
    material = _material_diffusing()
    shape = dict(pixel_x=12, pixel_y=14)
    kwargs = dict(width_pixel=16 * u.um, axis_xy=tuple(shape))
    wavelength = 304 * u.AA
    rng = np.random.default_rng(0)
    values = na.ScalarArray(rng.uniform(1, 100, tuple(shape.values())), tuple(shape))
    direction = _direction_ramp(shape)

    # a pixel in the middle of the grid, and of the range of the directions
    jx, jy = 5, 6
    direction_nan = direction.copy()
    direction_nan.ndarray[jx, jy] = np.nan
    values_without = values.copy()
    values_without.ndarray[jx, jy] = 0

    kernel = material.kernel(wavelength, "kx", "ky", width_pixel=16 * u.um)
    half = kernel.outputs.shape["kx"] // 2
    reached = np.zeros(tuple(shape.values()), dtype=bool)
    reached[jx - half : jx + half + 1, jy - half : jy + half + 1] = True
    assert not np.all(reached)

    photons = values * u.photon
    result = material.signal(photons, wavelength, direction_nan, noise=False, **kwargs)
    expected = material.signal(photons, wavelength, direction, noise=False, **kwargs)
    without = material.signal(
        photons=values_without * u.photon,
        wavelength=wavelength,
        direction=direction,
        noise=False,
        **kwargs,
    )
    assert np.array_equal(np.isnan(result.ndarray), reached)
    assert np.allclose(result.ndarray[~reached], expected.ndarray[~reached])
    assert np.allclose(without.ndarray[~reached], expected.ndarray[~reached])

    electrons = values * u.electron
    result = material.signal_transposed(electrons, wavelength, direction_nan, **kwargs)
    expected = material.signal_transposed(electrons, wavelength, direction, **kwargs)
    only = np.zeros_like(reached)
    only[jx, jy] = True
    assert np.array_equal(np.isnan(result.ndarray), only)
    assert np.allclose(result.ndarray[~only], expected.ndarray[~only])

    wavelengths = na.ScalarArray([304, np.nan, 630] * u.AA, axes="wavelength")
    finite = dict(wavelength=slice(None, None, 2))
    result = material.signal(photons, wavelengths, direction, noise=False, **kwargs)
    expected = material.signal(
        photons=photons,
        wavelength=wavelengths[finite],
        direction=direction,
        noise=False,
        **kwargs,
    )
    assert np.all(np.isnan(result[dict(wavelength=1)].ndarray))
    assert np.allclose(result[finite], expected)

    # a grid without a direction which is a number has no kernel at all
    result = material.signal(
        photons=photons,
        wavelength=wavelength,
        direction=np.nan * direction,
        noise=False,
        **kwargs,
    )
    assert np.all(np.isnan(result.ndarray))


def test_signal_expected_nan_sample() -> None:
    """
    A direction which is not a number in one sample of an uncertain direction
    leaves the nominal electrons and the other samples as they are.
    """
    material = _material_diffusing()
    shape = dict(pixel_x=12, pixel_y=14)
    kwargs = dict(width_pixel=16 * u.um, axis_xy=tuple(shape), noise=False)
    wavelength = 304 * u.AA
    photons = na.random.uniform(1, 100, shape_random=shape) * u.photon
    nominal = _direction_ramp(shape)
    axis = na.UncertainScalarArray.axis_distribution

    samples = np.repeat(nominal.ndarray[..., np.newaxis], 3, axis=-1)
    samples[5, 6, 1] = np.nan
    direction = na.UncertainScalarArray(
        nominal=nominal,
        distribution=na.ScalarArray(samples, axes=tuple(shape) + (axis,)),
    )

    result = material.signal(photons, wavelength, direction, **kwargs)
    expected = material.signal(photons, wavelength, nominal, **kwargs)

    assert np.allclose(result.nominal, expected)
    for i in (0, 2):
        assert np.allclose(result.distribution[{axis: i}], expected)
    sample = result.distribution[{axis: 1}].ndarray
    assert np.any(np.isnan(sample))
    assert np.allclose(sample[~np.isnan(sample)], expected.ndarray[~np.isnan(sample)])


@pytest.mark.parametrize("varies", [False, True])
def test_signal_expected_no_wavelengths(varies: bool) -> None:
    """
    Without a wavelength, as in an exposure without a wavelength bin,
    the expected signal, its transpose, its backprojection and its
    uncertainty are empty, whether or not the direction varies over the
    pixel grid.
    """
    material = _material_diffusing()
    shape = dict(pixel_x=12, pixel_y=14)
    width_pixel = 16 * u.um
    kwargs = dict(width_pixel=width_pixel, axis_xy=tuple(shape))
    wavelength = na.ScalarArray(np.zeros(0) * u.AA, axes="wavelength")
    direction = _direction_ramp(shape) if varies else 1
    values = na.random.uniform(1, 100, shape_random=shape)
    photons = values * u.photon
    electrons = values * u.electron

    results = [
        material.signal(photons, wavelength, direction, noise=False, **kwargs),
        material.signal_transposed(electrons, wavelength, direction, **kwargs),
        material.backproject(electrons, wavelength, direction, **kwargs),
        material.uncertainty(electrons, wavelength, direction, width_pixel),
    ]
    units = [u.electron, u.electron**2 / u.photon, u.photon, u.electron]
    for result, unit in zip(results, units):
        assert result.shape == dict(wavelength=0) | shape
        assert result.unit.is_equivalent(unit)

    kernel = material.kernel(wavelength, "kx", "ky", direction, width_pixel)
    assert kernel.outputs.shape["wavelength"] == 0


@pytest.mark.parametrize(
    argnames="axis_uniform,varies",
    argvalues=[
        (("pixel_x",), False),
        (("pixel_x",), True),
        (("pixel_y",), False),
        (("pixel_y",), True),
        (("pixel_x", "pixel_y"), False),
    ],
)
def test_signal_expected_uniform(axis_uniform: tuple[str, ...], varies: bool) -> None:
    """
    Photons which lack an axis of the pixel grid are the same in every pixel
    along it, without end:
    the expected signal, its transpose and its backprojection lack the axis
    too, and are those of the pixels in the middle of a grid which is wide
    enough along it that no charge reaches them from past its edges,
    with the edges along the other axis where they were,
    whether or not the direction varies along that other axis.
    """
    material = _material_diffusing()
    shape = dict(pixel_x=12, pixel_y=14)
    kwargs = dict(width_pixel=16 * u.um, axis_xy=tuple(shape))
    wavelength = na.linspace(200, 400, axis="wavelength", num=3) * u.AA
    shape_varying = {a: num for a, num in shape.items() if a not in axis_uniform}
    index_middle = {axis: shape[axis] // 2 for axis in axis_uniform}

    values = na.random.uniform(1, 100, shape_random=shape_varying)
    direction = 1
    if varies:
        ((axis, num),) = shape_varying.items()
        direction = na.ScalarArray(np.cos(np.deg2rad(np.linspace(0, 30, num))), axis)

    cases = [
        (functools.partial(material.signal, noise=False), u.photon),
        (material.signal_transposed, u.electron),
        (material.backproject, u.electron),
    ]
    for method, unit in cases:
        result = method(values * unit, wavelength, direction, **kwargs)
        everywhere = na.broadcast_to(values * unit, shape)
        expected = method(everywhere, wavelength, direction, **kwargs)[index_middle]
        assert result.shape == dict(wavelength=3) | shape_varying
        assert np.allclose(result, expected, rtol=1e-10)

    # a single pixel whose charge re-enters it from every side is the same
    if not shape_varying:
        pixel = na.broadcast_to(values * u.photon, {axis: 1 for axis in shape})
        wrapped = material.signal(pixel, wavelength, noise=False, wrap=True, **kwargs)
        result = material.signal(values * u.photon, wavelength, noise=False, **kwargs)
        wrapped = wrapped[{axis: 0 for axis in shape}]
        assert np.allclose(result, wrapped, rtol=1e-10)


def test_signal_expected_uniform_direction() -> None:
    """
    Photons which lack the axes of the pixel grid, with a direction which
    varies along them, are those photons in every pixel of the direction:
    the expected signal, its transpose and its backprojection have the edges
    of the grid of the direction.
    """
    material = _material_diffusing()
    shape = dict(pixel_x=12, pixel_y=14)
    kwargs = dict(width_pixel=16 * u.um, axis_xy=tuple(shape))
    wavelength = 304 * u.AA
    direction = _direction_ramp(shape)

    cases = [
        (functools.partial(material.signal, noise=False), 100 * u.photon),
        (material.signal_transposed, 100 * u.electron),
        (material.backproject, 100 * u.electron),
    ]
    for method, value in cases:
        result = method(value, wavelength, direction, **kwargs)
        everywhere = na.broadcast_to(value, shape)
        expected = method(everywhere, wavelength, direction, **kwargs)
        assert result.shape == shape
        assert np.all(result == expected)
        # the corner has lost charge which the middle has not
        corner = result[dict(pixel_x=0, pixel_y=0)]
        middle = result[dict(pixel_x=6, pixel_y=7)]
        assert corner < 0.9 * middle


def test_signal_noise_uniform() -> None:
    """
    The noise of each pixel is drawn together with that of the pixels around
    it if charge diffuses between pixels,
    so photons which lack an axis of the pixel grid are then refused,
    and otherwise each is drawn on its own, with no grid.
    """
    material = _material_diffusing()
    kwargs = dict(width_pixel=16 * u.um, axis_xy=("pixel_x", "pixel_y"))
    wavelength = 304 * u.AA
    photons = na.broadcast_to(1000 * u.photon, dict(pixel_y=400))

    with pytest.raises(ValueError, match="both axes"):
        material.signal(photons, wavelength, **kwargs)

    material = material.replace(diffusion=None)
    result = material.signal(photons, wavelength, **kwargs)
    expected = material.signal(photons, wavelength, noise=False, **kwargs)
    assert result.shape == photons.shape
    assert result.unit.is_equivalent(u.electron)
    assert np.abs(result.mean() - expected.mean()) < 0.01 * expected.mean()


def test_signal_expected_no_absorption(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A pixel which absorbs nothing, such as one whose direction is zero,
    has the kernel of photons absorbed uniformly in depth,
    that of the smallest optical depth the kernel is evaluated at,
    and does not stretch the nodes of the kernel to their largest number.
    """
    materials = optika.sensors.materials._materials
    monkeypatch.setattr(materials, "_tolerance_interpolation_kernel", 1e-4)

    nums = []
    interpolate_kernel = materials._interpolate_kernel

    def recorded(
        kernel: Callable[[na.AbstractScalar], na.AbstractScalar],
        axis_kernel: tuple[str, str],
    ) -> na.AbstractScalar:
        """The table of kernels, with its number of nodes written down."""
        table = interpolate_kernel(kernel, axis_kernel)
        nums.append(table.shape[materials._axis_interpolation])
        return table

    monkeypatch.setattr(materials, "_interpolate_kernel", recorded)

    material = _material_diffusing()
    shape = dict(pixel_x=12, pixel_y=14)
    width_pixel = 16 * u.um
    wavelength = 304 * u.AA
    jx, jy = 5, 6

    direction = _direction_ramp(shape)
    direction.ndarray[jx, jy] = 0
    photons = np.zeros(tuple(shape.values()))
    photons[jx, jy] = 100

    result = material.signal(
        photons=na.ScalarArray(photons, axes=tuple(shape)) * u.photon,
        wavelength=wavelength,
        direction=direction,
        width_pixel=width_pixel,
        axis_xy=tuple(shape),
        noise=False,
    )

    arguments = material._arguments(wavelength, 1, width_pixel)
    arguments["absorption"] = (
        materials._optical_depth_gain_min / material.thickness_substrate
    )
    expected = materials._kernel_signal(axis_x="kx", axis_y="ky", **arguments)
    expected = 100 * u.photon * expected
    half = expected.outputs.shape["kx"] // 2
    window = dict(
        pixel_x=slice(jx - half, jx + half + 1),
        pixel_y=slice(jy - half, jy + half + 1),
    )

    assert np.allclose(
        result[window].ndarray_aligned(tuple(shape)),
        expected.outputs.ndarray_aligned(("kx", "ky")),
        rtol=1e-12,
    )
    assert np.isclose(result.sum(), expected.outputs.sum())
    assert nums and max(nums) < materials._num_interpolation_kernel_max


@pytest.mark.parametrize(
    argnames="thickness_implant",
    argvalues=[
        0 * u.AA,
        1500 * u.AA,
        20 * u.um,
    ],
)
def test_gain(thickness_implant: u.Quantity) -> None:
    """
    With diffusion, the electrons measured per absorbed photon are the
    quantum yield times the average of the differential charge collection
    efficiency over the depths at which photons are absorbed in the
    light-sensitive region,
    for a sensor which absorbs everything at its surface, one which absorbs
    nothing, an implant which is thicker than the region,
    and a sensor without an implant, which collects all of the charge.
    """
    materials = optika.sensors.materials._materials
    wavelength = 304 * u.AA
    thickness_substrate = 14 * u.um
    cce_backsurface = 0.2
    diffusion = optika.sensors.diffusion.SlabDiffusionModel(
        thickness_depletion=7 * u.um,
    )
    absorption = na.ScalarArray(
        ndarray=np.append(0, np.geomspace(1e-12, 1e3, num=31)) / u.um,
        axes="absorption",
    )

    result = materials._gain(
        wavelength=wavelength,
        absorption=absorption,
        thickness_implant=thickness_implant,
        thickness_substrate=thickness_substrate,
        diffusion=diffusion,
        width_pixel=8 * u.um,
        cce_backsurface=cce_backsurface,
        temperature=300 * u.K,
    )

    def eta(depth: u.Quantity | na.AbstractScalar) -> na.AbstractScalar:
        """The differential charge collection efficiency at a depth."""
        if thickness_implant == 0:
            return 1 + 0 * depth.value
        slope = (1 - cce_backsurface) / thickness_implant
        return np.minimum(cce_backsurface + slope * depth, 1)

    expected = diffusion.average_depth(
        function=eta,
        absorption=absorption,
        thickness_substrate=thickness_substrate,
        depth_break=thickness_implant,
    )
    expected = expected * optika.sensors.quantum_yield_ideal(wavelength)

    assert np.allclose(result, expected, rtol=1e-6)
    assert np.all(np.isfinite(result.ndarray))


def test_backproject_no_implant() -> None:
    """
    A sensor without an implant, in which charge diffuses, backprojects the
    electrons of a uniform image onto that image in the middle of the grid.
    """
    material = dataclasses.replace(_material_diffusing(), thickness_implant=0 * u.nm)
    shape = dict(pixel_x=24, pixel_y=24)
    kwargs = dict(width_pixel=16 * u.um, axis_xy=tuple(shape))
    wavelength = 304 * u.AA
    photons = na.broadcast_to(50 * u.photon, shape)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        electrons = material.signal(photons, wavelength, noise=False, **kwargs)
        result = material.backproject(electrons, wavelength, **kwargs)

    assert np.all(np.isfinite(result.ndarray))
    assert np.isclose(result[dict(pixel_x=12, pixel_y=12)], 50 * u.photon, rtol=1e-5)


@pytest.mark.parametrize(
    argnames="thickness_implant",
    argvalues=[
        0 * u.AA,
        1500 * u.AA,
        20 * u.um,
    ],
)
@pytest.mark.parametrize(
    argnames="cce_backsurface",
    argvalues=[
        0.2,
        1,
    ],
)
def test_mtf_signal(
    thickness_implant: u.Quantity,
    cce_backsurface: float,
) -> None:
    """
    The MTF of the signal is the MTF of each depth averaged with the
    differential charge collection efficiency as its weight,
    for a sensor which absorbs everything at its surface, one which absorbs
    nothing, an implant which is thicker than the region,
    and a sensor without an implant, which collects all of the charge,
    and it is found without a division by zero.
    """
    materials = optika.sensors.materials._materials
    thickness_substrate = 14 * u.um
    diffusion = optika.sensors.diffusion.SlabDiffusionModel(
        thickness_depletion=7 * u.um,
    )
    absorption = na.ScalarArray(
        ndarray=np.append(0, np.geomspace(1e-12, 1e3, num=31)) / u.um,
        axes="absorption",
    )
    frequency = na.Cartesian2dVectorArray(
        x=na.linspace(0, 50, axis="frequency", num=6) / u.mm,
        y=10 / u.mm,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = materials._mtf_signal(
            frequency=frequency,
            absorption=absorption,
            thickness_implant=thickness_implant,
            thickness_substrate=thickness_substrate,
            diffusion=diffusion,
            cce_backsurface=cce_backsurface,
        )

    def eta(depth: u.Quantity | na.AbstractScalar) -> na.AbstractScalar:
        """The differential charge collection efficiency at a depth."""
        if thickness_implant == 0:
            return 1 + 0 * depth.value
        slope = (1 - cce_backsurface) / thickness_implant
        return np.minimum(cce_backsurface + slope * depth, 1)

    def weighted(depth: u.Quantity | na.AbstractScalar) -> na.AbstractScalar:
        """The MTF of a depth times the fraction of its charge collected."""
        return eta(depth) * diffusion.mtf(depth, thickness_substrate, frequency)

    kwargs = dict(
        absorption=absorption,
        thickness_substrate=thickness_substrate,
        depth_break=thickness_implant,
    )
    expected = diffusion.average_depth(weighted, **kwargs)
    expected = expected / diffusion.average_depth(eta, **kwargs)

    assert np.allclose(result, expected, rtol=1e-12)
    assert np.all(np.isfinite(result.ndarray))
    assert np.all(result > 0)
    assert np.all(result <= 1)


@pytest.mark.parametrize(
    argnames="cce_backsurface",
    argvalues=[
        0,
        0.5,
        1,
    ],
)
def test_no_implant(cce_backsurface: float) -> None:
    """
    A sensor without an implant collects all of the charge whatever the
    efficiency on its back surface, so its kernel and its MTF are those of a
    sensor with an implant which loses nothing,
    and neither is found with a division by zero.
    """
    kwargs = dict(
        thickness_substrate=14 * u.um,
        diffusion=optika.sensors.diffusion.SlabDiffusionModel(
            thickness_depletion=7 * u.um,
        ),
    )
    a = optika.sensors.materials.BackIlluminatedSiliconSensorMaterial(
        cce_backsurface=cce_backsurface,
        **kwargs,
    )
    b = optika.sensors.materials.BackIlluminatedSiliconSensorMaterial(
        thickness_implant=1500 * u.AA,
        cce_backsurface=1,
        **kwargs,
    )
    wavelength = 304 * u.AA
    frequency = na.Cartesian2dVectorArray(
        x=na.linspace(0, 50, axis="frequency", num=6) / u.mm,
        y=10 / u.mm,
    )
    kwargs_kernel = dict(axis_x="kernel_x", axis_y="kernel_y", width_pixel=16 * u.um)

    assert a.thickness_implant == 0

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mtf = a.mtf(wavelength, frequency)
        kernel = a.kernel(wavelength, **kwargs_kernel)

    mtf_expected = b.mtf(wavelength, frequency)
    kernel_expected = b.kernel(wavelength, **kwargs_kernel)

    assert np.allclose(mtf, mtf_expected, rtol=1e-6)
    assert np.allclose(kernel.outputs, kernel_expected.outputs, rtol=1e-6)


@pytest.mark.parametrize(
    argnames="kind",
    argvalues=["smooth", "linear", "capped", "blocks", "nan"],
)
def test_interpolate_kernel(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Interpolating linearly between the evenly spaced nodes gives the kernel
    to within the tolerance of its largest value for every element,
    a kernel which is linear needs no more than the first nodes,
    no kernel is given more than the largest number of nodes,
    the evaluations after the first are of a few nodes at a time,
    and an element which is not a number is left as it is.
    """
    materials = optika.sensors.materials._materials
    axis = materials._axis_interpolation
    axis_kernel = ("kernel_x", "kernel_y")
    weight = na.ScalarArray(
        ndarray=np.arange(1, 10).reshape(3, 3) * u.electron / u.photon,
        axes=axis_kernel,
    )
    lower = na.ScalarArray(np.array([-3, 0.5]), axes="element")
    if kind == "nan":
        lower = na.ScalarArray(np.array([-3, np.nan]), axes="element")

    nums = []

    def kernel(fraction: na.AbstractScalar) -> na.AbstractScalar:
        """A kernel which varies with the fraction of the way between the nodes."""
        if axis in fraction.shape:
            nums.append(fraction.shape[axis])
        position = lower + 4 * fraction
        if kind == "linear":
            return (1 + position) * weight
        return np.exp(-np.square(position)) * weight

    if kind == "capped":
        monkeypatch.setattr(materials, "_num_interpolation_kernel_max", 12)
    if kind == "blocks":
        # two elements of nine pixels each, so two nodes at a time
        monkeypatch.setattr(materials, "_size_kernel_max", 40)

    table = materials._interpolate_kernel(
        kernel=kernel,
        axis_kernel=axis_kernel,
    )

    num = table.shape[axis]
    assert nums[0] == materials._num_interpolation_kernel
    if kind == "blocks":
        assert len(nums) > 2
        assert max(nums[1:]) == 2
    else:
        assert nums[-1] == num
    if kind == "linear":
        assert num == materials._num_interpolation_kernel
    if kind == "capped":
        assert num == 12
        return

    fraction = na.linspace(0, 1, axis="p", num=1001)
    exact = kernel(fraction).ndarray_aligned(("element", "p") + axis_kernel)
    table = table.ndarray_aligned(("element", axis) + axis_kernel)
    elements = range(lower.shape["element"])
    if kind == "nan":
        assert np.all(np.isnan(table[1]))
        elements = [0]
    for e in elements:
        for a in range(3):
            for b in range(3):
                interpolated = np.interp(
                    fraction.ndarray,
                    np.linspace(0, 1, num),
                    table[e, :, a, b].value,
                )
                error = np.abs(interpolated - exact[e, :, a, b].value)
                peak = np.abs(exact[e]).max().value
                assert np.all(error <= materials._tolerance_interpolation_kernel * peak)


class AbstractTestAbstractSensorMaterial(
    AbstractTestAbstractMaterial,
):
    @pytest.mark.parametrize(
        argnames="photons",
        argvalues=[
            1e-6 * u.erg,
        ],
    )
    @pytest.mark.parametrize(
        argnames="wavelength",
        argvalues=[
            100 * u.AA,
        ],
    )
    @pytest.mark.parametrize(
        argnames="direction",
        argvalues=[
            1,
            0.5,
        ],
    )
    @pytest.mark.parametrize(
        argnames="noise",
        argvalues=[True, False],
    )
    def test_signal(
        self,
        a: optika.sensors.materials.AbstractSensorMaterial,
        photons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: float | na.AbstractScalar,
        noise: bool,
    ):
        result = a.signal(
            photons=photons,
            wavelength=wavelength,
            direction=direction,
            noise=noise,
        )
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert np.all(result >= 0 * u.electron)

    @pytest.mark.parametrize(
        argnames="electrons",
        argvalues=[
            100 * u.electron,
        ],
    )
    @pytest.mark.parametrize(
        argnames="wavelength",
        argvalues=[
            100 * u.AA,
        ],
    )
    @pytest.mark.parametrize(
        argnames="direction",
        argvalues=[
            na.Cartesian3dVectorArray(0, 0, 1),
        ],
    )
    @pytest.mark.parametrize(
        argnames="normal",
        argvalues=[
            na.Cartesian3dVectorArray(0, 0, -1),
        ],
    )
    def test_photons_incident(
        self,
        a: optika.sensors.materials.AbstractSensorMaterial,
        electrons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: na.AbstractCartesian3dVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
    ):
        result = a.photons_incident(
            electrons=electrons,
            wavelength=wavelength,
            direction=direction,
            normal=normal,
        )
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert result.unit.is_equivalent(u.photon)

    @pytest.mark.parametrize(
        argnames="wavelength",
        argvalues=[
            100 * u.AA,
        ],
    )
    @pytest.mark.parametrize(
        argnames="direction",
        argvalues=[
            1,
            0.5,
        ],
    )
    def test_kernel(
        self,
        a: optika.sensors.materials.AbstractSensorMaterial,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: float | na.AbstractScalar,
    ) -> None:
        """
        Without pixels the kernel is the noiseless signal of one photon in a
        single pixel, and with them it spreads the same signal over the
        pixels around it.
        """
        axis = ("kernel_x", "kernel_y")
        signal = a.signal(
            photons=1 * u.photon,
            wavelength=wavelength,
            direction=direction,
            noise=False,
        )

        result = a.kernel(wavelength, *axis, direction=direction)
        assert isinstance(result, na.FunctionArray)
        assert result.outputs.unit.is_equivalent(u.electron / u.photon)
        assert na.shape(result.outputs) == dict(kernel_x=1, kernel_y=1)
        assert np.allclose(result.outputs.sum(axis) * u.photon, signal)

        result = a.kernel(wavelength, *axis, direction=direction, width_pixel=15 * u.um)
        center = result.outputs[dict(kernel_x=result.outputs.shape["kernel_x"] // 2)]
        center = center[dict(kernel_y=result.outputs.shape["kernel_y"] // 2)]
        assert np.all(result.outputs >= 0 * u.electron / u.photon)
        assert np.all(result.outputs <= center)
        assert np.allclose(result.outputs.sum(axis) * u.photon, signal, rtol=1e-5)

        with pytest.raises(ValueError, match="num"):
            a.kernel(wavelength, *axis, direction=direction, num=2)

    @pytest.mark.parametrize(
        argnames="wavelength",
        argvalues=[
            304 * u.AA,
            550 * u.nm,
        ],
    )
    @pytest.mark.parametrize(
        argnames="direction",
        argvalues=[
            1,
            0.5,
        ],
    )
    def test_mtf(
        self,
        a: optika.sensors.materials.AbstractSensorMaterial,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: float | na.AbstractScalar,
    ) -> None:
        """
        The MTF is one at zero frequency, and the transform of the kernel is
        the MTF times the transfer function of a pixel twice, once for the
        pixel the charge is collected in and once for the position of the
        photon within its own, summed over the frequencies the pixels fold
        onto each other.

        The charge which does not spread, if any, has an MTF of one at every
        frequency, so its share of the sum, which converges slowly, is added
        whole, as the MTF at a frequency far beyond any of the others.
        """
        width_pixel = 15 * u.um
        result = a.mtf(
            wavelength,
            na.Cartesian2dVectorArray(0, 0) / u.mm,
            direction=direction,
        )
        assert np.allclose(result, 1, rtol=1e-12)

        kernel = a.kernel(
            wavelength,
            "kernel_x",
            "kernel_y",
            direction=direction,
            width_pixel=width_pixel,
        )
        line = kernel.outputs.sum("kernel_y") / kernel.outputs.sum(
            ("kernel_x", "kernel_y")
        )

        frequency = na.linspace(0, 50, axis="f", num=6) / u.mm
        phase = -2 * np.pi * frequency * kernel.inputs.x * width_pixel
        phase = phase.to(u.dimensionless_unscaled).value
        result = (line * np.exp(1j * phase)).sum("kernel_x")

        fold = frequency + na.arange(-200, 201, axis="fold") / width_pixel
        x = (fold * width_pixel).to(u.dimensionless_unscaled).value
        sinc = np.sin(np.pi * x) / (np.pi * np.where(x == 0, 1, x))
        sinc = np.where(x == 0, 1, sinc)
        weight = np.square(sinc)
        mtf = a.mtf(
            wavelength,
            na.Cartesian2dVectorArray(fold, 0 / u.mm),
            direction=direction,
        )
        sharp = a.mtf(
            wavelength,
            na.Cartesian2dVectorArray(1e9, 0) / u.mm,
            direction=direction,
        )
        expected = (weight * mtf).sum("fold") + (1 - weight.sum("fold")) * sharp

        assert np.allclose(result, expected, rtol=0, atol=2e-6)

    @pytest.mark.parametrize(
        argnames="wavelength",
        argvalues=[
            100 * u.AA,
        ],
    )
    @pytest.mark.parametrize(
        argnames="direction",
        argvalues=[
            1,
            0.5,
        ],
    )
    def test_kernel_covariance(
        self,
        a: optika.sensors.materials.AbstractSensorMaterial,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: float | na.AbstractScalar,
    ) -> None:
        """
        Without pixels the covariance is the variance of the noise of a
        single pixel per absorbed photon, the variance of :meth:`uncertainty`,
        and with them diffusion moves some of the variance of each pixel to
        the covariance with the pixels around it.
        """
        axis = ("kernel_x", "kernel_y")
        unit = u.electron**2 / u.photon
        electrons = a.signal(
            photons=1 * u.photon,
            wavelength=wavelength,
            direction=direction,
            noise=False,
        )
        uncertainty = a.uncertainty(
            electrons=electrons,
            wavelength=wavelength,
            direction=direction,
        )
        variance = np.square(uncertainty) / u.photon

        result = a.kernel_covariance(wavelength, *axis, direction=direction)
        assert isinstance(result, na.FunctionArray)
        assert result.outputs.unit.is_equivalent(unit)
        assert na.shape(result.outputs) == dict(kernel_x=1, kernel_y=1)
        assert np.allclose(result.outputs.sum(axis), variance)

        result = a.kernel_covariance(
            wavelength,
            *axis,
            direction=direction,
            width_pixel=15 * u.um,
        )
        center = result.outputs[dict(kernel_x=result.outputs.shape["kernel_x"] // 2)]
        center = center[dict(kernel_y=result.outputs.shape["kernel_y"] // 2)]
        assert np.all(result.outputs >= 0 * unit)
        assert np.all(result.outputs <= center)
        assert np.allclose(result.outputs.sum(axis), variance, rtol=1e-5)

        with pytest.raises(ValueError, match="num"):
            a.kernel_covariance(wavelength, *axis, direction=direction, num=2)

    @pytest.mark.parametrize(
        argnames="direction",
        argvalues=[
            1,
            0.5,
            na.linspace(0.8, 1, axis="detector_x", num=12),
        ],
    )
    @pytest.mark.parametrize(
        argnames="width_pixel",
        argvalues=[
            None,
            15 * u.um,
        ],
    )
    @pytest.mark.parametrize(
        argnames="wrap",
        argvalues=[False, True],
    )
    def test_signal_transposed(
        self,
        a: optika.sensors.materials.AbstractSensorMaterial,
        direction: float | na.AbstractScalar,
        width_pixel: None | u.Quantity,
        wrap: bool,
    ) -> None:
        """
        The transpose is the adjoint of the noiseless signal,
        whether or not the charge diffuses,
        and whether or not each pixel has its own kernel.
        """
        axis_xy = ("detector_x", "detector_y")
        shape = dict(detector_x=12, detector_y=10)
        wavelength = 100 * u.AA
        photons = na.random.uniform(0, 100, shape_random=shape) * u.photon
        electrons = na.random.uniform(0, 100, shape_random=shape) * u.electron
        kwargs = dict(
            wavelength=wavelength,
            direction=direction,
            width_pixel=width_pixel,
            axis_xy=axis_xy,
            wrap=wrap,
        )

        forward = a.signal(photons, noise=False, **kwargs)
        result = a.signal_transposed(electrons, **kwargs)

        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert np.allclose(
            (forward * electrons).sum(axis_xy),
            (photons * result).sum(axis_xy),
            rtol=1e-12,
        )

    @pytest.mark.parametrize(
        argnames="direction",
        argvalues=[
            1,
            0.5,
        ],
    )
    def test_backproject(
        self,
        a: optika.sensors.materials.AbstractSensorMaterial,
        direction: float | na.AbstractScalar,
    ) -> None:
        """
        The backprojection inverts the noiseless signal (which uses unit
        absorbance) of the photons absorbed in a single pixel,
        and of photons absorbed uniformly across a periodic grid of pixels
        over which the charge diffuses.
        """
        wavelength = 100 * u.AA
        photons = 100 * u.photon
        electrons = a.signal(
            photons=photons,
            wavelength=wavelength,
            direction=direction,
            noise=False,
        )
        result = a.backproject(
            electrons=electrons,
            wavelength=wavelength,
            direction=direction,
        )
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert result.unit.is_equivalent(u.photon)
        assert np.allclose(result, photons)

        axis_xy = ("detector_x", "detector_y")
        photons = na.broadcast_to(photons, dict(detector_x=12, detector_y=10))
        kwargs = dict(
            wavelength=wavelength,
            direction=direction,
            width_pixel=15 * u.um,
            axis_xy=axis_xy,
            wrap=True,
        )
        electrons = a.signal(photons, noise=False, **kwargs)
        result = a.backproject(electrons, **kwargs)
        assert np.allclose(result, photons, rtol=1e-5)

    @pytest.mark.parametrize(
        argnames="electrons",
        argvalues=[
            1000 * u.electron,
        ],
    )
    @pytest.mark.parametrize(
        argnames="wavelength",
        argvalues=[
            100 * u.AA,
        ],
    )
    @pytest.mark.parametrize(
        argnames="direction",
        argvalues=[
            1,
            0.5,
        ],
    )
    def test_uncertainty(
        self,
        a: optika.sensors.materials.AbstractSensorMaterial,
        electrons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: float | na.AbstractScalar,
    ):
        result = a.uncertainty(
            electrons=electrons,
            wavelength=wavelength,
            direction=direction,
        )
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert result.unit.is_equivalent(u.electron)
        assert np.all(result >= 0 * u.electron)

        result_diffusion = a.uncertainty(
            electrons=electrons,
            wavelength=wavelength,
            direction=direction,
            width_pixel=15 * u.um,
        )
        assert np.all(result_diffusion <= result)

    @pytest.mark.parametrize(
        argnames="wavelength",
        argvalues=[
            100 * u.AA,
        ],
    )
    def test_direction_refracted(
        self,
        a: optika.sensors.materials.AbstractSensorMaterial,
        wavelength: u.Quantity | na.AbstractScalar,
    ):
        # with the default direction and normal (normal incidence) the
        # refracted cosine is unity
        result = a.direction_refracted(wavelength=wavelength)
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert np.all(np.real(result) > 0)


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        optika.sensors.materials.IdealSensorMaterial(),
    ],
)
class TestIdealSensorMaterial(
    AbstractTestAbstractSensorMaterial,
):
    pass


class AbstractTestAbstractSiliconSensorMaterial(
    AbstractTestAbstractSensorMaterial,
):

    @pytest.mark.parametrize(
        argnames="wavelength",
        argvalues=[
            500 * u.nm,
        ],
    )
    def test_quantum_yield_ideal(
        self,
        a: optika.sensors.materials.AbstractSiliconSensorMaterial,
        wavelength: u.Quantity | na.AbstractScalar,
    ):
        result = a.quantum_yield_ideal(wavelength)
        assert result >= 0

    @pytest.mark.parametrize(
        argnames="wavelength",
        argvalues=[
            3 * u.eV,
            na.geomspace(1, 10000, axis="wavelength", num=5) * u.AA,
        ],
    )
    def test_fano_factor(
        self,
        a: optika.sensors.materials.AbstractSiliconSensorMaterial,
        wavelength: u.Quantity | na.AbstractScalar,
    ):
        result = a.fano_factor(wavelength)
        assert np.all(result >= 0 * u.electron / u.photon)


class AbstractTestAbstractBackIlluminatedSiliconSensorMaterial(
    AbstractTestAbstractSiliconSensorMaterial,
):
    def test_thickness_oxide(
        self,
        a: optika.sensors.materials.AbstractBackIlluminatedSiliconSensorMaterial,
    ):
        result = a.thickness_oxide
        assert result >= 0 * u.mm

    def test_thickness_implant(
        self,
        a: optika.sensors.materials.AbstractBackIlluminatedSiliconSensorMaterial,
    ):
        result = a.thickness_implant
        assert result >= 0 * u.mm

    def test_thickness_substrate(
        self,
        a: optika.sensors.materials.AbstractBackIlluminatedSiliconSensorMaterial,
    ):
        result = a.thickness_substrate
        assert result >= 0 * u.mm

    def test_cce_backsurface(
        self,
        a: optika.sensors.materials.AbstractBackIlluminatedSiliconSensorMaterial,
    ):
        result = a.cce_backsurface
        assert result >= 0

    def test_num_interpolation(
        self,
        a: optika.sensors.materials.AbstractBackIlluminatedSiliconSensorMaterial,
    ):
        result = a.num_interpolation
        assert (result is None) or (result > 0)

    def test_efficiency_interpolated(
        self,
        a: optika.sensors.materials.AbstractBackIlluminatedSiliconSensorMaterial,
    ):
        """
        Interpolating the absorbance over the angle of incidence reproduces
        computing it for every ray, and does so better the more nodes it is
        given.
        """
        angle = na.linspace(0, 20, axis="angle", num=25) * u.deg
        rays = optika.rays.RayVectorArray(
            wavelength=na.linspace(100, 1000, axis="wavelength", num=5) * u.AA,
            direction=na.Cartesian3dVectorArray(np.sin(angle), 0, np.cos(angle)),
        )
        normal = na.Cartesian3dVectorArray(0, 0, -1)

        expected = a.efficiency(rays, normal)
        scale = np.abs(expected).max()

        def error(num: int) -> float:
            result = dataclasses.replace(a, num_interpolation=num).efficiency(
                rays=rays,
                normal=normal,
            )
            assert na.shape(result) == na.shape(expected)
            return np.abs(result - expected).max() / scale

        coarse, fine = error(4), error(32)

        assert coarse < 0.01
        assert fine <= coarse

    def test_efficiency_interpolated_scalar(
        self,
        a: optika.sensors.materials.AbstractBackIlluminatedSiliconSensorMaterial,
    ):
        """With a single angle of incidence there is nothing to interpolate
        over, so the absorbance is computed directly."""
        rays = optika.rays.RayVectorArray(
            wavelength=200 * u.AA,
            direction=na.Cartesian3dVectorArray(0, 0, 1),
        )
        normal = na.Cartesian3dVectorArray(0, 0, -1)

        result = dataclasses.replace(a, num_interpolation=8).efficiency(
            rays=rays,
            normal=normal,
        )

        assert np.all(result == a.efficiency(rays, normal))

    def test_diffusion(
        self,
        a: optika.sensors.materials.AbstractBackIlluminatedSiliconSensorMaterial,
    ) -> None:
        result = a.diffusion
        if result is not None:
            assert isinstance(result, optika.sensors.diffusion.AbstractDiffusionModel)

    @pytest.mark.parametrize(
        argnames="wavelength",
        argvalues=[
            100 * u.AA,
        ],
    )
    def test_width_charge_diffusion(
        self,
        a: optika.sensors.materials.AbstractBackIlluminatedSiliconSensorMaterial,
        wavelength: u.Quantity | na.AbstractScalar,
    ) -> None:
        result = a.width_charge_diffusion(wavelength=wavelength)
        assert np.all(result >= 0 * u.um)

        # without a model the charge does not spread at any wavelength,
        # including those silicon does not absorb at all
        if a.diffusion is None:
            transparent = 20000 * u.AA
            assert a._chemical.absorption(transparent) == 0 / u.um
            wavelength = na.stack([wavelength, transparent], axis="wavelength")
            result = a.width_charge_diffusion(wavelength=wavelength)
            assert np.all(result == 0 * u.um)

    def test_signal_diffusion(
        self,
        a: optika.sensors.materials.AbstractBackIlluminatedSiliconSensorMaterial,
    ) -> None:
        """
        Charge diffuses over the pixel grid whenever the width of a pixel is
        given, as in :meth:`uncertainty`, so a material with a model of
        diffusion needs the axes of the grid too.
        """
        axis_xy = ("detector_x", "detector_y")
        photons = na.broadcast_to(
            100 * u.photon,
            shape=dict(detector_x=4, detector_y=4),
        )
        kwargs = dict(
            wavelength=304 * u.AA,
            width_pixel=15 * u.um,
        )
        for noise in [True, False]:
            result = a.signal(photons, axis_xy=axis_xy, noise=noise, **kwargs)
            assert result.shape == photons.shape
            assert np.all(result >= 0 * u.electron)

            if a.diffusion is not None:
                with pytest.raises(ValueError, match="axis_xy"):
                    a.signal(photons, noise=noise, **kwargs)
                with pytest.raises(ValueError, match="axis_xy"):
                    a.signal_transposed(result, **kwargs)

        # pixels of zero width turn off the effect of diffusion,
        # so they need no pixel grid, and do not change the noise
        kwargs = kwargs | dict(width_pixel=0 * u.um)
        for noise in [True, False]:
            result = a.signal(photons, noise=noise, **kwargs)
            assert result.shape == photons.shape
        assert a.signal_transposed(result, **kwargs).shape == photons.shape
        electrons = 100 * u.electron
        result = a.uncertainty(electrons, 304 * u.AA, width_pixel=0 * u.um)
        assert np.all(result == a.uncertainty(electrons, 304 * u.AA))

    @pytest.mark.parametrize(
        argnames="wavelength",
        argvalues=[
            100 * u.AA,
        ],
    )
    @pytest.mark.parametrize(
        argnames="direction",
        argvalues=[
            None,
        ],
    )
    @pytest.mark.parametrize(
        argnames="normal",
        argvalues=[
            None,
        ],
    )
    def test_transmittance(
        self,
        a: optika.sensors.materials.AbstractBackIlluminatedSiliconSensorMaterial,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: None | na.AbstractCartesian3dVectorArray,
        normal: None | na.AbstractCartesian3dVectorArray,
    ):
        result = a.transmittance(
            wavelength=wavelength,
            direction=direction,
            normal=normal,
        )
        assert np.all(result >= 0)
        assert np.all(result <= 1)

    @pytest.mark.parametrize(
        argnames="wavelength",
        argvalues=[
            100 * u.AA,
        ],
    )
    @pytest.mark.parametrize(
        argnames="direction",
        argvalues=[
            None,
        ],
    )
    @pytest.mark.parametrize(
        argnames="normal",
        argvalues=[
            None,
        ],
    )
    def test_absorbance(
        self,
        a: optika.sensors.materials.AbstractBackIlluminatedSiliconSensorMaterial,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: None | na.AbstractCartesian3dVectorArray,
        normal: None | na.AbstractCartesian3dVectorArray,
    ):
        result = a.absorbance(
            wavelength=wavelength,
            direction=direction,
            normal=normal,
        )
        assert np.all(result >= 0)
        assert np.all(result <= 1)

    @pytest.mark.parametrize(
        argnames="wavelength",
        argvalues=[
            100 * u.AA,
        ],
    )
    @pytest.mark.parametrize(
        argnames="direction",
        argvalues=[
            None,
        ],
    )
    @pytest.mark.parametrize(
        argnames="normal",
        argvalues=[
            None,
        ],
    )
    def test_charge_collection_efficiency(
        self,
        a: optika.sensors.materials.AbstractBackIlluminatedSiliconSensorMaterial,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: None | na.AbstractCartesian3dVectorArray,
        normal: None | na.AbstractCartesian3dVectorArray,
    ):
        result = a.charge_collection_efficiency(
            wavelength=wavelength,
            direction=direction,
            normal=normal,
        )
        assert np.all(result >= 0)
        assert np.all(result <= 1)

    @pytest.mark.parametrize(
        argnames="wavelength",
        argvalues=[
            100 * u.AA,
        ],
    )
    @pytest.mark.parametrize(
        argnames="direction",
        argvalues=[
            None,
        ],
    )
    @pytest.mark.parametrize(
        argnames="normal",
        argvalues=[
            None,
        ],
    )
    def test_quantum_efficiency(
        self,
        a: optika.sensors.materials.AbstractBackIlluminatedSiliconSensorMaterial,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: None | na.AbstractCartesian3dVectorArray,
        normal: None | na.AbstractCartesian3dVectorArray,
    ):
        result = a.quantum_efficiency(
            wavelength=wavelength,
            direction=direction,
            normal=normal,
        )
        assert result > 0 * u.electron / u.photon

    @pytest.mark.parametrize(
        argnames="wavelength",
        argvalues=[
            100 * u.AA,
        ],
    )
    @pytest.mark.parametrize(
        argnames="direction",
        argvalues=[
            None,
        ],
    )
    @pytest.mark.parametrize(
        argnames="normal",
        argvalues=[
            None,
        ],
    )
    def test_probability_measurement(
        self,
        a: optika.sensors.materials.AbstractBackIlluminatedSiliconSensorMaterial,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: None | na.AbstractCartesian3dVectorArray,
        normal: None | na.AbstractCartesian3dVectorArray,
    ):
        result = a.probability_measurement(
            wavelength=wavelength,
            direction=direction,
            normal=normal,
        )
        assert np.all(result >= 0)
        assert np.all(result <= 1)

    @pytest.mark.parametrize(
        argnames="photons_absorbed",
        argvalues=[
            (100 * u.photon).astype(int),
        ],
    )
    @pytest.mark.parametrize(
        argnames="wavelength",
        argvalues=[
            100 * u.AA,
        ],
    )
    @pytest.mark.parametrize(
        argnames="direction",
        argvalues=[
            None,
        ],
    )
    @pytest.mark.parametrize(
        argnames="normal",
        argvalues=[
            None,
        ],
    )
    def test_electrons_measured(
        self,
        a: optika.sensors.materials.AbstractBackIlluminatedSiliconSensorMaterial,
        photons_absorbed: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: None | na.AbstractCartesian3dVectorArray,
        normal: None | na.AbstractCartesian3dVectorArray,
    ):
        result = a.electrons_measured(
            photons_absorbed=photons_absorbed,
            wavelength=wavelength,
            direction=direction,
            normal=normal,
        )
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert np.all(result >= 0 * u.electron)


def _e2v_ccd97_janesick() -> (
    optika.sensors.materials.BackIlluminatedSiliconSensorMaterial
):
    """
    An e2v CCD97 with the model of Janesick (2001), whose charge spreads in
    the depletion region too.
    """
    result = optika.sensors.materials.e2v_ccd97()
    return result.replace(
        diffusion=optika.sensors.diffusion.JanesickDiffusionModel(
            thickness_depletion=result.diffusion.thickness_depletion,
            width_backsurface=5 * u.um,
            width_depletion=0.8 * u.um,
        ),
    )


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        optika.sensors.materials.tektronix_tk512cb(),
        optika.sensors.materials.e2v_ccd97(),
        optika.sensors.materials.e2v_ccd203(),
        _e2v_ccd97_janesick(),
        optika.sensors.materials.e2v_ccd97().replace(diffusion=None),
    ],
)
class TestBackIlluminatedSiliconSensorMaterial(
    AbstractTestAbstractBackIlluminatedSiliconSensorMaterial,
):
    def test_eqe_measured(
        self,
        a: optika.sensors.materials.BackIlluminatedSiliconSensorMaterial,
    ):
        result = a.eqe_measured
        assert isinstance(result, na.AbstractFunctionArray)
        assert np.all(result.outputs >= 0)
        assert np.all(result.outputs <= 1.1)
        assert np.all(result.inputs >= 0 * u.nm)


def test_fit_eqe_recovers_parameters():
    """
    :meth:`~optika.sensors.materials.BackIlluminatedSiliconSensorMaterial.fit_eqe`
    fits the same model that the fitted sensor evaluates, so it recovers the
    parameters of a sensor from that sensor's own effective quantum
    efficiency.
    """
    expected = optika.sensors.materials.BackIlluminatedSiliconSensorMaterial(
        thickness_oxide=30 * u.AA,
        thickness_implant=1500 * u.AA,
        thickness_substrate=14 * u.um,
        roughness_substrate=3 * u.nm,
        cce_backsurface=0.4,
    )
    wavelength = na.geomspace(10, 4000, axis="wavelength", num=61) * u.AA
    eqe = na.FunctionArray(
        inputs=wavelength,
        outputs=expected.quantum_efficiency_effective(wavelength),
    )
    result = optika.sensors.materials.BackIlluminatedSiliconSensorMaterial.fit_eqe(
        thickness_substrate=expected.thickness_substrate,
        diffusion=optika.sensors.diffusion.e2v_ccd64_thick(),
        eqe_measured=eqe,
    )
    assert np.isclose(result.thickness_oxide, expected.thickness_oxide, rtol=0.05)
    assert np.isclose(result.thickness_implant, expected.thickness_implant, rtol=0.05)
    assert np.isclose(
        result.roughness_substrate, expected.roughness_substrate, rtol=0.05
    )
    assert np.isclose(result.cce_backsurface, expected.cce_backsurface, rtol=0.05)


def test_fit_eqe_not_converged(
    monkeypatch: pytest.MonkeyPatch,
):
    """
    :meth:`~optika.sensors.materials.BackIlluminatedSiliconSensorMaterial.fit_eqe`
    raises an error, rather than returning parameters that were not fit, when
    the fit does not converge.
    """
    minimize = scipy.optimize.minimize

    def minimize_one_iteration(
        *args: object,
        **kwargs: object,
    ) -> scipy.optimize.OptimizeResult:
        """Stop the fit after one iteration."""
        return minimize(*args, **kwargs, options=dict(maxiter=1))

    monkeypatch.setattr(scipy.optimize, "minimize", minimize_one_iteration)

    sensor = optika.sensors.materials.BackIlluminatedSiliconSensorMaterial()
    wavelength = na.geomspace(10, 4000, axis="wavelength", num=11) * u.AA
    eqe = na.FunctionArray(
        inputs=wavelength,
        outputs=sensor.quantum_efficiency_effective(wavelength),
    )
    with pytest.raises(RuntimeError, match="did not converge"):
        optika.sensors.materials.BackIlluminatedSiliconSensorMaterial.fit_eqe(
            thickness_substrate=sensor.thickness_substrate,
            diffusion=optika.sensors.diffusion.e2v_ccd64_thick(),
            eqe_measured=eqe,
        )
