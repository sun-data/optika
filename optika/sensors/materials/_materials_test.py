import dataclasses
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

    photons_expected = na.broadcast_to(
        100 * u.photon,
        shape=dict(detector_x=4, detector_y=4),
    )
    with pytest.raises(ValueError, match="axis_xy"):
        optika.sensors.signal(
            photons_expected=photons_expected,
            wavelength=wavelength,
            thickness_substrate=thickness_substrate,
            diffusion=diffusion,
            width_pixel=27 * u.um,
        )
    for method in ["expected", "monte-carlo"]:
        with pytest.raises(ValueError, match="width_pixel"):
            optika.sensors.signal(
                photons_expected=photons_expected,
                wavelength=wavelength,
                thickness_substrate=thickness_substrate,
                diffusion=diffusion,
                method=method,
                axis_xy=("detector_x", "detector_y"),
            )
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
        argnames="photons",
        argvalues=[
            100 * u.photon,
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
    def test_photons_absorbed(
        self,
        a: optika.sensors.materials.AbstractSensorMaterial,
        photons: u.Quantity | na.AbstractScalar,
        wavelength: u.Quantity | na.AbstractScalar,
        direction: float | na.AbstractScalar,
    ):
        # `photons_absorbed` inverts the noiseless `signal` (which uses unit
        # absorbance), recovering the number of absorbed photons.
        electrons = a.signal(
            photons=photons,
            wavelength=wavelength,
            direction=direction,
            noise=False,
        )
        result = a.photons_absorbed(
            electrons=electrons,
            wavelength=wavelength,
            direction=direction,
        )
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert result.unit.is_equivalent(u.photon)
        assert np.allclose(
            na.as_named_array(result / photons).ndarray.to_value(
                u.dimensionless_unscaled
            ),
            1,
        )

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
            photons=photons,
            wavelength=304 * u.AA,
            width_pixel=15 * u.um,
        )
        result = a.signal(axis_xy=axis_xy, **kwargs)
        assert result.shape == photons.shape
        assert np.all(result >= 0 * u.electron)

        if a.diffusion is not None:
            with pytest.raises(ValueError, match="axis_xy"):
                a.signal(**kwargs)

        # pixels of zero width turn off the effect of diffusion,
        # so they need no pixel grid, and do not change the noise
        result = a.signal(**(kwargs | dict(width_pixel=0 * u.um)))
        assert result.shape == photons.shape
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
