import dataclasses
import pytest
import numpy as np
import scipy.special
import astropy.units as u
import named_arrays as na
import optika
from .._tests import test_mixins
from optika.rays._tests import test_ray_vectors
from optika._tests._measured import (
    wavelength_channel,
    efficiency_channel,
    interp_each,
)

_wavelength = na.linspace(100, 300, axis="wavelength", num=11) * u.AA


class AbstractTestAbstractRulings(
    test_mixins.AbstractTestPrintable,
    test_mixins.AbstractTestReplaceable,
    test_mixins.AbstractTestShaped,
):
    def test_diffraction_order(self, a: optika.rulings.AbstractRulings):
        assert np.issubdtype(na.get_dtype(a.diffraction_order), int)

    def test_spacing(self, a: optika.rulings.AbstractRulings):
        result = a.spacing
        types = (u.Quantity, na.AbstractScalar, optika.rulings.AbstractRulingSpacing)
        assert isinstance(result, types)

    def test_spacing_(self, a: optika.rulings.AbstractRulings):
        result = a.spacing_
        assert isinstance(result, optika.rulings.AbstractRulingSpacing)

    @pytest.mark.parametrize(
        argnames="rays",
        argvalues=test_ray_vectors.rays,
    )
    @pytest.mark.parametrize(
        argnames="normal",
        argvalues=[
            na.Cartesian3dVectorArray(0, 0, -1),
        ],
    )
    def test_rulings(
        self,
        a: optika.rulings.AbstractRulings,
        rays: optika.rays.RayVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
    ):
        result = a.incident_effective(
            rays=rays,
            normal=normal,
        )

        assert isinstance(result, optika.rays.RayVectorArray)

        assert not np.all(result == rays)

    @pytest.mark.parametrize(
        argnames="normal",
        argvalues=[
            na.Cartesian3dVectorArray(0, 0, -1),
        ],
    )
    def test_optical_path(
        self,
        a: optika.rulings.AbstractRulings,
        normal: na.AbstractCartesian3dVectorArray,
    ) -> None:
        """
        The derivative of the optical path along the surface is the change in
        the direction of the rays that :meth:`incident_effective` applies, so
        that the phase and the direction of the diffracted light agree.
        """
        angle = 10 * u.deg
        position = na.Cartesian3dVectorArray(
            x=na.linspace(-1, 1, axis="position_x", num=3) * u.um,
            y=na.linspace(-1, 1, axis="position_y", num=3) * u.um,
            z=0 * u.um,
        )
        rays = optika.rays.RayVectorArray(
            wavelength=500 * u.nm,
            position=position,
            direction=na.Cartesian3dVectorArray(np.sin(angle), 0, np.cos(angle)),
        )

        change = a.incident_effective(rays, normal).direction - rays.direction

        step = 1 * u.nm
        for unit_vector in [
            na.Cartesian3dVectorArray(1, 0, 0),
            na.Cartesian3dVectorArray(0, 1, 0),
        ]:
            rays_plus = rays.replace(position=position + step * unit_vector)
            rays_minus = rays.replace(position=position - step * unit_vector)
            derivative = a.optical_path(rays_plus, normal)
            derivative = derivative - a.optical_path(rays_minus, normal)
            derivative = derivative / (2 * step)
            assert np.allclose(derivative, change @ unit_vector)

    @pytest.mark.parametrize(
        argnames="rays",
        argvalues=test_ray_vectors.rays,
    )
    @pytest.mark.parametrize(
        argnames="normal",
        argvalues=[
            na.Cartesian3dVectorArray(0, 0, -1),
        ],
    )
    def test_efficiency(
        self,
        a: optika.rulings.AbstractRulings,
        rays: optika.rays.RayVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
    ):
        result = a.efficiency(
            rays=rays,
            normal=normal,
        )

        assert np.all(result >= 0)
        assert np.all(result <= 1)


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        optika.rulings.Rulings(
            spacing=1 * u.um,
            diffraction_order=1,
        ),
        optika.rulings.Rulings(
            spacing=1 * u.um,
            diffraction_order=na.ScalarArray(np.array([-1, 0, 1]), axes="m"),
        ),
    ],
)
class TestRulings(
    AbstractTestAbstractRulings,
):
    pass


_rulings_channel = optika.rulings.MeasuredRulings(
    spacing=1 * u.um,
    diffraction_order=1,
    efficiency_measured=na.FunctionArray(
        inputs=na.SpectralDirectionalVectorArray(
            wavelength=wavelength_channel,
            direction=na.Cartesian3dVectorArray(0, 0, 1),
        ),
        outputs=efficiency_channel,
    ),
    axis_wavelength="wavelength",
)
"""Rulings measured in each of two channels."""


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        optika.rulings.MeasuredRulings(
            spacing=1 * u.um,
            diffraction_order=1,
            efficiency_measured=na.FunctionArray(
                inputs=na.SpectralDirectionalVectorArray(
                    wavelength=_wavelength,
                    direction=na.Cartesian3dVectorArray(0, 0, 1),
                ),
                outputs=np.exp(-np.square(_wavelength / (10 * u.AA)) / 2),
            ),
        ),
        optika.rulings.MeasuredRulings(
            spacing=1 * u.um,
            diffraction_order=1,
            efficiency_measured=na.FunctionArray(
                inputs=na.SpectralDirectionalVectorArray(
                    wavelength=_wavelength,
                    direction=na.linspace(0, 40, axis="angle", num=3) * u.deg,
                ),
                outputs=np.exp(-np.square(_wavelength / (10 * u.AA)) / 2)
                * np.cos(na.linspace(0, 40, axis="angle", num=3) * u.deg),
            ),
            axis_angle="angle",
        ),
        _rulings_channel,
    ],
)
class TestMeasuredRulings(
    AbstractTestAbstractRulings,
):
    pass


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        optika.rulings.SinusoidalRulings(
            spacing=1 * u.um,
            depth=10 * u.nm,
            diffraction_order=na.ScalarArray(np.array([0, 1, 2]), axes="m"),
        ),
    ],
)
class TestSinusoidalRulings(
    AbstractTestAbstractRulings,
):
    pass


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        optika.rulings.SquareRulings(
            spacing=1 * u.um,
            depth=10 * u.nm,
            diffraction_order=na.ScalarArray(np.array([0, 1, 2]), axes="m"),
        ),
    ],
)
class TestSquareRulings(
    AbstractTestAbstractRulings,
):
    pass


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        optika.rulings.SawtoothRulings(
            spacing=1 * u.um,
            depth=10 * u.nm,
            diffraction_order=na.ScalarArray(np.array([0, 1, 2]), axes="m"),
        ),
    ],
)
class TestSawtoothRulings(
    AbstractTestAbstractRulings,
):
    pass


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        optika.rulings.TriangularRulings(
            spacing=1 * u.um,
            depth=10 * u.nm,
            diffraction_order=na.ScalarArray(np.array([0, 1, 2]), axes="m"),
        ),
    ],
)
class TestTriangularRulings(
    AbstractTestAbstractRulings,
):
    pass


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        optika.rulings.BlazedRulings(
            spacing=1 * u.um,
            angle_blaze=2 * u.deg,
            angle_antiblaze=10 * u.deg,
            diffraction_order=na.ScalarArray(np.array([0, 1, 2]), axes="m"),
        ),
        optika.rulings.BlazedRulings(
            spacing=optika.rulings.Polynomial1dRulingSpacing(
                coefficients={
                    0: 1 * u.um,
                    1: 1e-2,
                },
                normal=na.Cartesian3dVectorArray(1, 0, 0),
            ),
            angle_blaze=na.ScalarArray([1, 2] * u.deg, axes="blaze"),
            angle_antiblaze=90 * u.deg,
            diffraction_order=-1,
        ),
    ],
)
class TestBlazedRulings(
    AbstractTestAbstractRulings,
):
    pass


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        optika.rulings.RectangularRulings(
            spacing=1 * u.um,
            depth=10 * u.nm,
            ratio_duty=0.3,
            diffraction_order=na.ScalarArray(np.array([0, 1, 2]), axes="m"),
        ),
    ],
)
class TestRectangularRulings(
    AbstractTestAbstractRulings,
):
    pass


def _rays(
    wavelength: u.Quantity,
    direction: None | na.AbstractCartesian3dVectorArray = None,
) -> optika.rays.RayVectorArray:
    if direction is None:
        direction = na.Cartesian3dVectorArray(0, 0, 1)
    return optika.rays.RayVectorArray(
        wavelength=wavelength,
        position=na.Cartesian3dVectorArray(0, 0, 0) * u.mm,
        direction=direction,
    )


_normal = na.Cartesian3dVectorArray(0, 0, -1)
_orders = na.ScalarArray(np.arange(-100, 101), axes="m")

# a fine grating, for which the diffracted orders leave at angles that
# matter, and a coarse one, for which every order of consequence leaves
# close to the normal and the thin-grating formulas conserve energy
_spacing_fine = 1 / (2200 / u.mm)
_spacing_coarse = 100 * u.um

_angle_incidence = na.ScalarArray([0, 10, 30] * u.deg, axes="angle")
_direction_oblique = na.Cartesian3dVectorArray(
    x=np.sin(_angle_incidence),
    y=0,
    z=np.cos(_angle_incidence),
)


def test_sinusoidal_rulings_efficiency_bessel():
    """
    The efficiency of sinusoidal rulings is the square of the Bessel
    function, per Table 1 of Magnusson and Gaylord (1978), not the Bessel
    function itself, of the phase modulation of a relief grating, which
    for the first order at normal incidence is the depth times half of
    one plus the cosine of the angle the order leaves at.
    """
    depth = 42 * u.nm
    wavelength = 150 * u.nm
    rulings = optika.rulings.SinusoidalRulings(
        spacing=_spacing_fine,
        depth=depth,
        diffraction_order=1,
    )

    result = rulings.efficiency(_rays(wavelength), _normal)

    sin_beta = (wavelength / _spacing_fine).to_value(u.dimensionless_unscaled)
    cos_beta = np.sqrt(1 - np.square(sin_beta))
    gamma = (np.pi * depth / wavelength).to_value(u.dimensionless_unscaled)
    gamma = gamma * (1 + cos_beta) / 2
    expected = np.square(scipy.special.jv(1, 2 * gamma))
    assert np.isclose(result, expected)


def test_sinusoidal_rulings_efficiency_glass():
    """
    On a transmissive surface the phase modulation is the index contrast
    across the relief, so a grating carrying light from vacuum into glass
    is much weaker than the same relief on a mirror.
    """
    depth = 42 * u.nm
    wavelength = 150 * u.nm
    n2 = 1.5
    rulings = optika.rulings.SinusoidalRulings(
        spacing=_spacing_fine,
        depth=depth,
        diffraction_order=1,
    )

    result = rulings.efficiency(
        rays=_rays(wavelength),
        normal=_normal,
        index_refraction_new=n2,
        is_mirror=False,
    )

    sin_beta_1 = (wavelength / _spacing_fine).to_value(u.dimensionless_unscaled)
    cos_beta = np.sqrt(1 - np.square(sin_beta_1 / n2))
    gamma = (np.pi * depth / wavelength).to_value(u.dimensionless_unscaled)
    gamma = gamma * np.abs(1 - n2 * cos_beta) / 2
    expected = np.square(scipy.special.jv(1, 2 * gamma))
    assert np.isclose(result, expected)

    result_mirror = rulings.efficiency(_rays(wavelength), _normal)
    assert result < result_mirror


# rulings whose efficiency follows from the shape of their relief profile
_rulings_relief = [
    optika.rulings.SinusoidalRulings(
        spacing=_spacing_fine,
        depth=42 * u.nm,
        diffraction_order=1,
    ),
    optika.rulings.SquareRulings(
        spacing=_spacing_fine,
        depth=42 * u.nm,
        diffraction_order=1,
    ),
    optika.rulings.SawtoothRulings(
        spacing=_spacing_fine,
        depth=42 * u.nm,
        diffraction_order=1,
    ),
    optika.rulings.TriangularRulings(
        spacing=_spacing_fine,
        depth=42 * u.nm,
        diffraction_order=1,
    ),
    optika.rulings.BlazedRulings(
        spacing=_spacing_fine,
        angle_blaze=3 * u.deg,
        angle_antiblaze=12 * u.deg,
        diffraction_order=1,
    ),
    optika.rulings.RectangularRulings(
        spacing=_spacing_fine,
        depth=42 * u.nm,
        diffraction_order=1,
        ratio_duty=0.3,
    ),
]


@pytest.mark.parametrize(
    argnames="rulings",
    argvalues=_rulings_relief,
)
def test_efficiency_reciprocal(rulings: optika.rulings.AbstractRulings):
    """
    Sending the diffracted light back along its path returns it to the
    incident direction with the same efficiency, since the phase
    modulation of a relief grating is symmetric in the angles of
    incidence and diffraction.
    """
    wavelength = 150 * u.nm
    alpha = 30 * u.deg
    direction = na.Cartesian3dVectorArray(
        x=np.sin(alpha),
        y=0,
        z=np.cos(alpha),
    )
    rays = _rays(wavelength, direction)

    result = rulings.efficiency(rays, _normal)

    rays_effective = rulings.incident_effective(rays, _normal)
    direction_diffracted = optika.materials.snells_law(
        direction=rays_effective.direction,
        index_refraction=1,
        index_refraction_new=1,
        is_mirror=True,
        normal=_normal,
    )
    rays_reversed = _rays(wavelength, -direction_diffracted)

    result_reversed = rulings.efficiency(rays_reversed, _normal)

    assert np.isclose(result, result_reversed)


def test_efficiency_evanescent():
    """An order that cannot propagate carries no light."""
    rulings = optika.rulings.SinusoidalRulings(
        spacing=_spacing_fine,
        depth=42 * u.nm,
        diffraction_order=5,
    )
    result = rulings.efficiency(_rays(150 * u.nm), _normal)
    assert np.isfinite(result)
    assert result == 0


@pytest.mark.parametrize(
    argnames="rulings",
    argvalues=[
        optika.rulings.SinusoidalRulings(
            spacing=_spacing_coarse,
            depth=42 * u.nm,
            diffraction_order=_orders,
        ),
        optika.rulings.TriangularRulings(
            spacing=_spacing_coarse,
            depth=42 * u.nm,
            diffraction_order=_orders,
        ),
        optika.rulings.BlazedRulings(
            spacing=_spacing_coarse,
            angle_blaze=0.05 * u.deg,
            angle_antiblaze=0.2 * u.deg,
            diffraction_order=_orders,
        ),
    ],
)
def test_efficiency_conserved(rulings: optika.rulings.AbstractRulings):
    """
    A thin phase grating absorbs nothing, so the efficiency summed over
    all orders is one. Only the profiles whose efficiency falls off faster
    than the square of the order can be checked to high precision with a
    finite sum, and only for a grating coarse enough that every order of
    consequence leaves close to the normal.
    """
    wavelength = na.ScalarArray([100, 150, 200, 400] * u.nm, axes="w")
    result = rulings.efficiency(_rays(wavelength), _normal).sum("m")
    assert np.allclose(result, 1)


def test_sawtooth_rulings_efficiency_blazed():
    """
    A sawtooth profile a whole wave deep sends all of the light into the
    blazed order. This is a removable singularity of the formula.
    """
    wavelength = 150 * u.nm
    rulings = optika.rulings.SawtoothRulings(
        spacing=_spacing_coarse,
        depth=wavelength / 2,
        diffraction_order=_orders,
    )
    result = rulings.efficiency(_rays(wavelength), _normal)
    assert np.isfinite(result).all()
    assert np.isclose(result.sum("m"), 1)
    assert np.isclose(result.max("m"), 1)


def _upside_down(
    rulings: optika.rulings.AbstractRulings,
) -> optika.rulings.AbstractRulings:
    """The given rulings with their relief profile turned upside down."""
    if isinstance(rulings, optika.rulings.BlazedRulings):
        return dataclasses.replace(
            rulings,
            angle_blaze=-rulings.angle_blaze,
            angle_antiblaze=-rulings.angle_antiblaze,
        )
    return dataclasses.replace(rulings, depth=-rulings.depth)


@pytest.mark.parametrize(
    argnames="rulings",
    argvalues=_rulings_relief,
)
@pytest.mark.parametrize(
    argnames="is_mirror,index_refraction_new",
    argvalues=[
        (True, None),
        (False, 1.5),
    ],
)
def test_efficiency_back(
    rulings: optika.rulings.AbstractRulings,
    is_mirror: bool,
    index_refraction_new: None | float,
) -> None:
    """
    Light arriving from the back of the surface sees the profile upside
    down, and its diffraction orders are counted from its own side, so its
    efficiency is that of light arriving from the front, reflected through
    the surface, in the opposite order of the profile turned upside down.
    """
    direction = _direction_oblique
    direction_back = na.Cartesian3dVectorArray(
        x=direction.x,
        y=direction.y,
        z=-direction.z,
    )
    rulings_front = dataclasses.replace(
        _upside_down(rulings),
        diffraction_order=-rulings.diffraction_order,
    )
    kwargs = dict(
        index_refraction_new=index_refraction_new,
        is_mirror=is_mirror,
    )
    wavelength = 150 * u.nm
    result = rulings.efficiency(_rays(wavelength, direction_back), _normal, **kwargs)
    expected = rulings_front.efficiency(_rays(wavelength, direction), _normal, **kwargs)
    assert np.allclose(result, expected)
    assert np.all(expected > 0)


@pytest.mark.parametrize(
    argnames="angle_antiblaze",
    argvalues=[None, 12 * u.deg],
)
@pytest.mark.parametrize(
    argnames="side",
    argvalues=[+1, -1],
)
@pytest.mark.parametrize(
    argnames="angle_incidence",
    argvalues=[0 * u.deg, 10 * u.deg],
)
@pytest.mark.parametrize(
    argnames="is_mirror,index_refraction_new",
    argvalues=[
        (True, 1),
        (False, 1.5),
    ],
)
def test_efficiency_facet(
    angle_antiblaze: None | u.Quantity,
    side: int,
    angle_incidence: u.Quantity,
    is_mirror: bool,
    index_refraction_new: float,
) -> None:
    """
    Sawtooth rulings, and blazed rulings with an antiblaze facet, blaze the
    order closest to the direction in which their blaze facet reflects or
    refracts the light, from either side of the surface. A facet which
    reflects light one way refracts the light entering a denser medium the
    other way.
    """
    spacing = 20 * u.um
    angle = 3 * u.deg
    wavelength = 500 * u.nm
    orders = na.arange(-40, 41, axis="m")
    if angle_antiblaze is None:
        rulings = optika.rulings.SawtoothRulings(
            spacing=spacing,
            depth=spacing * np.tan(angle),
            diffraction_order=orders,
        )
        efficiency_min = 0.8
    else:
        rulings = optika.rulings.BlazedRulings(
            spacing=spacing,
            angle_blaze=angle,
            angle_antiblaze=angle_antiblaze,
            diffraction_order=orders,
        )
        efficiency_min = 0.5
    direction = na.Cartesian3dVectorArray(
        x=np.sin(angle_incidence),
        y=0,
        z=side * np.cos(angle_incidence),
    )
    rays = _rays(wavelength, direction)
    result = rulings.efficiency(
        rays=rays,
        normal=_normal,
        index_refraction_new=index_refraction_new,
        is_mirror=is_mirror,
    )

    # The facet, which faces the ruling vector, turned toward the light.
    facet = na.Cartesian3dVectorArray(np.sin(angle), 0, -np.cos(angle))
    facet = -np.sign(direction @ facet) * facet
    cos_incident = -(direction @ facet)
    if is_mirror:
        direction_facet = direction + 2 * cos_incident * facet
        index_refraction_new = 1
    else:
        r = 1 / index_refraction_new
        cos_refracted = np.sqrt(1 - np.square(r) * (1 - np.square(cos_incident)))
        direction_facet = r * direction + (r * cos_incident - cos_refracted) * facet

    # The order whose tangential wavevector is that of the light from the
    # facet, counted from the side the light arrives on.
    order_facet = index_refraction_new * direction_facet.x - direction.x
    order_facet = order_facet * spacing / wavelength
    order_facet = order_facet / np.sign(direction @ _normal)
    order_facet = np.round(order_facet.to(u.dimensionless_unscaled))

    result_facet = np.where(orders == order_facet, result, 0).sum("m")
    assert result_facet == result.max()
    assert result_facet > efficiency_min


def test_triangular_rulings_efficiency_resonant():
    """
    A triangular profile a whole wave deep puts a quarter of the light
    into each of the two orders its slopes are blazed for. This is a
    removable singularity of the formula.
    """
    wavelength = 150 * u.nm
    rulings = optika.rulings.TriangularRulings(
        spacing=_spacing_coarse,
        depth=wavelength / 2,
        diffraction_order=_orders,
    )
    result = rulings.efficiency(_rays(wavelength), _normal)
    assert np.isfinite(result).all()
    assert np.isclose(result.sum("m"), 1)
    assert np.isclose(result[dict(m=100 - 2)], 1 / 4)
    assert np.isclose(result[dict(m=100 + 2)], 1 / 4)


_wavelength_blazed = na.ScalarArray([50, 100, 150, 400] * u.nm, axes="w")


def test_blazed_rulings_sawtooth() -> None:
    """
    Blazed rulings with a vertical antiblaze facet are sawtooth rulings as
    deep as the spacing times the tangent of the blaze angle.
    """
    angle_blaze = 3 * u.deg
    rulings = optika.rulings.BlazedRulings(
        spacing=_spacing_fine,
        angle_blaze=angle_blaze,
        angle_antiblaze=90 * u.deg,
        diffraction_order=_orders,
    )
    sawtooth = optika.rulings.SawtoothRulings(
        spacing=_spacing_fine,
        depth=_spacing_fine * np.tan(angle_blaze),
        diffraction_order=_orders,
    )
    rays = _rays(_wavelength_blazed, _direction_oblique)
    result = rulings.efficiency(rays, _normal)
    expected = sawtooth.efficiency(rays, _normal)
    assert np.allclose(result, expected)
    assert result.max() > 0.5


def test_blazed_rulings_triangular() -> None:
    """
    Blazed rulings whose two facets have the same angle are triangular
    rulings as deep as half the spacing times the tangent of that angle.
    """
    angle = 3 * u.deg
    rulings = optika.rulings.BlazedRulings(
        spacing=_spacing_fine,
        angle_blaze=angle,
        angle_antiblaze=angle,
        diffraction_order=_orders,
    )
    triangular = optika.rulings.TriangularRulings(
        spacing=_spacing_fine,
        depth=_spacing_fine * np.tan(angle) / 2,
        diffraction_order=_orders,
    )
    rays = _rays(_wavelength_blazed, _direction_oblique)
    result = rulings.efficiency(rays, _normal)
    expected = triangular.efficiency(rays, _normal)
    assert np.allclose(result, expected)
    assert result.max() > 0.1


def test_blazed_rulings_quadrature() -> None:
    """
    The efficiency of blazed rulings is the squared magnitude of the
    integral of the phase the profile adds across one period, here at normal
    incidence on a mirror, computed with the midpoint rule.
    """
    spacing = 10 * u.um
    wavelength = 150 * u.nm
    angle_blaze = 1 * u.deg
    angle_antiblaze = 4 * u.deg
    orders = na.ScalarArray(np.arange(-4, 5), axes="m")
    rulings = optika.rulings.BlazedRulings(
        spacing=spacing,
        angle_blaze=angle_blaze,
        angle_antiblaze=angle_antiblaze,
        diffraction_order=orders,
    )

    result = rulings.efficiency(_rays(wavelength), _normal)

    # the depth of the profile and the fraction of the period covered by the
    # blaze facet, from the widths of the two facets
    width_blaze = 1 / np.tan(angle_blaze)
    width_antiblaze = 1 / np.tan(angle_antiblaze)
    depth = spacing / (width_blaze + width_antiblaze)
    ratio = width_blaze / (width_blaze + width_antiblaze)

    sin_beta = (orders * wavelength / spacing).to(u.dimensionless_unscaled)
    cos_beta = np.sqrt(1 - np.square(sin_beta))
    gamma = (depth * (1 + cos_beta) / wavelength).to(u.dimensionless_unscaled)

    num = 100000
    x = (na.arange(0, num, axis="x") + 1 / 2) / num
    height = np.where(x < ratio, x / ratio, (1 - x) / (1 - ratio))
    phase = 2 * np.pi * (gamma * height + orders * x)
    amplitude = np.exp(1j * phase).mean("x")
    expected = np.square(np.abs(amplitude))

    assert np.allclose(result, expected, atol=1e-7)
    assert expected.max() > 0.3


def test_blazed_rulings_spacing_local() -> None:
    """
    Where the spacing of the rulings varies, the facets keep their angles,
    so the depth of the grooves follows the local spacing.
    """
    spacing = optika.rulings.Polynomial1dRulingSpacing(
        coefficients={
            0: 1 * u.um,
            1: 2e-2,
        },
        normal=na.Cartesian3dVectorArray(1, 0, 0),
    )
    position = na.Cartesian3dVectorArray(
        x=na.linspace(-10, 10, axis="position", num=5) * u.um,
        y=0 * u.um,
        z=0 * u.um,
    )
    rays = optika.rays.RayVectorArray(
        wavelength=_wavelength_blazed,
        position=position,
        direction=_direction_oblique,
    )
    kwargs = dict(
        angle_blaze=3 * u.deg,
        angle_antiblaze=12 * u.deg,
        diffraction_order=na.ScalarArray(np.arange(-3, 4), axes="m"),
    )
    rulings = optika.rulings.BlazedRulings(
        spacing=spacing,
        **kwargs,
    )
    spacing_local = spacing(position, _normal).length
    rulings_local = optika.rulings.BlazedRulings(
        spacing=spacing_local,
        **kwargs,
    )
    result = rulings.efficiency(rays, _normal)
    expected = rulings_local.efficiency(rays, _normal)
    assert np.allclose(result, expected)
    assert not np.allclose(
        result[dict(position=0)],
        result[dict(position=~0)],
    )


def test_blazed_rulings_period_tangential() -> None:
    """
    Where the planes of the rulings are not perpendicular to the surface,
    the depth of the grooves follows their period along the surface, so the
    rulings are the same as rulings whose planes are perpendicular to the
    surface with that period.
    """
    angle_tilt = 30 * u.deg
    normal = na.Cartesian3dVectorArray(
        x=-np.sin(angle_tilt),
        y=0,
        z=-np.cos(angle_tilt),
    )
    spacing = 1 * u.um
    direction = na.Cartesian3dVectorArray(1, 0, 0)
    tangent = direction - (direction @ normal) * normal
    kwargs = dict(
        angle_blaze=3 * u.deg,
        angle_antiblaze=12 * u.deg,
        diffraction_order=na.ScalarArray(np.arange(-3, 4), axes="m"),
    )
    rulings = optika.rulings.BlazedRulings(
        spacing=optika.rulings.ConstantRulingSpacing(
            constant=spacing,
            normal=direction,
        ),
        **kwargs,
    )
    rulings_tangential = optika.rulings.BlazedRulings(
        spacing=optika.rulings.ConstantRulingSpacing(
            constant=spacing / tangent.length,
            normal=tangent / tangent.length,
        ),
        **kwargs,
    )
    rays = _rays(_wavelength_blazed, _direction_oblique)
    result = rulings.efficiency(rays, normal)
    expected = rulings_tangential.efficiency(rays, normal)
    assert np.allclose(result, expected)
    assert result.max() > 0.3


def test_blazed_rulings_mirrored() -> None:
    """
    Negative angles mirror the groove, so mirroring the incident light and
    the diffraction order as well gives the same efficiency.
    """
    orders = na.ScalarArray(np.arange(-3, 4), axes="m")
    kwargs = dict(
        spacing=_spacing_fine,
        angle_blaze=3 * u.deg,
        angle_antiblaze=12 * u.deg,
    )
    rulings = optika.rulings.BlazedRulings(
        diffraction_order=orders,
        **kwargs,
    )
    rulings_mirrored = optika.rulings.BlazedRulings(
        spacing=kwargs["spacing"],
        angle_blaze=-kwargs["angle_blaze"],
        angle_antiblaze=-kwargs["angle_antiblaze"],
        diffraction_order=-orders,
    )
    direction_mirrored = na.Cartesian3dVectorArray(
        x=-_direction_oblique.x,
        y=_direction_oblique.y,
        z=_direction_oblique.z,
    )
    result = rulings_mirrored.efficiency(
        rays=_rays(_wavelength_blazed, direction_mirrored),
        normal=_normal,
    )
    expected = rulings.efficiency(
        rays=_rays(_wavelength_blazed, _direction_oblique),
        normal=_normal,
    )
    assert np.allclose(result, expected)
    assert result.max() > 0.3


def test_blazed_rulings_radians() -> None:
    """
    Angles given as plain numbers are in radians.
    """
    angle_blaze = 3 * u.deg
    angle_antiblaze = 12 * u.deg
    kwargs = dict(
        spacing=_spacing_fine,
        diffraction_order=na.ScalarArray(np.arange(-3, 4), axes="m"),
    )
    rulings = optika.rulings.BlazedRulings(
        angle_blaze=angle_blaze.to_value(u.rad),
        angle_antiblaze=angle_antiblaze.to_value(u.rad),
        **kwargs,
    )
    rulings_degrees = optika.rulings.BlazedRulings(
        angle_blaze=angle_blaze,
        angle_antiblaze=angle_antiblaze,
        **kwargs,
    )
    rays = _rays(_wavelength_blazed, _direction_oblique)
    result = rulings.efficiency(rays, _normal)
    expected = rulings_degrees.efficiency(rays, _normal)
    assert np.allclose(result, expected)


@pytest.mark.parametrize(
    argnames="angle_blaze,angle_antiblaze",
    argvalues=[
        (0 * u.deg, 0 * u.deg),
        (0 * u.deg, 12 * u.deg),
        (3 * u.deg, 0 * u.deg),
        (20 * u.deg, 150 * u.deg),
        (100 * u.deg, 30 * u.deg),
        (-5 * u.deg, 30 * u.deg),
        (3 * u.deg, -12 * u.deg),
        (90 * u.deg, 90 * u.deg),
        (-90 * u.deg, -90 * u.deg),
        (3 * u.deg, na.ScalarArray([12, -12] * u.deg, axes="antiblaze")),
    ],
)
def test_blazed_rulings_invalid(
    angle_blaze: u.Quantity,
    angle_antiblaze: u.Quantity | na.AbstractScalar,
) -> None:
    """
    Angles which do not describe a groove raise an error.
    """
    rulings = optika.rulings.BlazedRulings(
        spacing=_spacing_fine,
        angle_blaze=angle_blaze,
        angle_antiblaze=angle_antiblaze,
        diffraction_order=1,
    )
    with pytest.raises(ValueError, match="facet angles"):
        rulings.efficiency(_rays(_wavelength_blazed), _normal)


def test_measured_rulings_axis_wavelength() -> None:
    """Each channel is interpolated on its own samples, and keeps its axis."""
    a = _rulings_channel
    assert a.shape == dict(channel=2)
    wavelength = 150 * u.AA
    rays = optika.rays.RayVectorArray(
        wavelength=wavelength,
        position=na.Cartesian3dVectorArray() * u.mm,
        direction=na.Cartesian3dVectorArray(0, 0, 1),
    )
    result = a.efficiency(rays, na.Cartesian3dVectorArray(0, 0, -1))
    measurement = a.efficiency_measured
    expected = interp_each(
        x=wavelength,
        xp=measurement.inputs.wavelength,
        fp=measurement.outputs,
        axis="wavelength",
        axis_each="channel",
    )
    assert result.shape == dict(channel=2)
    assert np.allclose(result, expected)
    assert not np.allclose(
        expected[dict(channel=0)],
        expected[dict(channel=1)],
    )
