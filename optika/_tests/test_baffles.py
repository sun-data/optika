import pathlib
import sys
import ezdxf
import shapely
import numpy as np
import pytest
import astropy.units as u
import named_arrays as na
import optika
from . import test_mixins


def _surface(
    half_width: u.Quantity | na.AbstractCartesian2dVectorArray,
    x: u.Quantity | na.AbstractScalar = 0 * u.mm,
    y: u.Quantity | na.AbstractScalar = 0 * u.mm,
    z: u.Quantity = 0 * u.mm,
) -> optika.surfaces.Surface:
    """
    A flat, rectangular surface perpendicular to the :math:`z` axis.

    Parameters
    ----------
    half_width
        Half the width of the rectangle.
    x
        The horizontal position of its center.
    y
        The vertical position of its center.
    z
        Where it is along the optic axis.
    """
    return optika.surfaces.Surface(
        aperture=optika.apertures.RectangularAperture(half_width),
        transformation=na.transformations.Cartesian3dTranslation(x=x, y=y, z=z),
    )


def _cut_rectangle(
    baffle: optika.baffles.Baffle,
    half_width: u.Quantity | na.AbstractCartesian2dVectorArray,
    x: u.Quantity | na.AbstractScalar = 0 * u.mm,
    y: u.Quantity | na.AbstractScalar = 0 * u.mm,
) -> optika.baffles.Baffle:
    """
    Cut an opening for a beam with a constant, rectangular cross section.

    Parameters
    ----------
    baffle
        The baffle to cut, which has to be between 0 and 100 mm.
    half_width
        Half the width of the beam.
    x
        The horizontal position of its center.
    y
        The vertical position of its center.
    """
    return baffle.cut_loft(
        _surface(half_width, x=x, y=y),
        _surface(half_width, x=x, y=y, z=100 * u.mm),
    )


_primary = optika.surfaces.Surface(
    name="primary",
    sag=optika.sags.SphericalSag(-400 * u.mm),
    material=optika.materials.Mirror(),
    aperture=optika.apertures.CircularAperture(20 * u.mm),
    is_pupil_stop=True,
    transformation=na.transformations.TransformationList(
        [
            na.transformations.Cartesian3dRotationY(8 * u.deg),
            na.transformations.Cartesian3dTranslation(z=200 * u.mm),
        ]
    ),
)
"""A mirror tilted so that the light it reflects is beside the light it receives."""

_sensor = optika.sensors.ImagingSensor(
    name="sensor",
    width_pixel=50 * u.um,
    axis_pixel=na.Cartesian2dVectorArray("detector_x", "detector_y"),
    num_pixel=na.Cartesian2dVectorArray(128, 128),
    timedelta_exposure=1 * u.s,
    is_field_stop=True,
    transformation=na.transformations.TransformationList(
        [
            na.transformations.Cartesian3dTranslation(z=-200 * u.mm),
            na.transformations.Cartesian3dRotationY(16 * u.deg),
            na.transformations.Cartesian3dTranslation(z=200 * u.mm),
        ]
    ),
)
"""A sensor at the focus of :obj:`_primary`."""

_system = optika.systems.SequentialSystem(
    surfaces=[_primary],
    sensor=_sensor,
    grid_input=optika.vectors.ObjectVectorArray(
        wavelength=500 * u.nm,
        field=na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray("field_x", "field_y"),
            num=3,
            centers=True,
        ),
        pupil=na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray("pupil_x", "pupil_y"),
            num=3,
            centers=True,
        ),
    ),
)
"""A telescope whose beam crosses a plate at :math:`z=50` mm twice."""

_kwargs_samples = dict(samples_field_stop=21, samples_pupil_stop=41)
"""Few enough samples along the stops of :obj:`_system` to trace quickly."""

_baffle = optika.baffles.Baffle(
    name="baffle",
    outline=optika.apertures.RectangularAperture(80 * u.mm),
    transformation=na.transformations.Cartesian3dTranslation(z=50 * u.mm),
)
"""A solid plate across both beams of :obj:`_system`."""


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        _baffle,
        _cut_rectangle(
            baffle=optika.baffles.Baffle(),
            half_width=10 * u.mm,
        ),
        _baffle.replace(
            holes=[optika.apertures.CircularAperture(2 * u.mm)],
            kwargs_plot=dict(color="black"),
        ).cut_beam(_system, **_kwargs_samples),
    ],
)
class TestBaffle(
    test_mixins.AbstractTestDxfWritable,
    test_mixins.AbstractTestPlottable,
    test_mixins.AbstractTestPrintable,
    test_mixins.AbstractTestReplaceable,
    test_mixins.AbstractTestTransformable,
):
    def test_cutouts(self, a: optika.baffles.Baffle):
        result = a.cutouts
        if not a.beams:
            assert result is None
            return
        assert isinstance(result, optika.apertures.PolygonalAperture)

        # every opening acts together as one aperture
        assert result.axis_compound == "cutout"
        assert result.shape == {}

        # all the light gets through, with room to spare
        for beam in a.beams:
            position = np.moveaxis(beam.vertices, "vertex", "point")
            where = np.isfinite(position.x)
            assert np.any(where)
            assert np.all(result(position) | ~where)

    def test_plot_beams(self, a: optika.baffles.Baffle):
        result = a.plot(plot_beams=True, components=("x", "y"))
        assert len(result["beams"]) == len(a.beams)
        assert len(result["holes"]) == len(a.holes)
        assert ("outline" in result) == (a.outline is not None)
        assert ("cutouts" in result) == bool(a.beams)
        assert "beams" not in a.plot(components=("x", "y"))


def _unvignetted(system: optika.systems.SequentialSystem) -> na.AbstractScalar:
    """Which of a fixed set of random rays reach the end of a system."""
    rng = np.random.default_rng(42)

    def uniform(name: str) -> na.Cartesian2dVectorArray:
        """Random normalized positions along a pair of axes."""
        axes = (f"{name}_x", f"{name}_y")
        return na.Cartesian2dVectorArray(
            x=na.ScalarArray(rng.uniform(-1, 1, size=(20, 20)), axes=axes),
            y=na.ScalarArray(rng.uniform(-1, 1, size=(20, 20)), axes=axes),
        )

    return system.rayfunction(
        field=uniform("field"),
        pupil=uniform("pupil"),
        efficiency=False,
    ).outputs.unvignetted


@pytest.mark.parametrize(
    argnames="margin,is_clear",
    argvalues=[
        (1 * u.mm, True),
        (-1 * u.mm, False),
    ],
)
def test_cut_beam_passes_the_beam(margin: u.Quantity, is_clear: bool):
    """
    A plate with openings for the beam of a system blocks none of its light,
    in either direction, unless the openings are smaller than the beam.
    """
    baffle = _baffle.replace(margin=margin).cut_beam(_system, **_kwargs_samples)
    cutouts = baffle.cutouts
    assert cutouts.vertices.shape["cutout"] == 2

    surface = optika.surfaces.Surface(
        aperture=cutouts,
        transformation=baffle.transformation,
    )
    baffled = _system.replace(surfaces=[surface, _primary, surface])

    expected = _unvignetted(_system)
    result = _unvignetted(baffled)
    assert np.any(expected)
    assert np.all(result == expected) == is_clear


def test_cut_beam_wavelength():
    """Each wavelength of the beam gets an opening, and these are joined."""
    wavelength = na.linspace(400, 600, axis="wavelength", num=3) * u.nm
    result = _baffle.cut_beam(_system, wavelength=wavelength, **_kwargs_samples)
    (beam,) = result.beams
    assert beam.vertices.shape["wavelength"] == 3
    assert result.cutouts.vertices.shape["cutout"] == 2


def test_cut_beam_misses():
    baffle = _baffle.replace(
        transformation=na.transformations.Cartesian3dTranslation(z=500 * u.mm),
    )
    with pytest.raises(ValueError, match="crosses the plane of baffle 'baffle'"):
        baffle.cut_beam(_system, **_kwargs_samples)


def test_cut_loft_between_rectangles():
    """
    A quarter of the way between two rectangles, the lines between them fill
    a rectangle with a quarter of the difference between their widths, and
    the opening is larger than that by the margin, with sharp corners.
    """
    baffle = optika.baffles.Baffle(
        margin=0.5 * u.mm,
        transformation=na.transformations.Cartesian3dTranslation(z=25 * u.mm),
    )
    result = baffle.cut_loft(
        _surface(10 * u.mm),
        _surface(20 * u.mm, x=8 * u.mm, z=100 * u.mm),
    ).cutouts

    assert result.vertices.shape == dict(cutout=1, vertex=4)
    assert np.allclose(result.bound_lower.x, (2 - 13) * u.mm)
    assert np.allclose(result.bound_upper.x, (2 + 13) * u.mm)
    assert np.allclose(result.bound_lower.y, -13 * u.mm)
    assert np.allclose(result.bound_upper.y, 13 * u.mm)


@pytest.mark.parametrize("piston", [0 * u.mm, 7 * u.mm])
def test_cut_loft_starts_on_the_sag(piston: u.Quantity):
    """
    A loft starts on the sag of a surface, not on the plane of its vertex,
    wherever the sag has been moved to on that surface.
    """
    radius = 30 * u.mm
    depth = 10 * u.mm
    sag = optika.sags.SphericalSag(50 * u.mm)
    edge = na.Cartesian3dVectorArray(1, 0, 0) * radius
    assert np.allclose(sag(edge), depth)

    sag = sag.replace(
        transformation=na.transformations.Cartesian3dTranslation(z=piston),
    )
    depth = depth + piston

    mirror = optika.surfaces.Surface(
        sag=sag,
        aperture=optika.apertures.CircularAperture(radius),
    )
    detector = optika.surfaces.Surface(
        aperture=optika.apertures.CircularAperture(radius / 3),
        transformation=na.transformations.Cartesian3dTranslation(z=3 * depth),
    )

    # the edge of the mirror is in the plane of the plate
    result = optika.baffles.Baffle(
        margin=1 * u.mm,
        transformation=na.transformations.Cartesian3dTranslation(z=depth + 1e-6 * u.mm),
    ).cut_loft(mirror, detector)
    assert np.allclose(result.beams[0].bound_upper.x, radius, atol=1 * u.um)


def test_cut_loft_channels():
    """Every element of an array of surfaces gets an opening of its own."""
    x = na.linspace(-40, 40, axis="channel", num=3) * u.mm
    result = _cut_rectangle(_baffle, half_width=10 * u.mm, x=x)
    cutouts = result.cutouts
    assert cutouts.vertices.shape == dict(cutout=3, vertex=4)
    assert np.allclose(np.sort(cutouts.vertices.x.mean("vertex").ndarray), x.ndarray)


@pytest.mark.parametrize("angle", [10, 25, 40, 55, 70] * u.deg)
def test_cut_loft_in_the_plane_of_a_tilted_surface(angle: u.Quantity):
    """
    A plate in the plane of one of the two surfaces is at the end of every
    line, and its opening is the whole aperture of that surface, however
    rounding places the ends of the lines about the plate.
    """
    transformation = na.transformations.TransformationList(
        [
            na.transformations.Cartesian3dRotationX(angle),
            na.transformations.Cartesian3dRotationY(2 * angle),
            na.transformations.Cartesian3dTranslation(x=3 * u.mm, z=7 * u.mm),
        ]
    )
    surface = optika.surfaces.Surface(
        aperture=optika.apertures.RectangularAperture(10 * u.mm),
        transformation=transformation,
    )
    for other in [-300 * u.mm, 300 * u.mm]:
        result = optika.baffles.Baffle(transformation=transformation).cut_loft(
            surface,
            _surface(10 * u.mm, z=other),
        )
        vertices = result.beams[0].vertices
        assert np.allclose(vertices.x.min(), -10 * u.mm)
        assert np.allclose(vertices.x.max(), 10 * u.mm)
        assert np.allclose(vertices.y.min(), -10 * u.mm)
        assert np.allclose(vertices.y.max(), 10 * u.mm)
        polygon = optika.baffles._polygon(vertices, axis="vertex")
        assert np.isclose(polygon.area, 400)


@pytest.mark.parametrize("num", [2, 3])
def test_cut_loft_between_the_cutouts_of_other_baffles(num: int):
    """
    Every opening of one plate is joined to every opening of another, so a
    plate between them passes the lines which cross from one side to the
    other, even though both plates name the axis of their openings the same.
    """
    x_1 = na.ScalarArray([-30, 30] * u.mm, axes="channel")
    x_2 = na.linspace(-30, 30, axis="channel", num=num) * u.mm
    plates = [
        _cut_rectangle(
            baffle=optika.baffles.Baffle(
                transformation=na.transformations.Cartesian3dTranslation(z=z),
            ),
            half_width=5 * u.mm,
            x=x,
        )
        for x, z in [(x_1, 20 * u.mm), (x_2, 80 * u.mm)]
    ]
    surfaces = [
        optika.surfaces.Surface(
            aperture=plate.cutouts,
            transformation=plate.transformation,
        )
        for plate in plates
    ]
    assert surfaces[1].aperture.vertices.shape["cutout"] == num

    result = optika.baffles.Baffle(
        transformation=na.transformations.Cartesian3dTranslation(z=50 * u.mm),
    ).cut_loft(*surfaces)

    beam = result.beams[0].vertices
    assert beam.shape == dict(cutout_1=2, cutout_2=num, vertex=beam.shape["vertex"])

    # halfway between the plates, a line crosses at the mean of its ends
    x = (x_1[dict(channel=[0, 0, 1, 1])] + x_2[dict(channel=[0, ~0, 0, ~0])]) / 2
    x = np.moveaxis(x, "channel", "point")
    point = na.Cartesian3dVectorArray(x, 0 * u.mm, 0 * u.mm)
    assert np.all(result.cutouts(point))


def test_cut_loft_without_an_aperture():
    surface = optika.surfaces.Surface(name="open")
    with pytest.raises(ValueError, match="surface 'open' has no aperture"):
        _baffle.cut_loft(surface, _surface(10 * u.mm, z=100 * u.mm))


def test_cut_loft_misses():
    baffle = optika.baffles.Baffle()
    with pytest.raises(ValueError, match="crosses the plane of this baffle"):
        baffle.cut_loft(
            _surface(10 * u.mm, z=50 * u.mm),
            _surface(10 * u.mm, z=100 * u.mm),
        )


@pytest.mark.parametrize(
    argnames="width_web,num_cutouts",
    argvalues=[
        (0 * u.mm, 2),
        (2.9 * u.mm, 2),
        (3.1 * u.mm, 1),
    ],
)
def test_width_web(width_web: u.Quantity, num_cutouts: int):
    """
    Openings with less than :attr:`width_web` of material between them are
    joined across the whole strip, and their other edges stay where they were.

    The two beams are 5 mm apart, so a margin of 1 mm leaves a strip 3 mm wide.
    """
    baffle = _baffle.replace(margin=1 * u.mm, width_web=width_web)
    x = na.ScalarArray([-12.5, 12.5] * u.mm, axes="channel")
    result = _cut_rectangle(baffle, half_width=10 * u.mm, x=x).cutouts
    assert result.vertices.shape == dict(cutout=num_cutouts, vertex=4)
    bound = na.Cartesian2dVectorArray(23.5, 11) * u.mm
    assert np.allclose(result.bound_lower.xy, -bound)
    assert np.allclose(result.bound_upper.xy, bound)


def _cut_shape(
    baffle: optika.baffles.Baffle,
    aperture: optika.apertures.AbstractAperture,
    x: u.Quantity,
    angle: u.Quantity = 0 * u.deg,
) -> optika.baffles.Baffle:
    """
    Cut an opening for a beam with a constant cross section.

    Parameters
    ----------
    baffle
        The baffle to cut, which has to be between 0 and 100 mm.
    aperture
        The cross section of the beam.
    x
        The horizontal position of its center.
    angle
        How far to roll the beam about its center.
    """
    surfaces = [
        optika.surfaces.Surface(
            aperture=aperture,
            transformation=na.transformations.TransformationList(
                [
                    na.transformations.Cartesian3dRotationZ(angle),
                    na.transformations.Cartesian3dTranslation(x=x, z=z),
                ]
            ),
        )
        for z in [0 * u.mm, 100 * u.mm]
    ]
    return baffle.cut_loft(*surfaces)


@pytest.mark.parametrize("gap", [0.1, 0.5, 1.0, 1.5, 1.9, 2.1, 3.0] * u.mm)
@pytest.mark.parametrize("shape", ["round", "corner"])
def test_width_web_between_edges_which_are_not_parallel(
    gap: u.Quantity,
    shape: str,
):
    """
    Openings whose facing edges are not parallel, two round ones or a corner
    facing an edge, are joined if there is less than :attr:`width_web` of
    material between them, and left as they were otherwise.
    """
    margin = 1 * u.mm
    width_web = 2 * u.mm
    baffle = optika.baffles.Baffle(margin=margin, width_web=width_web)
    radius = 10 * u.mm
    if shape == "round":
        separation = radius + margin + gap + margin
        circle = optika.apertures.CircularAperture(radius, samples_wire=361)
        baffle = _cut_shape(baffle, circle, x=0 * u.mm)
        baffle = _cut_shape(baffle, circle, x=separation + radius)
    else:
        # the margin keeps the corner sharp, so it reaches farther there
        separation = radius + margin + gap + margin * np.sqrt(2)
        square = optika.apertures.RectangularAperture(radius)
        baffle = _cut_shape(baffle, square, x=0 * u.mm)
        baffle = _cut_shape(
            baffle=baffle,
            aperture=square,
            x=separation + radius * np.sqrt(2),
            angle=45 * u.deg,
        )

    separate = baffle.replace(width_web=0 * u.mm)._rings()
    assert len(separate) == 2

    rings = baffle._rings()
    if gap < width_web:
        assert len(rings) == 1
    else:
        assert len(rings) == 2
        areas = [shapely.Polygon(ring).area for ring in rings]
        areas_separate = [shapely.Polygon(ring).area for ring in separate]
        assert np.allclose(np.sort(areas), np.sort(areas_separate))


def test_width_web_joins_a_third_opening_near_the_bridge():
    """
    The bridge between two openings can leave too little material beside a
    third, which was far enough from both, and then it is joined as well.
    """
    baffle = optika.baffles.Baffle(margin=0 * u.mm, width_web=2 * u.mm)
    circle = optika.apertures.CircularAperture(10 * u.mm, samples_wire=361)
    baffle = _cut_shape(baffle, circle, x=-10.5 * u.mm)
    baffle = _cut_shape(baffle, circle, x=10.5 * u.mm)
    assert len(baffle._rings()) == 1

    small = optika.apertures.RectangularAperture(
        half_width=na.Cartesian2dVectorArray(0.1, 0.5) * u.mm,
        transformation=na.transformations.Cartesian3dTranslation(y=7.5 * u.mm),
    )
    with_small = _cut_shape(baffle, small, x=0 * u.mm)
    assert len(with_small.replace(width_web=0 * u.mm)._rings()) == 3
    assert len(with_small._rings()) == 1


def test_cutouts_surround_material():
    """A piece of the plate with openings all the way around it would fall out."""
    position = na.ScalarArray([-20, 20] * u.mm, axes="side")
    horizontal = na.Cartesian2dVectorArray(30, 5) * u.mm
    vertical = na.Cartesian2dVectorArray(5, 30) * u.mm
    baffle = _cut_rectangle(_baffle, half_width=horizontal, y=position)
    assert baffle.cutouts.vertices.shape["cutout"] == 2
    baffle = _cut_rectangle(baffle, half_width=vertical, x=position)
    with pytest.raises(ValueError, match="nothing to hold it in place"):
        baffle.cutouts


def _polylines(file: pathlib.Path) -> list[np.ndarray]:
    """The vertices of every polyline in a DXF file, each a closed loop."""
    entities = ezdxf.readfile(file).modelspace().query("POLYLINE")
    assert all(e.is_closed for e in entities)
    return [np.array([tuple(v) for v in e.points()]) for e in entities]


def _layers(file: pathlib.Path) -> list[str]:
    """The layer of every polyline in a DXF file."""
    entities = ezdxf.readfile(file).modelspace().query("POLYLINE")
    return [e.dxf.layer for e in entities]


def test_to_dxf_in_the_plane_of_the_plate(tmp_path: pathlib.Path):
    """
    In its own plane, a plate is drawn as its edge, its openings, and its
    holes, each a closed outline through every one of its corners.
    """
    baffle = _baffle.replace(
        holes=[optika.apertures.RectangularAperture(1 * u.mm)],
        transformation=na.transformations.TransformationList(
            [
                na.transformations.Cartesian3dRotationY(30 * u.deg),
                na.transformations.Cartesian3dTranslation(z=50 * u.mm),
            ]
        ),
    ).cut_beam(_system, **_kwargs_samples)

    file = tmp_path / "baffle.dxf"
    baffle.to_dxf(
        file=file,
        unit=u.imperial.inch,
        transformation=baffle.transformation.inverse,
    )
    outline, *cutouts, hole = _polylines(file)

    for polyline in [outline, *cutouts, hole]:
        assert not np.allclose(polyline[0], polyline[~0])
        assert np.allclose(polyline[:, 2], 0)

    assert _layers(file) == [
        "baffle_outline",
        "baffle_cutouts",
        "baffle_cutouts",
        "baffle_holes",
    ]

    assert np.allclose(np.abs(outline[:, :2]).max(0), 80 / 25.4)
    assert np.allclose(np.abs(hole[:, :2]).max(0), 1 / 25.4)

    vertices = baffle.cutouts.vertices
    assert len(cutouts) == vertices.shape["cutout"] == 2
    for i, cutout in enumerate(cutouts):
        v = vertices[dict(cutout=i)]
        expected = np.stack([v.x.ndarray, v.y.ndarray], axis=~0)
        expected = expected.to_value(u.imperial.inch)
        # the openings are padded to the same number of vertices by repeating
        # the last of each, which are left out of the drawing
        assert np.all(np.linalg.norm(np.diff(cutout, axis=0), axis=~0) > 0)
        expected = expected[: len(cutout)]
        # the file has only six decimals
        assert np.allclose(cutout[:, :2], expected, atol=2e-6)


def test_to_dxf_opening_past_the_edge(tmp_path: pathlib.Path):
    """An opening which breaks through the edge of the plate is not drawn."""
    baffle = _cut_rectangle(_baffle, half_width=10 * u.mm, x=75 * u.mm)
    file = tmp_path / "baffle.dxf"
    with pytest.raises(ValueError, match="past the edge of the plate"):
        baffle.to_dxf(file=file, unit=u.mm)
    baffle.replace(outline=None).to_dxf(file=file, unit=u.mm)
    assert len(_polylines(file)) == 1


@pytest.mark.parametrize(
    argnames="outline,x_inside,x_outside",
    argvalues=[
        (
            optika.apertures.AnnularAperture(
                radius_inner=5 * u.mm,
                radius_outer=60 * u.mm,
            ),
            [30, -30] * u.mm,
            [0, 12, 55] * u.mm,
        ),
        (
            optika.apertures.AnnularAperture(
                radius_inner=5 * u.mm,
                radius_outer=60 * u.mm,
                angle_start=-90 * u.deg,
                angle_stop=90 * u.deg,
            ),
            [30] * u.mm,
            [-30, 9, 55] * u.mm,
        ),
        (
            optika.apertures.CircularAperture(60 * u.mm),
            [30, 0, -30] * u.mm,
            [55] * u.mm,
        ),
    ],
)
def test_to_dxf_outline_with_a_hole(
    tmp_path: pathlib.Path,
    outline: optika.apertures.AbstractAperture,
    x_inside: u.Quantity,
    x_outside: u.Quantity,
):
    """
    A plate can be a ring or a sector of one, and an opening is drawn
    anywhere on it, but not across its hole or its edges.
    """
    baffle = optika.baffles.Baffle(outline=outline)
    file = tmp_path / "baffle.dxf"
    for x in x_inside:
        _cut_rectangle(baffle, 10 * u.mm, x=x).to_dxf(file=file, unit=u.mm)
    for x in x_outside:
        with pytest.raises(ValueError, match="past the edge of the plate"):
            _cut_rectangle(baffle, 10 * u.mm, x=x).to_dxf(file=file, unit=u.mm)


def test_without_shapely(monkeypatch: pytest.MonkeyPatch):
    """Without shapely installed, the error says how to install it."""
    monkeypatch.setitem(sys.modules, "shapely", None)
    with pytest.raises(ImportError, match=r"pip install optika\[baffles\]"):
        _baffle.cut_beam(_system, **_kwargs_samples).cutouts
