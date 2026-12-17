import pathlib
import pytest
import matplotlib.axes
import matplotlib.pyplot as plt
import mpl_toolkits.mplot3d.art3d
import numpy as np
import astropy.units as u
import named_arrays as na
import ezdxf
import ezdxf.enums
import ezdxf.units
import optika
from . import test_mixins
from . import test_propagators

surfaces = [
    optika.surfaces.Surface(),
    optika.surfaces.Surface(
        name="test_surface",
        sag=optika.sags.SphericalSag(radius=1000 * u.mm),
        material=optika.materials.Mirror(),
        aperture=optika.apertures.RectangularAperture(half_width=10 * u.mm),
        transformation=na.transformations.Cartesian3dTranslation(z=100 * u.mm),
    ),
    optika.surfaces.Surface(
        name="test_surface",
        sag=optika.sags.SphericalSag(radius=1000 * u.mm),
        material=optika.materials.Mirror(),
        aperture=optika.apertures.RectangularAperture(half_width=10 * u.mm),
        aperture_mechanical=optika.apertures.RectangularAperture(11 * u.mm),
        transformation=na.transformations.Cartesian3dTranslation(z=100 * u.mm),
        rulings=optika.rulings.Rulings(spacing=1 * u.um, diffraction_order=1),
    ),
    optika.surfaces.Surface(
        name="reflection grating",
        sag=optika.sags.SphericalSag(radius=1000 * u.mm),
        material=optika.materials.Mirror(),
        aperture=optika.apertures.RectangularAperture(half_width=10 * u.mm),
        transformation=na.transformations.Cartesian3dTranslation(z=100 * u.mm),
        rulings=optika.rulings.SinusoidalRulings(
            spacing=1 * u.um,
            depth=20 * u.nm,
            diffraction_order=1,
        ),
    ),
    optika.surfaces.Surface(
        name="transmission grating",
        sag=optika.sags.SphericalSag(radius=1000 * u.mm),
        material=optika.materials.Glass(b1=1),
        aperture=optika.apertures.RectangularAperture(half_width=10 * u.mm),
        transformation=na.transformations.Cartesian3dTranslation(z=100 * u.mm),
        rulings=optika.rulings.SinusoidalRulings(
            spacing=1 * u.um,
            depth=20 * u.nm,
            diffraction_order=1,
        ),
    ),
    optika.surfaces.Surface(
        name="coated window",
        material=optika.materials.MeasuredFilter(
            efficiency_measured=na.FunctionArray(
                inputs=na.SpectralDirectionalVectorArray(
                    wavelength=na.linspace(100, 1000, axis="wavelength", num=11) * u.nm,
                    direction=na.Cartesian3dVectorArray(0, 0, 1),
                ),
                outputs=na.ScalarArray(np.full(11, 0.5), axes="wavelength"),
            ),
            medium=optika.materials.Dielectric("MgF2"),
        ),
        aperture=optika.apertures.RectangularAperture(half_width=10 * u.mm),
        transformation=na.transformations.Cartesian3dTranslation(z=100 * u.mm),
    ),
]


class AbstractTestAbstractSurface(
    test_mixins.AbstractTestDxfWritable,
    test_mixins.AbstractTestPlottable,
    test_mixins.AbstractTestPrintable,
    test_mixins.AbstractTestReplaceable,
    test_mixins.AbstractTestTransformable,
    test_mixins.AbstractTestShaped,
    test_propagators.AbstractTestAbstractLightPropagator,
):
    def test_name(self, a: optika.surfaces.AbstractSurface):
        if a.name is not None:
            assert isinstance(a.name, str)

    def test_sag(self, a: optika.surfaces.AbstractSurface):
        assert isinstance(a.sag, optika.sags.AbstractSag)

    def test_material(self, a: optika.surfaces.AbstractSurface):
        assert isinstance(a.material, optika.materials.AbstractMaterial)

    def test_aperture(self, a: optika.surfaces.AbstractSurface):
        if a.aperture is not None:
            assert isinstance(a.aperture, optika.apertures.AbstractAperture)

    def test_aperture_mechanical(self, a: optika.surfaces.AbstractSurface):
        if a.aperture_mechanical is not None:
            assert isinstance(a.aperture_mechanical, optika.apertures.AbstractAperture)

    def test_rulings(self, a: optika.surfaces.AbstractSurface):
        if a.rulings is not None:
            assert isinstance(a.rulings, optika.rulings.AbstractRulings)

    def test_is_field_stop(self, a: optika.surfaces.AbstractSurface):
        assert isinstance(a.is_field_stop, bool)

    def test_is_pupil_stop(self, a: optika.surfaces.AbstractSurface):
        assert isinstance(a.is_pupil_stop, bool)

    def test_is_stop(self, a: optika.surfaces.AbstractSurface):
        assert isinstance(a.is_stop, bool)

    class TestPlot(
        test_mixins.AbstractTestPlottable.TestPlot,
    ):
        def test_plot(
            self,
            a: optika.surfaces.AbstractSurface,
            ax: None | matplotlib.axes.Axes | na.ScalarArray,
            transformation: None | na.transformations.AbstractTransformation,
        ):
            if a.aperture is not None:
                if na.unit_normalized(a.aperture.wire()).is_equivalent(u.mm):
                    super().test_plot(
                        a=a,
                        ax=ax,
                        transformation=transformation,
                    )


@pytest.mark.parametrize("a", surfaces)
class TestSurface(
    AbstractTestAbstractSurface,
):
    pass


def test_plot_kwargs_plot():
    """A surface can carry the keywords it is to be drawn with."""
    color = "tab:red"
    surface = optika.surfaces.Surface(
        aperture=optika.apertures.CircularAperture(10 * u.mm),
        kwargs_plot=dict(color=color),
    )

    fig, ax = plt.subplots()
    surface.plot(ax=ax, components=("x", "y"))
    colors = [line.get_color() for line in ax.lines]
    plt.close(fig)

    assert colors
    assert all(c == color for c in colors)


_substrate = optika.materials.Mirror(
    substrate=optika.materials.Layer(chemical="SiO2", thickness=20 * u.mm),
)


def _surface(material) -> optika.surfaces.Surface:
    return optika.surfaces.Surface(
        sag=optika.sags.SphericalSag(radius=-400 * u.mm),
        material=material,
        aperture=optika.apertures.RegularPolygonalAperture(
            radius=50 * u.mm,
            num_vertices=8,
        ),
    )


def test_plot_substrate():
    """A surface whose material has a substrate is given a thickness."""
    fig, ax = plt.subplots()
    result = _surface(_substrate).plot(ax=ax, components=("z", "x"))
    plt.close(fig)

    assert "substrate" in result
    assert "back" in result["substrate"]
    assert "edges" in result["substrate"]


def test_plot_no_substrate():
    """A surface without one is drawn exactly as it was before."""
    fig, ax = plt.subplots()
    result = _surface(optika.materials.Mirror()).plot(ax=ax, components=("z", "x"))
    plt.close(fig)

    assert "substrate" not in result


def test_plot_substrate_behind_the_surface():
    """
    The substrate lies on the far side of the surface from its normal.

    A fixed sign would be right for a surface facing one way and wrong for one
    facing the other, so the side is taken from the surface itself.
    """
    surface = _surface(_substrate)
    thickness = surface.material.substrate.thickness
    normal = surface.sag.normal(na.Cartesian3dVectorArray() * u.mm)

    fig, ax = plt.subplots()
    result = surface.plot(ax=ax, components=("z", "x"))

    lines = np.atleast_1d(result["substrate"]["back"].ndarray)
    drawn = np.concatenate([np.asarray(a.get_xdata()) for a in lines.flat])
    plt.close(fig)

    # the back of the substrate is a thickness away, on the side the normal
    # points away from
    assert drawn == pytest.approx(-np.sign(na.value(normal.z)) * na.value(thickness))


def test_plot_substrate_uses_the_aperture_transformation():
    """
    The wall of the substrate is built where the faces of it are.

    An aperture can be placed within its surface. `wire` accounts for that and
    `vertices` does not, so a wall built from the raw vertices is drawn beside
    the optic instead of on it.
    """
    offset = 17 * u.mm
    surface = optika.surfaces.Surface(
        material=_substrate,
        aperture=optika.apertures.RectangularAperture(
            half_width=10 * u.mm,
            transformation=na.transformations.Cartesian3dTranslation(x=offset),
        ),
    )

    fig, ax = plt.subplots()
    result = surface.plot(ax=ax, components=("x", "z"))

    def extent(artist) -> tuple[float, float]:
        lines = np.atleast_1d(artist.ndarray if hasattr(artist, "ndarray") else artist)
        x = np.concatenate([np.asarray(a.get_xdata()) for a in lines.flat])
        return float(x.min()), float(x.max())

    back = extent(result["substrate"]["back"])
    edges = extent(result["substrate"]["edges"])
    plt.close(fig)

    # the wall meets the back of the substrate rather than sitting beside it
    assert back[0] == pytest.approx(edges[0], abs=1e-9)
    assert back[1] == pytest.approx(edges[1], abs=1e-9)

    # and both are where the aperture was put, not where it was defined
    assert back[0] == pytest.approx(offset.value - 10, abs=1e-9)


def test_plot_substrate_3d():
    """
    Seen in 3D the substrate is a solid: a filled back, and a wall around it.

    The wall is drawn a panel at a time rather than as one artist, since
    matplotlib sorts a 3D axes by one depth per artist, and a wall which
    wraps around the optic is nearer the viewer on one side than the other.
    """
    surface = _surface(_substrate)
    num_vertices = surface.aperture.num_vertices

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    result = surface.plot(ax=ax, components=("x", "y", "z"))["substrate"]
    plt.close(fig)

    assert "wall" in result
    assert "edges" not in result

    for artist in [result["back"], result["wall"]]:
        for a in np.atleast_1d(na.as_named_array(artist).ndarray).flat:
            assert isinstance(a, mpl_toolkits.mplot3d.art3d.Poly3DCollection)

    # one panel of the wall for each edge of the aperture
    assert na.shape(result["wall"]) == dict(vertex=num_vertices)


def test_plot_substrate_unit():
    """The substrate is drawn in the unit asked for, like the rest of the surface."""
    surface = _surface(_substrate)
    thickness = na.value(surface.material.substrate.thickness)

    fig, ax = plt.subplots()
    result = surface.plot(ax=ax, components=("z", "x"), unit=u.um)["substrate"]

    lines = np.atleast_1d(na.as_named_array(result["back"]).ndarray)
    drawn = np.concatenate([np.asarray(a.get_xdata()) for a in lines.flat])
    plt.close(fig)

    # micrometres, so a thousand times the number millimetres would give
    assert np.abs(drawn) == pytest.approx(1000 * thickness)


def test_plot_substrate_without_an_aperture():
    """A surface with no aperture has no edge to hang a substrate on."""
    fig, ax = plt.subplots()
    result = optika.surfaces.Surface(material=_substrate).plot(
        ax=ax,
        components=("z", "x"),
    )
    plt.close(fig)

    assert result["substrate"] == dict()


def test_plot_substrate_without_vertices():
    """
    An aperture with no corners is still given a wall.

    A circle has no vertices to build one from, so the samples along its edge
    are used instead. Without this its substrate is a back face with nothing
    joining it to the front.
    """
    surface = optika.surfaces.Surface(
        sag=optika.sags.SphericalSag(radius=-400 * u.mm),
        material=_substrate,
        aperture=optika.apertures.CircularAperture(50 * u.mm),
    )

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    result = surface.plot(ax=ax, components=("x", "y", "z"))["substrate"]
    plt.close(fig)

    assert "wall" in result
    assert na.shape(result["wall"])["vertex"] > 2


_transformation_sag = na.transformations.TransformationList(
    [
        na.transformations.Cartesian3dRotationY(4 * u.deg),
        na.transformations.Cartesian3dTranslation(x=3 * u.mm, z=2 * u.mm),
    ]
)
"""A sag decentered, pistoned and tilted a little with respect to its surface."""

_transformation_sag_off_axis = na.transformations.TransformationList(
    [
        na.transformations.Cartesian3dRotationY(-20 * u.deg),
        na.transformations.Cartesian3dTranslation(x=-150 * u.mm, z=-30 * u.mm),
    ]
)
"""
The sag of a segment well off the axis of its parent surface, whose vertex,
the vertex of the parent, is far off the part.
"""


def _surface_dxf(
    transformation: None | na.transformations.AbstractTransformation = None,
    transformation_sag: na.transformations.AbstractTransformation = (
        _transformation_sag
    ),
) -> optika.surfaces.Surface:
    """
    A mirror on a substrate whose sag is decentered, pistoned and tilted with
    respect to the surface, as the sag of an off-axis segment of a parent
    surface is.
    """
    if transformation is None:
        transformation = na.transformations.TransformationList(
            [
                na.transformations.Cartesian3dRotationX(10 * u.deg),
                na.transformations.Cartesian3dTranslation(y=20 * u.mm, z=100 * u.mm),
            ]
        )
    return optika.surfaces.Surface(
        name="mirror",
        sag=optika.sags.SphericalSag(
            radius=-400 * u.mm,
            transformation=transformation_sag,
        ),
        material=_substrate,
        aperture=optika.apertures.RegularPolygonalAperture(
            radius=40 * u.mm,
            num_vertices=8,
        ),
        aperture_mechanical=optika.apertures.RegularPolygonalAperture(
            radius=50 * u.mm,
            num_vertices=8,
        ),
        transformation=transformation,
    )


def _dxf_layer(file: pathlib.Path, layer: str) -> list[tuple]:
    """The entities on one layer of a DXF file, as `dxf_entities` gives them."""
    return [e for e in test_mixins.dxf_entities(file) if e[1] == layer]


def _in_sag(
    surface: optika.surfaces.Surface,
    points: list[tuple],
) -> na.Cartesian3dVectorArray:
    """Points of a drawing of `surface` in the coordinates of its sag."""
    points = np.array(points)
    result = na.Cartesian3dVectorArray(
        x=na.ScalarArray(points[:, 0], axes="p") << u.mm,
        y=na.ScalarArray(points[:, 1], axes="p") << u.mm,
        z=na.ScalarArray(points[:, 2], axes="p") << u.mm,
    )
    result = surface.transformation.inverse(result)
    return surface.sag.transformation.inverse(result)


def _in_surface(
    surface: optika.surfaces.Surface,
    points: list[tuple],
) -> na.Cartesian3dVectorArray:
    """Points of a drawing of `surface` in the coordinates of the surface."""
    points = np.array(points)
    result = na.Cartesian3dVectorArray(
        x=na.ScalarArray(points[:, 0], axes="p") << u.mm,
        y=na.ScalarArray(points[:, 1], axes="p") << u.mm,
        z=na.ScalarArray(points[:, 2], axes="p") << u.mm,
    )
    return surface.transformation.inverse(result)


def _middle(surface: optika.surfaces.Surface) -> na.Cartesian3dVectorArray:
    """Where the sag of `surface` crosses its :math:`z` axis, the middle of the part."""
    rays = optika.rays.RayVectorArray(
        position=na.Cartesian3dVectorArray() * u.mm,
        direction=na.Cartesian3dVectorArray(0, 0, 1),
    )
    return surface.sag.intercept(rays).position


def _xyz(a: na.AbstractCartesian3dVectorArray) -> np.ndarray:
    """The coordinates of points along the `p` axis, in millimeters."""
    a = a.broadcasted
    return np.stack([a.x.ndarray, a.y.ndarray, a.z.ndarray], axis=~0).to_value(u.mm)


def test_to_dxf_apertures_on_sag(tmp_path):
    """
    The edges of the apertures lie on the sag, even when the sag is pistoned
    and tilted with respect to the surface.

    Taking the height the sag gives in its own coordinates as the height in
    the surface's put the edges off the sag by the piston, and by the tilt
    times the distance from the vertex.
    """
    surface = _surface_dxf()
    file = tmp_path / "surface.dxf"
    surface.to_dxf(file, unit=u.mm)

    sag = surface.sag.replace(transformation=None)
    for layer in ["mirror_clear", "mirror_mechanical"]:
        (entity,) = _dxf_layer(file, layer)
        kind, _, _, points = entity
        assert kind == "POLYLINE"
        assert points[~0] is True
        # the wire repeats its first point to close itself, which the closed
        # polyline does instead
        assert len(points[:~0]) == len(set(points[:~0]))
        a = _in_sag(surface, points[:~0])
        assert np.allclose(a.z.ndarray, sag(a).ndarray, rtol=0, atol=1e-9 * u.mm)


def test_to_dxf_vertex(tmp_path):
    """
    The vertex of the sag is drawn with its axes, so a part can be placed and
    clocked against it.
    """
    surface = _surface_dxf()
    length = 7 * u.mm
    file = tmp_path / "surface.dxf"
    surface.to_dxf(file, unit=u.mm, length_axes=length)

    entities = _dxf_layer(file, "mirror_vertex")
    points = [e for e in entities if e[0] == "POINT"]
    lines = [e for e in entities if e[0] == "LINE"]
    assert len(points) == 1
    assert len(lines) == 3

    (vertex,) = points[0][3]
    assert np.allclose(_xyz(_in_sag(surface, [vertex])), 0, atol=1e-9)

    for (_, _, color, (start, end)), axis in zip(lines, ["x", "y", "z"]):
        assert start == vertex
        assert color == dict(x=1, y=3, z=5)[axis]
        (tip,) = _xyz(_in_sag(surface, [end]))
        expected = length.to_value(u.mm) * (np.array(["x", "y", "z"]) == axis)
        assert np.allclose(tip, expected, atol=1e-9)


def test_to_dxf_vertex_each(tmp_path):
    """Every surface of an array of surfaces has its own vertex drawn."""
    transformation = na.transformations.Cartesian3dTranslation(
        x=na.linspace(0, 200, axis="channel", num=3) * u.mm,
    )
    surface = _surface_dxf(transformation)
    file = tmp_path / "surface.dxf"
    surface.to_dxf(file, unit=u.mm)

    # each on its own layers, so each can be picked out on its own
    x = []
    for i in range(3):
        for role in ["clear", "mechanical", "substrate"]:
            assert _dxf_layer(file, f"mirror_channel{i}_{role}")
        entities = _dxf_layer(file, f"mirror_channel{i}_vertex")
        (point,) = [e for e in entities if e[0] == "POINT"]
        x.append(point[3][0][0])
    assert np.allclose(np.diff(x), 100)


@pytest.mark.parametrize(
    argnames="transformation_sag",
    argvalues=[_transformation_sag, _transformation_sag_off_axis],
)
def test_to_dxf_substrate(
    tmp_path,
    transformation_sag: na.transformations.AbstractTransformation,
):
    """
    The back of the substrate is flat, square to the axis of the part, and a
    thickness behind the middle of the optic, and joined to the surface at
    each vertex of the mechanical aperture.

    The back is placed by the part, not by the sag, so it stays behind the
    part even when the vertex of the sag, the vertex of a parent surface the
    part is a segment of, is far off the part.
    """
    surface = _surface_dxf(transformation_sag=transformation_sag)
    thickness = surface.material.substrate.thickness.to_value(u.mm)
    file = tmp_path / "surface.dxf"
    surface.to_dxf(file, unit=u.mm)

    entities = _dxf_layer(file, "mirror_substrate")
    backs = [e for e in entities if e[3][~0] is True]
    edges = [e for e in entities if e[3][~0] is False]

    # the substrate is on the far side of the surface from its normal
    middle = _middle(surface)
    normal = surface.sag.normal(middle)
    depth = middle.z.ndarray.to_value(u.mm)
    depth = depth - np.sign(normal.z.ndarray) * thickness

    (back,) = backs
    a = _xyz(_in_surface(surface, back[3][:~0]))
    assert np.allclose(a[:, 2], depth)

    assert len(edges) == surface.aperture_mechanical.num_vertices
    for _, _, _, points in edges:
        front, behind = _xyz(_in_surface(surface, points[:~0]))
        on_sag = _in_sag(surface, points[:1])
        sag = surface.sag.replace(transformation=None)
        assert np.isclose(_xyz(on_sag)[0, 2], sag(on_sag).ndarray[0].to_value(u.mm))
        assert np.allclose(front[:2], behind[:2])
        assert np.isclose(behind[2], depth)


def test_to_dxf_substrate_without_an_aperture(tmp_path):
    """A surface with no aperture has no edge to hang a substrate on."""
    file = tmp_path / "surface.dxf"
    optika.surfaces.Surface(name="mirror", material=_substrate).to_dxf(file, u.mm)
    assert not _dxf_layer(file, "mirror_substrate")


def test_to_dxf_substrate_not_a_length(tmp_path):
    """
    An aperture whose size is not a length, like the field stop of an object
    at infinity, has no substrate drawn, since it cannot be placed in the
    drawing.
    """
    surface = optika.surfaces.Surface(
        name="mirror",
        material=_substrate,
        aperture=optika.apertures.CircularAperture(radius=0.1),
    )
    file = tmp_path / "surface.dxf"
    surface.to_dxf(file, u.mm)
    assert not _dxf_layer(file, "mirror_substrate")


def test_to_dxf_substrate_circle(tmp_path):
    """
    The substrate of a circular aperture is its back face alone, with no lines
    joining it to the front, since a circle has no vertices to put them at.
    """
    surface = optika.surfaces.Surface(
        name="mirror",
        sag=optika.sags.SphericalSag(radius=-400 * u.mm),
        material=_substrate,
        aperture=optika.apertures.CircularAperture(50 * u.mm),
    )
    file = tmp_path / "surface.dxf"
    surface.to_dxf(file, u.mm)
    (back,) = _dxf_layer(file, "mirror_substrate")
    assert back[3][~0] is True


def test_to_dxf_substrate_aperture_transformation(tmp_path):
    """
    The lines joining the substrate to the surface are at the vertices of the
    aperture where its transformation puts them.
    """
    shift = 7 * u.mm
    aperture = optika.apertures.RegularPolygonalAperture(
        radius=40 * u.mm,
        num_vertices=6,
        transformation=na.transformations.Cartesian3dTranslation(x=shift),
    )
    surface = optika.surfaces.Surface(
        name="mirror",
        sag=optika.sags.SphericalSag(radius=-400 * u.mm),
        material=_substrate,
        aperture=aperture,
    )
    file = tmp_path / "surface.dxf"
    surface.to_dxf(file, u.mm)
    edges = [e for e in _dxf_layer(file, "mirror_substrate") if e[3][~0] is False]
    assert len(edges) == 6
    x = np.array([e[3][0][0] for e in edges])
    vertices = aperture.vertices.x.ndarray.to_value(u.mm) + shift.to_value(u.mm)
    assert np.allclose(np.sort(x), np.sort(vertices))


def _plotted(surface: optika.surfaces.Surface, key: tuple[str, ...]) -> np.ndarray:
    """
    The points plotted for one part of the drawing of a surface, found by
    plotting it from the side twice, as :math:`x, z` and as :math:`y, z`.
    """
    xyz = []
    for components in [("x", "z"), ("y", "z")]:
        fig, ax = plt.subplots()
        result = surface.plot(ax=ax, components=components)
        for k in key:
            result = result[k]
        lines = np.atleast_1d(result.ndarray).flat
        xyz.append(
            np.concatenate(
                [np.stack([a.get_xdata(), a.get_ydata()], axis=~0) for a in lines]
            )
        )
        plt.close(fig)
    (x, z), (y, _) = xyz[0].T, xyz[1].T
    return np.stack([x, y, z], axis=~0)


def test_plot_on_sag():
    """
    The edges of the apertures, and the substrate joined to them, are plotted
    on the sag, even when the sag is pistoned and tilted with respect to the
    surface.
    """
    surface = _surface_dxf().replace(transformation=None)
    sag = surface.sag.replace(transformation=None)
    thickness = surface.material.substrate.thickness
    middle = _middle(surface)
    normal = surface.sag.normal(middle)
    depth = middle.z.ndarray - np.sign(normal.z.ndarray) * thickness
    depth = depth.to_value(u.mm)

    def in_sag(points: np.ndarray) -> na.Cartesian3dVectorArray:
        result = na.Cartesian3dVectorArray(
            *[na.ScalarArray(c, axes="p") << u.mm for c in points.T]
        )
        return surface.sag.transformation.inverse(result)

    for key in [("aperture",), ("aperture_mechanical",)]:
        a = in_sag(_plotted(surface, key))
        assert np.allclose(a.z, sag(a), rtol=0, atol=1e-9 * u.mm)

    # each edge of the substrate runs from the surface straight back, along
    # the axis of the part, to the back, which is square to that axis
    edges = _plotted(surface, ("substrate", "edges")).reshape(-1, 2, 3)
    front = in_sag(edges[:, 0])
    assert np.allclose(front.z, sag(front), rtol=0, atol=1e-9 * u.mm)
    assert np.allclose(edges[:, 0, :2], edges[:, 1, :2])
    assert np.allclose(edges[:, 1, 2], depth * u.mm)
    back = _plotted(surface, ("substrate", "back"))
    assert np.allclose(back[:, 2], depth * u.mm)


@pytest.mark.parametrize("unit", list(optika.mixins._DXF_UNITS))
def test_dxf_units(unit: u.UnitBase):
    """
    Each length unit is given the code of DXF for a unit of the same length.
    """
    code = optika.mixins._dxf_units(unit)
    per_meter = ezdxf.units.METER_FACTOR[code]
    if per_meter is not None:
        assert np.isclose((1 * u.m).to_value(unit), per_meter, rtol=1e-3)


def test_dxf_units_unknown():
    """A unit DXF has no code for leaves the drawing unitless."""
    assert optika.mixins._dxf_units(u.lyr / 2) == ezdxf.enums.InsertUnits.Unitless


def test_to_dxf_units(tmp_path):
    """The header gives the unit of the drawing, so it opens at its true size."""
    file = tmp_path / "surface.dxf"
    _surface_dxf().to_dxf(file, unit=u.um)

    assert ezdxf.readfile(file).units == 13


def test_propagate_rays_multilayer_grating():
    """
    A multilayer on a grating reflects the diffracted rays with its
    reflectivity at the effective angle, whose cosine is the mean of the
    cosines of the angles of incidence and diffraction, not with its
    reflectivity at the angle of incidence.

    The grating deviates the rays through about 15 degrees, and the period
    of the stack puts its peak at the effective angle, where it reflects
    about 40 times more than at the angle of incidence.
    """
    wavelength = 13.5 * u.nm
    period = 10.9 * u.nm
    coating = optika.materials.MultilayerMirror(
        layers=optika.materials.PeriodicLayerSequence(
            [
                optika.materials.Layer("Si", thickness=0.6 * period),
                optika.materials.Layer("Mo", thickness=0.4 * period),
            ],
            num_periods=40,
        ),
        substrate=optika.materials.Layer("SiO2", thickness=1 * u.mm),
    )

    # ideal rulings, so the throughput of the surface is that of the coating
    surface = optika.surfaces.Surface(
        material=coating,
        rulings=optika.rulings.Rulings(
            spacing=76.5 * u.nm,
            diffraction_order=-1,
        ),
    )

    angle = 40 * u.deg
    rays = optika.rays.RayVectorArray(
        wavelength=wavelength,
        position=na.Cartesian3dVectorArray(0, 0, -1) * u.mm,
        direction=na.Cartesian3dVectorArray(np.sin(angle), 0, np.cos(angle)),
    )
    result = surface.propagate_rays(rays)

    normal = na.Cartesian3dVectorArray(0, 0, -1)
    cos_incidence = -rays.direction @ normal
    cos_diffraction = result.direction @ normal
    cos_effective = (cos_incidence + cos_diffraction) / 2

    def reflectivity(cos: na.AbstractScalar) -> na.AbstractScalar:
        """
        The reflectivity of the coating as a mirror.

        Parameters
        ----------
        cos
            The cosine of the angle of incidence.
        """
        r, _ = optika.materials.multilayer_efficiency(
            wavelength=wavelength,
            direction=cos,
            layers=coating.layers,
            substrate=coating.substrate,
        )
        return r.average

    assert np.allclose(result.intensity, reflectivity(cos_effective))
    assert result.intensity > 10 * reflectivity(cos_incidence)


def test_propagate_rays_optical_path_figure_error() -> None:
    """
    A figure error of uniform height :math:`h` on a flat mirror lengthens the
    optical path of a ray reflected at an angle :math:`\\theta` by
    :math:`2 h \\cos \\theta`, as if the mirror were moved back by
    :math:`h`, without moving the point where the ray is reflected.
    """
    height = 10 * u.nm
    angle = 20 * u.deg
    grid = na.Cartesian2dVectorLinearSpace(
        start=-60 * u.mm,
        stop=60 * u.mm,
        axis=na.Cartesian2dVectorArray("map_x", "map_y"),
        num=11,
    ).explicit
    sag = optika.sags.FigureErrorSag(
        figure_error=na.FunctionArray(grid, height + 0 * grid.x),
        axis=("map_x", "map_y"),
    )
    rays = optika.rays.RayVectorArray(
        wavelength=500 * u.nm,
        position=na.Cartesian3dVectorArray(
            x=na.linspace(-50, 50, axis="ray", num=5) * u.mm,
            y=0 * u.mm,
            z=-100 * u.mm,
        ),
        direction=na.Cartesian3dVectorArray(np.sin(angle), 0, np.cos(angle)),
    )
    surface = optika.surfaces.Surface(sag=sag, material=optika.materials.Mirror())
    surface_flat = optika.surfaces.Surface(material=optika.materials.Mirror())

    result = surface.propagate_rays(rays, optical_path=True)
    result_flat = surface_flat.propagate_rays(rays, optical_path=True)

    assert np.all(result.position == result_flat.position)
    assert np.all(result.direction == result_flat.direction)
    assert np.allclose(
        result.optical_path - result_flat.optical_path,
        2 * height * np.cos(angle),
    )


def test_propagate_rays_optical_path_grating() -> None:
    """
    A grating of constant spacing diffracts a plane wave into another plane
    wave, so the optical path of the diffracted rays, less the projection of
    their position onto their direction, is the same for every ray.
    """
    angle = 10 * u.deg
    direction = na.Cartesian3dVectorArray(np.sin(angle), 0, np.cos(angle))
    position = na.Cartesian3dVectorArray(
        x=na.linspace(-5, 5, axis="ray_x", num=5) * u.mm,
        y=na.linspace(-5, 5, axis="ray_y", num=5) * u.mm,
        z=-100 * u.mm,
    )
    rays = optika.rays.RayVectorArray(
        wavelength=500 * u.nm,
        position=position,
        direction=direction,
        optical_path=direction @ position,
    )
    surface = optika.surfaces.Surface(
        material=optika.materials.Mirror(),
        rulings=optika.rulings.Rulings(
            spacing=2 * u.um,
            diffraction_order=1,
        ),
    )

    result = surface.propagate_rays(rays, optical_path=True)

    phase = result.optical_path - result.direction @ result.position
    assert np.allclose(phase, phase[dict(ray_x=0, ray_y=0)], rtol=0, atol=1e-9 * u.mm)
    assert not np.allclose(result.direction, rays.direction)


def test_propagate_rays_optical_path_untracked() -> None:
    """
    Unless it is asked for, the optical path is left as it was, including the
    phase of the rulings and the height of a figure error.
    """
    rays = optika.rays.RayVectorArray(
        wavelength=500 * u.nm,
        position=na.Cartesian3dVectorArray(
            x=na.linspace(-5, 5, axis="ray", num=5) * u.mm,
            y=0 * u.mm,
            z=-100 * u.mm,
        ),
        direction=na.Cartesian3dVectorArray(0, 0, 1),
        optical_path=7 * u.mm,
    )
    grid = na.Cartesian2dVectorLinearSpace(
        start=-10 * u.mm,
        stop=10 * u.mm,
        axis=na.Cartesian2dVectorArray("map_x", "map_y"),
        num=11,
    ).explicit
    surface = optika.surfaces.Surface(
        sag=optika.sags.FigureErrorSag(
            figure_error=na.FunctionArray(grid, 10 * u.nm + 0 * grid.x),
            axis=("map_x", "map_y"),
        ),
        material=optika.materials.Mirror(),
        rulings=optika.rulings.Rulings(
            spacing=2 * u.um,
            diffraction_order=1,
        ),
    )

    result = surface.propagate_rays(rays)
    result_tracked = surface.propagate_rays(rays, optical_path=True)

    assert np.all(result.optical_path == rays.optical_path)
    assert np.all(result.position == result_tracked.position)
    assert np.all(result.direction == result_tracked.direction)
    assert not np.allclose(result_tracked.optical_path, rays.optical_path)
