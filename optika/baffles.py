"""
Plates placed across the beam of an optical system to block stray light.

The openings of each plate are sized by the light which has to pass through it.
"""

from typing import Any, Self, Sequence, TYPE_CHECKING
import types
import dataclasses
import numpy as np
import numpy.typing as npt
import matplotlib.axes
import astropy.units as u
import named_arrays as na
import optika
import ezdxf.layouts

if TYPE_CHECKING:
    import shapely

__all__ = [
    "Baffle",
]


_unit = u.mm
"""The unit of the coordinates of every :mod:`shapely` polygon in this module."""

_tolerance = 1e-6
"""
How far the corners of an opening can be from a straight edge before they are
left out, in units of :obj:`_unit`.

This is a nanometer, enough to drop the corners which are only there because
of rounding, and much less than any plate can be cut to.
"""


def _shapely() -> types.ModuleType:
    """
    Import :mod:`shapely`, which joins the openings of a baffle.

    It is an optional dependency, since only baffles need it, so it is
    imported where it is used instead of with this package.
    """
    try:
        import shapely
    except ImportError as error:
        raise ImportError(
            "the openings of a baffle are joined with shapely, which is not "
            "installed. Install it with `pip install optika[baffles]`"
        ) from error
    return shapely


def _polygon(
    vertices: na.AbstractCartesian3dVectorArray,
    axis: str,
) -> "shapely.Geometry":
    """
    Convert the vertices of one convex outline to a :mod:`shapely` geometry.

    This is a polygon, unless every vertex lies on a line or at a point, as
    where a beam is in focus.

    Parameters
    ----------
    vertices
        The vertices of the outline, which vary only along `axis`.
    axis
        The axis along which the vertices vary.
    """
    shapely = _shapely()
    xy = _coordinates(vertices, axis)
    return shapely.MultiPoint(xy[np.isfinite(xy).all(axis=~0)]).convex_hull


def _coordinates(
    vertices: na.AbstractCartesian3dVectorArray,
    axis: str,
) -> np.ndarray:
    """
    The :math:`x` and :math:`y` coordinates of some points as a plain array,
    one row for each point.

    Parameters
    ----------
    vertices
        The points, which vary only along `axis`.
    axis
        The axis along which the points vary.
    """
    shape = na.shape(vertices.xy)
    return np.stack(
        arrays=[
            na.as_named_array(c).broadcast_to(shape).ndarray_aligned((axis,))
            for c in (vertices.x.to_value(_unit), vertices.y.to_value(_unit))
        ],
        axis=~0,
    )


def _aperture(
    coordinates: np.ndarray,
    axes: tuple[str, ...],
) -> optika.apertures.PolygonalAperture:
    """
    An aperture with the given vertices, whose wire passes through every one.

    Parameters
    ----------
    coordinates
        The :math:`x` and :math:`y` coordinates of the vertices in units of
        :obj:`_unit`, along the last axis.
    axes
        The names of the other axes, the last of which is ``vertex``.
    """
    x, y = np.moveaxis(coordinates, ~0, 0) << _unit
    x = na.ScalarArray(x, axes=axes)
    y = na.ScalarArray(y, axes=axes)
    return optika.apertures.PolygonalAperture(
        vertices=na.Cartesian3dVectorArray(x=x, y=y, z=0 * x),
        # one sample for each vertex, and one to close the outline
        samples_wire=x.shape["vertex"] + 1,
    )


def _buffer(polygon: "shapely.Geometry", distance: float) -> "shapely.Geometry":
    """
    Move the edges of a polygon outward, or inward if `distance` is negative,
    keeping its corners sharp.

    A corner so sharp that it would reach farther than a few times `distance`
    is cut square there, still at least `distance` away from where it was.

    Parameters
    ----------
    polygon
        The polygon, or any other geometry, to move the edges of.
    distance
        How far to move the edges.
    """
    return _shapely().buffer(
        polygon,
        distance=distance,
        cap_style="square",
        join_style="mitre",
    )


def _join(openings: "shapely.Geometry", width: float) -> "shapely.Geometry":
    """
    Join every pair of the given openings which has a strip of material
    narrower than `width` between them.

    The two are joined by a bridge over everywhere that is within `width` of
    both of them, and inside the smallest convex shape which holds them both,
    so the bridge does not reach past their outer edges.  The material left
    beside the bridge is then farther than `width` from one of the two, and
    two parallel edges are joined along the whole strip between them.

    Openings which are at least `width` apart are left as they were.

    Parameters
    ----------
    openings
        The openings to join.
    width
        The narrowest strip of material to leave between two openings.
    """
    shapely = _shapely()
    while True:
        pieces = shapely.get_parts(openings)
        bridges = []
        for i, piece_1 in enumerate(pieces):
            for piece_2 in pieces[i + 1 :]:
                if shapely.distance(piece_1, piece_2) < width:
                    reach_1 = shapely.buffer(piece_1, width, quad_segs=16)
                    reach_2 = shapely.buffer(piece_2, width, quad_segs=16)
                    hull = shapely.union(piece_1, piece_2).convex_hull
                    bridge = shapely.intersection(reach_1, reach_2)
                    bridges.append(shapely.intersection(bridge, hull))
        if not bridges:
            return openings
        # a bridge can come close to a third opening, so look again
        openings = shapely.union_all([openings, *bridges])


@dataclasses.dataclass(eq=False, repr=False)
class Baffle(
    optika.mixins.DxfWritable,
    optika.mixins.Plottable,
    optika.mixins.Printable,
    optika.mixins.Replaceable,
    optika.mixins.Transformable,
):
    """
    A flat plate across an optical system, with openings just large enough for
    the light which has to pass through it.

    The plate lies in the plane :math:`z=0` of its own coordinates, and
    :attr:`transformation` places it in the system.  It starts out solid.
    :meth:`cut_beam` cuts an opening everywhere that the beam of a system
    crosses the plate, and :meth:`cut_loft` one for all of the light which
    can travel between two surfaces.  Each returns a new baffle, so they can
    be chained, for a plate which passes the beams of several systems.

    The openings are worked out together in :attr:`cutouts`: each beam is
    grown by :attr:`margin` on every side, and any openings with too little
    material between them to hold together, less than :attr:`width_web`, are
    merged into one.

    :meth:`to_dxf` draws the edge of the plate and everything cut out of it.
    Like every other drawing this package makes, it is in global coordinates,
    so it can be laid over a drawing of the system.  To draw the plate in its
    own plane instead, to cut it from, set the `transformation` argument to
    ``baffle.transformation.inverse``.

    Examples
    --------

    Place a baffle in front of the primary mirror of a Newtonian telescope,
    where the light crosses it twice: once on its way to the mirror, and again
    on its way back to a detector in front of the baffle.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import astropy.visualization
        import named_arrays as na
        import optika

        # Define a primary mirror tilted to send the light to one side
        primary = optika.surfaces.Surface(
            name="primary",
            sag=optika.sags.SphericalSag(-400 * u.mm),
            material=optika.materials.Mirror(),
            aperture=optika.apertures.CircularAperture(20 * u.mm),
            is_pupil_stop=True,
            transformation=na.transformations.TransformationList([
                na.transformations.Cartesian3dRotationY(8 * u.deg),
                na.transformations.Cartesian3dTranslation(z=200 * u.mm),
            ]),
        )

        # Define a detector at the focus of the primary mirror
        sensor = optika.sensors.ImagingSensor(
            name="sensor",
            width_pixel=50 * u.um,
            axis_pixel=na.Cartesian2dVectorArray("detector_x", "detector_y"),
            num_pixel=na.Cartesian2dVectorArray(128, 128),
            timedelta_exposure=1 * u.s,
            is_field_stop=True,
            transformation=na.transformations.TransformationList([
                na.transformations.Cartesian3dTranslation(z=-200 * u.mm),
                na.transformations.Cartesian3dRotationY(16 * u.deg),
                na.transformations.Cartesian3dTranslation(z=200 * u.mm),
            ]),
        )

        # Define the optical system
        system = optika.systems.SequentialSystem(
            surfaces=[primary],
            sensor=sensor,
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
                    num=5,
                    centers=True,
                ),
            ),
        )

        # Define a solid plate between the sensor and the primary
        baffle = optika.baffles.Baffle(
            name="baffle",
            outline=optika.apertures.RectangularAperture(80 * u.mm),
            margin=1 * u.mm,
            transformation=na.transformations.Cartesian3dTranslation(
                z=50 * u.mm,
            ),
        )

        # Cut openings in the plate for the beam
        baffle = baffle.cut_beam(system)

        # Plot the plate as seen along the optic axis
        with astropy.visualization.quantity_support():
            fig, ax = plt.subplots()
            ax.set_aspect("equal")
            baffle.plot(ax=ax, components=("x", "y"), color="black");

    Put the baffle in the system as a surface to check that it does not block
    any of the light.
    Here the light crosses the baffle both before and after the primary
    mirror, so it needs to appear in the sequence twice.

    .. jupyter-execute::

        surface = optika.surfaces.Surface(
            name=baffle.name,
            aperture=baffle.cutouts,
            transformation=baffle.transformation,
        )

        system_baffled = system.replace(surfaces=[surface, primary, surface])

        (
            system.rayfunction_default.outputs.unvignetted.sum(),
            system_baffled.rayfunction_default.outputs.unvignetted.sum(),
        )
    """

    name: None | str = None
    """The human-readable name of this baffle."""

    outline: None | optika.apertures.AbstractAperture = None
    """
    The outer edge of the plate.

    If :obj:`None`, the plate has no edge, and only its openings are drawn.
    """

    margin: u.Quantity = 1 * u.mm
    """The distance between the edge of each beam and the edge of its opening."""

    width_web: u.Quantity = 2 * u.mm
    """
    The narrowest strip of material left between two openings.

    Openings which are closer together than this are joined, by a bridge
    over everywhere between them that is within this distance of both.
    """

    holes: Sequence[optika.apertures.AbstractAperture] = ()
    """
    Other holes to make in the plate, for alignment or for fasteners.

    These are drawn exactly as they are, without :attr:`margin`, and are not
    part of :attr:`cutouts`.
    """

    beams: Sequence[optika.apertures.PolygonalAperture] = ()
    """
    The outlines of the light which has to pass through the plate, in the
    coordinates of the plate and without :attr:`margin`.

    :meth:`cut_beam` and :meth:`cut_loft` each append an element, every
    outline of which is light that this plate passes, whatever axes they
    vary along.  An outline whose vertices are all NaN is ignored.
    """

    transformation: None | na.transformations.AbstractTransformation = None
    """The transformation from the coordinates of the plate to global coordinates."""

    kwargs_plot: None | dict[str, Any] = None
    """Additional keyword arguments used by default in :meth:`plot`."""

    def cut_beam(
        self,
        system: "optika.systems.AbstractSequentialSystem",
        wavelength: None | u.Quantity | na.AbstractScalar = None,
        samples_field_stop: int = 401,
        samples_pupil_stop: int = 401,
    ) -> Self:
        """
        Cut an opening everywhere that the beam of a system crosses this plate.

        The beam is all the light which reaches the end of the system, from
        anywhere in its field of view, as
        :meth:`~optika.systems.AbstractSequentialSystem.beam_section` outlines
        it.  It may cross the plate several times, and each crossing gets an
        opening of its own, as does each element of a system with a shape,
        such as each channel of a spectrograph.

        Parameters
        ----------
        system
            The system whose beam has to pass through this plate.
        wavelength
            The wavelengths of the beam.
            If :obj:`None` (the default), the wavelengths of the default grid
            of the system are used.
        samples_field_stop
            The number of points along the edge of the field stop of the system
            to trace.
        samples_pupil_stop
            The number of points along the edge of the pupil stop of the system
            to trace.
        """
        return self._cut(
            beam=system.beam_section(
                transformation=self.transformation,
                wavelength=wavelength,
                samples_field_stop=samples_field_stop,
                samples_pupil_stop=samples_pupil_stop,
            ),
            description="light which reaches the end of the system",
        )

    def cut_loft(
        self,
        surface_1: "optika.surfaces.AbstractSurface",
        surface_2: "optika.surfaces.AbstractSurface",
    ) -> Self:
        """
        Cut an opening for every straight line from the aperture of one
        surface to the aperture of another.

        This is larger than the opening :meth:`cut_beam` makes between the same
        two surfaces, since it doesn't depend on which way the light leaves
        the first.  So it passes light of any wavelength from a diffraction
        grating to its detector, for example.

        If the aperture of either surface is made of several pieces, as the
        :attr:`cutouts` of another baffle are, each piece of one is joined to
        each piece of the other.

        Parameters
        ----------
        surface_1
            The surface the lines start on, in global coordinates.
            If it is part of a system with a transformation, take it from
            :attr:`~optika.systems.AbstractSequentialSystem.surfaces_all`.
        surface_2
            The surface the lines end on, in global coordinates.
        """
        wires = []
        for i, surface in enumerate([surface_1, surface_2]):
            if surface.aperture is None:
                raise ValueError(
                    f"surface {surface.name!r} has no aperture to make a loft from"
                )
            # A ray along the z axis finds the edge of the aperture on the sag
            # even if the sag has a transformation of its own, which the
            # height that calling the sag gives would leave out.
            wire = surface.aperture.wire().explicit
            rays = optika.rays.RayVectorArray(
                position=wire.replace(z=0 * wire.z),
                direction=na.Cartesian3dVectorArray(0, 0, 1),
            )
            wire = surface.sag.intercept(rays).position
            if surface.transformation is not None:
                wire = surface.transformation(wire)
            if self.transformation is not None:
                wire = self.transformation.inverse(wire)
            wire = np.moveaxis(wire, "wire", f"_wire_{i}")
            # Every piece of an aperture made of several is joined to every
            # piece of the other, each pair with an opening of its own, even
            # if both name the axis of their pieces the same.
            axis = surface.aperture.axis_compound
            if axis is not None:
                wire = np.moveaxis(wire, axis, f"{axis}_{i + 1}")
            wires.append(wire)
        start, stop = wires

        step = stop - start

        # the fraction of the way along each line that it crosses the plate,
        # which is not a number, or infinite, for a line along the plate
        with np.errstate(divide="ignore", invalid="ignore"):
            fraction = -start.z / step.z
            crossing = start + fraction * step

        # a plate in the plane of either surface is at the end of every
        # line, to within rounding, and crosses all of them
        rounding = (1 * u.nm / step.length).to_value(u.dimensionless_unscaled)

        hull = na.geometry.convex_hull(
            points=crossing.xy,
            axis=("_wire_0", "_wire_1"),
            where=(-rounding <= fraction) & (fraction <= 1 + rounding),
        )

        return self._cut(
            beam=optika.apertures.PolygonalAperture(
                vertices=na.Cartesian3dVectorArray(
                    x=hull.x,
                    y=hull.y,
                    z=0 * hull.x,
                ),
            ),
            description=(
                f"line from surface {surface_1.name!r} to surface {surface_2.name!r}"
            ),
        )

    def _cut(
        self,
        beam: optika.apertures.PolygonalAperture,
        description: str,
    ) -> Self:
        """
        Append an element to :attr:`beams`, if any of it crosses this plate.

        Parameters
        ----------
        beam
            The outlines to append.
        description
            What the outlines are of, for the error raised if there are none.
        """
        if not np.any(np.isfinite(beam.vertices.x)):
            name = "this baffle" if self.name is None else f"baffle {self.name!r}"
            raise ValueError(f"no {description} crosses the plane of {name}")
        return self.replace(beams=[*self.beams, beam])

    @property
    def cutouts(self) -> None | optika.apertures.PolygonalAperture:
        """
        The openings in this plate for the light in :attr:`beams`, in the
        coordinates of the plate.

        This is a single aperture made of several pieces, which vary along the
        axis ``cutout``, and a ray passes if it is inside any of them.  So a
        surface with this aperture blocks the same rays that this plate would,
        other than those which pass outside :attr:`outline` or through
        :attr:`holes`.

        If there are no :attr:`beams`, the plate is solid, and this is
        :obj:`None`.
        """
        rings = self._rings()

        if not rings:
            return None

        # repeating the last vertex leaves a polygon unchanged
        num = max(len(ring) for ring in rings)
        rings = [np.pad(r, [(0, num - len(r)), (0, 0)], mode="edge") for r in rings]

        return dataclasses.replace(
            _aperture(np.stack(rings), axes=("cutout", "vertex")),
            axis_compound="cutout",
        )

    def _rings(self) -> list[np.ndarray]:
        """
        The vertices of each of the :attr:`cutouts`, as plain arrays in units
        of :obj:`_unit` with one row for each vertex.

        Unlike those of :attr:`cutouts`, which all have to have the same number
        of vertices, none of these repeats a vertex.
        """
        shapely = _shapely()

        polygons = []
        for beam in self.beams:
            vertices = beam.vertices.explicit
            vertices = vertices.broadcast_to(na.shape(vertices))
            for index in na.ndindex(na.shape(vertices), axis_ignored="vertex"):
                polygons.append(_polygon(vertices[index], axis="vertex"))

        margin = self.margin.to_value(_unit)
        polygons = [_buffer(p, margin) for p in polygons]

        width_web = self.width_web.to_value(_unit)
        openings = shapely.union_all(polygons)

        # Growing the openings and then shrinking them by as much fills in
        # every notch and hole narrower than the web, such as the sliver left
        # where several beams overlap, and leaves the rest of their edges
        # where they were.  It does not always fill the strip between two
        # openings whose edges are not parallel, which are joined afterwards.
        openings = _buffer(_buffer(openings, width_web / 2), -width_web / 2)
        openings = _join(openings, width_web)

        if openings.is_empty:
            return []

        pieces = shapely.get_parts(shapely.simplify(openings, _tolerance))

        if any(len(piece.interiors) for piece in pieces):
            raise ValueError(
                "the openings surround a piece of the plate, so there is "
                "nothing to hold it in place. Reduce `margin` or `width_web` "
                "to leave some material between the openings"
            )

        # the last vertex of each ring is the first again
        return [
            shapely.get_coordinates(shapely.orient_polygons(piece).exterior)[:~0]
            for piece in pieces
        ]

    def _check_outline(self, rings: list[np.ndarray]) -> None:
        """
        Raise if any of the given openings breaks through the edge of the plate.

        Parameters
        ----------
        rings
            The vertices of the openings, as :meth:`_rings` gives them.
        """
        if self.outline is None:
            return
        shapely = _shapely()
        outer, inner = self.outline.rings()
        outer = _coordinates(outer, axis="wire")
        inner = _coordinates(inner, axis="wire")
        if np.allclose(outer[0], outer[~0]):
            # the two edges are loops of their own, and the inner one is a
            # hole in the plate, unless it is only the center of a plate
            # without one
            outline = shapely.Polygon(outer)
            hole = shapely.Polygon(inner)
            if hole.area > 0:
                outline = shapely.difference(outline, hole)
        else:
            # the two edges are the arcs of a sector, joined at their ends
            outline = shapely.Polygon(np.concatenate([outer, inner[::-1]]))
        for ring in rings:
            if not outline.contains_properly(shapely.Polygon(ring)):
                raise ValueError(
                    "one of the openings reaches past the edge of the plate. "
                    "Enlarge `outline`, or set it to `None` to draw only the "
                    "openings"
                )

    def plot(
        self,
        ax: None | matplotlib.axes.Axes | na.ScalarArray[npt.NDArray] = None,
        transformation: None | na.transformations.AbstractTransformation = None,
        components: None | tuple[str, ...] = None,
        unit: None | u.UnitBase = None,
        plot_beams: bool = False,
        **kwargs,
    ) -> dict[str, Any]:
        """
        Draw this baffle onto the given axes.

        Parameters
        ----------
        ax
            The matplotlib axes to draw onto.
            If :obj:`None`, the current axes is used.
        transformation
            Any extra transformation to apply before drawing.
        components
            Which components of the baffle to draw, in the order of the axes
            of the plot.
        unit
            The unit to express every drawn length in.
        plot_beams
            Whether to also draw :attr:`beams`, the light that the openings
            were cut for.
        kwargs
            Additional keyword arguments passed along to
            :meth:`optika.apertures.AbstractAperture.plot`.

        Returns
        -------
        A dictionary of the artists drawn, under the keys

        ``outline``
            the outer edge of the plate, if it has one.

        ``cutouts``
            the openings for the light, if there are any.

        ``holes``
            a list with the artists of each element of :attr:`holes`.

        ``beams``
            a list with the artists of each element of :attr:`beams`, if
            `plot_beams` is :obj:`True`.
        """
        if self.kwargs_plot is not None:
            kwargs = self.kwargs_plot | kwargs

        kwargs = kwargs | dict(
            ax=ax,
            transformation=na.transformations.compose(
                transformation,
                self.transformation,
            ),
            components=components,
            unit=unit,
        )

        result = dict()
        if self.outline is not None:
            result["outline"] = self.outline.plot(**kwargs)
        cutouts = self.cutouts
        if cutouts is not None:
            result["cutouts"] = cutouts.plot(**kwargs)
        result["holes"] = [hole.plot(**kwargs) for hole in self.holes]
        if plot_beams:
            result["beams"] = [beam.plot(**kwargs) for beam in self.beams]
        return result

    def _write_to_dxf(
        self,
        dxf: ezdxf.layouts.Modelspace,
        unit: u.Unit,
        transformation: None | na.transformations.AbstractTransformation = None,
        layer: None | str = None,
        **kwargs,
    ) -> None:
        rings = self._rings()
        self._check_outline(rings)
        cutouts = [_aperture(ring, axes=("vertex",)) for ring in rings]

        transformation = na.transformations.compose(
            transformation,
            self.transformation,
        )

        if layer is None:
            layer = self.name if isinstance(self.name, str) else "baffle"

        # The edge, the openings and the holes are each drawn on a layer of
        # their own, so that each can be picked out in a CAD program.
        roles = dict(
            outline=[self.outline],
            cutouts=cutouts,
            holes=self.holes,
        )
        for role, apertures in roles.items():
            for aperture in apertures:
                if aperture is not None:
                    aperture._write_to_dxf(
                        dxf=dxf,
                        unit=unit,
                        transformation=transformation,
                        layer=optika.mixins._dxf_layer(dxf, f"{layer}_{role}"),
                        **kwargs,
                    )
