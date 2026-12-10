"""
Optical interfaces used to focus light.

The building block of an optical system.
"""

from typing import Callable, TypeVar, Generic
import abc
import dataclasses
import pathlib
import numpy as np
import numpy.typing as npt
import matplotlib.axes
from astropy import units as u
import named_arrays as na
import optika
import ezdxf.layouts

__all__ = [
    "AbstractSurface",
    "Surface",
]

SagT = TypeVar(
    "SagT",
    bound=None | optika.sags.AbstractSag,
)
MaterialT = TypeVar(
    "MaterialT",
    bound=None | optika.materials.AbstractMaterial,
)
ApertureT = TypeVar(
    "ApertureT",
    bound=None | optika.apertures.AbstractAperture,
)
ApertureMechanicalT = TypeVar(
    "ApertureMechanicalT",
    bound=None | optika.apertures.AbstractAperture,
)
RulingsT = TypeVar(
    "RulingsT",
    bound=None | optika.rulings.AbstractRulings,
)


def _depth_substrate(
    sag: optika.sags.AbstractSag,
    thickness: u.Quantity | na.AbstractScalar,
) -> u.Quantity | na.AbstractScalar:
    """
    The :math:`z` coordinate, in the coordinates of a surface, of the flat back
    of the substrate holding its sag.

    The back is square to the :math:`z` axis of the surface, the axis of the
    part, and `thickness` behind the point where the sag crosses that axis,
    which is the middle of the part. For a sag which is not transformed with
    respect to the surface, that point is its vertex. For an off-axis segment
    of a parent surface, whose sag is transformed, the vertex of the sag is
    the vertex of the parent, which can be well off the part, so the back is
    placed by the part rather than by the sag.

    The substrate lies behind the optic, on the far side from the face the
    light meets, which is the side the normal of the sag points away from.
    Deriving it means a surface facing either direction is drawn correctly;
    a fixed sign would be right for half of them.

    Parameters
    ----------
    sag
        The sag the substrate holds.
    thickness
        The thickness of the substrate at the middle of the part.
    """
    middle = optika.apertures._apertures._lift(
        sag=sag,
        position=na.Cartesian3dVectorArray() * u.mm,
    )
    normal = sag.normal(middle)
    return middle.z - np.sign(normal.z) * thickness


def _behind(
    front: na.AbstractCartesian3dVectorArray,
    depth: u.Quantity | na.AbstractScalar,
) -> na.AbstractCartesian3dVectorArray:
    """
    The points on the back of a substrate behind points on its surface,
    along the :math:`z` axis of the surface.

    Parameters
    ----------
    front
        Points on the surface, in the coordinates of the surface.
    depth
        The :math:`z` coordinate of the back in the coordinates of the surface,
        as given by :func:`_depth_substrate`.
    """
    return front.replace(z=na.broadcast_to(depth, na.shape(front.z)))


@dataclasses.dataclass(eq=False, repr=False)
class AbstractSurface(
    optika.mixins.DxfWritable,
    optika.mixins.Plottable,
    optika.mixins.Printable,
    optika.mixins.Replaceable,
    optika.mixins.Transformable,
    optika.mixins.Shaped,
    optika.propagators.AbstractLightPropagator,
    Generic[SagT, MaterialT, ApertureT, ApertureMechanicalT, RulingsT],
):
    """
    Interface describing a single optical interface.
    """

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """
        The human-readable name of this surface.
        """

    @property
    @abc.abstractmethod
    def sag(self) -> SagT:
        """
        The sag profile of this surface.
        """

    @property
    @abc.abstractmethod
    def material(self) -> MaterialT:
        """
        The optical material type of this surface.
        """

    @property
    @abc.abstractmethod
    def aperture(self) -> ApertureT:
        """
        The region of this surface which allows light to propagate.
        """

    @property
    @abc.abstractmethod
    def aperture_mechanical(self) -> ApertureMechanicalT:
        """
        The shape of the physical substrate containing this optical surface.
        """

    @property
    @abc.abstractmethod
    def rulings(self) -> RulingsT:
        """
        The optional ruling profile of this surface.
        """

    @property
    @abc.abstractmethod
    def is_field_stop(self) -> bool:
        """
        A flag controlling whether this surface should act as the field stop
        for the system
        """

    @property
    @abc.abstractmethod
    def is_pupil_stop(self) -> bool:
        """
        A flag controlling whether this surface should act as the pupil stop
        for the system
        """

    @property
    def is_stop(self) -> bool:
        """
        If this surface is pupil stop or the field stop, return :obj:`True`.
        """
        return self.is_field_stop or self.is_pupil_stop

    def propagate_rays(
        self,
        rays: optika.rays.RayVectorArray,
        efficiency: bool = True,
        optical_path: bool = False,
    ) -> optika.rays.RayVectorArray:
        r"""
        Refract, reflect, and/or diffract the given rays off of this surface

        Parameters
        ----------
        rays
            A set of input rays that will interact with this surface.
        efficiency
            A boolean flag indicating whether to accumulate the efficiency of
            this surface into
            :attr:`~optika.rays.AbstractRayVectorArray.intensity`.
            If :obj:`False`, the intensity of the result is meaningless, but
            the geometry is unchanged and much cheaper to compute, since the
            efficiency of a multilayer coating usually costs far more than
            the raytrace it belongs to.
        optical_path
            A boolean flag indicating whether to accumulate the optical path
            length to and through this surface into
            :attr:`~optika.rays.AbstractRayVectorArray.optical_path`,
            including the phase of the rulings and the height of the sag
            from :meth:`~optika.sags.AbstractSag.height_phase`.
            If :obj:`False` (the default), the optical path of the result is
            meaningless, but the rest of the result is unchanged and, for
            rulings with a variable spacing, much cheaper to compute.
        """
        sag = self.sag
        material = self.material
        aperture = self.aperture
        rulings = self.rulings
        transformation = self.transformation

        if transformation is not None:
            rays = transformation.inverse(rays)

        rays_1 = sag.propagate_rays(
            rays,
            efficiency=efficiency,
            optical_path=optical_path,
        )

        position_1 = rays_1.position

        normal = sag.normal(position_1)

        rays_incident = rays_1
        if rulings is not None:
            rays_1 = rulings.incident_effective(
                rays=rays_1,
                normal=normal,
            )

        wavelength_1 = rays_1.wavelength
        a = rays_1.direction
        intensity_1 = rays_1.intensity
        n1 = rays_1.index_refraction

        position_2 = position_1
        n2 = material.index_refraction(rays_1)
        r = n1 / n2

        wavelength_2 = wavelength_1 / r

        b = optika.materials.snells_law(
            direction=a,
            index_refraction=n1,
            index_refraction_new=n2,
            is_mirror=material.is_mirror,
            normal=normal,
        )

        if efficiency:
            throughput = material.efficiency(rays_1, normal)
            if rulings is not None:
                throughput = throughput * rulings.efficiency(
                    rays=rays_incident,
                    normal=normal,
                    index_refraction_new=n2,
                    is_mirror=material.is_mirror,
                )
            intensity_2 = intensity_1 * throughput
        else:
            intensity_2 = intensity_1

        attenuation_2 = material.attenuation(rays_1)

        # The phase the rulings add, and the height of the sag that shifts the
        # phase of the light without deflecting it, as a thin phase screen:
        # moving the surface by a height `h` along `z` lengthens the optical
        # path of the incident ray by `n1 h a_z` and shortens that of the
        # outgoing ray by `n2 h b_z`.
        optical_path_2 = rays_incident.optical_path
        if optical_path:
            if rulings is not None:
                optical_path_2 = optical_path_2 + rulings.optical_path(
                    rays=rays_incident,
                    normal=normal,
                )
            height = sag.height_phase(position_1)
            direction_incident = rays_incident.direction
            optical_path_2 = optical_path_2 + height * (
                n1 * direction_incident.z - n2 * b.z
            )

        rays_2 = dataclasses.replace(
            rays_1,
            wavelength=wavelength_2,
            position=position_2,
            direction=b,
            intensity=intensity_2,
            attenuation=attenuation_2,
            index_refraction=n2,
            optical_path=optical_path_2,
        )

        if aperture is not None:
            rays_2 = aperture.clip_rays(rays_2)

        if transformation is not None:
            rays_2 = transformation(rays_2)

        return rays_2

    def plot(
        self,
        ax: None | matplotlib.axes.Axes | na.ScalarArray[npt.NDArray] = None,
        transformation: None | na.transformations.AbstractTransformation = None,
        components: None | tuple[str, ...] = None,
        unit: None | u.UnitBase = None,
        **kwargs,
    ) -> dict[str, na.AbstractScalar]:
        """
        Draw this surface onto the given axes.

        Parameters
        ----------
        ax
            The matplotlib axes to draw onto.
            If :obj:`None`, the current axes is used.
        transformation
            Any extra transformation to apply before drawing.
        components
            Which components of the surface to draw, in the order of the axes
            of the plot.
        unit
            The unit to express every drawn length in.
        kwargs
            Additional keyword arguments passed along to the apertures and the
            substrate.

        Returns
        -------
        A dictionary of the artists drawn, under the keys

        ``aperture``
            the region which admits light, if this surface has one.

        ``aperture_mechanical``
            the outline of the substrate, if this surface has one.

        ``substrate``
            the thickness of the substrate, if the material of this surface
            has one. Itself a dictionary, holding the ``back`` face and either
            the ``wall`` joining it to the front on a 3D axes, or the
            ``edges`` of the substrate on a 2D one.
        """
        sag = self.sag
        material = self.material
        aperture = self.aperture
        aperture_mechanical = self.aperture_mechanical
        transformation_self = self.transformation
        kwargs_plot = self.kwargs_plot

        if transformation is not None:
            if transformation_self is not None:
                transformation = transformation @ transformation_self
        else:
            if transformation_self is not None:
                transformation = transformation_self

        if kwargs_plot is not None:
            kwargs = kwargs | kwargs_plot

        result = dict()

        if aperture is not None:
            result["aperture"] = aperture.plot(
                ax=ax,
                transformation=transformation,
                components=components,
                sag=sag,
                unit=unit,
                **kwargs,
            )

        if aperture_mechanical is not None:
            result["aperture_mechanical"] = aperture_mechanical.plot(
                ax=ax,
                transformation=transformation,
                components=components,
                sag=sag,
                unit=unit,
                **kwargs,
            )

        substrate = getattr(material, "substrate", None)
        if substrate is not None:
            result["substrate"] = self._plot_substrate(
                thickness=substrate.thickness,
                aperture=(
                    aperture_mechanical if aperture_mechanical is not None else aperture
                ),
                sag=sag,
                ax=ax,
                transformation=transformation,
                components=components,
                unit=unit,
                **kwargs,
            )

        return result

    def _plot_substrate(
        self,
        thickness: u.Quantity | na.AbstractScalar,
        aperture: None | optika.apertures.AbstractAperture,
        sag: optika.sags.AbstractSag,
        ax: None | matplotlib.axes.Axes | na.ScalarArray[npt.NDArray] = None,
        transformation: None | na.transformations.AbstractTransformation = None,
        components: None | tuple[str, ...] = None,
        unit: None | u.UnitBase = None,
        **kwargs,
    ) -> dict[str, na.AbstractScalar]:
        """
        Draw the substrate holding this surface, giving it a visible thickness.

        An optic drawn as a bare outline reads as a plane rather than a piece
        of glass. The back of the substrate is drawn flat, a thickness behind
        the vertex, and joined to the front at each vertex of the aperture, so
        the optic reads as a solid seen edge on.

        On a 3D axes the faces are filled, so that the optic is opaque and
        hides whatever lies behind it. Seen flat there is nothing to hide, so
        the substrate is drawn as outlines, which is how a layout drawing
        shows one.
        """
        result = dict()

        if aperture is None:
            return result

        solid = optika.plot.is_3d(ax)

        depth = _depth_substrate(sag, thickness)
        lift = optika.apertures._apertures._lift

        def draw(
            a: na.AbstractCartesian3dVectorArray,
            fill: bool = False,
        ) -> na.AbstractScalar:
            if unit is not None:
                a = a.to(unit)

            if fill and solid:
                # An opaque face is what hides whatever is behind the optic,
                # which is the whole reason for filling it. The face is left
                # blank and the colour asked for is used for the edges, so the
                # solid reads as a drawing rather than a silhouette.
                kwargs_fill = optika.plot.kwargs_filled(kwargs)
                return na.plt.fill(
                    a,
                    ax=ax,
                    axis="wire",
                    transformation=transformation,
                    components=components,
                    **kwargs_fill,
                )

            return na.plt.plot(
                a,
                ax=ax,
                axis="wire",
                transformation=transformation,
                components=components,
                **kwargs,
            )

        # the back of the substrate. The front is left open, so what is seen
        # through it is the inside of the back face, and the apertures drawn on
        # the surface itself stay on top of it.
        back = _behind(lift(sag, aperture.wire().explicit), depth)
        result["back"] = draw(back, fill=True)

        axis = "vertex"

        vertices = getattr(aperture, "vertices", None)
        if vertices is not None:
            # An aperture can be placed within its surface, and `wire` returns
            # points which already account for that while `vertices` returns
            # them as the shape was defined. Without this the wall is built
            # from corners which are not where the faces are.
            if aperture.transformation is not None:
                vertices = aperture.transformation(vertices)
        else:
            # An aperture with no corners, a circle for instance, is walled
            # from the samples along its edge instead, which `wire` gives
            # already placed.
            vertices = aperture.wire().explicit.combine_axes(
                axes=("wire",),
                axis_new=axis,
            )

        front = lift(sag, vertices)
        behind = _behind(front, depth)

        if solid:
            # the wall between the faces, a panel at a time so that each is
            # sorted by depth on its own
            rolled = {
                axis: na.ScalarArray(
                    ndarray=np.roll(np.arange(front.shape[axis]), -1),
                    axes=(axis,),
                )
            }
            panel = np.stack(
                arrays=[front, front[rolled], behind[rolled], behind],
                axis="wire",
            )
            result["wall"] = draw(panel, fill=True)
        else:
            # seen flat there is no wall to speak of, only the edge of the
            # substrate showing at each vertex
            result["edges"] = draw(np.stack([front, behind], axis="wire"))

        return result

    def to_dxf(
        self,
        file: pathlib.Path,
        unit: u.Unit,
        transformation: None | na.transformations.AbstractTransformation = None,
        length_axes: u.Quantity = 10 * u.mm,
    ) -> None:
        """
        Write a drawing of this surface to a DXF file.

        A DXF file cannot represent uncertainty, so if this surface has any
        uncertain parameters, the drawing is of its nominal value.

        The file's header records `unit`, so a CAD program can place the
        drawing at its true size without being told the units.
        The surface is drawn on layers named after it: its clear aperture on
        ``<name>_clear``, its mechanical aperture on ``<name>_mechanical``,
        the back of its substrate on ``<name>_substrate``, and the vertex of
        its sag, with the sag's axes, on ``<name>_vertex``.
        If the surface stands for several, such as the channels of an
        instrument, each is drawn on its own layers, named after its index
        along each logical axis, like ``<name>_channel0_clear``.

        Parameters
        ----------
        file
            The path of the DXF file to write.
        unit
            The length units to use for this file.
        transformation
            An additional transformation to apply to the coordinate system
            before writing to the DXF file.
        length_axes
            The length of the axes drawn at the vertex of the sag.
        """
        self._to_dxf(
            file=file,
            unit=unit,
            transformation=transformation,
            length_axes=length_axes,
        )

    def _write_to_dxf(
        self,
        dxf: ezdxf.layouts.Modelspace,
        unit: u.Unit,
        transformation: None | na.transformations.AbstractTransformation = None,
        layer: None | str = None,
        length_axes: u.Quantity = 10 * u.mm,
        **kwargs,
    ) -> None:

        if self.transformation is not None:
            if transformation is not None:
                transformation = transformation @ self.transformation
            else:
                transformation = self.transformation

        super()._write_to_dxf(
            dxf=dxf,
            unit=unit,
            transformation=transformation,
        )

        if layer is None:
            layer = self.name if isinstance(self.name, str) else "surface"

        # A surface which stands for several, like the channels of an
        # instrument, draws each on its own layers, so that each can be
        # picked out on its own in a CAD program.
        axes = tuple(self.shape)

        def layers(role: str, color: int) -> Callable[[dict[str, int]], str]:
            def result(index: dict[str, int]) -> str:
                name = layer
                for axis in axes:
                    if axis in index:
                        name = f"{name}_{axis}{index[axis]}"
                return optika.mixins._dxf_layer(dxf, f"{name}_{role}", color)

            return result

        aperture = self.aperture
        aperture_mechanical = self.aperture_mechanical
        sag = self.sag

        if aperture is not None:
            aperture._write_to_dxf(
                dxf=dxf,
                unit=unit,
                transformation=transformation,
                sag=sag,
                layer=layers("clear", color=3),
            )

        if aperture_mechanical is not None:
            aperture_mechanical._write_to_dxf(
                dxf=dxf,
                unit=unit,
                transformation=transformation,
                sag=sag,
                layer=layers("mechanical", color=7),
            )

        substrate = getattr(self.material, "substrate", None)
        if substrate is not None:
            self._write_substrate_to_dxf(
                dxf=dxf,
                unit=unit,
                transformation=transformation,
                thickness=substrate.thickness,
                aperture=(
                    aperture_mechanical if aperture_mechanical is not None else aperture
                ),
                layer=layers("substrate", color=8),
            )

        self._write_vertex_to_dxf(
            dxf=dxf,
            unit=unit,
            transformation=transformation,
            length=length_axes,
            layer=layers("vertex", color=6),
        )

    def _write_substrate_to_dxf(
        self,
        dxf: ezdxf.layouts.Modelspace,
        unit: u.Unit,
        transformation: None | na.transformations.AbstractTransformation,
        thickness: u.Quantity | na.AbstractScalar,
        aperture: None | optika.apertures.AbstractAperture,
        layer: Callable[[dict[str, int]], str],
    ) -> None:
        """
        Draw the back of the substrate holding this surface.

        The back is flat, perpendicular to the :math:`z` axis of this surface
        and `thickness` behind the point where the sag crosses it, which is
        how a drawing gives the center thickness of an optic. It is outlined by the aperture moved straight back from
        the surface, and joined to the surface by a line at each vertex of the
        aperture, so that the edge of the substrate can be extruded between
        the two faces in a CAD program.

        An aperture without vertices, such as a circle, is not joined by any
        lines, unlike in :meth:`plot`, which walls it from the samples of its
        edge: a CAD program extrudes its closed outline on its own, and a line
        at each of those samples would only crowd the drawing.

        Parameters
        ----------
        dxf
            The model space of the DXF file.
        unit
            The length unit of the file.
        transformation
            The transformation from the coordinates of this surface to those
            of the file.
        thickness
            The thickness of the substrate at the middle of the part.
        aperture
            The outline of the substrate.
        layer
            The layer of the substrate at each index.
        """
        if aperture is None:
            return

        sag = self.sag
        depth = _depth_substrate(sag, thickness)

        def behind(
            front: na.AbstractCartesian3dVectorArray,
        ) -> na.AbstractCartesian3dVectorArray:
            return _behind(front, depth)

        def place(
            a: na.AbstractCartesian3dVectorArray,
        ) -> na.AbstractCartesian3dVectorArray:
            if transformation is not None:
                a = transformation(a)
            return a

        wire = aperture.wire()
        if not na.unit_normalized(wire).is_equivalent(unit):
            return
        wire = optika.apertures._apertures._lift(sag, wire)

        optika.mixins._dxf_polylines(
            dxf=dxf,
            points=place(behind(wire)),
            axis="wire",
            unit=unit,
            layer=layer,
            close=True,
        )

        vertices = getattr(aperture, "vertices", None)
        if vertices is None:
            return
        if aperture.transformation is not None:
            vertices = aperture.transformation(vertices)

        front = optika.apertures._apertures._lift(sag, vertices)
        edges = np.stack([front, behind(front)], axis="_edge")

        optika.mixins._dxf_polylines(
            dxf=dxf,
            points=place(edges),
            axis="_edge",
            unit=unit,
            layer=layer,
        )

    def _write_vertex_to_dxf(
        self,
        dxf: ezdxf.layouts.Modelspace,
        unit: u.Unit,
        transformation: None | na.transformations.AbstractTransformation,
        length: u.Quantity,
        layer: Callable[[dict[str, int]], str],
    ) -> None:
        """
        Draw the vertex of the sag of this surface and the axes of its
        coordinate system.

        The vertex is drawn as a point, and the :math:`x`, :math:`y`, and
        :math:`z` axes of the sag as lines from it, colored red, green, and
        blue, so that a part can be placed and clocked against the surface in
        a CAD program.

        Parameters
        ----------
        dxf
            The model space of the DXF file.
        unit
            The length unit of the file.
        transformation
            The transformation from the coordinates of this surface to those
            of the file.
        length
            The length of each axis.
        layer
            The layer of the vertex at each index.
        """
        axes = dict(
            x=(na.Cartesian3dVectorArray(length, 0 * length, 0 * length), 1),
            y=(na.Cartesian3dVectorArray(0 * length, length, 0 * length), 3),
            z=(na.Cartesian3dVectorArray(0 * length, 0 * length, length), 5),
        )

        def place(
            a: na.AbstractCartesian3dVectorArray,
        ) -> na.AbstractCartesian3dVectorArray:
            if self.sag.transformation is not None:
                a = self.sag.transformation(a)
            if transformation is not None:
                a = transformation(a)
            return a

        origin = na.Cartesian3dVectorArray() * length.unit
        tips = {component: place(axis) for component, (axis, _) in axes.items()}
        origin = place(origin)

        shape = na.broadcast_shapes(
            origin.shape,
            *[tip.shape for tip in tips.values()],
        )
        origin = origin.broadcast_to(shape)
        tips = {component: tip.broadcast_to(shape) for component, tip in tips.items()}

        def point(a: na.AbstractCartesian3dVectorArray, index: dict) -> tuple:
            a = a[index]
            return tuple(
                float(na.as_named_array(c).ndarray.to_value(unit))
                for c in (a.x, a.y, a.z)
            )

        for index in na.ndindex(shape):
            o = point(origin, index)
            name = layer(index)
            dxf.add_point(o, dxfattribs=dict(layer=name))
            for component, (_, color) in axes.items():
                dxf.add_line(
                    start=o,
                    end=point(tips[component], index),
                    dxfattribs=dict(layer=name, color=color),
                )


@dataclasses.dataclass(eq=False, repr=False)
class Surface(
    AbstractSurface[SagT, MaterialT, ApertureT, ApertureMechanicalT, RulingsT],
):
    """
    Representation of a single optical interface.

    Composition of a sag profile, material type, aperture, and ruling specification (all optional).

    Examples
    --------

    Define a spherical mirror, with a rectangular aperture, :math:`z=50 \\; \\text{mm}` from the origin.

    Reflect a grid of collimated rays off of this mirror and measure their position
    at the origin.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import astropy.visualization
        import named_arrays as na
        import optika

        # define a spherical reflective surface 50 mm from the origin
        mirror = optika.surfaces.Surface(
            sag=optika.sags.SphericalSag(radius=-100 * u.mm),
            material=optika.materials.Mirror(),
            aperture=optika.apertures.RectangularAperture(30 * u.mm),
            transformation=na.transformations.Cartesian3dTranslation(z=50 * u.mm),
        )

        # define a detector surface at the origin to capture the reflected rays
        detector=optika.surfaces.Surface()

        # define a grid of collimated input rays
        rays_input = optika.rays.RayVectorArray(
            position=na.Cartesian3dVectorArray(
                x=na.linspace(-25, 25, axis="pupil_x", num=5) * u.mm,
                y=na.linspace(-25, 25, axis="pupil_y", num=5) * u.mm,
                z=0 * u.mm,
            ),
            direction=na.Cartesian3dVectorArray(0, 0, 1),
        )

        # propagate the rays through the mirror and detector surfaces
        rays_mirror = mirror.propagate_rays(rays_input)
        rays_detector = detector.propagate_rays(rays_mirror)

        # stack the 3 sets of rays into a single object
        # for easier plotting
        rays = [
            rays_input,
            rays_mirror,
            rays_detector,
        ]
        rays = na.stack(rays, axis="surface")

        # plot the rays and surface
        with astropy.visualization.quantity_support():
            fig, ax = plt.subplots()
            ax.set_aspect("equal")
            components_plot = ("z", "y")
            na.plt.plot(rays.position, axis="surface", components=components_plot, color="tab:blue");
            mirror.plot(ax=ax, components=components_plot, color="black");
    """

    name: None | str = None
    """The human-readable name of the surface."""

    sag: SagT = None
    """The sag profile of this surface."""

    material: MaterialT = None
    """The optical material type of this surface."""

    aperture: ApertureT = None
    """The region of this surface which allows light to propagate."""

    aperture_mechanical: ApertureMechanicalT = None
    """The shape of the physical substrate containing this optical surface."""

    rulings: RulingsT = None
    """The optional ruling profile of this surface."""

    is_field_stop: bool = False
    """Whether this surface is the field stop of an optical system."""

    is_pupil_stop: bool = False
    """Whether this surface is the pupil stop of an optical system."""

    transformation: None | na.transformations.AbstractTransformation = None
    """The transformation between system coordinates and this surface."""

    kwargs_plot: None | dict = None
    """Additional keyword arguments to pass to the :meth:`plot` function."""

    def __post_init__(self):
        if self.sag is None:
            self.sag = optika.sags.NoSag()
        if self.material is None:
            self.material = optika.materials.Vacuum()

    @property
    def shape(self) -> dict[str, int]:
        return na.broadcast_shapes(
            optika.shape(self.name),
            optika.shape(self.sag),
            optika.shape(self.material),
            optika.shape(self.aperture),
            optika.shape(self.rulings),
            optika.shape(self.transformation),
        )
