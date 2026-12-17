from __future__ import annotations
from typing import TypeVar, Generic
from collections.abc import Sequence, Callable
import abc
import dataclasses
import numpy as np
import astropy.units as u
import named_arrays as na
import ezdxf.layouts
from .. import mixins

__all__ = [
    "AbstractRayVectorArray",
    "RayVectorArray",
]

IntensityT = TypeVar("IntensityT", bound=na.ScalarLike)
AttenuationT = TypeVar("AttenuationT", bound=na.ScalarLike)
PositionT = TypeVar("PositionT", bound=na.Cartesian3dVectorArray)
DirectionT = TypeVar("DirectionT", bound=na.Cartesian3dVectorArray)
WavelengthT = TypeVar("WavelengthT", bound=na.ScalarLike)
IndexRefractionT = TypeVar("IndexRefractionT", bound=na.ScalarLike)
UnvignettedT = TypeVar("UnvignettedT", bound=na.ScalarLike)
OpticalPathT = TypeVar("OpticalPathT", bound=na.ScalarLike)


@dataclasses.dataclass(eq=False, repr=False)
class AbstractRayVectorArray(
    mixins.DxfWritable,
    na.AbstractSpectralPositionalVectorArray,
):
    """An interface describing an ensemble of lights rays."""

    @property
    @abc.abstractmethod
    def direction(self) -> na.AbstractCartesian3dVectorArray:
        """
        the propagation direction of the ray expressed in
        `direction cosines <https://en.wikipedia.org/wiki/Direction_cosine>`_
        """

    @property
    @abc.abstractmethod
    def intensity(self) -> na.AbstractScalar:
        """
        The radiometric contribution of the light ray.
        """

    @property
    @abc.abstractmethod
    def attenuation(self) -> na.AbstractScalar:
        """
        the current
        `attenuation coefficient <https://en.wikipedia.org/wiki/Absorption_coefficient>`_
        of the medium that the ray is propagating in
        """

    @property
    @abc.abstractmethod
    def index_refraction(self):
        """
        the current index of refraction of the medium that the ray is
        traveling in
        """

    @property
    @abc.abstractmethod
    def unvignetted(self) -> na.AbstractScalar:
        """
        A boolean mask where :obj:`True` indicates the ray makes it all the
        way through the optical system without being blocked by an aperture,
        and :obj:`False` indicates the ray has been blocked by an aperture.
        """

    @property
    @abc.abstractmethod
    def optical_path(self) -> na.AbstractScalar:
        """
        The optical path length the ray has traveled since it left the
        object.

        This is the sum of the geometric length of each segment of the ray
        multiplied by the index of refraction of its medium, plus the phase
        added by any rulings and by the parts of a sag which shift the phase
        of the light without deflecting it, such as the figure error of a
        :class:`optika.sags.FigureErrorSag`, expressed as a length.
        For an object at infinity, it starts at the distance of the ray's
        starting point from the plane through the origin of the object
        perpendicular to the ray, so that the rays of a plane wave start
        in phase.

        The phase of the light at the ray's position is :math:`2 \\pi`
        times this length divided by the vacuum wavelength.

        It is only accumulated by a raytrace which asks for it, such as
        :meth:`optika.systems.SequentialSystem.raytrace` with
        ``optical_path=True``, since it can cost more than the rest of the
        raytrace.
        """

    @property
    def n(self) -> complex | na.AbstractScalar:
        """
        The complex index of refraction of the medium that the ray is
        traveling in.

        The real part is :attr:`index_refraction` and the imaginary part is the
        extinction coefficient, :math:`k = \\alpha \\lambda / 4 \\pi`, computed
        from the :attr:`attenuation` coefficient :math:`\\alpha` and the
        :attr:`wavelength` :math:`\\lambda`.
        """
        return (
            self.index_refraction
            + self.attenuation * self.wavelength / (4 * np.pi) * 1j
        )

    @property
    def type_abstract(self) -> type[na.AbstractArray]:
        return AbstractRayVectorArray

    @property
    def type_explicit(self) -> type[na.AbstractExplicitArray]:
        return RayVectorArray

    @property
    def type_matrix(self) -> type[na.AbstractMatrixArray]:
        raise NotImplementedError

    def volume_cell(self, axis: None | str | Sequence[str]) -> na.AbstractScalar:
        """
        A ray bundle is a scattered collection of rays rather than a
        logically-rectangular grid, so the per-voxel volume is undefined.
        """
        raise NotImplementedError

    @property
    def explicit(self) -> RayVectorArray:
        return super().explicit

    def __array_matmul__(
        self,
        x1: na.ArrayLike,
        x2: na.ArrayLike,
        out: tuple[None | na.AbstractExplicitArray] = (None,),
        **kwargs,
    ) -> na.AbstractExplicitArray | RayVectorArray:
        result = super().__array_matmul__(
            x1=x1,
            x2=x2,
            out=out,
            **kwargs,
        )
        if result is not NotImplemented:
            return result

        if isinstance(x1, AbstractRayVectorArray):
            if isinstance(x2, na.AbstractCartesian3dMatrixArray):
                return dataclasses.replace(
                    x1,
                    position=x1.position @ x2,
                    direction=x1.direction @ x2,
                )
            else:
                return NotImplemented
        elif isinstance(x2, AbstractRayVectorArray):
            if isinstance(x1, na.AbstractCartesian3dMatrixArray):
                return dataclasses.replace(
                    x2,
                    position=x1 @ x2.position,
                    direction=x1 @ x2.direction,
                )
            else:
                return NotImplemented
        else:
            return NotImplemented

    def __array_add__(
        self,
        x1: na.ArrayLike,
        x2: na.ArrayLike,
        out: tuple[None | na.AbstractExplicitArray] = (None,),
        **kwargs,
    ) -> na.AbstractExplicitArray:
        if isinstance(x1, AbstractRayVectorArray):
            if isinstance(x2, na.AbstractCartesian3dVectorArray):
                return dataclasses.replace(
                    x1,
                    position=x1.position + x2,
                )
            else:
                return NotImplemented
        elif isinstance(x2, AbstractRayVectorArray):
            if isinstance(x1, na.AbstractCartesian3dVectorArray):
                return dataclasses.replace(
                    x2,
                    position=x1 + x2.position,
                )
            else:
                return NotImplemented
        else:
            return NotImplemented

    def __array_ufunc__(
        self,
        function: np.ufunc,
        method: str,
        *inputs,
        **kwargs,
    ) -> None | RayVectorArray | tuple[RayVectorArray, ...]:
        result = super().__array_ufunc__(
            function,
            method,
            *inputs,
            **kwargs,
        )
        if result is not NotImplemented:
            return result

        if function is np.add:
            if method == "__call__":
                return self.__array_add__(*inputs, **kwargs)

    def _write_to_dxf(
        self,
        dxf: ezdxf.layouts.Modelspace,
        unit: u.Unit,
        transformation: None | na.transformations.AbstractTransformation = None,
        axis: None | str = None,
        layer: str | Callable[[dict[str, int]], str] = "rays",
        where: None | na.AbstractScalar = None,
        vignetted: bool = False,
        layer_vignetted: str | Callable[[dict[str, int]], str] = "rays_vignetted",
        **kwargs,
    ) -> None:
        """
        Draw the path of each ray which passes the whole system as a
        polyline, and optionally the path of each ray which is stopped on the
        way, up to the surface which stops it.

        Parameters
        ----------
        dxf
            The model space of the open DXF file.
        unit
            The length units to use for this file.
        transformation
            An additional transformation to apply to the rays.
        axis
            The logical axis along which each ray visits the surfaces.
        layer
            The layer to draw on, or a function giving the layer of the ray at
            each index.
        where
            Which of the rays to draw.
            If :obj:`None` (the default), every ray which passes the whole
            system is drawn, and every ray which is stopped if `vignetted`.
        vignetted
            Whether to draw the rays which are stopped on the way through the
            system too, each up to and including where it meets the surface
            which stops it.
        layer_vignetted
            The layer to draw the stopped rays on, or a function giving the
            layer of the stopped ray at each index, like `layer`.
        kwargs
            Unused.
        """

        if axis is None:  # pragma: nocover
            raise ValueError("`axis` cannot be None.")

        super()._write_to_dxf(
            dxf=dxf,
            unit=unit,
            transformation=transformation,
        )

        position = self.position

        if transformation is not None:
            position = transformation(position)

        unvignetted = self.unvignetted
        shape = na.broadcast_shapes(na.shape(position), na.shape(unvignetted))
        if where is not None:
            shape = na.broadcast_shapes(shape, na.shape(where))
        shape_ray = {a: n for a, n in shape.items() if a != axis}
        axes = tuple(shape_ray) + (axis,)
        num_surface = shape[axis]

        # Whether each ray is still going after each surface, so the first
        # surface after which it is not is the surface which stopped it.
        unvignetted = na.as_named_array(unvignetted).broadcast_to(shape)
        unvignetted = np.asarray(unvignetted.ndarray_aligned(axes), dtype=bool)
        unvignetted = unvignetted.reshape(-1, num_surface)
        passes = unvignetted[:, ~0]
        stop = np.argmin(unvignetted, axis=~0)

        if where is None:
            where = True
        where = na.as_named_array(where).broadcast_to(shape_ray).ndarray
        where = np.asarray(where, dtype=bool).reshape(-1)

        vertices = np.stack(
            arrays=[
                na.as_named_array(c).broadcast_to(shape).ndarray_aligned(axes)
                for c in (position.x, position.y, position.z)
            ],
            axis=~0,
        )
        vertices = vertices.to_value(unit).reshape(-1, num_surface, 3)

        # The layer of every ray is looked up from its index, and each
        # distinct layer is added to the file only once. The rays which pass
        # are drawn in red, and the rays which are stopped in gray.
        layers = dict()

        def draw(
            i: int,
            points: np.ndarray,
            layer_i: str | Callable[[dict[str, int]], str],
            color: int,
        ) -> None:
            if isinstance(layer_i, str):
                name = layer_i
            else:
                index = np.unravel_index(i, tuple(shape_ray.values()))
                name = layer_i(dict(zip(shape_ray, (int(j) for j in index))))
            if name not in layers:
                layers[name] = mixins._dxf_layer(dxf, name, color=color)
            dxf.add_polyline3d(
                points=points,
                dxfattribs=dict(layer=layers[name]),
            )

        for i in np.flatnonzero(where & passes):
            draw(i, vertices[i], layer, color=1)

        if vignetted:
            for i in np.flatnonzero(where & ~passes):
                points = vertices[i, : stop[i] + 1]
                points = points[np.isfinite(points).all(~0)]
                if len(points) > 1:
                    draw(i, points, layer_vignetted, color=8)


@dataclasses.dataclass(eq=False, repr=False)
class RayVectorArray(
    AbstractRayVectorArray,
    na.SpectralPositionalVectorArray[WavelengthT, PositionT],
    Generic[
        IntensityT,
        PositionT,
        DirectionT,
        WavelengthT,
        IndexRefractionT,
        UnvignettedT,
    ],
):
    """
    An ensemble of light rays propagating through an optical system.
    """

    direction: DirectionT = 0
    """
    The propagation direction of the light.
    
    Expressed in terms of
    `direction cosines <https://en.wikipedia.org/wiki/Direction_cosine>`_.
    """

    intensity: IntensityT = 1
    """The radiometric contribution of the light ray."""

    attenuation: AttenuationT = 0 / u.mm
    """The attenuation coefficient of the current medium."""

    index_refraction: IndexRefractionT = 1
    """The index of refraction of then current medium."""

    unvignetted: na.AbstractScalar = True
    """
    A boolean mask where :obj:`True` indicates the ray makes it all the
    way through the optical system without being blocked by an aperture,
    and :obj:`False` indicates the ray has been blocked by an aperture.
    """

    optical_path: OpticalPathT = 0 * u.mm
    """
    The optical path length the ray has traveled since it left the object.

    See :attr:`AbstractRayVectorArray.optical_path` for its definition.
    """

    @classmethod
    def from_scalar(
        cls,
        scalar: na.AbstractScalar,
        like: None | na.AbstractExplicitVectorArray = None,
    ) -> RayVectorArray:
        return cls(
            wavelength=scalar,
            position=scalar,
            direction=scalar,
            intensity=scalar,
            attenuation=scalar,
            index_refraction=scalar,
            unvignetted=scalar,
            optical_path=scalar,
        )
