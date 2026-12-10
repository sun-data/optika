"""Mixin classes used throughout this package."""

from __future__ import annotations
from typing import Any, Callable, Self
import abc
import dataclasses
import pathlib
import numpy as np
import numpy.typing as npt
import matplotlib.axes
import astropy.units as u
from astropy.units import imperial
import named_arrays as na
import re
import ezdxf
import ezdxf.enums
import ezdxf.layouts

__all__ = [
    "Shaped",
    "Replaceable",
    "Printable",
    "Plottable",
    "Transformable",
    "Translatable",
    "Pitchable",
    "Yawable",
    "Rollable",
]


@dataclasses.dataclass(repr=False)
class Shaped(abc.ABC):
    """An object with an array shape."""

    @property
    @abc.abstractmethod
    def shape(self) -> dict[str, int]:
        """
        The array shape of this object.
        """


@dataclasses.dataclass(repr=False)
class Replaceable(abc.ABC):
    """
    An object which can be copied with some of its fields changed.

    Examples
    --------
    Move a surface without disturbing the one it was copied from.

    .. jupyter-execute::

        import astropy.units as u
        import named_arrays as na
        import optika

        surface = optika.surfaces.Surface(
            sag=optika.sags.SphericalSag(radius=100 * u.mm),
        )

        moved = surface.replace(
            transformation=na.transformations.Cartesian3dTranslation(
                z=10 * u.mm,
            ),
        )

        moved.transformation, surface.transformation
    """

    # The executed example lives on the class rather than on `replace()`.
    # The class pages in the docs render inherited members, so an example
    # on the method would be executed again, in a fresh kernel, on the page
    # of every class that inherits it.
    def replace(self, /, **changes) -> Self:
        """
        A copy of this object with the given fields replaced.

        A method version of :func:`dataclasses.replace`, matching
        :meth:`named_arrays.AbstractArray.replace`, so that a nested change
        reads the same at every level:

        .. code-block:: python

            system.replace(
                surface=system.surface.replace(
                    sag=system.surface.sag.replace(radius=r),
                ),
            )

        The copy is shallow, as :func:`dataclasses.replace` is: every field
        which is not named is shared with the original, and mutating one
        through the copy is mutating it in both. Take
        :func:`copy.deepcopy` of the result where that matters.

        Parameters
        ----------
        changes
            The fields to overwrite in the copy.
        """
        return dataclasses.replace(self, **changes)


@dataclasses.dataclass(repr=False)
class Printable(abc.ABC):
    """An object that can be printed."""

    @classmethod
    def _val_to_string(
        cls,
        val: Any,
        pre: str,
        tab: str,
        field_str: str,
    ) -> str:
        if isinstance(val, Printable):
            val_str = val.to_string(prefix=f"{pre}{tab}")
        elif isinstance(val, na.AbstractArray):
            val_str = val.to_string(prefix=f"{pre}{tab}")
        elif isinstance(val, np.ndarray):
            val_str = np.array2string(
                a=val,
                separator=", ",
                prefix=field_str,
            )
            if isinstance(val, u.Quantity):
                val_str = f"{val_str} {val.unit}"
        elif isinstance(val, list):
            val_str = "[\n"
            for v in val:
                val_str += f"{pre}{tab}{tab}"
                val_str += cls._val_to_string(
                    val=v,
                    pre=f"{pre}{tab}",
                    tab=tab,
                    field_str=f"{pre}{tab}",
                )
                val_str += ",\n"
            val_str += f"{pre}{tab}]"
        else:
            val_str = repr(val)

        return val_str

    def to_string(
        self,
        prefix: None | str = None,
    ) -> str:
        """
        Public-facing version of the ``__repr__`` method that allows for
        defining a prefix string, which can be used to calculate how much
        whitespace to add to the beginning of each line of the result.

        Parameters
        ----------
        prefix
            an optional string, the length of which is used to calculate how
            much whitespace to add to the result.
        """

        fields = dataclasses.fields(self)

        delim_field = "\n"
        pre = " " * len(prefix) if prefix is not None else ""
        tab = " " * 4

        result_fields = ""
        for i, f in enumerate(fields):
            field_str = f"{pre}{tab}{f.name}="
            val = getattr(self, f.name)
            val_str = self._val_to_string(
                val=val,
                pre=pre,
                tab=tab,
                field_str=field_str,
            )
            field_str += val_str
            field_str += f",{delim_field}"
            result_fields += field_str

        if result_fields:
            result_fields = f"\n{result_fields}{pre}"

        result = f"{self.__class__.__qualname__}({result_fields})"

        return result

    def __repr__(self):
        return self.to_string()


@dataclasses.dataclass(eq=False, repr=False)
class Plottable(abc.ABC):
    """An object that can be plotted."""

    @property
    @abc.abstractmethod
    def kwargs_plot(self) -> None | dict:
        """
        Extra keyword arguments that will be used in the call to
        :func:`named_arrays.plt.plot` within the :meth:`plot` method.
        """

    @abc.abstractmethod
    def plot(
        self,
        ax: None | matplotlib.axes.Axes | na.ScalarArray[npt.NDArray] = None,
        transformation: None | na.transformations.AbstractTransformation = None,
        components: None | tuple[str, ...] = None,
        **kwargs,
    ) -> na.AbstractScalar | dict[str, na.AbstractScalar]:
        """
        Plot the selected components onto the given axes.

        Parameters
        ----------
        ax
            The matplotlib axes to plot onto
        transformation
            Any extra transformations to apply to the coordinate system before
            plotting
        components
            Which 3d components to plot, helpful if plotting in 2d.
        kwargs
            Additional keyword arguments that will be passed along to
            :func:`named_arrays.plt.plot`.

            On a 3D axes a surface is drawn filled rather than as an outline,
            so that it hides whatever lies behind it, and these are passed to
            :func:`named_arrays.plt.fill` instead. The colour asked for becomes
            the edge of the polygon and ``facecolor`` its face.
        """


@dataclasses.dataclass(eq=False, repr=False)
class Transformable(abc.ABC):
    """An object that can be transformed in 3D coordinates."""

    @property
    @abc.abstractmethod
    def transformation(self) -> None | na.transformations.AbstractTransformation:
        """
        the coordinate transformation between the global coordinate system
        and this object's local coordinate system
        """
        return na.transformations.IdentityTransformation()


@dataclasses.dataclass(eq=False, repr=False)
class Translatable(
    Transformable,
):
    """An object that can be translated in 3D coordinates."""

    @property
    @abc.abstractmethod
    def translation(self) -> u.Quantity | na.AbstractScalar | na.AbstractVectorArray:
        """translate the coordinate system"""

    @property
    def transformation(self) -> na.transformations.AbstractTransformation:
        translation = na.asanyarray(self.translation, like=na.Cartesian3dVectorArray())
        return super().transformation @ na.transformations.Translation(translation)


@dataclasses.dataclass(eq=False, repr=False)
class Pitchable(
    Transformable,
):
    """An object that can be pitched."""

    @property
    @abc.abstractmethod
    def pitch(self) -> u.Quantity | na.ScalarLike:
        """pitch angle of this object"""

    @property
    def transformation(self) -> na.transformations.AbstractTransformation:
        return super().transformation @ na.transformations.Cartesian3dRotationX(
            angle=self.pitch
        )


@dataclasses.dataclass(eq=False, repr=False)
class Yawable(
    Transformable,
):
    """An object that can be yawed."""

    @property
    @abc.abstractmethod
    def yaw(self) -> u.Quantity | na.ScalarLike:
        """yaw angle of this object"""

    @property
    def transformation(self) -> na.transformations.AbstractTransformation:
        return super().transformation @ na.transformations.Cartesian3dRotationY(
            angle=self.yaw,
        )


@dataclasses.dataclass(eq=False, repr=False)
class Rollable(
    Transformable,
):
    """An object that can be rolled."""

    @property
    @abc.abstractmethod
    def roll(self) -> u.Quantity | na.ScalarLike:
        """roll angle of this object"""

    @property
    def transformation(self) -> na.transformations.AbstractTransformation:
        return super().transformation @ na.transformations.Cartesian3dRotationZ(
            angle=self.roll
        )


_DXF_UNITS = {
    imperial.inch: ezdxf.enums.InsertUnits.Inches,
    imperial.ft: ezdxf.enums.InsertUnits.Feet,
    imperial.mi: ezdxf.enums.InsertUnits.Miles,
    u.mm: ezdxf.enums.InsertUnits.Millimeters,
    u.cm: ezdxf.enums.InsertUnits.Centimeters,
    u.m: ezdxf.enums.InsertUnits.Meters,
    u.km: ezdxf.enums.InsertUnits.Kilometers,
    imperial.mil: ezdxf.enums.InsertUnits.Mils,
    imperial.yd: ezdxf.enums.InsertUnits.Yards,
    u.AA: ezdxf.enums.InsertUnits.Angstroms,
    u.nm: ezdxf.enums.InsertUnits.Nanometers,
    u.um: ezdxf.enums.InsertUnits.Microns,
    u.dm: ezdxf.enums.InsertUnits.Decimeters,
    u.dam: ezdxf.enums.InsertUnits.Decameters,
    u.hm: ezdxf.enums.InsertUnits.Hectometers,
    u.Gm: ezdxf.enums.InsertUnits.Gigameters,
    u.AU: ezdxf.enums.InsertUnits.AstronomicalUnits,
    u.lyr: ezdxf.enums.InsertUnits.Lightyears,
    u.pc: ezdxf.enums.InsertUnits.Parsecs,
}
"""
The codes of the ``$INSUNITS`` header variable for each length unit.

The codes are those of :class:`ezdxf.enums.InsertUnits`. Only microinches and
the U.S. survey units, which :mod:`astropy.units` does not have, are left
out.
"""


def _dxf_units(unit: u.UnitBase) -> int:
    """
    The ``$INSUNITS`` code of a length unit, so that a CAD program reading the
    file knows its scale instead of asking for it, or 0, meaning unitless, if
    DXF has no code for the unit.
    """
    for key, code in _DXF_UNITS.items():
        if unit == key:
            return int(code)
    return int(ezdxf.enums.InsertUnits.Unitless)


def _dxf_layer(
    dxf: ezdxf.layouts.Modelspace,
    name: str,
    color: int = 7,
) -> str:
    """
    Add a layer to a DXF file if it is not there already, and return its name.

    Characters a DXF layer name cannot hold are replaced with underscores.

    Parameters
    ----------
    dxf
        The model space of the DXF file.
    name
        The name of the layer.
    color
        The AutoCAD color index of the layer, used if it is new.
    """
    name = re.sub(r'[<>/\\":;?*|=`,]', "_", name)
    layers = dxf.doc.layers
    if not layers.has_entry(name):
        layers.add(name, color=color)
    return name


def _dxf_polylines(
    dxf: ezdxf.layouts.Modelspace,
    points: na.AbstractCartesian3dVectorArray,
    axis: str,
    unit: u.UnitBase,
    layer: str | Callable[[dict[str, int]], str],
    close: bool = False,
) -> None:
    """
    Draw a 3D polyline along `axis` for every other index of `points`.

    Parameters
    ----------
    dxf
        The model space of the DXF file.
    points
        The vertices of the polylines.
    axis
        The logical axis along which the vertices of each polyline lie.
    unit
        The length unit of the file.
    layer
        The layer on which to draw the polylines, or a function giving the
        layer of the polyline at each index.
    close
        Whether each polyline is a closed loop.
        If the last vertex repeats the first, as the wire of an aperture
        does, it is dropped, so that the loop is closed by the polyline
        itself rather than by two coincident vertices.
    """
    points = points.broadcasted
    x = na.as_named_array(points.x)
    y = na.as_named_array(points.y)
    z = na.as_named_array(points.z)

    for index in x.ndindex(axis_ignored=axis):
        vertices = np.stack(
            arrays=[
                x[index].ndarray,
                y[index].ndarray,
                z[index].ndarray,
            ],
            axis=~0,
        )
        vertices = vertices.to_value(unit)

        if close and len(vertices) > 2:
            if np.allclose(vertices[0], vertices[~0]):
                vertices = vertices[:~0]

        dxf.add_polyline3d(
            points=vertices,
            close=close,
            dxfattribs=dict(layer=layer if isinstance(layer, str) else layer(index)),
        )


@dataclasses.dataclass(eq=False, repr=False)
class DxfWritable(abc.ABC):

    def to_dxf(
        self,
        file: pathlib.Path,
        unit: u.Unit,
        transformation: None | na.transformations.AbstractTransformation = None,
    ) -> None:
        """
        Write a drawing of this object to a DXF file.

        A DXF file cannot represent uncertainty, so if this object has any
        uncertain parameters, the drawing is of its nominal value.

        The file's header records `unit`, so a CAD program can place the
        drawing at its true size without being told the units.

        Parameters
        ----------
        file
            The path of the DXF file to write.
        unit
            The length units to use for this file.
        transformation
            An additional transformation to apply to the coordinate system
            before writing to the DXF file.
        """
        self._to_dxf(file=file, unit=unit, transformation=transformation)

    def _to_dxf(
        self,
        file: pathlib.Path,
        unit: u.Unit,
        transformation: None | na.transformations.AbstractTransformation = None,
        **kwargs,
    ) -> None:
        """
        Write a drawing of this object to a DXF file, with the options of the
        drawing which only some objects take.

        Each object which takes options declares them in its own
        :meth:`to_dxf`, so that an option it does not take, or a misspelled
        one, is an error rather than being dropped without a word.

        Parameters
        ----------
        file
            The path of the DXF file to write.
        unit
            The length units to use for this file.
        transformation
            An additional transformation to apply to the coordinate system
            before writing to the DXF file.
        kwargs
            The options of the drawing, passed to :meth:`_write_to_dxf`.
        """
        # The nominal value is taken before anything is computed, rather than
        # from the results, so that quantities like the rays of a system are
        # only ever computed for the nominal value.
        nominal = na.nominal(self)

        doc = ezdxf.new(dxfversion="R2010", units=_dxf_units(unit))

        nominal._write_to_dxf(
            dxf=doc.modelspace(),
            unit=unit,
            transformation=na.nominal(transformation),
            **kwargs,
        )

        doc.saveas(file)

    @abc.abstractmethod
    def _write_to_dxf(
        self,
        dxf: ezdxf.layouts.Modelspace,
        unit: u.Unit,
        transformation: None | na.transformations.AbstractTransformation = None,
        **kwargs,
    ) -> None:
        """
        Write a representation of this object to a DXF file.

        Parameters
        ----------
        dxf
            The model space of the open DXF file.
        unit
            The length units to use for this file.
        transformation
            An additional transformation to apply to the coordinate system
            before writing to the DXF file.
        kwargs
            Additional keyword arguments passed to subclass implementations.
        """
