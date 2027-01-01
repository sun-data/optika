from typing import Any
import dataclasses
import types
import unittest.mock
import warnings
import matplotlib.lines
import matplotlib.pyplot as plt
import mpl_toolkits.mplot3d.art3d
import pytest
import ezdxf
import numpy as np
import astropy.units as u
import named_arrays as na
import optika
from optika.sensors._sensors_test import _double_readout, _assert_doubled
from .._tests import test_mixins
from ._systems_test import AbstractTestAbstractSystem

_motion_rigid = na.transformations.compose(
    na.transformations.Cartesian3dTranslation(
        x=7 * u.mm,
        y=-13 * u.mm,
        z=29 * u.mm,
    ),
    na.transformations.compose(
        na.transformations.Cartesian3dRotationZ(23 * u.deg),
        na.transformations.Cartesian3dRotationY(17 * u.deg),
    ),
)
"""
A rigid motion used to describe a system in a different frame.

The angles and distances are deliberately unrounded, so that a frame error
cannot hide behind a symmetry of the system it is applied to, and moderate,
so that no system is carried near the pole of the chart the launch solve
parametrizes a ray direction on.
"""


def _moved_rigidly(
    system: optika.systems.AbstractSequentialSystem,
    motion: na.transformations.AbstractTransformation,
) -> optika.systems.AbstractSequentialSystem:
    """
    Describe `system` in a frame moved by `motion`.

    Every surface moves together, so this is a relabeling of the same
    instrument rather than a different instrument, and every result of the
    system must survive it unchanged.
    :attr:`~optika.systems.AbstractSequentialSystem.transformation` already
    carries onto every surface except the object, so moving the object is all
    that is left to do.
    """
    obj = system.object
    if obj is not None:
        obj = dataclasses.replace(
            obj,
            transformation=na.transformations.compose(motion, obj.transformation),
        )
    return dataclasses.replace(
        system,
        object=obj,
        transformation=na.transformations.compose(motion, system.transformation),
    )


_grid_field_rigid = na.Cartesian2dVectorLinearSpace(
    start=-0.9,
    stop=0.9,
    axis=na.Cartesian2dVectorArray("_rigid_field_x", "_rigid_field_y"),
    num=4,
)
"""
The normalized field grid the rigid-motion tests trace.

It stops short of the edge of the field so that no ray lands exactly on the
boundary of an aperture, where the roundoff a rigid motion introduces would
decide which side of it the ray falls on.
"""

_grid_pupil_rigid = dataclasses.replace(
    _grid_field_rigid,
    axis=na.Cartesian2dVectorArray("_rigid_pupil_x", "_rigid_pupil_y"),
)
"""
The normalized pupil grid the rigid-motion tests trace.

The same grid as :obj:`_grid_field_rigid` on its own pair of axes, so that the
two sweep a four-dimensional grid instead of being broadcast against each
other.
"""


def _support(
    points: na.AbstractCartesian2dVectorArray,
    axis: str | tuple[str, ...],
    where: bool | na.AbstractScalar = True,
) -> na.AbstractScalar:
    """
    How far a set of points reaches along each of a fan of directions.

    This is the support function of the convex hull of the points, and two
    convex polygons with the same support function are the same polygon,
    whatever vertices each is listed with.  So it compares outlines whose
    vertices differ by points along their edges.

    Parameters
    ----------
    points
        The points to reach with.
    axis
        The axes along which the points of a single set vary.
    where
        Which of the points take part.
    """
    angle = na.linspace(0, 360, axis="_direction", num=72, endpoint=False) * u.deg
    direction = na.Cartesian2dVectorArray(np.cos(angle), np.sin(angle))
    reach = points @ direction
    reach = np.where(where, reach, -np.inf * na.unit_normalized(reach))
    return reach.max(axis)


def _sagitta(samples: int) -> float:
    """
    How far the chords between points sampled along the edge of a round stop
    fall short of it, as a fraction of its radius.

    So it is half as large a fraction of the size of an outline across the
    stop, and an outline made from the samples reaches, in every direction,
    to within this fraction of its size of the beam, with a factor of two to
    spare for the system carrying the stops onto other surfaces at different
    scales.

    Parameters
    ----------
    samples
        The number of points along the edge, the first and the last of which
        coincide, as :meth:`~optika.apertures.CircularAperture.wire` samples
        them.
    """
    return 1 - np.cos(np.pi / (samples - 1))


class AbstractTestAbstractSequentialSystem(
    test_mixins.AbstractTestDxfWritable,
    test_mixins.AbstractTestPlottable,
    AbstractTestAbstractSystem,
):
    def test_object(self, a: optika.systems.AbstractSequentialSystem):
        if a.object is not None:
            assert isinstance(a.object, optika.surfaces.AbstractSurface)

    def test_object_is_at_infinity(self, a: optika.systems.AbstractSequentialSystem):
        result = a.object_is_at_infinity
        assert isinstance(result, bool)

    def test_to_dxf_rays(self, a: optika.systems.AbstractSequentialSystem, tmp_path):
        """
        The rays can be left out of a drawing, leaving the surfaces as they
        were.
        """
        with_rays = tmp_path / "with_rays.dxf"
        without_rays = tmp_path / "without_rays.dxf"
        a.to_dxf(with_rays, unit=u.mm)
        a.to_dxf(without_rays, unit=u.mm, rays=False)

        sparse = tmp_path / "sparse.dxf"
        a.to_dxf(sparse, unit=u.mm, rays="sparse")

        with_rays = test_mixins.dxf_entities(with_rays)
        without_rays = test_mixins.dxf_entities(without_rays)
        sparse = test_mixins.dxf_entities(sparse)

        def is_ray(e: tuple) -> bool:
            return e[1] == "rays" or e[1].startswith("rays_")

        rays_all = [e for e in with_rays if is_ray(e)]
        rays_sparse = [e for e in sparse if is_ray(e)]
        assert rays_all
        assert not any(is_ray(e) for e in without_rays)
        assert [e for e in with_rays if not is_ray(e)] == without_rays
        assert [e for e in sparse if not is_ray(e)] == without_rays

        # the sparse rays are a few of the same rays, on the same layers
        assert 0 < len(rays_sparse) < len(rays_all)
        drawn = {(e[1], tuple(e[3])) for e in rays_all}
        assert all((e[1], tuple(e[3])) in drawn for e in rays_sparse)

        # the rays through each index of the system have a layer of their own
        layers = {"rays"}
        for index in na.ndindex(a.shape):
            layers.add("rays" + "".join(f"_{k}{i}" for k, i in index.items()))
        assert {e[1] for e in rays_all} <= layers

        # every surface has its vertex drawn on layers of its own
        layers = {e[1] for e in without_rays if e[0] == "POINT"}
        assert len(layers) == sum(
            max(1, int(np.prod(list(s.shape.values())))) for s in a.surfaces_all
        )

    def test_to_dxf_rays_vignetted(
        self,
        a: optika.systems.AbstractSequentialSystem,
        tmp_path,
    ):
        """
        The rays which are stopped can be drawn too, each up to where it meets
        the surface which stops it, on layers of their own.
        """
        passing = tmp_path / "passing.dxf"
        both = tmp_path / "both.dxf"
        sparse = tmp_path / "sparse.dxf"
        a.to_dxf(passing, unit=u.mm)
        a.to_dxf(both, unit=u.mm, vignetted=True)
        a.to_dxf(sparse, unit=u.mm, rays="sparse", vignetted=True)
        passing = test_mixins.dxf_entities(passing)
        both = test_mixins.dxf_entities(both)
        sparse = test_mixins.dxf_entities(sparse)

        def is_stopped(e: tuple) -> bool:
            return e[1].startswith("rays_vignetted")

        # the rays which pass, and the surfaces, are drawn as they were
        assert [e for e in both if not is_stopped(e)] == passing
        stopped = [e for e in both if is_stopped(e)]

        # the rays which are stopped, worked out from the raytrace
        rays = na.nominal(a).raytrace(efficiency=False).outputs
        axis = a.axis_surface
        shape = na.broadcast_shapes(
            na.shape(rays.position),
            na.shape(rays.unvignetted),
        )
        axes = tuple(k for k in shape if k != axis) + (axis,)
        unvignetted = na.as_named_array(rays.unvignetted).broadcast_to(shape)
        unvignetted = unvignetted.ndarray_aligned(axes).reshape(-1, shape[axis])
        position = rays.position.broadcast_to(shape)
        position = np.stack(
            [
                na.as_named_array(c).ndarray_aligned(axes).to_value(u.mm)
                for c in (position.x, position.y, position.z)
            ],
            axis=~0,
        ).reshape(-1, shape[axis], 3)
        ends = []
        for i in np.flatnonzero(~unvignetted[:, ~0]):
            index_stop = np.argmin(unvignetted[i])
            path = position[i, : index_stop + 1]
            path = path[np.isfinite(path).all(~0)]
            if len(path) > 1:
                ends.append(tuple(path[~0]))

        # each is drawn once, on layers of a color of their own, and ends
        # where it meets the surface which stops it
        assert len(stopped) == len(ends)
        if ends:
            drawn = np.array(sorted(e[3][-2] for e in stopped))
            assert np.allclose(drawn, np.array(sorted(ends)))
            layers = ezdxf.readfile(tmp_path / "both.dxf").layers
            color = {layers.get(e[1]).color for e in stopped}
            color_passing = {
                layers.get(e[1]).color for e in passing if e[1].startswith("rays")
            }
            assert not color & color_passing

        # the sparse drawing picks out a few of the same rays
        drawn = {(e[1], tuple(e[3])) for e in both}
        rays_sparse = [e for e in sparse if e[1].startswith("rays")]
        assert all((e[1], tuple(e[3])) in drawn for e in rays_sparse)
        if stopped:
            assert 0 < sum(is_stopped(e) for e in sparse) < len(stopped)

        # the stopped rays through each index of the system have layers of
        # their own
        layers = set()
        for index in na.ndindex(a.shape):
            name = "".join(f"_{k}{i}" for k, i in index.items())
            layers.add("rays_vignetted" + name)
        assert {e[1] for e in stopped} <= layers

    def test_where_rays_sparse(self, a: optika.systems.AbstractSequentialSystem):
        """
        A few rays are picked at each wavelength and index of the system,
        all of them rays which pass the whole system, so long as any do.
        """
        axis = a.axis_surface
        grid = a.grid_input
        traced = a.raytrace(efficiency=False).outputs
        where = optika.systems._sequential._where_rays_sparse(a, traced)
        passes = na.as_named_array(traced.unvignetted[{axis: ~0}])

        assert not np.any(where & ~passes)

        axes_other = set(na.shape(grid.wavelength)) | set(a.shape)
        axes = [
            ax
            for ax in where.shape
            if ax not in axes_other
            and (ax in na.shape(grid.field) or ax in na.shape(grid.pupil))
        ]
        count = where.sum(axes)
        assert np.all((count > 0) == passes.broadcast_to(where.shape).any(axes))
        # the middle and four edges of the field, and the middle of the
        # beam and eight points around its edge for each
        assert np.all(count <= 5 * 9)

    def test_image_seed(self, a: optika.systems.AbstractSequentialSystem) -> None:
        scene = na.FunctionArray(
            inputs=na.SpectralPositionalVectorArray(
                wavelength=na.linspace(
                    530 * u.nm, 531 * u.nm, axis="wavelength", num=3
                ),
                position=na.Cartesian2dVectorLinearSpace(
                    start=-1,
                    stop=+1,
                    axis=na.Cartesian2dVectorArray("field_x", "field_y"),
                    num=11,
                ),
            ),
            outputs=100 * u.photon / u.cm**2 / u.arcsec**2 / u.s / u.nm,
        )
        # the seed places every ray inside its cell, so the same seed gives
        # the same image and another seed moves the rays
        expected = a.image(scene, noise=False, seed=0).outputs
        assert np.all(a.image(scene, noise=False, seed=0).outputs == expected)
        assert np.any(a.image(scene, noise=False, seed=1).outputs != expected)

    @staticmethod
    def _scene_chunk(
        radiance: u.Quantity = 100 * u.photon / u.cm**2 / u.arcsec**2 / u.s / u.nm,
    ) -> na.FunctionArray:
        """A scene of two wavelength bins and 10 x 10 field cells to cut up."""
        return na.FunctionArray(
            inputs=na.SpectralPositionalVectorArray(
                wavelength=na.linspace(
                    530 * u.nm, 531 * u.nm, axis="wavelength", num=3
                ),
                position=na.Cartesian2dVectorLinearSpace(
                    start=-1,
                    stop=+1,
                    axis=na.Cartesian2dVectorArray("field_x", "field_y"),
                    num=11,
                ),
            ),
            outputs=radiance,
        )

    @pytest.mark.parametrize(
        argnames="chunk_size",
        argvalues=[
            2,
            {"wavelength": 5, "field_x": 10},
            {"field_x": None, "field_y": 100},
        ],
    )
    @pytest.mark.parametrize("integrate", [True, False])
    def test_image_chunk_size_whole(
        self,
        a: optika.systems.AbstractSequentialSystem,
        chunk_size: int | dict,
        integrate: bool,
    ) -> None:
        # a chunk which covers the whole grid draws its rays from the seed
        # itself, so it gives exactly the image of no chunking at all
        scene = self._scene_chunk()
        kwargs = dict(noise=False, integrate=integrate, seed=0)
        result = a.image(scene, chunk_size=chunk_size, **kwargs)
        expected = a.image(scene, **kwargs)
        assert np.all(result.inputs == expected.inputs)
        assert np.all(result.outputs == expected.outputs)

    @pytest.mark.parametrize(
        argnames="chunk_size",
        argvalues=[
            1,
            {"field_x": 3},
            {"pupil_x": 4},
            {"wavelength": 1, "field_x": 2, "field_y": 5},
        ],
    )
    @pytest.mark.parametrize("integrate", [True, False])
    def test_image_chunk_size(
        self,
        a: optika.systems.AbstractSequentialSystem,
        chunk_size: int | dict,
        integrate: bool,
    ) -> None:
        # each chunk draws its own rays, so the image differs from the
        # unchunked one by the sampling noise of the grid, but it has the
        # same coordinates, it is reproducible for a given seed, and it
        # collects the same light to within that noise.  With 10 x 10 pupil
        # cells, the light collected scatters by about half a percent from
        # one seed to the next, where a single pupil cell scatters by several
        scene = self._scene_chunk()
        pupil = na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray("pupil_x", "pupil_y"),
            num=11,
        )
        kwargs = dict(noise=False, integrate=integrate, seed=0, pupil=pupil)
        result = a.image(scene, chunk_size=chunk_size, **kwargs)
        again = a.image(scene, chunk_size=chunk_size, **kwargs)
        expected = a.image(scene, **kwargs)

        assert isinstance(result, na.FunctionArray)
        assert np.all(result.inputs == expected.inputs)
        assert result.outputs.shape == expected.outputs.shape
        assert np.all(result.outputs == again.outputs)

        total = result.outputs.sum()
        total_expected = expected.outputs.sum()
        assert np.isclose(total, total_expected, rtol=0.03)

    @pytest.mark.parametrize("chunk_size", [None, {"field_x": 1}])
    def test_image_chunk_size_read_noise(
        self,
        a: optika.systems.AbstractSequentialSystem,
        chunk_size: None | dict,
    ) -> None:
        # the read noise is added once, to the sum of the chunks, so a dark
        # scene imaged one column of the field at a time has the read noise
        # of one readout, not of one readout per chunk
        read_noise = 10 * u.electron
        sensor = dataclasses.replace(a.sensor, read_noise=read_noise)
        b = dataclasses.replace(a, sensor=sensor)
        scene = self._scene_chunk(0 * u.photon / u.cm**2 / u.arcsec**2 / u.s / u.nm)
        result = b.image(scene, chunk_size=chunk_size)
        std = np.std(result.outputs.ndarray)
        assert np.isclose(std, read_noise, rtol=0.15)

    def test_image_chunk_size_order(
        self,
        a: optika.systems.AbstractSequentialSystem,
    ) -> None:
        # the chunks, and so the seed each one draws from, follow the order of
        # the axes of the grids, not the order of the dictionary
        scene = self._scene_chunk()
        kwargs = dict(noise=False, seed=0)
        result = a.image(scene, chunk_size={"field_x": 5, "field_y": 5}, **kwargs)
        expected = a.image(scene, chunk_size={"field_y": 5, "field_x": 5}, **kwargs)
        assert np.all(result.outputs == expected.outputs)

    def test_image_chunk_size_stops(
        self,
        a: optika.systems.AbstractSequentialSystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # the stops depend only on the wavelength, so they are solved once for
        # each chunk of wavelength, not again for each chunk of the field
        solve = type(a)._stops_and_pupil_fit
        calls = []

        def counted(
            self: optika.systems.AbstractSequentialSystem,
            *args: Any,
            **kwargs: Any,
        ) -> tuple[optika.rays.RayFunctionArray, Any]:
            calls.append(args)
            return solve(self, *args, **kwargs)

        monkeypatch.setattr(type(a), "_stops_and_pupil_fit", counted)
        a.image(
            self._scene_chunk(),
            noise=False,
            seed=0,
            chunk_size={"wavelength": 1, "field_x": 5},
        )
        assert len(calls) == 2

    def test_image_readout(
        self,
        a: optika.systems.AbstractSequentialSystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # the chunks are read out once by the `readout` of the sensor, so a
        # sensor which overrides it changes the image
        scene = self._scene_chunk()
        kwargs = dict(noise=False, seed=0, chunk_size={"wavelength": 1, "field_x": 5})
        expected = a.image(scene, **kwargs)
        _double_readout(monkeypatch, a.sensor)
        result = a.image(scene, **kwargs)
        _assert_doubled(result.outputs, expected.outputs)

    @pytest.mark.parametrize(
        argnames="axis,chunk_size",
        argvalues=[
            ("wavelength", None),
            ("wavelength", 1),
            ("field_x", {"field_x": 5}),
        ],
    )
    def test_image_radiance_vertices(
        self,
        a: optika.systems.AbstractSequentialSystem,
        axis: str,
        chunk_size: None | int | dict,
    ) -> None:
        # a radiance with a value for each vertex of the grid, instead of each
        # cell, is rejected rather than cut to fit the chunks
        scene = self._scene_chunk()
        num = scene.inputs.shape[axis]
        radiance = na.linspace(1, 2, axis=axis, num=num) * scene.outputs
        with pytest.raises(ValueError, match="cells"):
            a.image(scene.replace(outputs=radiance), chunk_size=chunk_size)

    @pytest.mark.parametrize(
        argnames="chunk_size",
        argvalues=[0, -1, 2.0, True, {"field_x": 0}, {"slit": 1}],
    )
    def test_image_chunk_size_invalid(
        self,
        a: optika.systems.AbstractSequentialSystem,
        chunk_size: object,
    ) -> None:
        with pytest.raises(ValueError, match="chunk_size"):
            a.image(self._scene_chunk(), chunk_size=chunk_size)

    def test_image_chunk_size_mapping(
        self,
        a: optika.systems.AbstractSequentialSystem,
    ) -> None:
        # any mapping gives the chunk size along each axis, and a bad size
        # names the axis it was given for
        scene = self._scene_chunk()
        kwargs = dict(noise=False, seed=0)
        chunk_size = types.MappingProxyType({"field_x": 5})
        result = a.image(scene, chunk_size=chunk_size, **kwargs)
        expected = a.image(scene, chunk_size={"field_x": 5}, **kwargs)
        assert np.all(result.outputs == expected.outputs)

        chunk_size = types.MappingProxyType({"field_x": 0})
        with pytest.raises(ValueError, match=r"`chunk_size\['field_x'\]`"):
            a.image(scene, chunk_size=chunk_size)

    def test_image_axis_field_missing(
        self,
        a: optika.systems.AbstractSequentialSystem,
    ) -> None:
        # an axis of the field which the grid does not vary along has no
        # cells to image
        with pytest.raises(ValueError, match="no axis 'field_z'"):
            a.image(self._scene_chunk(), axis_field=("field_x", "field_z"))

    def test_image_physical(
        self,
        a: optika.systems.AbstractSequentialSystem,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # a grid whose field and pupil are both physical needs no stops, so it
        # is imaged without solving them, whether it is chunked or not
        axis_field = na.Cartesian2dVectorArray("field_x", "field_y")
        axis_pupil = na.Cartesian2dVectorArray("pupil_x", "pupil_y")
        field = na.Cartesian2dVectorLinearSpace(
            start=a.field_min,
            stop=a.field_max,
            axis=axis_field,
            num=11,
        )
        pupil = na.Cartesian2dVectorLinearSpace(
            start=a.pupil_min,
            stop=a.pupil_max,
            axis=axis_pupil,
            num=11,
        )
        scene = self._scene_chunk()
        scene = scene.replace(inputs=scene.inputs.replace(position=field))

        solve = unittest.mock.Mock(
            side_effect=AssertionError("the stops were solved for a physical grid"),
        )
        monkeypatch.setattr(type(a), "_stops_and_pupil_fit", solve)

        kwargs = dict(noise=False, seed=0, pupil=pupil)
        expected = a.image(scene, **kwargs)
        whole = a.image(scene, chunk_size={"field_x": 10}, **kwargs)
        chunked = a.image(scene, chunk_size={"field_x": 5}, **kwargs)

        assert np.sum(expected.outputs) > 0 * u.electron
        assert np.all(whole.outputs == expected.outputs)
        assert np.all(chunked.inputs == expected.inputs)
        assert chunked.outputs.shape == expected.outputs.shape
        solve.assert_not_called()

    def test_surfaces(self, a: optika.systems.AbstractSequentialSystem):
        for surface in a.surfaces:
            assert isinstance(surface, optika.surfaces.AbstractSurface)

    def test_sensor(self, a: optika.systems.AbstractSequentialSystem):
        if a.sensor is not None:
            assert isinstance(a.sensor, optika.sensors.AbstractImagingSensor)

    def test_axis_surface(self, a: optika.systems.AbstractSequentialSystem):
        assert isinstance(a.axis_surface, str)

    def test_surfaces_all(self, a: optika.systems.AbstractSequentialSystem):
        for surface in a.surfaces_all:
            assert isinstance(surface, optika.surfaces.AbstractSurface)

    def test_grid_input(self, a: optika.systems.AbstractSequentialSystem):
        assert isinstance(a.grid_input, optika.vectors.ObjectVectorArray)

    def test_axis_wavelength(self, a: optika.systems.AbstractSequentialSystem):
        result = a.axis_wavelength
        if result is not None:
            assert isinstance(result, str)

    def test_axis_field(self, a: optika.systems.AbstractSequentialSystem):
        result = a.axis_field
        if result is not None:
            assert len(result) == 2
            for axis in result:
                assert isinstance(axis, str)

    def test_axis_pupil(self, a: optika.systems.AbstractSequentialSystem):
        result = a.axis_pupil
        if result is not None:
            assert len(result) == 2
            for axis in result:
                assert isinstance(axis, str)

    def test_axis_wavelength_(self, a: optika.systems.AbstractSequentialSystem):
        result = a.axis_wavelength_
        assert isinstance(result, tuple)
        assert len(result) <= 1
        for axis in result:
            assert isinstance(axis, str)
            assert axis in a.grid_input.wavelength.shape
        if a.axis_wavelength is not None:
            assert result == (a.axis_wavelength,)

    def test_axis_field_(self, a: optika.systems.AbstractSequentialSystem):
        result = a.axis_field_
        assert len(result) == 2
        for axis in result:
            assert isinstance(axis, str)
            assert axis in a.grid_input.field.shape
        if a.axis_field is not None:
            assert result == a.axis_field
        assert not set(result) & set(a.axis_wavelength_)

    def test_axis_pupil_(self, a: optika.systems.AbstractSequentialSystem):
        result = a.axis_pupil_
        assert len(result) == 2
        for axis in result:
            assert isinstance(axis, str)
            assert axis in a.grid_input.pupil.shape
        if a.axis_pupil is not None:
            assert result == a.axis_pupil
        assert not set(result) & set(a.axis_wavelength_)
        assert not set(result) & set(a.axis_field_)

    def test_index_field_stop(self, a: optika.systems.AbstractSequentialSystem):
        assert isinstance(a.index_field_stop, int)
        assert a.surfaces_all[a.index_field_stop].is_field_stop

    def test_index_pupil_stop(self, a: optika.systems.AbstractSequentialSystem):
        assert isinstance(a.index_pupil_stop, int)
        assert a.surfaces_all[a.index_pupil_stop].is_pupil_stop

    def test_field_stop(self, a: optika.systems.AbstractSequentialSystem):
        assert a.field_stop.is_field_stop

    def test_pupil_stop(self, a: optika.systems.AbstractSequentialSystem):
        assert a.pupil_stop.is_pupil_stop

    def test_rayfunction_stops(self, a: optika.systems.AbstractSequentialSystem):
        result = a.rayfunction_stops
        assert isinstance(result, optika.rays.RayFunctionArray)
        assert isinstance(result.inputs, optika.vectors.ObjectVectorArray)
        assert isinstance(result.outputs, optika.rays.RayVectorArray)
        assert result.ndim >= 2

    def test_axis_stops(self, a: optika.systems.AbstractSequentialSystem):
        result = a.axis_stops
        assert result == (a.axis_field_stop, a.axis_pupil_stop)

        # the axes a caller has to name to reduce either outline
        assert set(result).issubset(na.shape(a.field_boundary))
        assert set(result).issubset(na.shape(a.pupil_boundary))

    def test_field_boundary(self, a: optika.systems.AbstractSequentialSystem):
        result = a.field_boundary
        assert isinstance(result, na.AbstractCartesian2dVectorArray)

        # the outline of the field, along the edge of each stop
        assert set(a.axis_stops).issubset(na.shape(result))

        if a.object_is_at_infinity:
            assert na.unit(result).is_equivalent(u.deg)
        else:
            assert na.unit(result).is_equivalent(u.m)

    def test_pupil_boundary(self, a: optika.systems.AbstractSequentialSystem):
        result = a.pupil_boundary
        assert isinstance(result, na.AbstractCartesian2dVectorArray)
        assert set(a.axis_stops).issubset(na.shape(result))

        if a.object_is_at_infinity:
            assert na.unit(result).is_equivalent(u.m)
        else:
            assert na.unit(result).is_equivalent(u.deg)

    def test_field_min(self, a: optika.systems.AbstractSequentialSystem):
        result = a.field_min
        assert isinstance(result, na.AbstractCartesian2dVectorArray)

        # the corner of the field is a reduction of its outline
        assert np.all(result == a.field_boundary.min(a.axis_stops))

        if a.object_is_at_infinity:
            assert na.unit(result).is_equivalent(u.deg)
        else:
            assert na.unit(result).is_equivalent(u.m)

    def test_field_max(self, a: optika.systems.AbstractSequentialSystem):
        result = a.field_max
        assert isinstance(result, na.AbstractCartesian2dVectorArray)
        assert np.all(result > a.field_min)
        if a.object_is_at_infinity:
            assert na.unit(result).is_equivalent(u.deg)
        else:
            assert na.unit(result).is_equivalent(u.m)

    def test_pupil_min(self, a: optika.systems.AbstractSequentialSystem):
        result = a.pupil_min
        assert isinstance(result, na.AbstractCartesian2dVectorArray)
        if a.object_is_at_infinity:
            assert na.unit(result).is_equivalent(u.m)
        else:
            assert na.unit(result).is_equivalent(u.deg)

    def test_pupil_max(self, a: optika.systems.AbstractSequentialSystem):
        result = a.pupil_max
        assert isinstance(result, na.AbstractCartesian2dVectorArray)
        assert np.all(result > a.pupil_min)
        if a.object_is_at_infinity:
            assert na.unit(result).is_equivalent(u.m)
        else:
            assert na.unit(result).is_equivalent(u.deg)

    @pytest.mark.parametrize(
        argnames="wavelength,field,pupil",
        argvalues=[
            (
                None,
                None,
                None,
            ),
            (
                500 * u.nm,
                na.Cartesian2dVectorLinearSpace(
                    start=-1,
                    stop=1,
                    axis=na.Cartesian2dVectorArray("x", "y"),
                    num=11,
                ),
                na.Cartesian2dVectorLinearSpace(
                    start=-1,
                    stop=1,
                    axis=na.Cartesian2dVectorArray("x", "y"),
                    num=11,
                ),
            ),
        ],
    )
    @pytest.mark.parametrize("accumulate", [True, False])
    def test_raytrace(
        self,
        a: optika.systems.AbstractSequentialSystem,
        wavelength: None | u.Quantity | na.AbstractScalar,
        field: None | na.AbstractCartesian2dVectorArray,
        pupil: None | na.AbstractCartesian2dVectorArray,
        accumulate: bool,
    ):
        raytrace = a.raytrace(
            wavelength=wavelength,
            field=field,
            pupil=pupil,
            accumulate=accumulate,
        )
        assert isinstance(raytrace, optika.rays.RayFunctionArray)
        assert isinstance(raytrace.inputs, optika.vectors.ObjectVectorArray)
        assert isinstance(raytrace.outputs, optika.rays.RayVectorArray)
        if accumulate:
            assert a.axis_surface in raytrace.shape

    def test_rayfunction_is_invariant_under_a_rigid_motion(
        self,
        a: optika.systems.AbstractSequentialSystem,
    ):
        """
        Moving every surface of a system together describes the same
        instrument in a different frame, so :meth:`rayfunction` must return
        what it did before.

        Specifically: the field and the pupil it was traced at, the position
        and the direction of every ray, and which rays were vignetted. Each is
        measured in a frame the system carries with it, the first two in the
        frame of the object and the rays in the frame of the sensor, so any of
        them measured in the global frame instead moves with the motion, and
        any solve anchored to the global frame finds a different answer. That
        exercises every frame the system works in at once.

        It is an invariance rather than a system built at an angle on purpose,
        since tilting one surface of a system changes the instrument and can
        quietly stop any light reaching the sensor, which no amount of broken
        frame handling would then make worse.

        What this does not cover: :meth:`raytrace`, whose output is global and
        so moves with the motion rather than staying put, though it is pinned
        indirectly, since the sensor frame these rays are in is the moved
        sensor's; and the three models fit from these rays, which
        :func:`test_models_are_invariant_under_a_rigid_motion` takes.
        """
        b = _moved_rigidly(a, _motion_rigid)

        kwargs = dict(
            field=_grid_field_rigid,
            pupil=_grid_pupil_rigid,
        )
        expected = a.rayfunction(**kwargs)
        result = b.rayfunction(**kwargs)

        # the field and the pupil are denormalized against the stops, which
        # the system solves for in the frame of its object surface, and the
        # rays are measured in the frame of the sensor
        for r, e in [
            (result.inputs.field, expected.inputs.field),
            (result.inputs.pupil, expected.inputs.pupil),
            (result.outputs.position, expected.outputs.position),
            (result.outputs.direction, expected.outputs.direction),
        ]:
            error = (r - e).length.max()
            assert error < 1e-6 * e.length.max()

        # no ray sits on the edge of an aperture, so the motion cannot move
        # one across it and every ray must be vignetted exactly as before
        assert np.all(result.outputs.unvignetted == expected.outputs.unvignetted)

    @pytest.mark.parametrize(
        argnames="wavelength,field,pupil",
        argvalues=[
            (
                None,
                None,
                None,
            ),
            (
                500 * u.nm,
                na.Cartesian2dVectorLinearSpace(
                    start=-1,
                    stop=1,
                    axis=na.Cartesian2dVectorArray("x", "y"),
                    num=11,
                ),
                na.Cartesian2dVectorLinearSpace(
                    start=-1,
                    stop=1,
                    axis=na.Cartesian2dVectorArray("x", "y"),
                    num=11,
                ),
            ),
        ],
    )
    def test_rayfunction(
        self,
        a: optika.systems.AbstractSequentialSystem,
        wavelength: None | u.Quantity | na.AbstractScalar,
        field: None | na.AbstractCartesian2dVectorArray,
        pupil: None | na.AbstractCartesian2dVectorArray,
    ):
        raytrace = a.rayfunction(
            wavelength=wavelength,
            field=field,
            pupil=pupil,
        )
        assert isinstance(raytrace, optika.rays.RayFunctionArray)
        assert isinstance(raytrace.inputs, optika.vectors.ObjectVectorArray)
        assert isinstance(raytrace.outputs, optika.rays.RayVectorArray)
        assert a.axis_surface not in raytrace.shape

    def test_rayfunction_efficiency(
        self,
        a: optika.systems.AbstractSequentialSystem,
    ):
        """
        Skipping the efficiency of each surface leaves the geometry of the
        rays untouched.
        """
        expected = a.rayfunction()
        result = a.rayfunction(efficiency=False)

        assert np.all(result.outputs.position == expected.outputs.position)
        assert np.all(result.outputs.direction == expected.outputs.direction)
        assert np.all(result.outputs.unvignetted == expected.outputs.unvignetted)

    def test_rayfunction_default(self, a: optika.systems.AbstractSequentialSystem):
        rayfunction = a.rayfunction_default
        assert isinstance(rayfunction, optika.rays.RayFunctionArray)
        assert isinstance(rayfunction.inputs, optika.vectors.ObjectVectorArray)
        assert isinstance(rayfunction.outputs, optika.rays.RayVectorArray)
        assert a.axis_surface not in rayfunction.shape

    @pytest.mark.parametrize(
        argnames="wavelength,field,pupil",
        argvalues=[
            (
                None,
                None,
                None,
            ),
            (
                na.linspace(500, 600, axis="wavelength", num=3) * u.nm,
                na.Cartesian2dVectorLinearSpace(
                    start=-1,
                    stop=1,
                    axis=na.Cartesian2dVectorArray("field_x", "field_y"),
                    num=5,
                ),
                na.Cartesian2dVectorLinearSpace(
                    start=-1,
                    stop=1,
                    axis=na.Cartesian2dVectorArray("pupil_x", "pupil_y"),
                    num=5,
                ),
            ),
        ],
    )
    @pytest.mark.parametrize("degree", [1, 2])
    def test_distortion(
        self,
        a: optika.systems.AbstractSequentialSystem,
        wavelength: None | u.Quantity | na.AbstractScalar,
        field: None | na.AbstractCartesian2dVectorArray,
        pupil: None | na.AbstractCartesian2dVectorArray,
        degree: int,
    ):
        if wavelength is None and not a.axis_wavelength_:
            with pytest.raises(ValueError):
                a.distortion(
                    wavelength=wavelength,
                    field=field,
                    pupil=pupil,
                    degree=degree,
                )
            return
        result = a.distortion(
            wavelength=wavelength,
            field=field,
            pupil=pupil,
            degree=degree,
        )
        assert isinstance(result, optika.distortion.PolynomialDistortionModel)
        assert result.degree == degree

    @pytest.mark.parametrize(
        argnames="wavelength,field,pupil",
        argvalues=[
            (
                None,
                None,
                None,
            ),
            (
                na.linspace(500, 600, axis="wavelength", num=3) * u.nm,
                na.Cartesian2dVectorLinearSpace(
                    start=-1,
                    stop=1,
                    axis=na.Cartesian2dVectorArray("field_x", "field_y"),
                    num=5,
                ),
                na.Cartesian2dVectorLinearSpace(
                    start=-1,
                    stop=1,
                    axis=na.Cartesian2dVectorArray("pupil_x", "pupil_y"),
                    num=5,
                ),
            ),
        ],
    )
    @pytest.mark.parametrize("degree", [1, 2])
    def test_vignetting(
        self,
        a: optika.systems.AbstractSequentialSystem,
        wavelength: None | u.Quantity | na.AbstractScalar,
        field: None | na.AbstractCartesian2dVectorArray,
        pupil: None | na.AbstractCartesian2dVectorArray,
        degree: int,
    ):
        if wavelength is None and not a.axis_wavelength_:
            with pytest.raises(ValueError):
                a.vignetting(
                    wavelength=wavelength,
                    field=field,
                    pupil=pupil,
                    degree=degree,
                )
            return
        result = a.vignetting(
            wavelength=wavelength,
            field=field,
            pupil=pupil,
            degree=degree,
        )
        assert isinstance(result, optika.radiometry.PolynomialVignettingModel)
        assert result.degree == degree
        assert np.all(result.illumination >= 0)
        # normalized over the field positions inside the half-light outline
        # of the field of view which pass any light, whether or not it lands
        # on the sensor, or over the ones it was fit over at a wavelength
        # where the grid put none inside it.  With the field stop and the
        # sensor open, a field position passes light exactly where its
        # illumination is above zero.
        polygon = a.field_stop_polygon(wavelength)
        sample = result.coordinates_sample.position
        inside = (result.illumination > 0) & polygon(
            na.Cartesian3dVectorArray(x=sample.x, y=sample.y, z=0 * sample.x)
        )
        inside = np.where(inside.any(result.axis_field), inside, result.where)
        mean = np.mean(
            result.illumination,
            axis=result.axis_field,
            where=inside,
        )
        assert np.allclose(mean, 1)

    @pytest.mark.parametrize(
        argnames="wavelength,field,pupil",
        argvalues=[
            (
                None,
                None,
                None,
            ),
            (
                na.linspace(500, 600, axis="wavelength", num=3) * u.nm,
                na.Cartesian2dVectorLinearSpace(
                    start=-1,
                    stop=1,
                    axis=na.Cartesian2dVectorArray("field_x", "field_y"),
                    num=5,
                ),
                na.Cartesian2dVectorLinearSpace(
                    start=-1,
                    stop=1,
                    axis=na.Cartesian2dVectorArray("pupil_x", "pupil_y"),
                    num=5,
                ),
            ),
        ],
    )
    def test_area_effective(
        self,
        a: optika.systems.AbstractSequentialSystem,
        wavelength: None | u.Quantity | na.AbstractScalar,
        field: None | na.AbstractCartesian2dVectorArray,
        pupil: None | na.AbstractCartesian2dVectorArray,
    ):
        if wavelength is None and not a.axis_wavelength_:
            with pytest.raises(ValueError):
                a.area_effective(
                    wavelength=wavelength,
                    field=field,
                    pupil=pupil,
                )
            return
        result = a.area_effective(
            wavelength=wavelength,
            field=field,
            pupil=pupil,
        )
        assert isinstance(result, optika.radiometry.InterpolatedEffectiveAreaModel)
        if a.object_is_at_infinity:
            assert na.unit(result.area).is_equivalent(u.cm**2)
        else:
            assert na.unit(result.area).is_equivalent(u.deg**2)
        assert np.all(result.area >= 0)

    @pytest.mark.parametrize(
        argnames="wavelength,field,pupil",
        argvalues=[
            (
                None,
                None,
                None,
            ),
            (
                na.linspace(500, 600, axis="wavelength", num=3) * u.nm,
                na.Cartesian2dVectorLinearSpace(
                    start=-1,
                    stop=1,
                    axis=na.Cartesian2dVectorArray("field_x", "field_y"),
                    num=5,
                ),
                na.Cartesian2dVectorLinearSpace(
                    start=-1,
                    stop=1,
                    axis=na.Cartesian2dVectorArray("pupil_x", "pupil_y"),
                    num=5,
                ),
            ),
        ],
    )
    def test_linearize(
        self,
        a: optika.systems.AbstractSequentialSystem,
        wavelength: None | u.Quantity | na.AbstractScalar,
        field: None | na.AbstractCartesian2dVectorArray,
        pupil: None | na.AbstractCartesian2dVectorArray,
    ):
        if wavelength is None and not a.axis_wavelength_:
            with pytest.raises(ValueError):
                a.linearize(wavelength=wavelength, field=field, pupil=pupil)
            return
        result = a.linearize(wavelength=wavelength, field=field, pupil=pupil)
        assert isinstance(result, optika.systems.LinearSystem)
        assert isinstance(result.distortion, optika.distortion.AbstractDistortionModel)
        assert isinstance(result.vignetting, optika.radiometry.AbstractVignettingModel)
        assert isinstance(
            result.area_effective, optika.radiometry.AbstractEffectiveAreaModel
        )
        assert result.sensor is a.sensor
        assert isinstance(
            result.field_stop,
            optika.radiometry.PolynomialFieldStopModel,
        )

        # `direction` has to be a scalar.  `expose` indexes it by the cell
        # centers of the *scene's* wavelength grid, which is unrelated to the
        # grid linearized here, so an array would either fail to broadcast or
        # silently pair up wavelengths which are not the same.
        assert na.shape(result.direction) == {}

    def test_field_stop_polygon(self, a: optika.systems.AbstractSequentialSystem):
        result = a.field_stop_polygon()
        assert isinstance(result, optika.apertures.PolygonalAperture)
        assert "vertex" in na.shape(result.vertices)
        assert a.axis_field_stop not in na.shape(result.vertices)
        assert a.axis_pupil_stop not in na.shape(result.vertices)

        # the half-light outline: each vertex is the average of the stop
        # rays through one point on the edge of the field stop
        # the wire of the pupil stop closes on itself, so its last sample
        # repeats its first; in polar coordinates the stops are solved from
        # the outer ring of the pupil stop and then its inner ring, and only
        # the outer ring is averaged over
        boundary = a.field_boundary
        if a.coordinates_pupil == "polar":
            num = boundary.shape[a.axis_pupil_stop] // 2
            boundary = boundary[{a.axis_pupil_stop: slice(None, num)}]
        chief = boundary[{a.axis_pupil_stop: slice(None, -1)}].mean(a.axis_pupil_stop)
        chief = na.Cartesian2dVectorArray(
            x=chief.x.combine_axes(axes=(a.axis_field_stop,), axis_new="vertex"),
            y=chief.y.combine_axes(axes=(a.axis_field_stop,), axis_new="vertex"),
        )
        assert np.allclose(
            na.value(result.vertices.x).ndarray,
            na.value(chief.x).ndarray_aligned(result.vertices.x.axes),
        )

    def test_plate_scale(self, a: optika.systems.AbstractSequentialSystem) -> None:
        result = a.plate_scale()
        assert isinstance(result, na.Cartesian2dVectorArray)

        # in field coordinates per pixel
        unit = na.unit_normalized(a.field_boundary.x) / u.pix
        assert na.unit_normalized(result.x).is_equivalent(unit)
        assert na.unit_normalized(result.y).is_equivalent(unit)

        # Only the field is averaged over, so the result has the axes of the
        # wavelengths and of the system, and none of its own.
        shape = na.broadcast_shapes(na.shape(a.grid_input.wavelength), a.shape)
        assert na.shape(result) == shape

        assert np.all(na.value(result.x) > 0)
        assert np.all(na.value(result.y) > 0)

    def test_radius_spot(self, a: optika.systems.AbstractSequentialSystem) -> None:
        result = a.radius_spot()
        assert isinstance(result, na.AbstractScalar)

        # in the units of position on the sensor
        assert na.unit_normalized(result).is_equivalent(u.mm)

        # Each spot is measured over the pupil, so the result has the axes of
        # the wavelengths, the field, and the system, and none of the pupil.
        shape = na.broadcast_shapes(
            na.shape(a.grid_input.wavelength),
            na.shape(a.grid_input.field),
            a.shape,
        )
        assert na.shape(result) == shape

        # a radius, or NaN where a spot is wholly vignetted or off the sensor,
        # which not every spot of the grid is
        value = na.value(result)
        assert np.all((value >= 0) | np.isnan(value))
        assert np.any(np.isfinite(value))

    def test_beam_footprint(self, a: optika.systems.AbstractSequentialSystem) -> None:
        rays = a.raytrace(efficiency=False).outputs
        unvignetted = rays.unvignetted[{a.axis_surface: ~0}]
        for index, surface in enumerate(a.surfaces_all):
            result = a.beam_footprint(
                index=index,
                samples_field_stop=21,
                samples_pupil_stop=21,
            )
            assert isinstance(result, optika.apertures.PolygonalAperture)
            vertices = result.vertices
            assert "vertex" in na.shape(vertices)
            assert not set(a.axis_stops) & set(na.shape(vertices))

            # Light reaches every surface of each of these systems, even the
            # one whose stops do not bound its beam, so every outline is a
            # number.
            size = np.maximum(vertices.x.ptp("vertex"), vertices.y.ptp("vertex"))
            assert np.all(np.isfinite(size))

            # Every ray of the default grid which reaches the end of the
            # system crosses the surface inside the outline, which is made
            # from them as well as from the rays along the edges of the stops.
            position = rays.position[{a.axis_surface: index}]
            if surface.transformation is not None:
                position = surface.transformation.inverse(position)
            reach = _support(
                points=position.xy,
                axis=a.axis_field_ + a.axis_pupil_,
                where=unvignetted,
            )
            reach_outline = _support(vertices.xy, axis="vertex")
            assert np.all(reach <= reach_outline + 1e-6 * size)

    def test_linearize_field_stop(self, a: optika.systems.AbstractSequentialSystem):
        if not a.axis_wavelength_:
            pytest.skip("linearizing needs a wavelength grid with its own axis")
        result = a.linearize()
        assert isinstance(
            result.field_stop,
            optika.radiometry.PolynomialFieldStopModel,
        )
        # the center of the field is inside the stop at every wavelength, and
        # the outline lands on the sensor at every wavelength
        wavelength = a.grid_input.wavelength
        center = a.field_boundary.mean(a.axis_stops)
        inside = result.field_stop(
            na.SpectralPositionalVectorArray(wavelength, center),
        )
        assert np.all(na.value(inside).ndarray)
        footprint = result.footprint(wavelength)
        assert isinstance(footprint, na.AbstractCartesian2dVectorArray)
        assert "wire" in na.shape(footprint)
        assert np.all(np.isfinite(na.value(footprint.x).ndarray))
        # without a stop there is nothing to outline
        without = a.linearize(field_stop=False)
        assert without.field_stop is None
        with pytest.raises(ValueError):
            without.footprint(wavelength)

    def test_spot_diagram(self, a: optika.systems.AbstractSequentialSystem):
        fig, axs = a.spot_diagram()
        assert isinstance(fig, plt.Figure)

        for ax in axs.ndarray.flat:
            assert isinstance(ax, plt.Axes)
            assert ax.has_data()

        plt.close(fig)

    @pytest.mark.parametrize("seed", [None, 0])
    def test_rayfunction_from_pupil_vertices(
        self,
        a: optika.systems.AbstractSequentialSystem,
        seed: None | int,
    ) -> None:
        pupil = _grid_vertices("vertex", num=5)
        axis_pupil = ("vertex_x", "vertex_y")

        result = a.rayfunction_from_pupil_vertices(pupil=pupil, seed=seed)
        assert isinstance(result, optika.rays.RayFunctionArray)

        # one ray for each cell of the pupil grid, at every wavelength and
        # field position
        shape = na.broadcast_shapes(
            a.shape,
            na.shape(a.grid_input.wavelength),
            na.shape(a.grid_input.field),
            {axis: 5 for axis in axis_pupil},
        )
        assert result.shape == shape

        # each ray carries the area of its pupil cell
        area = a.rayfunction_from_pupil_vertices(
            pupil=pupil,
            seed=seed,
            efficiency=False,
        ).outputs.intensity
        # of the aperture if the object is at infinity, and otherwise of the
        # cone of directions it stands for
        unit = u.mm**2 if a.object_is_at_infinity else u.deg**2
        assert na.unit_normalized(area).is_equivalent(unit)
        assert np.all(na.value(area) > 0)

        # which the throughput of the system can only take away from
        intensity = result.outputs.intensity
        assert np.all(na.value(intensity) <= na.value(area))


_objects = [
    None,
    optika.surfaces.Surface(),
    optika.surfaces.Surface(
        aperture=optika.apertures.CircularAperture(10 * u.mm),
    ),
    optika.surfaces.Surface(
        aperture=optika.apertures.CircularAperture(0.1),
    ),
]

_transformations = [
    None,
    None,
    na.transformations.Cartesian3dTranslation(x=1 * u.mm),
    na.transformations.Cartesian3dRotationZ(23 * u.deg),
]

_surfaces = [
    optika.surfaces.Surface(
        name="mirror",
        sag=optika.sags.SphericalSag(-200 * u.mm),
        material=optika.materials.Mirror(),
        aperture=optika.apertures.CircularAperture(20 * u.mm),
        is_pupil_stop=True,
        transformation=na.transformations.Cartesian3dTranslation(z=100 * u.mm),
    ),
]

_sensor = optika.sensors.ImagingSensor(
    name="sensor",
    width_pixel=15 * u.um,
    axis_pixel=na.Cartesian2dVectorArray("detector_x", "detector_y"),
    timedelta_exposure=1 * u.s,
    num_pixel=na.Cartesian2dVectorArray(128, 128),
    transformation=na.transformations.Cartesian3dTranslation(z=1 * u.mm),
    is_field_stop=True,
)

_grid_input = optika.vectors.ObjectVectorArray(
    wavelength=500 * u.nm,
    field=na.Cartesian2dVectorLinearSpace(
        start=0,
        stop=1,
        axis=na.Cartesian2dVectorArray("field_x", "field_y"),
        num=5,
    ),
    pupil=na.Cartesian2dVectorLinearSpace(
        start=0,
        stop=1,
        axis=na.Cartesian2dVectorArray("pupil_x", "pupil_y"),
        num=5,
    ),
)

_grid_input_wavelength = optika.vectors.ObjectVectorArray(
    wavelength=na.linspace(
        start=500 * u.nm,
        stop=600 * u.nm,
        axis="wavelength",
        num=3,
    ),
    field=_grid_input.field,
    pupil=_grid_input.pupil,
)


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        optika.systems.SequentialSystem(
            object=obj,
            surfaces=_surfaces,
            sensor=_sensor,
            grid_input=_grid_input,
            transformation=transform,
        )
        for obj, transform in zip(_objects, _transformations)
    ]
    + [
        optika.systems.SequentialSystem(
            surfaces=_surfaces,
            sensor=_sensor,
            grid_input=_grid_input_wavelength,
        ),
        optika.systems.SequentialSystem(
            surfaces=_surfaces,
            sensor=_sensor,
            grid_input=_grid_input_wavelength,
            axis_wavelength="wavelength",
            axis_field=("field_x", "field_y"),
            axis_pupil=("pupil_x", "pupil_y"),
        ),
    ],
)
class TestSequentialSystem(AbstractTestAbstractSequentialSystem):
    pass


def test_extremes():
    """
    On a square grid, the point at the middle is picked, the middle of each
    side rather than one of its corners, and each corner along a diagonal.
    """
    x, y = np.meshgrid(np.linspace(-1, 1, 11), np.linspace(-1, 1, 11))
    points = np.stack([x.ravel(), y.ravel()], axis=~0)
    directions = optika.systems._sequential._directions(8)
    result = optika.systems._sequential._extremes(points, directions)
    expected = [
        (0, 0),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
    ]
    assert np.allclose(points[result], expected)

    # a single point is picked once
    assert optika.systems._sequential._extremes(points[:1], directions) == [0]


def test_to_dxf_rays_channels(tmp_path):
    """
    The rays through each channel of a system are drawn on a layer of their
    own, sparse or not.
    """
    system = dataclasses.replace(
        _system_newtonian,
        transformation=na.transformations.Cartesian3dTranslation(
            x=na.linspace(0, 10, axis="channel", num=2) * u.mm,
        ),
    )
    for rays in [True, "sparse"]:
        file = tmp_path / "rays.dxf"
        system.to_dxf(file, unit=u.mm, rays=rays)
        layers = {
            e[1] for e in test_mixins.dxf_entities(file) if e[1].startswith("rays")
        }
        assert layers == {"rays_channel0", "rays_channel1"}


def test_to_dxf_rays_invalid(tmp_path):
    with pytest.raises(ValueError, match="`rays` must be"):
        _system_newtonian.to_dxf(tmp_path / "rays.dxf", unit=u.mm, rays="all")


def test_to_dxf_options_misspelled(tmp_path):
    """
    An option of the drawing which is misspelled, or which the object does
    not take, is an error rather than being dropped without a word.
    """
    file = tmp_path / "system.dxf"
    with pytest.raises(TypeError, match="ray"):
        _system_newtonian.to_dxf(file, unit=u.mm, ray="sparse")
    surface = _system_newtonian.surfaces[0]
    with pytest.raises(TypeError, match="rays"):
        surface.to_dxf(file, unit=u.mm, rays=False)
    with pytest.raises(TypeError, match="length_axes"):
        surface.aperture.to_dxf(file, unit=u.mm, length_axes=1 * u.mm)

    # the options it does take are drawn
    _system_newtonian.to_dxf(file, unit=u.mm, length_axes=1 * u.mm, rays=False)
    surface.to_dxf(file, unit=u.mm, length_axes=1 * u.mm)


def test_to_dxf_rays_channel_dark(tmp_path):
    """
    A channel no ray passes through has no rays picked, and is drawn with
    the rest.
    """
    primary, *rest = _system_newtonian.surfaces
    # the primary of the second channel is covered, so no light reaches it
    inverted = na.ScalarArray(np.array([False, True]), axes="channel")
    primary = primary.replace(aperture=primary.aperture.replace(inverted=inverted))
    system = dataclasses.replace(_system_newtonian, surfaces=[primary, *rest])
    rays = system.raytrace(efficiency=False).outputs
    where = optika.systems._sequential._where_rays_sparse(system, rays)
    assert np.any(where[dict(channel=0)])
    assert not np.any(where[dict(channel=1)])

    file = tmp_path / "rays.dxf"
    system.to_dxf(file, unit=u.mm, rays="sparse")
    layers = {e[1] for e in test_mixins.dxf_entities(file)}
    assert "rays_channel0" in layers
    assert "rays_channel1" not in layers


def test_to_dxf_surfaces_same_name(tmp_path):
    """
    Surfaces with the same name are told apart by their place in the
    system, so each has layers of its own.
    """
    surfaces = [s.replace(name="mirror") for s in _system_newtonian.surfaces]
    system = dataclasses.replace(_system_newtonian, surfaces=surfaces)
    file = tmp_path / "system.dxf"
    system.to_dxf(file, unit=u.mm, rays=False)
    layers = {e[1] for e in test_mixins.dxf_entities(file)}
    assert {"mirror_1_vertex", "mirror_2_vertex"} <= layers


def test_ray_vectors_to_dxf_layer(tmp_path):
    """The rays of a system can all be drawn on a single layer, given by name."""
    rays = _system_newtonian.raytrace(efficiency=False).outputs
    doc = ezdxf.new(dxfversion="R2010")
    rays._write_to_dxf(
        dxf=doc.modelspace(),
        unit=u.mm,
        axis=_system_newtonian.axis_surface,
        layer="beam",
    )
    layers = {e.dxf.layer for e in doc.modelspace()}
    assert layers == {"beam"}


def test_where_rays_sparse_axis_field():
    """
    An axis the field grid varies along, but which the system does not
    declare as one of its field axes, is kept apart as the rest of the system
    keeps it, so the rays picked at each index along it are those which would
    be picked if the system were traced at that index alone.
    """
    grid = _system_newtonian.grid_input
    scale = na.linspace(0.5, 1, axis="scale", num=2)

    def system(field: na.AbstractCartesian2dVectorArray):
        return dataclasses.replace(
            _system_newtonian,
            grid_input=dataclasses.replace(grid, field=field),
            axis_field=("field_x", "field_y"),
            axis_pupil=("pupil_x", "pupil_y"),
        )

    def where(system: optika.systems.SequentialSystem) -> na.ScalarArray:
        rays = system.raytrace(efficiency=False).outputs
        return optika.systems._sequential._where_rays_sparse(system, rays)

    result = where(system(grid.field * scale))
    assert "scale" in result.shape
    for i in range(result.shape["scale"]):
        alone = where(system(grid.field * scale[dict(scale=i)]))
        assert np.any(alone)
        assert np.all(result[dict(scale=i)] == alone)


def test_transformation_moves_optics_not_object():
    """
    The system transformation repositions the optics relative to a fixed
    object, so it changes the raytrace instead of being a rigid relabel of the
    whole system that leaves the image unmoved.
    """
    base = _system_newtonian
    shift = 10 * u.mm
    moved = dataclasses.replace(
        base,
        transformation=na.transformations.Cartesian3dTranslation(x=shift),
    )

    axis = base.axis_surface
    kwargs = dict(
        wavelength=500 * u.nm,
        field=na.Cartesian2dVectorArray(0, 0),
        pupil=na.Cartesian2dVectorArray(0, 0),
        accumulate=True,
    )
    sensor_x_base = base.raytrace(**kwargs).outputs.position[{axis: ~0}].x
    sensor_x_moved = moved.raytrace(**kwargs).outputs.position[{axis: ~0}].x

    # the image moves with the optics by the amount of the system translation
    assert not np.allclose(sensor_x_base.ndarray, sensor_x_moved.ndarray)
    assert np.allclose((sensor_x_moved - sensor_x_base).ndarray, shift)

    # the object surface is left in its own frame, untouched by the transform
    assert moved.surfaces_all[0].transformation == base.surfaces_all[0].transformation


@dataclasses.dataclass(eq=False, repr=False)
class _HalfMirror(optika.materials.Mirror):
    """A mirror which reflects half of the light which strikes it."""

    def efficiency(
        self,
        rays: optika.rays.RayVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
    ) -> na.ScalarLike:
        return 0.5


def test_rayfunction_efficiency_skipped():
    """
    Skipping the efficiency of each surface leaves the intensity of the rays
    at its input value, instead of the throughput of the system.
    """
    system = optika.systems.SequentialSystem(
        surfaces=[dataclasses.replace(_surfaces[0], material=_HalfMirror())],
        sensor=_sensor,
        grid_input=_grid_input,
    )

    expected = system.rayfunction()
    result = system.rayfunction(efficiency=False)

    assert np.all(expected.outputs.intensity < 1)
    assert np.all(result.outputs.intensity == 1)
    assert np.all(result.outputs.position == expected.outputs.position)
    assert np.all(result.outputs.unvignetted == expected.outputs.unvignetted)


def _system_round_pupil(
    coordinates_pupil: str = "rectangular",
    material: None | optika.materials.AbstractMaterial = None,
) -> optika.systems.SequentialSystem:
    """
    A spherical mirror with a round aperture, focusing onto a sensor at its
    paraxial focus, whose only aberration on the axis is spherical.

    Parameters
    ----------
    coordinates_pupil
        The coordinates a normalized pupil is sampled in.
    material
        The material of the mirror, a perfect mirror if :obj:`None`.
    """
    if material is None:
        material = optika.materials.Mirror()
    return optika.systems.SequentialSystem(
        surfaces=[
            optika.surfaces.Surface(
                name="mirror",
                sag=optika.sags.SphericalSag(-200 * u.mm),
                material=material,
                aperture=optika.apertures.CircularAperture(_radius_round_pupil),
                is_pupil_stop=True,
                transformation=na.transformations.Cartesian3dTranslation(
                    z=100 * u.mm,
                ),
            ),
        ],
        sensor=optika.sensors.ImagingSensor(
            name="sensor",
            width_pixel=15 * u.um,
            axis_pixel=na.Cartesian2dVectorArray("detector_x", "detector_y"),
            timedelta_exposure=1 * u.s,
            num_pixel=na.Cartesian2dVectorArray(128, 128),
            is_field_stop=True,
        ),
        grid_input=optika.vectors.ObjectVectorArray(
            wavelength=500 * u.nm,
            field=0,
            pupil=0,
        ),
        coordinates_pupil=coordinates_pupil,
    )


_radius_round_pupil = 20 * u.mm
"""The radius of the aperture of :func:`_system_round_pupil`."""


def _spot(
    rays: optika.rays.AbstractRayVectorArray,
    weight: float | na.AbstractScalar,
    axis: tuple[str, str],
) -> tuple[na.AbstractScalar, na.AbstractScalar]:
    """
    The total weight and the RMS radius of the spot the given rays make.

    Parameters
    ----------
    rays
        The rays on the sensor.
    weight
        The weight of each ray.
    axis
        The axes of the pupil, which the spot is summed over.
    """
    weight = np.where(rays.unvignetted, weight, 0)
    total = weight.sum(axis)
    position = rays.position.xy
    offset = position - (weight * position).sum(axis) / total
    radius = np.sqrt((weight * np.square(offset.length)).sum(axis) / total)
    return total, radius


@pytest.mark.parametrize("coordinates_pupil", ["rectangular", "polar"])
@pytest.mark.parametrize("seed", [None, 0])
def test_rayfunction_from_pupil_vertices_integrates_over_the_pupil(
    coordinates_pupil: str,
    seed: None | int,
) -> None:
    """
    The intensities of the rays which pass sum to the area of the entrance
    pupil, and the spot they make is the same size whichever coordinates the
    pupil was sampled in.

    A grid which is uniform in polar coordinates crowds its rays toward the
    center of a round pupil, where the spherical aberration is least, so the
    same rays counted equally make a spot which is too small.
    """
    system = _system_round_pupil(coordinates_pupil)
    pupil = _grid_vertices("pupil", num=101)
    axis = ("pupil_x", "pupil_y")

    rays = system.rayfunction_from_pupil_vertices(pupil=pupil, seed=seed).outputs

    area, radius = _spot(rays, rays.intensity, axis)
    _, radius_unweighted = _spot(rays, 1, axis)

    # the RMS radius of third-order spherical aberration at the paraxial
    # focus, which is half the radius of the marginal ray
    marginal = system.rayfunction(
        pupil=na.Cartesian2dVectorArray(_radius_round_pupil, 0 * u.mm),
        normalized_pupil=False,
    ).outputs
    radius_expected = marginal.position.xy.length / 2

    # the edge of a polar pupil is known only at the samples of the stop,
    # and the polygon through them is about a percent smaller than the circle
    assert np.isclose(area, np.pi * np.square(_radius_round_pupil), rtol=0.02)
    assert np.isclose(radius, radius_expected, rtol=0.02)

    if coordinates_pupil == "polar":
        assert radius_unweighted < 0.9 * radius


def test_rayfunction_from_pupil_vertices_takes_the_cell_centers_unseeded() -> None:
    """
    Without a seed the rays are the ones :meth:`rayfunction` traces through
    the centers of the cells, and with one they are drawn inside the cells,
    the same way each time.
    """
    system = _system_round_pupil()
    pupil = _grid_vertices("pupil", num=11)
    axis = ("pupil_x", "pupil_y")

    def trace(seed: None | int) -> na.AbstractScalar:
        return system.rayfunction_from_pupil_vertices(
            pupil=pupil,
            seed=seed,
        ).outputs.position.x

    expected = system.rayfunction(pupil=pupil.cell_centers(axis)).outputs.position.x

    assert np.all(trace(None) == expected)
    assert np.any(trace(42) != expected)
    assert np.all(trace(42) == trace(42))
    assert np.any(trace(42) != trace(43))


def test_rayfunction_from_pupil_vertices_draws_the_pupil_at_every_field_point() -> None:
    """
    A seeded pupil position is drawn afresh at every field position, so
    that no two spots share where the edge of an aperture falls between
    their rays.
    """
    system = _system_round_pupil()
    axis = "field"

    rays = system.rayfunction_from_pupil_vertices(
        field=na.Cartesian2dVectorArray(
            x=na.linspace(-0.5, 0.5, axis=axis, num=3),
            y=0,
        ),
        pupil=_grid_vertices("pupil", num=11, span=5.5) * u.mm,
        normalized_pupil=False,
        seed=0,
    )
    pupil = rays.inputs.pupil.x

    assert axis in pupil.shape
    assert np.any(pupil[{axis: 0}] != pupil[{axis: 1}])


def test_rayfunction_from_pupil_vertices_default_pupil() -> None:
    """
    Given no pupil grid, the rays are traced through the cells of the grid
    :meth:`area_effective` uses when given none.
    """
    system = _system_round_pupil()
    vertices = system._pupil_vertices_default

    result = system.rayfunction_from_pupil_vertices()
    expected = system.rayfunction_from_pupil_vertices(pupil=vertices)

    assert result.shape == {axis: num - 1 for axis, num in vertices.shape.items()}
    assert np.all(result.outputs.position.x == expected.outputs.position.x)
    assert np.all(result.outputs.intensity == expected.outputs.intensity)


def test_rayfunction_from_pupil_vertices_scales_with_the_irradiance() -> None:
    """
    The rays carry the irradiance times the area of their pupil cells, times
    the throughput of the system unless the efficiency is skipped.
    """
    system = _system_round_pupil(material=_HalfMirror())
    irradiance = 3 * u.erg / u.s / u.cm**2
    kwargs = dict(
        pupil=_grid_vertices("pupil", num=11, span=5.5) * u.mm,
        normalized_pupil=False,
    )

    area = system.rayfunction_from_pupil_vertices(
        efficiency=False,
        **kwargs,
    ).outputs.intensity
    result = system.rayfunction_from_pupil_vertices(
        intensity=irradiance,
        **kwargs,
    ).outputs.intensity

    assert np.allclose(area, 1 * u.mm**2)
    assert na.unit_normalized(result).is_equivalent(u.erg / u.s)
    assert np.allclose(result, irradiance * area / 2)


def test_rayfunction_from_pupil_vertices_physical_does_not_solve_for_the_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A grid given in physical units is traced without solving for the stops,
    as :meth:`rayfunction` traces it, so a system without them still works.
    """
    system = _system_round_pupil()
    axis = ("pupil_x", "pupil_y")
    pupil = _grid_vertices("pupil", num=11, span=5.5) * u.mm
    kwargs = dict(
        wavelength=600 * u.nm,
        field=na.Cartesian2dVectorArray(0, 0) * u.deg,
        normalized_field=False,
        normalized_pupil=False,
    )

    monkeypatch.setattr(
        type(system),
        "_stops_and_pupil_fit",
        unittest.mock.Mock(side_effect=AssertionError("the stops were solved for")),
    )

    result = system.rayfunction_from_pupil_vertices(pupil=pupil, **kwargs)
    expected = system.rayfunction(pupil=pupil.cell_centers(axis), **kwargs)

    assert np.all(result.outputs.position.x == expected.outputs.position.x)
    assert np.allclose(result.outputs.intensity, 1 * u.mm**2)


@pytest.mark.parametrize("coordinates_pupil", ["rectangular", "polar"])
@pytest.mark.parametrize(
    argnames="axis_pupil",
    argvalues=[
        ("pupil_x", "pupil_x"),
        ("pupil_x", "pupil_Y"),
        ("pupil_x", "pupil_y", "pupil_y"),
    ],
)
def test_rayfunction_from_pupil_vertices_refuses_axes_the_grid_lacks(
    coordinates_pupil: str,
    axis_pupil: tuple[str, ...],
) -> None:
    """
    Pupil axes which are not two different axes of the grid are refused,
    rather than returning rays which carry no area.
    """
    system = _system_round_pupil(coordinates_pupil)

    with pytest.raises(ValueError, match="two different axes"):
        system.rayfunction_from_pupil_vertices(
            pupil=_grid_vertices("pupil", num=6),
            axis_pupil=axis_pupil,
        )


@pytest.mark.parametrize("coordinates_pupil", ["rectangular", "polar"])
def test_spot_diagram_sizes_each_marker_by_the_area_of_its_pupil_cell(
    coordinates_pupil: str,
) -> None:
    """
    The area of each marker is proportional to the area of the pupil cell
    its ray stands for: equal across a rectangular pupil, and growing toward
    the edge of a polar one, whose cells are wedges.
    """
    system = _system_round_pupil(coordinates_pupil)
    system = dataclasses.replace(
        system,
        grid_input=dataclasses.replace(
            system.grid_input,
            field=na.Cartesian2dVectorArray(
                x=na.linspace(0, 0, axis="field_x", num=1),
                y=na.linspace(0, 0, axis="field_y", num=1),
            ),
        ),
    )
    s = 7

    fig, ax = system.spot_diagram(s=s, pupil=_grid_vertices("pupil", num=6), seed=0)
    (collection,) = ax.ndarray.collections
    sizes = collection.get_sizes()
    plt.close(fig)

    # the rays which miss the mirror carry no light
    sizes = sizes[sizes > 0]

    assert np.isclose(sizes.max(), s)
    if coordinates_pupil == "rectangular":
        assert np.allclose(sizes, s)
    else:
        assert sizes.min() < s / 2


def test_area_effective_ignores_field_outside_the_field_of_view():
    """
    The effective area is averaged over the field of view, so sampling more
    of the field which lies outside it does not change the answer.

    This is what lets the model be multiplied by the vignetting model, which
    normalizes its illumination over that same set of field positions.
    """
    system = optika.systems.SequentialSystem(
        surfaces=_surfaces,
        sensor=_sensor,
        grid_input=_grid_input_wavelength,
    )

    # `field` holds cell vertices, so these bound ten cells along each axis
    vertices = np.linspace(0, 1, num=11)
    field = na.Cartesian2dVectorArray(
        x=na.ScalarArray(vertices, axes="field_x"),
        y=na.ScalarArray(vertices, axes="field_y"),
    )

    # the same ten cells, plus four along each axis which lie beyond the
    # normalized field entirely, so no ray through them reaches the sensor
    vertices_extended = np.concatenate([vertices, [1.5, 2, 2.5, 3]])
    field_extended = na.Cartesian2dVectorArray(
        x=na.ScalarArray(vertices_extended, axes="field_x"),
        y=na.ScalarArray(vertices_extended, axes="field_y"),
    )

    result = system.area_effective(field=field)
    result_extended = system.area_effective(field=field_extended)

    # `area_effective` samples a random point inside every cell, and the two
    # grids draw different points, so the two results differ by about a
    # percent at this resolution.  Averaging over the dark
    # cells instead of ignoring them would leave the result 49% low, which
    # this separates comfortably.
    assert np.allclose(result_extended.area, result.area, rtol=0.1)


def _system_vignetted(
    radius_field_stop: u.Quantity | na.AbstractScalar = 0.96 * u.mm,
) -> optika.systems.SequentialSystem:
    """
    A system whose field stop is a circle rather than the sensor.

    The normalized field grid is the bounding box of the field of view, so a
    field stop shaped like the sensor fills it and nothing is vignetted.  A
    round one leaves the corners dark, which is what a system like ESIS
    actually looks like and what makes the vignetting model do any work.

    The field stop sits a millimeter from the focus of the mirror, so the
    edge of the field of view is soft.

    Parameters
    ----------
    radius_field_stop
        The radius of the field stop.
    """
    surfaces = [
        optika.surfaces.Surface(
            name="mirror",
            sag=optika.sags.SphericalSag(-200 * u.mm),
            material=optika.materials.Mirror(),
            aperture=optika.apertures.CircularAperture(20 * u.mm),
            is_pupil_stop=True,
            transformation=na.transformations.Cartesian3dTranslation(z=100 * u.mm),
        ),
        optika.surfaces.Surface(
            name="field stop",
            aperture=optika.apertures.CircularAperture(radius_field_stop),
            is_field_stop=True,
            transformation=na.transformations.Cartesian3dTranslation(z=2 * u.mm),
        ),
    ]
    sensor = optika.sensors.ImagingSensor(
        name="sensor",
        width_pixel=15 * u.um,
        axis_pixel=na.Cartesian2dVectorArray("detector_x", "detector_y"),
        timedelta_exposure=1 * u.s,
        num_pixel=na.Cartesian2dVectorArray(128, 128),
        transformation=na.transformations.Cartesian3dTranslation(z=1 * u.mm),
    )
    grid = optika.vectors.ObjectVectorArray(
        wavelength=na.linspace(500, 600, axis="wavelength", num=3) * u.nm,
        field=na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray("field_x", "field_y"),
            num=11,
        ),
        pupil=na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray("pupil_x", "pupil_y"),
            num=11,
        ),
    )
    return optika.systems.SequentialSystem(
        surfaces=surfaces,
        sensor=sensor,
        grid_input=grid,
    )


def test_linearize_conserves_flux():
    """
    A flat field through the linearized system collects the same number of
    electrons as the same flat field traced through the system it came from.

    This is the end-to-end statement of what `linearize` is for, and the one
    thing that exercises the distortion, vignetting, and effective-area
    models against each other rather than one at a time.
    """
    system = _system_vignetted()

    # a uniform scene covering the inner half of the field of view, kept away
    # from the edge where the polynomial vignetting model cannot follow the
    # hard cutoff of the field stop
    center = (system.field_max + system.field_min) / 2
    half = (system.field_max - system.field_min) / 4
    num = 12
    scene = na.FunctionArray(
        inputs=na.SpectralPositionalVectorArray(
            wavelength=na.linspace(500, 600, axis="wavelength", num=4) * u.nm,
            position=na.Cartesian2dVectorArray(
                x=na.linspace(
                    center.x - half.x, center.x + half.x, axis="field_x", num=num + 1
                ),
                y=na.linspace(
                    center.y - half.y, center.y + half.y, axis="field_y", num=num + 1
                ),
            ),
        ),
        outputs=1e3
        * u.photon
        / u.s
        / u.cm**2
        / u.arcsec**2
        / u.nm
        * na.ScalarArray(np.ones((num, num)), axes=("field_x", "field_y")),
    )

    expected = system.image(scene, noise=False).outputs.sum()
    result = system.linearize(degree=2).image(scene, noise=False).outputs.sum()

    # the two discretize the problem differently, and every model of the
    # linearized system is fit to randomly placed samples inside the cells of
    # its grids, so they agree to a few percent rather than exactly.  The
    # linearized system is seeded, but the raytraced image it is compared
    # against is not, so the ratio moves by several percent between runs.
    # An average of the effective area taken over a different set of field
    # positions than the vignetting model is normalized over would put this
    # near 0.56, which the tolerance excludes.
    assert np.allclose(result, expected, rtol=0.15)


def _scene_annulus(
    radius_inner: u.Quantity,
    radius_outer: u.Quantity,
    extent: u.Quantity,
    num: int = 44,
) -> na.FunctionArray:
    """
    A uniform scene lit only between two radii about the center of the
    field, on a square grid of cells spanning `extent` either side of it.
    """
    x = na.linspace(-extent, extent, axis="field_x", num=num + 1)
    y = na.linspace(-extent, extent, axis="field_y", num=num + 1)
    radius = np.sqrt(
        np.square(x.cell_centers("field_x")) + np.square(y.cell_centers("field_y"))
    )
    lit = (radius >= radius_inner) & (radius <= radius_outer)
    return na.FunctionArray(
        inputs=na.SpectralPositionalVectorArray(
            wavelength=na.linspace(500, 600, axis="wavelength", num=4) * u.nm,
            position=na.Cartesian2dVectorArray(x=x, y=y),
        ),
        outputs=1e3 * u.photon / u.s / u.cm**2 / u.arcsec**2 / u.nm * lit,
    )


def test_field_stop_polygon_is_the_half_light_outline():
    """
    At every vertex of the field-stop polygon, the field stop passes half of
    the light the rest of the system does.

    The field stop of this system is out of focus, so the edge of its field
    of view is soft: a field position a little outside the image of the stop
    still passes part of its pupil.  The polygon runs through the middle of
    that falloff, which is where an edge measured in an image sits.
    """
    system = _system_vignetted()
    vertices = system.field_stop_polygon().vertices

    kwargs = dict(
        field=na.Cartesian2dVectorArray(x=vertices.x, y=vertices.y),
        pupil=na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray("pupil_x", "pupil_y"),
            num=41,
        ),
        normalized_field=False,
        efficiency=False,
    )
    closed = system.rayfunction(**kwargs)
    opened = system._rayfunction(surfaces=system._surfaces_open, **kwargs)

    axis_pupil = ("pupil_x", "pupil_y")
    passed = closed.outputs.unvignetted.mean(axis_pupil)
    passed = passed / opened.outputs.unvignetted.mean(axis_pupil)

    # measured between 0.486 and 0.493 around the polygon; it was 0.46 to
    # 0.52 while the sample which closes the wire of the pupil stop was
    # averaged in twice
    assert np.all(np.abs(passed - 0.5) < 0.02)


def test_linearize_conserves_flux_across_the_soft_edge_of_the_field():
    """
    A flat field reaching past the edge of the field of view collects as much
    light through the linearized system as through the system it came from.

    The field stop of this system sits a millimeter from focus, so the edge
    of its field of view is soft.  The linear system cuts it at the
    half-light outline, and the vignetting model, fit with the field stop
    left open, does not fall off across it: the light lost just outside the
    outline is the light gained just inside it, to first order.  What that
    does not keep is where the light is, and a scene lit only between the
    half-light outline and the outermost field position which passes any
    light images nothing at all.
    """
    system = _system_vignetted()
    linear = system.linearize(degree=2)

    scene = _scene_annulus(0 * u.deg, 2 * u.deg, extent=1.1 * u.deg)
    result = linear.image(scene, noise=False).outputs.sum()

    # the raytraced image is not seeded, and one trace of it scatters by two
    # percent about its mean, which against this tolerance failed about one
    # run in fifteen; the mean of ten scatters by under one percent.  The
    # ratio to that mean was measured at 1.02.
    num = 10
    expected = 0 * result
    for _ in range(num):
        expected = expected + system.image(scene, noise=False).outputs.sum() / num
    assert np.allclose(result, expected, rtol=0.05)

    band = _scene_annulus(0.58 * u.deg, 0.68 * u.deg, extent=1.1 * u.deg)
    assert np.all(system.image(band, noise=False).outputs.sum() > 0 * result.unit)
    assert np.all(linear.image(band, noise=False).outputs.sum() == 0 * result.unit)


def test_linearize_field_stop_blocks_light_from_outside_the_field_of_view():
    """
    The field stop of a linearized system blocks light from beyond the field
    of view which would otherwise land on the sensor.

    The field stop here is small enough that its field of view sits well
    inside the sensor's, and the vignetting model is removed so that nothing
    but the field stop can keep that light off the sensor.  A polynomial
    vignetting model which falls off steeply does that job by accident, as
    it does in this system, but one which is nearly flat, like that of ESIS,
    does not.
    """
    system = _system_vignetted(radius_field_stop=0.35 * u.mm)
    scene = _scene_annulus(
        radius_inner=0.41 * u.deg,
        radius_outer=0.54 * u.deg,
        extent=0.6 * u.deg,
    )

    linear = dataclasses.replace(system.linearize(field_stop=True), vignetting=None)
    with_stop = linear.image(scene, noise=False).outputs.sum()
    without_stop = dataclasses.replace(linear, field_stop=None)
    without_stop = without_stop.image(scene, noise=False).outputs.sum()
    raytraced = system.image(scene, noise=False).outputs.sum()

    assert np.all(raytraced == 0 * raytraced.unit)
    assert np.all(without_stop > 0 * without_stop.unit)
    assert np.all(with_stop == 0 * with_stop.unit)


def _grid_vertices(name: str, num: int, span: float = 1) -> na.Cartesian2dVectorArray:
    """The vertices of `num` by `num` normalized cells spanning `span` either side."""
    return na.Cartesian2dVectorLinearSpace(
        start=-span,
        stop=span,
        axis=na.Cartesian2dVectorArray(f"{name}_x", f"{name}_y"),
        num=num + 1,
    )


def test_surfaces_open_leave_the_field_stop_and_the_sensor_open():
    """
    Traced through :attr:`_surfaces_open`, rays beyond the field stop, and
    beyond the edge of the sensor, are kept, and land where they would have.

    The public :meth:`rayfunction` is the trace through :attr:`surfaces_all`,
    with both apertures closed, as it always was.
    """
    system = _system_vignetted()
    kwargs = dict(
        field=_grid_vertices("field", 8, span=2),
        pupil=_grid_vertices("pupil", 4),
        efficiency=False,
    )
    surfaces = system.surfaces_all

    def deactivate(surface: optika.surfaces.Surface) -> optika.surfaces.Surface:
        aperture = dataclasses.replace(surface.aperture, active=False)
        return dataclasses.replace(surface, aperture=aperture)

    closed = system._rayfunction(surfaces=surfaces, **kwargs)
    stop_open = system._rayfunction(
        surfaces=[deactivate(s) if s.is_field_stop else s for s in surfaces],
        **kwargs,
    )
    both_open = system._rayfunction(surfaces=system._surfaces_open, **kwargs)

    # only the sensor stops clipping, and the field stop keeps the shape
    # the stop rays were solved against
    sensor = system._surfaces_open[-1]
    assert sensor.clip_rays is False
    (field_stop,) = [s for s in system._surfaces_open if s.is_field_stop]
    assert not field_stop.aperture.active
    assert np.allclose(field_stop.aperture.wire(), system.field_stop.aperture.wire())

    def count(rays: optika.rays.RayFunctionArray) -> na.AbstractScalar:
        return rays.outputs.unvignetted.sum()

    # the grid reaches twice as far as the field stop, and its light lands
    # past the edge of the sensor
    assert count(closed) < count(stop_open) < count(both_open)
    assert np.allclose(both_open.outputs.position, closed.outputs.position)

    public = system.rayfunction(**kwargs)
    assert np.all(public.outputs.unvignetted == closed.outputs.unvignetted)


def test_fit_domain_does_not_depend_on_whether_the_sensor_clips():
    """
    A system whose sensor does not clip is fit over the same field positions,
    and to the same rays, as one whose sensor does.

    The models are fit to a trace which leaves the sensor open either way,
    and which field positions land on the sensor is decided by its pixels,
    not by whether its aperture vignettes, which passes every point once
    :attr:`~optika.sensors.AbstractImagingSensor.clip_rays` is off.
    """
    system = _system_vignetted(radius_field_stop=3 * u.mm)
    unclipped = dataclasses.replace(
        system,
        sensor=dataclasses.replace(system.sensor, clip_rays=False),
    )

    a = system.vignetting(degree=1)
    b = unclipped.vignetting(degree=1)

    # the field of view reaches past the edge of the sensor, so the test of
    # the pixels is what leaves those field positions out
    assert not np.all(a.where)
    assert np.all(a.where == b.where)
    assert np.all(a.illumination == b.illumination)


@pytest.mark.parametrize(
    argnames="radius_field_stop",
    argvalues=[0.96 * u.mm, 3 * u.mm],
)
def test_vignetting_is_not_cut_by_the_field_stop_or_the_sensor(
    radius_field_stop: u.Quantity,
):
    """
    A field position whose beam straddles the edge of the field stop or of
    the sensor is fit with the illumination it would have without them, not
    with the part of its beam which gets through.

    Both sit near an image of the object, where they cut across the field
    in a step no polynomial can follow, and a field position drawn inside
    that step used to be fit with a sliver of its illumination: on ESIS one
    such field position put the largest residual of the vignetting fit at
    1.04, where the rest were under 0.03.  Which field positions fell inside
    the step depended on where they were drawn, so the fit did too.  Nothing
    else in this system vignettes, so every field position the model is fit
    over is lit alike.

    The smaller field stop has its field of view inside the sensor's, so the
    edge the grid crosses is the field stop's; the larger one's reaches past
    the sensor, so it is the sensor's.
    """
    system = _system_vignetted(radius_field_stop=radius_field_stop)
    model = system.vignetting(
        field=_grid_vertices("field", 24),
        pupil=_grid_vertices("pupil", 40),
        degree=1,
    )

    where = na.broadcast_to(model.where, model.illumination.shape)
    assert np.any(where) and not np.all(where)

    illumination = model.illumination[where]
    assert np.all(np.abs(illumination - 1) < 0.03)


def test_field_stop_polygon_follows_a_round_field_stop():
    """
    The field-stop polygon of a round field stop holds nearly all of it.

    The polygon is inscribed in the stop, its vertices sampled along the
    edge, and at 21 samples it fell 1.6% short of the area of a round stop.
    The full-disk FURST telescope takes the solar disk as its field stop,
    and lost a sliver around the limb.
    """
    system = _system_vignetted()

    def area(polygon: optika.apertures.PolygonalAperture) -> float:
        vertices = polygon.vertices
        x = na.value(vertices.x).ndarray_aligned(("vertex",))
        y = na.value(vertices.y).ndarray_aligned(("vertex",))
        return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

    wavelength = system.grid_input.wavelength
    stops = system._calc_rayfunction_stops(wavelength, samples_field_stop=401)
    fine = system._field_stop_polygon_from_rays(system._without_center(stops))

    assert area(system.field_stop_polygon()) / area(fine) > 0.998


def test_field_stop_polygon_of_an_uncertain_system():
    """
    The field-stop polygon of a system with uncertain parameters carries
    their uncertainty, rather than failing to read the vertices.
    """
    radius = na.NormalUncertainScalarArray(
        nominal=0.96 * u.mm,
        width=0.01 * u.mm,
        num_distribution=3,
        seed=1,
    )
    polygon = _system_vignetted(radius_field_stop=radius).field_stop_polygon()

    assert isinstance(polygon.vertices.x, na.UncertainScalarArray)
    assert set(na.shape(polygon.vertices)) == {"vertex"}


def _system_dispersed() -> optika.systems.SequentialSystem:
    """
    A spectrograph whose field stop is its sensor, behind the grating, so
    that its field of view moves across the scene with wavelength.

    Every other system in this module has its field stop ahead of any
    dispersive element, and so the same field of view at every wavelength.

    The object's aperture is widened well past the field of view, so that
    the sensor is the only edge of the field.  Left at the 0.25 degrees of
    the system this is built from, it cut the field with a hard edge of its
    own, which a linear system carries only for its field stop.
    """
    base = _system_grazing
    wavelength = base.grid_input.wavelength * na.linspace(
        0.97,
        1.03,
        axis="wavelength",
        num=3,
    )
    return dataclasses.replace(
        base,
        object=dataclasses.replace(
            base.object,
            aperture=optika.apertures.CircularAperture(radius=np.sin(2 * u.deg)),
            is_field_stop=False,
        ),
        sensor=dataclasses.replace(base.sensor, is_field_stop=True),
        grid_input=dataclasses.replace(base.grid_input, wavelength=wavelength),
    )


def test_linearize_conserves_flux_behind_a_grating():
    """
    A flat scene through a linearized spectrograph whose field stop is its
    sensor collects as much light as the same scene traced through it.

    With the object's aperture also cutting the field, which the linear
    system does not carry, this came out at twice the light.
    """
    system = _system_dispersed()
    linear = system.linearize(degree=2)

    wavelength = _system_grazing.grid_input.wavelength
    num = 60
    extent = 0.8 * u.deg
    position = na.Cartesian2dVectorArray(
        x=na.linspace(-extent, extent, axis="field_x", num=num + 1),
        y=na.linspace(-extent, extent, axis="field_y", num=num + 1),
    )
    radiance = u.photon / u.s / u.cm**2 / u.arcsec**2 / u.nm
    scene = na.FunctionArray(
        inputs=na.SpectralPositionalVectorArray(
            wavelength=na.linspace(0.999, 1.001, axis="wavelength", num=2) * wavelength,
            position=position,
        ),
        outputs=na.ScalarArray.ones({"field_x": num, "field_y": num}) * radiance,
    )
    result = linear.image(scene, noise=False).outputs.sum()

    # one raytrace of this scene scatters by four percent about its mean,
    # and the mean of ten by about one; the ratio to it was measured at 0.997
    num_raytrace = 10
    expected = 0 * result
    for _ in range(num_raytrace):
        expected = expected + system.image(scene, noise=False).outputs.sum()
    expected = expected / num_raytrace
    assert np.allclose(result, expected, rtol=0.05)


def test_field_stop_polygon_behind_a_grating_moves_with_wavelength():
    """
    The field of view of a system whose field stop sits behind its grating
    is a different polygon at each wavelength.
    """
    system = _system_dispersed()
    polygon = system.field_stop_polygon()

    x = polygon.vertices.x
    assert "wavelength" in na.shape(x)
    assert np.all(x.ptp("wavelength") > 0 * na.unit(x))


def test_linearize_field_stop_follows_the_wavelength():
    """
    The field stop of a linearized spectrograph is evaluated at the
    wavelengths of the scene, not at the ones it was sampled at.

    Carried as a polygon sampled at three wavelengths, the field stop gave
    the linearized system their axis: a scene sampled at any other number of
    wavelengths failed to broadcast against it, one sampled at the same
    number was paired with it by position whatever its wavelengths were, and
    the footprint at a single wavelength came back once for every sample.
    """
    system = _system_dispersed()
    linear = system.linearize()
    field_stop = linear.field_stop

    assert "wavelength" not in linear.shape

    # between the samples and beyond them, the fit is the outline which the
    # stops, solved at that wavelength, give directly
    for factor in [0.985, 1.015, 1.04]:
        wavelength = _system_grazing.grid_input.wavelength * factor
        expected = system.field_stop_polygon(wavelength).vertices
        result = field_stop.polygon(wavelength).vertices
        tolerance = 1e-6 * u.deg
        assert np.allclose(result.x, expected.x, rtol=0, atol=tolerance)
        assert np.allclose(result.y, expected.y, rtol=0, atol=tolerance)

    footprint = linear.footprint(_system_grazing.grid_input.wavelength)
    assert "wavelength" not in na.shape(footprint)

    # a scene sampled at a different number of wavelengths is imaged, over
    # every field position any of the sampled wavelengths sees, since the
    # bounds of the field move with wavelength too
    fmin = na.Cartesian2dVectorArray(system.field_min.x.min(), system.field_min.y.min())
    fmax = na.Cartesian2dVectorArray(system.field_max.x.max(), system.field_max.y.max())
    wmin = na.value(system.grid_input.wavelength).ndarray.min()
    wmax = na.value(system.grid_input.wavelength).ndarray.max()
    unit = na.unit(system.grid_input.wavelength)
    scene = na.FunctionArray(
        inputs=na.SpectralPositionalVectorArray(
            wavelength=na.linspace(wmin, wmax, axis="wavelength", num=5) * unit,
            position=na.Cartesian2dVectorArray(
                x=na.linspace(fmin.x, fmax.x, axis="field_x", num=13),
                y=na.linspace(fmin.y, fmax.y, axis="field_y", num=13),
            ),
        ),
        outputs=1
        * u.photon
        / u.s
        / u.cm**2
        / u.arcsec**2
        / u.nm
        * na.ScalarArray.ones({"field_x": 12, "field_y": 12}),
    )
    image = linear.image(scene, noise=False).outputs
    assert np.all(np.isfinite(image))
    assert np.all(image.sum() > 0 * image.unit)


def test_area_effective_without_any_illuminated_field():
    """
    A wavelength which no sampled field position admits has no effective
    area, rather than the undefined average of an empty set.

    Averaging with `where` over nothing gives `nan`, which would carry
    silently into every image the resulting model produces.
    """
    system = optika.systems.SequentialSystem(
        surfaces=_surfaces,
        sensor=_sensor,
        grid_input=_grid_input_wavelength,
    )

    # cells lying entirely beyond the normalized field, so nothing gets through
    field = na.Cartesian2dVectorArray(
        x=na.linspace(5, 7, axis="field_x", num=3),
        y=na.linspace(5, 7, axis="field_y", num=3),
    )

    result = system.area_effective(field=field)

    assert np.all(np.isfinite(result.area))
    assert np.all(result.area == 0 * result.area.unit)


def test_linearize_keeps_axes_it_is_not_sampling():
    """
    Only the two field axes and the two pupil axes are collapsed from
    vertices to samples.

    A grid may carry axes of its own, such as one of ``system.shape``, and
    those have to survive.  Taking the axes to sample from the shape of the
    grid rather than naming them would collapse such an axis into itself.
    """
    system = optika.systems.SequentialSystem(
        surfaces=_surfaces,
        sensor=_sensor,
        grid_input=_grid_input_wavelength,
    )

    num = 5
    wavelength = _grid_input_wavelength.wavelength
    num_wavelength = na.shape(wavelength)["wavelength"]

    # a field grid which drifts with wavelength, so that it carries an axis
    # which is not one of the two being sampled
    drift = 1e-6 * na.linspace(0, 1, axis="wavelength", num=num_wavelength)
    field = na.Cartesian2dVectorArray(
        x=na.linspace(0, 1, axis="field_x", num=num) + drift,
        y=na.linspace(0, 1, axis="field_y", num=num) + drift,
    )
    pupil = na.Cartesian2dVectorArray(
        x=na.linspace(-1, 1, axis="pupil_x", num=num),
        y=na.linspace(-1, 1, axis="pupil_y", num=num),
    )

    result = system.linearize(
        wavelength=wavelength,
        field=field,
        pupil=pupil,
        degree=1,
    )

    # the cells the distortion is fit over are the grid it was given, and
    # there is one sample inside each of them, so each field axis loses
    # exactly one sample while the wavelength axis, which is not being
    # sampled, keeps all of its own
    distortion = result.distortion
    shape_cells = na.shape(distortion.coordinates_scene.position)
    shape_samples = na.shape(distortion.coordinates_sample.position)
    for ax in ("field_x", "field_y"):
        assert shape_cells[ax] == num
        assert shape_samples[ax] == num - 1
    assert shape_cells["wavelength"] == num_wavelength
    assert shape_samples["wavelength"] == num_wavelength


def test__anchor_surface():
    first = optika.surfaces.Surface(name="first")
    last = optika.surfaces.Surface(name="last")
    mirror = optika.surfaces.Surface(
        name="mirror",
        material=optika.materials.Mirror(),
    )
    curved = optika.surfaces.Surface(
        name="curved",
        sag=optika.sags.SphericalSag(radius=-100 * u.mm),
    )
    grating = optika.surfaces.Surface(
        name="grating",
        rulings=optika.rulings.Rulings(spacing=1 * u.um, diffraction_order=1),
    )
    flat = optika.surfaces.Surface(name="flat")

    anchor = optika.systems.SequentialSystem._anchor_surface
    assert anchor([first, flat, mirror, last]) is mirror
    assert anchor([first, curved, last]) is curved
    assert anchor([first, grating, last]) is grating
    assert anchor([first, flat, last]) is last


# small enough that the image of the field fits on the sensor
_radius_field_newtonian = 0.05 * u.deg

_system_newtonian = optika.systems.SequentialSystem(
    object=optika.surfaces.Surface(
        name="source",
        aperture=optika.apertures.CircularAperture(
            radius=np.sin(_radius_field_newtonian),
        ),
        is_field_stop=True,
    ),
    surfaces=[
        optika.surfaces.Surface(
            name="primary",
            sag=optika.sags.SphericalSag(radius=-2000 * u.mm),
            material=optika.materials.Mirror(),
            aperture=optika.apertures.CircularAperture(radius=50 * u.mm),
            transformation=na.transformations.Cartesian3dTranslation(
                z=500 * u.mm,
            ),
        ),
        optika.surfaces.Surface(
            name="aperture",
            aperture=optika.apertures.CircularAperture(radius=10 * u.mm),
            transformation=na.transformations.Cartesian3dTranslation(
                z=250 * u.mm,
            ),
            is_pupil_stop=True,
        ),
    ],
    sensor=optika.sensors.ImagingSensor(
        name="sensor",
        width_pixel=15 * u.um,
        axis_pixel=na.Cartesian2dVectorArray("detector_x", "detector_y"),
        timedelta_exposure=1 * u.s,
        num_pixel=na.Cartesian2dVectorArray(128, 128),
        transformation=na.transformations.Cartesian3dTranslation(
            z=-500 * u.mm,
        ),
    ),
    grid_input=_grid_input,
)


@pytest.mark.parametrize(argnames="a", argvalues=[_system_newtonian])
class TestSequentialSystemNewtonian(
    AbstractTestAbstractSequentialSystem,
):
    """
    A Newtonian-style telescope where the pupil stop is downstream of the
    primary mirror, so that the initial guess of the stop root-finding
    problem must be aimed at the center of the primary instead of directly
    at its own target on the pupil stop.
    """

    def test_field_max_matches_source_aperture(
        self,
        a: optika.systems.AbstractSequentialSystem,
    ):
        result = a.field_max
        assert np.abs(result.x - _radius_field_newtonian) < 1e-6 * u.deg
        assert np.abs(result.y - _radius_field_newtonian) < 1e-6 * u.deg


def _system_rectangular() -> optika.systems.SequentialSystem:
    """
    A mirror whose rectangular aperture is the pupil stop, imaging onto the
    sensor, which is the field stop, with no other aperture to vignette it.

    The aperture of the mirror is off its center, so that its own
    transformation has to be carried into the outline.
    """
    return optika.systems.SequentialSystem(
        surfaces=[
            optika.surfaces.Surface(
                name="mirror",
                sag=optika.sags.SphericalSag(-200 * u.mm),
                material=optika.materials.Mirror(),
                aperture=optika.apertures.RectangularAperture(
                    half_width=na.Cartesian2dVectorArray(20, 10) * u.mm,
                    transformation=na.transformations.Cartesian3dTranslation(
                        x=3 * u.mm,
                    ),
                ),
                is_pupil_stop=True,
                transformation=na.transformations.Cartesian3dTranslation(
                    z=100 * u.mm,
                ),
            ),
        ],
        sensor=_sensor,
        grid_input=_grid_input,
    )


def test_beam_footprint_on_a_stop_is_the_stop() -> None:
    """
    On either stop of a system which nothing else vignettes, the outline of
    the beam is the stop itself, since the rays it is made from land on its
    edge.

    The system is moved rigidly first, so that an outline left in the frame
    of the system, rather than in that of the surface, is caught.
    """
    system = _moved_rigidly(_system_rectangular(), _motion_rigid)
    for index in [system.index_pupil_stop, system.index_field_stop]:
        result = system.beam_footprint(index)
        aperture = system.surfaces_all[index].aperture
        expected = aperture.vertices
        if aperture.transformation is not None:
            expected = aperture.transformation(expected)
        assert np.allclose(
            _support(result.vertices.xy, axis="vertex"),
            _support(expected.xy, axis="vertex"),
            rtol=0,
            atol=1e-6 * u.mm,
        )


_cut_newtonian = 6 * u.mm
"""
Where the obscuration of :func:`_system_newtonian_cut` cuts the beam, which is
about 13 mm in radius where it crosses the obscuration.
"""


def _system_newtonian_cut() -> optika.systems.SequentialSystem:
    """
    :obj:`_system_newtonian` with an obscuration just in front of its primary
    mirror, whose straight edge cuts off the side of the beam beyond
    :obj:`_cut_newtonian`.
    """
    half_width = na.Cartesian2dVectorArray(20, 40) * u.mm
    obscuration = optika.surfaces.Surface(
        name="obscuration",
        aperture=optika.apertures.RectangularAperture(
            half_width=half_width,
            inverted=True,
            transformation=na.transformations.Cartesian3dTranslation(
                x=_cut_newtonian + half_width.x,
            ),
        ),
        transformation=na.transformations.Cartesian3dTranslation(z=490 * u.mm),
    )
    return dataclasses.replace(
        _system_newtonian,
        surfaces=[obscuration, *_system_newtonian.surfaces],
    )


def test_beam_footprint_is_cut_by_an_aperture_with_straight_edges() -> None:
    """
    Where an aperture other than the stops cuts the beam along a straight
    edge, the outline holds every ray which reaches the end of the system,
    reaches no farther than they do, and runs along the edge of the cut.
    """
    system = _system_newtonian_cut()
    rays = system.raytrace(
        field=_grid_vertices("field", 8),
        pupil=_grid_vertices("pupil", 32),
        efficiency=False,
    ).outputs
    unvignetted = rays.unvignetted[{system.axis_surface: ~0}]
    axis = ("field_x", "field_y", "pupil_x", "pupil_y")
    for index, surface in enumerate(system.surfaces_all):
        result = system.beam_footprint(index)
        vertices = result.vertices
        position = rays.position[{system.axis_surface: index}]
        if surface.transformation is not None:
            position = surface.transformation.inverse(position)
        reach = _support(position.xy, axis=axis, where=unvignetted)
        reach_outline = _support(vertices.xy, axis="vertex")
        size = np.maximum(vertices.x.ptp("vertex"), vertices.y.ptp("vertex"))
        assert np.all(reach <= reach_outline + _sagitta(401) * size)
        # the grid falls short of the corners by up to a few percent, which
        # is why the outline is not made from one
        assert np.all(reach_outline <= reach + 0.1 * size)

    # on the obscuration, the corners of the cut are on its edge
    index = [surface.name for surface in system.surfaces_all].index("obscuration")
    result = system.beam_footprint(index)
    assert np.abs(result.vertices.x.max("vertex") - _cut_newtonian) < 5 * u.um


def test_beam_footprint_holds_a_corner_inside_the_beam() -> None:
    """
    Where a corner of an aperture other than the stops lies inside the beam,
    the rays along the edges of the stops miss it, and the rays of the default
    grid fill it in.

    The sensor of :obj:`_system_newtonian` is moved so that one of its corners
    lies at the center of the image of the field, so the sensor takes one
    quarter of the beam, the quarter which the default grid, over one quarter
    of the field, lands on.  The rays along the edges of the stops land
    around the outside of the image, so their hull cuts straight across that
    quarter from one edge of the sensor to the other, short of its corner.
    """
    half_width = _system_newtonian.sensor.width_pixel * 128 / 2
    sensor = dataclasses.replace(
        _system_newtonian.sensor,
        transformation=na.transformations.Cartesian3dTranslation(
            x=-half_width,
            y=-half_width,
            z=-500 * u.mm,
        ),
    )
    system = dataclasses.replace(_system_newtonian, sensor=sensor)
    rays = system.raytrace(efficiency=False).outputs
    unvignetted = rays.unvignetted[{system.axis_surface: ~0}]
    assert np.any(unvignetted)
    index = len(system.surfaces_all) - 1
    result = system.beam_footprint(index)
    vertices = result.vertices
    position = rays.position[{system.axis_surface: index}]
    position = system.surfaces_all[index].transformation.inverse(position)
    reach = _support(
        points=position.xy,
        axis=system.axis_field_ + system.axis_pupil_,
        where=unvignetted,
    )
    reach_outline = _support(vertices.xy, axis="vertex")
    size = np.maximum(vertices.x.ptp("vertex"), vertices.y.ptp("vertex"))
    assert np.all(reach <= reach_outline + 1e-6 * size)


def test_beam_footprint_opens_the_stops_the_solve_finishes_on() -> None:
    """
    With more than one surface marked as the pupil stop, the rays along the
    edges are solved between the last pair of stops the solve runs between,
    and only those two are left open, so the other stop vignettes them like
    any other aperture.

    The primary of :obj:`_system_newtonian` is marked as a pupil stop too,
    and its aperture, the last marked, is made smaller than the beam the
    primary passes.  The solve runs from the source to the primary, so if
    the aperture were opened instead, the outline on it would reach past
    its edge.
    """
    radius = 5 * u.mm
    primary, aperture = _system_newtonian.surfaces
    system = dataclasses.replace(
        _system_newtonian,
        surfaces=[
            dataclasses.replace(
                primary,
                aperture=optika.apertures.CircularAperture(radius=8 * u.mm),
                is_pupil_stop=True,
            ),
            dataclasses.replace(
                aperture,
                aperture=optika.apertures.CircularAperture(radius=radius),
            ),
        ],
    )
    names = [surface.name for surface in system.surfaces_all]
    pairs = system._pairs_stops(system.surfaces_all)
    assert pairs[~0] == (names.index("primary"), names.index("source"))

    result = system.beam_footprint(names.index("aperture"))
    assert np.all(result.vertices.xy.length <= radius * (1 + 1e-6))


_radius_field_grazing = 0.25 * u.deg

_system_grazing = optika.systems.SequentialSystem(
    object=optika.surfaces.Surface(
        name="source",
        aperture=optika.apertures.CircularAperture(
            radius=np.sin(_radius_field_grazing),
        ),
        is_field_stop=True,
    ),
    surfaces=[
        optika.surfaces.Surface(
            name="paraboloid",
            sag=optika.sags.ParabolicSag(focal_length=-2000 * u.mm),
            material=optika.materials.Mirror(),
            aperture=optika.apertures.CircularAperture(radius=260 * u.mm),
            transformation=na.transformations.Cartesian3dTranslation(
                z=2500 * u.mm,
            ),
            is_pupil_stop=True,
        ),
        optika.surfaces.Surface(
            name="grating",
            rulings=optika.rulings.Rulings(
                spacing=10 * u.um,
                diffraction_order=1,
            ),
            aperture=optika.apertures.RectangularAperture(
                half_width=60 * u.mm,
            ),
            transformation=na.transformations.Cartesian3dTranslation(
                z=1000 * u.mm,
            ),
        ),
    ],
    sensor=optika.sensors.ImagingSensor(
        name="sensor",
        width_pixel=15 * u.um,
        axis_pixel=na.Cartesian2dVectorArray("detector_x", "detector_y"),
        # short exposure so that the Poisson lam stays representable for the
        # large collecting area of the grazing primary
        timedelta_exposure=1 * u.us,
        num_pixel=na.Cartesian2dVectorArray(2048, 1024),
        # offset by the deflection of the first diffraction order,
        # (z_grating - z_sensor) * wavelength / spacing
        transformation=na.transformations.Cartesian3dTranslation(
            x=26 * u.mm,
            z=480 * u.mm,
        ),
    ),
    grid_input=_grid_input,
)


@pytest.mark.parametrize(argnames="a", argvalues=[_system_grazing])
class TestSequentialSystemGrazingSpectrograph(
    AbstractTestAbstractSequentialSystem,
):
    """
    A grazing-incidence spectrograph with a transmission grating, where the
    object surface (with an angular aperture) is the field stop. This guards
    against regressions in the object-as-field-stop code path of the stop
    root-finding problem.
    """

    def test_field_max_matches_source_aperture(
        self,
        a: optika.systems.AbstractSequentialSystem,
    ):
        result = a.field_max
        assert np.abs(result.x - _radius_field_grazing) < 1e-6 * u.deg
        assert np.abs(result.y - _radius_field_grazing) < 1e-6 * u.deg


def _system_wolter() -> optika.systems.SequentialSystem:
    """
    A Wolter-I telescope sampled in polar pupil coordinates.

    Its entrance pupil is a thin annulus, the projection of a 200 mm shell at
    a quarter of a degree of graze, which covers 4% of its own box: in
    rectangular coordinates 24 rays in 25 miss the pupil stop, and in polar
    coordinates none do.
    """
    width_pixel = 10 * u.um
    focal_length = (width_pixel / (1 * u.arcsec)).to(
        u.mm,
        equivalencies=u.dimensionless_angles(),
    )
    radius_aperture = 72 * u.mm
    angle_graze = 0.25 * np.arctan(radius_aperture / focal_length)
    focus_parabola = (radius_aperture / np.tan(2 * angle_graze)).to(u.mm)
    f_parabola = (radius_aperture**2 / (4 * focus_parabola)).to(u.mm)
    halfwidth = (200 * u.mm * np.tan(angle_graze) / 2).to(u.mm)

    z_parabola_focus = focus_parabola - f_parabola
    z_center = (focal_length + z_parabola_focus) / 2
    c_hyp = (z_parabola_focus - focal_length) / 2
    z_intercept = 500 * u.mm
    radius_intercept = radius_aperture * (z_parabola_focus - z_intercept)
    radius_intercept = radius_intercept / z_parabola_focus
    d_far = np.sqrt(radius_intercept**2 + (z_intercept - z_parabola_focus) ** 2)
    d_near = np.sqrt(radius_intercept**2 + (z_intercept - focal_length) ** 2)
    a_hyp = np.abs(d_far - d_near) / 2
    e_hyp = (c_hyp / a_hyp).to_value(u.dimensionless_unscaled)

    return optika.systems.SequentialSystem(
        object=optika.surfaces.Surface(
            name="source",
            aperture=optika.apertures.CircularAperture(
                radius=np.sin(_radius_field_grazing),
            ),
            is_field_stop=True,
        ),
        surfaces=[
            optika.surfaces.Surface(
                name="paraboloid",
                sag=optika.sags.ParabolicSag(focal_length=-f_parabola),
                material=optika.materials.Mirror(),
                aperture=optika.apertures.AnnularAperture(
                    radius_inner=radius_aperture - halfwidth,
                    radius_outer=radius_aperture + halfwidth,
                ),
                transformation=na.transformations.Cartesian3dTranslation(
                    z=focus_parabola,
                ),
                is_pupil_stop=True,
            ),
            optika.surfaces.Surface(
                name="hyperboloid",
                sag=optika.sags.ConicSag(
                    radius=-a_hyp * (e_hyp**2 - 1),
                    conic=-(e_hyp**2),
                ),
                material=optika.materials.Mirror(),
                aperture=optika.apertures.AnnularAperture(
                    radius_inner=radius_intercept - halfwidth,
                    radius_outer=radius_intercept + halfwidth,
                ),
                transformation=na.transformations.Cartesian3dTranslation(
                    z=z_center - a_hyp,
                ),
            ),
        ],
        sensor=optika.sensors.ImagingSensor(
            name="sensor",
            width_pixel=width_pixel,
            axis_pixel=na.Cartesian2dVectorArray("detector_x", "detector_y"),
            timedelta_exposure=1 * u.us,
            num_pixel=na.Cartesian2dVectorArray(1024, 1024),
            transformation=na.transformations.Cartesian3dTranslation(
                z=focal_length,
            ),
        ),
        grid_input=optika.vectors.ObjectVectorArray(
            wavelength=na.linspace(15, 20, axis="wavelength", num=3) * u.AA,
            field=na.Cartesian2dVectorLinearSpace(
                start=-1,
                stop=1,
                axis=na.Cartesian2dVectorArray("field_x", "field_y"),
                num=5,
                centers=True,
            ),
            pupil=na.Cartesian2dVectorLinearSpace(
                start=-1,
                stop=1,
                axis=na.Cartesian2dVectorArray("pupil_x", "pupil_y"),
                num=7,
                centers=True,
            ),
        ),
        coordinates_pupil="polar",
    )


_system_wolter = _system_wolter()


@pytest.mark.parametrize(argnames="a", argvalues=[_system_wolter])
class TestSequentialSystemWolter(
    AbstractTestAbstractSequentialSystem,
):
    """
    A Wolter-I telescope with an annular entrance pupil, sampled in polar
    pupil coordinates.  This exercises the polar code path of the stop
    solve, the pupil fit, and the denormalization end to end.
    """

    def test_every_ray_inside_the_field_lands_on_the_pupil_stop(
        self,
        a: optika.systems.AbstractSequentialSystem,
    ):
        """
        The rays are drawn between the rings of the annulus, so the pupil
        stop vignettes none of the rays the field stop admits.
        """
        unvignetted = a.raytrace().outputs.unvignetted
        at_object = unvignetted[{a.axis_surface: 0}]
        at_stop = unvignetted[{a.axis_surface: a.index_pupil_stop}]
        assert np.all(at_stop == at_object)

    def test_rectangular_coordinates_miss_the_annulus(
        self,
        a: optika.systems.AbstractSequentialSystem,
    ):
        """
        The same telescope in rectangular coordinates loses most of its rays
        at the pupil stop, which is what polar coordinates are for.
        """
        b = dataclasses.replace(a, coordinates_pupil="rectangular")
        unvignetted = b.raytrace().outputs.unvignetted
        at_object = unvignetted[{b.axis_surface: 0}]
        at_stop = unvignetted[{b.axis_surface: b.index_pupil_stop}]
        assert at_stop.sum() < 0.1 * at_object.sum()

    def test_pupil_fit_reproduces_the_edge_of_the_pupil(
        self,
        a: optika.systems.AbstractSequentialSystem,
    ):
        """
        The polar fit is one quadratic in field per point along the edge of
        the pupil, and reproduces every point of the stop rays it was made
        from.
        """
        wavelength = a.grid_input.wavelength
        stops = a._calc_rayfunction_stops(wavelength)
        fit = a._calc_pupil_fit(wavelength, stops)
        assert isinstance(fit, na.PolynomialFitFunctionArray)

        field, pupil = a._field_and_pupil(stops.outputs)
        x = optika.vectors.SceneVectorArray(wavelength, a._field_of_stop_samples(field))
        error = (fit(x).outputs - pupil).length
        width = (pupil.max(a.axis_stops) - pupil.min(a.axis_stops)).length
        assert np.all(error < 1e-5 * width)

    def test_plate_scale_of_the_annulus(
        self,
        a: optika.systems.AbstractSequentialSystem,
    ):
        """
        No ray passes the center of the annulus, so the chief ray is the
        centroid of a ring of rays across it, which lands where a chief ray
        would: the telescope is symmetric about its axis, so the plate scale
        is the same along both axes of the field.
        """
        result = a.plate_scale().to(u.arcsec / u.pix)
        x = na.value(result.x).ndarray
        y = na.value(result.y).ndarray
        assert np.all(np.isfinite(x))
        assert np.all(x > 0)
        assert np.allclose(x, y, rtol=1e-6)


def test_plate_scale_in_polar_coordinates_matches_the_chief_ray():
    """
    For a pupil with no hole, the centroid of the ring of rays which stands
    in for the chief ray in polar coordinates gives the plate scale of the
    chief ray itself.
    """
    system = optika.systems.SequentialSystem(
        surfaces=[
            optika.surfaces.Surface(
                name="mirror",
                sag=optika.sags.SphericalSag(-400 * u.mm),
                material=optika.materials.Mirror(),
                aperture=optika.apertures.CircularAperture(10 * u.mm),
                is_pupil_stop=True,
                transformation=na.transformations.Cartesian3dTranslation(
                    z=200 * u.mm,
                ),
            ),
        ],
        sensor=optika.sensors.ImagingSensor(
            name="sensor",
            width_pixel=15 * u.um,
            axis_pixel=na.Cartesian2dVectorArray("detector_x", "detector_y"),
            timedelta_exposure=1 * u.s,
            num_pixel=na.Cartesian2dVectorArray(128, 128),
            is_field_stop=True,
        ),
        grid_input=optika.vectors.ObjectVectorArray(
            wavelength=500 * u.nm,
            field=0,
            pupil=0,
        ),
    )
    rectangular = system.plate_scale()
    polar = dataclasses.replace(system, coordinates_pupil="polar").plate_scale()
    for component in ("x", "y"):
        assert np.allclose(
            na.value(getattr(polar, component)).ndarray,
            na.value(getattr(rectangular, component)).ndarray,
            rtol=1e-3,
        )


_radius_field_rotated = 2 * u.mm
_decenter_field_rotated = 3 * u.mm

_system_rotated_object = optika.systems.SequentialSystem(
    object=optika.surfaces.Surface(
        name="source",
        aperture=optika.apertures.CircularAperture(
            radius=_radius_field_rotated,
            transformation=na.transformations.Cartesian3dTranslation(
                x=_decenter_field_rotated,
            ),
        ),
        is_field_stop=True,
        transformation=na.transformations.Cartesian3dRotationY(180 * u.deg),
    ),
    surfaces=[
        optika.surfaces.Surface(
            name="mirror",
            sag=optika.sags.SphericalSag(radius=240 * u.mm),
            material=optika.materials.Mirror(),
            aperture=optika.apertures.CircularAperture(radius=15 * u.mm),
            is_pupil_stop=True,
            transformation=na.transformations.Cartesian3dTranslation(
                z=-200 * u.mm,
            ),
        ),
    ],
    sensor=optika.sensors.ImagingSensor(
        name="sensor",
        width_pixel=150 * u.um,
        axis_pixel=na.Cartesian2dVectorArray("detector_x", "detector_y"),
        timedelta_exposure=1 * u.s,
        num_pixel=na.Cartesian2dVectorArray(128, 128),
        transformation=na.transformations.Cartesian3dTranslation(
            z=100 * u.mm,
        ),
    ),
    grid_input=_grid_input,
)


@pytest.mark.parametrize(argnames="a", argvalues=[_system_rotated_object])
class TestSequentialSystemRotatedObject(
    AbstractTestAbstractSequentialSystem,
):
    """
    A finite-conjugate relay whose object surface is rotated 180 degrees
    about :math:`y`, so its local coordinate frame differs from the global
    frame. This guards the object-local frame handling of the stop
    root-finding problem: the solved stop rays must be expressed in the
    object surface's local coordinates before their direction is flipped,
    since that is the frame in which the field and pupil coordinates of the
    input grid are interpreted.
    """

    def test_field_bounds_match_decentered_aperture(
        self,
        a: optika.systems.AbstractSequentialSystem,
    ):
        x_min = _decenter_field_rotated - _radius_field_rotated
        x_max = _decenter_field_rotated + _radius_field_rotated
        assert np.abs(a.field_min.x - x_min) < 1 * u.um
        assert np.abs(a.field_max.x - x_max) < 1 * u.um

    def test_rays_reach_the_sensor(
        self,
        a: optika.systems.AbstractSequentialSystem,
    ):
        # the square field/pupil grids overfill the circular apertures, so
        # the unvignetted fraction is well below 1 even for a healthy trace;
        # with a mirrored object frame it is exactly 0
        unvignetted = a.rayfunction_default.outputs.unvignetted
        assert unvignetted.mean().ndarray > 0.25


@pytest.mark.parametrize(
    argnames="system",
    argvalues=[
        optika.systems.SequentialSystem(
            surfaces=_surfaces,
            sensor=_sensor,
            grid_input=_grid_input,
        ),
        _system_vignetted(),
        _system_newtonian,
        _system_rotated_object,
    ],
)
def test_beam_footprint_holds_rays_between_the_samples(
    system: optika.systems.AbstractSequentialSystem,
) -> None:
    """
    Where only the stops vignette the beam, the outline holds every ray which
    reaches the end of the system to within the chords which the samples
    along the edge of a round stop cut across it.

    The default grids of these systems land rays on the edges of the stops
    only where there are samples too, so a grid over the whole field and
    pupil is traced instead, whose rays on and near the edges fall between
    the samples.

    In each of these systems, no aperture but the stops blocks a ray of that
    grid.  Where another aperture cuts the beam, the corners of the cut are
    found only to within the spacing of the samples, which is much coarser
    than the chords at this few, so
    :func:`test_beam_footprint_is_cut_by_an_aperture_with_straight_edges`
    checks those at the default number of samples instead.
    """
    samples = 21
    rays = system.raytrace(
        field=_grid_vertices("field", 6),
        pupil=_grid_vertices("pupil", 30),
        efficiency=False,
    ).outputs
    unvignetted = rays.unvignetted[{system.axis_surface: ~0}]
    axis = ("field_x", "field_y", "pupil_x", "pupil_y")
    for index, surface in enumerate(system.surfaces_all):
        result = system.beam_footprint(
            index=index,
            samples_field_stop=samples,
            samples_pupil_stop=samples,
        )
        vertices = result.vertices
        position = rays.position[{system.axis_surface: index}]
        if surface.transformation is not None:
            position = surface.transformation.inverse(position)
        reach = _support(position.xy, axis=axis, where=unvignetted)
        reach_outline = _support(vertices.xy, axis="vertex")
        size = np.maximum(vertices.x.ptp("vertex"), vertices.y.ptp("vertex"))
        assert np.all(reach <= reach_outline + _sagitta(samples) * size)


def test_beam_footprint_at_other_wavelengths() -> None:
    """
    Outlines at wavelengths other than those of the default grid, along an
    axis of their own, are each the outline of the same system with its
    default grid at that wavelength alone, and the grating of
    :obj:`_system_grazing` moves them across the sensor.
    """
    system = _system_grazing
    axis = "_wavelength"
    wavelength = na.linspace(500, 600, axis=axis, num=3) * u.nm
    index = len(system.surfaces_all) - 1
    kwargs = dict(samples_field_stop=21, samples_pupil_stop=21)

    result = system.beam_footprint(index, wavelength=wavelength, **kwargs)
    reach = _support(result.vertices.xy, axis="vertex")
    assert axis in na.shape(reach)

    expected = [
        _support(
            dataclasses.replace(
                system,
                grid_input=dataclasses.replace(
                    system.grid_input,
                    wavelength=wavelength[{axis: i}],
                ),
            )
            .beam_footprint(index, **kwargs)
            .vertices.xy,
            axis="vertex",
        )
        for i in range(wavelength.shape[axis])
    ]
    expected = na.stack(expected, axis=axis)
    assert np.allclose(reach, expected, rtol=0, atol=1 * u.um)

    # the grating disperses the outline by a few millimeters
    shift = reach[{axis: ~0}] - reach[{axis: 0}]
    assert np.max(np.abs(shift)) > 1 * u.mm


def test_beam_section_on_a_flat_surface_is_the_footprint() -> None:
    """
    In the plane of a flat surface, the section of the legs on either side of
    it is the footprint of the beam on that surface, at every wavelength.

    The systems are moved rigidly first, so that a section left in the frame
    of the system, rather than in that of the plane, is caught.
    """
    kwargs = dict(samples_field_stop=21, samples_pupil_stop=21)
    wavelength = na.linspace(500, 600, axis="_wavelength", num=2) * u.nm
    for system, index, legs in [
        (_system_newtonian, 2, (1, 2)),
        (_system_grazing, 3, (2,)),
    ]:
        system = _moved_rigidly(system, _motion_rigid)
        footprint = system.beam_footprint(index, wavelength=wavelength, **kwargs)
        section = system.beam_section(
            transformation=system.surfaces_all[index].transformation,
            wavelength=wavelength,
            **kwargs,
        )
        assert isinstance(section, optika.apertures.PolygonalAperture)
        for leg in legs:
            assert np.allclose(
                _support(
                    points=section.vertices.xy[{system.axis_surface: leg}],
                    axis="vertex",
                ),
                _support(footprint.vertices.xy, axis="vertex"),
                rtol=0,
                atol=1e-6 * u.mm,
            )


@pytest.mark.parametrize(
    argnames="system,z,crosses",
    argvalues=[
        # between the pupil stop and the sensor, where the light entering the
        # telescope passes too
        (_system_newtonian, 100 * u.mm, [True, False, True]),
        # upstream of every surface, where light from infinity comes from
        (_system_newtonian, -1000 * u.mm, [True, False, False]),
        # behind the primary mirror, where no light goes
        (_system_newtonian, 1000 * u.mm, [False, False, False]),
        # between the object and the mirror, with the object nearer than
        # the sensor
        (_system_rotated_object, -100 * u.mm, [True, True]),
        # upstream of the object, where no light comes from since it is not
        # at infinity
        (_system_rotated_object, 50 * u.mm, [False, True]),
    ],
)
def test_beam_section_holds_the_rays_crossing_the_plane(
    system: optika.systems.AbstractSequentialSystem,
    z: u.Quantity,
    crosses: list[bool],
) -> None:
    """
    The section of each leg which crosses a tilted plane holds every ray on
    that leg, found here by interpolating between the surfaces at either end,
    and reaches little farther than they do.
    """
    samples = 21
    plane = na.transformations.TransformationList(
        [
            na.transformations.Cartesian3dRotationY(10 * u.deg),
            na.transformations.Cartesian3dTranslation(z=z),
        ]
    )
    rays = system.raytrace(
        field=_grid_vertices("field", 6),
        pupil=_grid_vertices("pupil", 30),
        efficiency=False,
    ).outputs
    unvignetted = rays.unvignetted[{system.axis_surface: ~0}]

    section = system.beam_section(
        transformation=plane,
        samples_field_stop=samples,
        samples_pupil_stop=samples,
    )
    vertices = section.vertices
    assert na.shape(vertices)[system.axis_surface] == len(crosses)

    for leg, is_crossed in enumerate(crosses):
        outline = vertices[{system.axis_surface: leg}]
        assert np.all(np.isfinite(outline.x) == is_crossed)
        if not is_crossed:
            continue
        a = plane.inverse(rays.position[{system.axis_surface: leg}])
        b = plane.inverse(rays.position[{system.axis_surface: leg + 1}])
        crossing = a + (b - a) * (a.z / (a.z - b.z))
        assert np.allclose(crossing.z, 0 * u.mm, atol=1e-9 * u.mm)
        reach = _support(
            points=crossing.xy,
            axis=("field_x", "field_y", "pupil_x", "pupil_y"),
            where=unvignetted,
        )
        reach_outline = _support(outline.xy, axis="vertex")
        size = np.maximum(outline.x.ptp("vertex"), outline.y.ptp("vertex"))
        assert np.all(reach <= reach_outline + _sagitta(samples) * size)
        assert np.all(reach_outline <= reach + 0.1 * size)


def test_beam_section_ignores_a_leg_against_the_light() -> None:
    """
    A surface placed upstream of the one before it is reached by extending the
    rays backward, where there is no light which the leg before does not
    already have, and the leg after starts where the light was before that.
    """

    def flat(z: u.Quantity) -> optika.surfaces.Surface:
        """An empty surface at the given position along the optic axis."""
        return optika.surfaces.Surface(
            transformation=na.transformations.Cartesian3dTranslation(z=z),
        )

    system = dataclasses.replace(
        _system_newtonian,
        surfaces=[
            flat(300 * u.mm),
            flat(100 * u.mm),
            *_system_newtonian.surfaces,
        ],
    )
    kwargs = dict(samples_field_stop=21, samples_pupil_stop=21)

    def crosses(
        system: optika.systems.AbstractSequentialSystem,
        z: u.Quantity,
    ) -> list[bool]:
        """Which legs of a system cross the plane at the given position."""
        section = system.beam_section(
            transformation=na.transformations.Cartesian3dTranslation(z=z),
            **kwargs,
        )
        result = np.isfinite(section.vertices.x).all("vertex")
        return result.ndarray_aligned((system.axis_surface,)).tolist()

    # The light passes 200 mm on its way in, on the first leg, and not again
    # until it has come back from the primary at 500 mm.
    assert crosses(system, 200 * u.mm) == [True, False, False, False, True]
    assert crosses(system, 350 * u.mm) == [False, False, True, True, False]

    # An empty surface behind the primary, which the light never reaches,
    # leaves nothing to cross there on the leg after it either.
    system = dataclasses.replace(
        _system_newtonian,
        surfaces=[
            _system_newtonian.surfaces[0],
            flat(600 * u.mm),
            *_system_newtonian.surfaces[1:],
        ],
    )
    assert crosses(system, 550 * u.mm) == [False, False, False, False]
    assert crosses(system, 350 * u.mm) == [True, False, True, False]


def _pupil_shared_box(
    a: optika.systems.AbstractSequentialSystem,
    grid: optika.vectors.ObjectVectorArray,
) -> na.AbstractCartesian2dVectorArray:
    """
    The pupil of `grid` denormalized onto the box shared by every field
    point, which is what the system falls back to without a per-field fit.
    """
    return a._denormalize_interval(grid.pupil, lower=a.pupil_min, upper=a.pupil_max)


def test_rayfunction_stops_leaves_out_the_center_it_was_solved_with():
    """
    :attr:`rayfunction_stops` is the outline of the field, so the rays through
    the center of the field stop, which are solved along with it for the sake
    of the pupil fit, are not among them.
    """
    a = _system_newtonian
    with_center = a._rayfunction_stops_with_center
    outline = a.rayfunction_stops
    axis_wire, axis_edge = a.axis_pupil_stop, a.axis_field_stop

    assert na.shape(with_center)[axis_edge] == na.shape(outline)[axis_edge] + 1

    # and it is the same solve, not a second one
    kept = with_center.outputs[{axis_edge: slice(None, -1)}]
    assert np.all(kept.position == outline.outputs.position)

    # the extra sample sits inside the outline of the field
    field, _ = a._field_and_pupil(with_center.outputs)
    center = field[{axis_edge: -1}].mean(axis_wire)
    edge = field[{axis_edge: slice(None, -1)}]
    assert np.all(center.x > edge.x.min())
    assert np.all(center.x < edge.x.max())
    assert np.all(center.y > edge.y.min())
    assert np.all(center.y < edge.y.max())


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[_system_newtonian, _system_grazing],
)
def test_pupil_fit_resolves_the_entrance_pupil_per_field(
    a: optika.systems.AbstractSequentialSystem,
):
    """
    The entrance pupil is denormalized per field point, from a fit which
    reproduces the pupil of every point along the edge of the field, and which
    is narrower at the center of the field than the box shared by every field
    point, since the pupil of these systems walks across the field.
    """
    wavelength = a.grid_input.wavelength
    stops = a._calc_rayfunction_stops(wavelength)
    fit_min, fit_max = a._calc_pupil_fit(wavelength, stops)

    # the field and pupil along the edge of both stops, in whichever of angle
    # and position each is measured in for this object
    field = a.field_boundary
    pupil = a.pupil_boundary

    # the axis along the edge of the pupil stop, whichever stop axis the pupil
    # grid was swept over
    axis_wire = a.axis_pupil_stop
    axis_edge = a.axis_field_stop

    width = pupil.max(a.axis_stops) - pupil.min(a.axis_stops)
    tolerance = 1e-5 * width

    # the fit reproduces the pupil at every point along the edge of the field
    field_edge = field.mean(axis_wire)
    x = optika.vectors.SceneVectorArray(wavelength, field_edge)
    error_min = np.abs(fit_min(x).outputs - pupil.min(axis_wire))
    error_max = np.abs(fit_max(x).outputs - pupil.max(axis_wire))
    assert np.all(error_min.x < tolerance.x)
    assert np.all(error_min.y < tolerance.y)
    assert np.all(error_max.x < tolerance.x)
    assert np.all(error_max.y < tolerance.y)

    # the pupil at the center of the field is narrower than the box shared by
    # every field point
    x_center = optika.vectors.SceneVectorArray(wavelength, field_edge.mean(axis_edge))
    width_center = fit_max(x_center).outputs - fit_min(x_center).outputs
    assert np.all(width_center.x < width.x)
    assert np.all(width_center.y < width.y)


def test_pupil_fit_is_made_against_an_uncertain_field():
    """
    The fit is made against the field as it actually is, uncertainty and all,
    so it reproduces the pupil of every sample of the distribution rather than
    only of the nominal value.

    An uncertain field stop is what makes the field uncertain here. The optics
    are untouched, so every sample sees the same quadratic relation between
    the pupil and the field, sampled at a different set of field points. A fit
    made against the nominal field alone would reproduce the nominal pupil and
    miss each sample by roughly the width of the distribution.
    """
    base = _system_newtonian
    radius = base.object.aperture.radius
    a = dataclasses.replace(
        base,
        object=dataclasses.replace(
            base.object,
            aperture=dataclasses.replace(
                base.object.aperture,
                radius=na.NormalUncertainScalarArray(
                    nominal=radius,
                    width=0.05 * radius,
                    num_distribution=5,
                    seed=42,
                ),
            ),
        ),
    )

    wavelength = a.grid_input.wavelength
    stops = a._calc_rayfunction_stops(wavelength)
    fit_min, fit_max = a._calc_pupil_fit(wavelength, stops)

    field = a.field_boundary
    pupil = a.pupil_boundary

    assert isinstance(field.x, na.AbstractUncertainScalarArray)
    assert isinstance(pupil.x, na.AbstractUncertainScalarArray)

    axis_wire = a.axis_pupil_stop

    width = pupil.max(a.axis_stops) - pupil.min(a.axis_stops)
    tolerance = 1e-5 * width

    x = optika.vectors.SceneVectorArray(wavelength, field.mean(axis_wire))
    error_min = np.abs(fit_min(x).outputs - pupil.min(axis_wire))
    error_max = np.abs(fit_max(x).outputs - pupil.max(axis_wire))

    # `np.all` leaves the distribution alone, since it is a batch axis, so
    # these hold sample by sample and not merely on the nominal value
    assert np.all(error_min.x < tolerance.x)
    assert np.all(error_min.y < tolerance.y)
    assert np.all(error_max.x < tolerance.x)
    assert np.all(error_max.y < tolerance.y)


def test_pupil_of_the_center_of_the_field_is_measured_on_a_translated_object():
    """
    The rays which find the pupil at the center of the field lie on the object
    surface itself, even when it is translated along the axis, since the
    entrance pupil is measured on the object.

    They are solved along with the rays which graze both stops and carried
    back to the object with them, so this holds for the same reason it holds
    for the outline of the field.
    """
    base = _system_newtonian
    shift = -500 * u.mm
    a = dataclasses.replace(
        base,
        object=dataclasses.replace(
            base.object,
            transformation=na.transformations.Cartesian3dTranslation(z=shift),
        ),
    )

    wavelength = a.grid_input.wavelength
    stops = a._calc_rayfunction_stops(wavelength)
    axis_edge = a.axis_field_stop
    center = stops.outputs[{axis_edge: -1}]

    # these come back in the object's own coordinates, as the stop rays do, so
    # carry them into the world's to say where the object actually is
    position = a.object.transformation(center.position)

    assert np.allclose(position.z, shift)


def test_models_are_invariant_under_a_rigid_motion():
    """
    The three models fit from a raytrace survive a rigid motion of the whole
    system, in the same way and for the same reason the rays do.

    Fit on one system rather than on all of them, since these need a
    wavelength grid on an axis of its own which not every system in this
    module has, and each one costs a raytrace of its own.

    The grid stops short of the edge of the field, for a sharper reason than
    :func:`AbstractTestAbstractSequentialSystem.test_rayfunction_is_invariant_under_a_rigid_motion`
    has. Both models fit through a mask built from ``unvignetted``, so a ray
    which the roundoff of a motion carries across an aperture edge does not
    merely move, it joins or leaves the fitted set, and a vignetted ray landed
    wherever it landed. With a grid running to the edge that moves the
    distortion model by tens of pixels; an interior grid holds it to roundoff.
    That is a fact about sampling on aperture edges rather than about frames,
    and the reason :obj:`_grid_field_rigid` stops short as well.
    """
    a = _system_grazing
    b = _moved_rigidly(a, _motion_rigid)

    wavelength = na.linspace(500, 600, axis="_rigid_wavelength", num=3) * u.nm
    kwargs = dict(
        wavelength=wavelength,
        field=_grid_field_rigid,
        pupil=_grid_pupil_rigid,
        degree=1,
    )

    distortion_a = a.distortion(**kwargs)
    distortion_b = b.distortion(**kwargs)
    sensor_a = distortion_a.coordinates_sensor
    sensor_b = distortion_b.coordinates_sensor
    assert (sensor_b - sensor_a).length.max() < 1e-6 * sensor_a.length.max()

    vignetting_a = a.vignetting(**kwargs)
    vignetting_b = b.vignetting(**kwargs)
    illumination_a = vignetting_a.illumination
    illumination_b = vignetting_b.illumination
    assert np.abs(illumination_b - illumination_a).max() < 1e-6

    # the sampling of this one is random, so hold it to a seed
    area_a = a.area_effective(wavelength=wavelength, seed_field=42, seed_pupil=42).area
    area_b = b.area_effective(wavelength=wavelength, seed_field=42, seed_pupil=42).area
    assert np.abs(area_b - area_a).max() < 1e-6 * np.abs(area_a).max()


def test_area_effective_gives_each_ray_the_pupil_of_its_own_field_point(
    monkeypatch,
):
    """
    Every ray the effective area traces is drawn inside the entrance pupil
    of the field position it was drawn at, and weighted by the area of its
    pupil cell there.

    The entrance pupil walks across the field, so the pupil at the center of
    a field cell is not the pupil of a ray drawn near the cell's edge. One box
    for the whole cell either clips the pupils near the edges, if it is the
    center's, or wastes rays outside their own pupil, if it is the union of
    the pupils at the vertices. On FURST the pupil walks eight times its own
    width across one cell of the default grid, and a union would waste nine
    rays in ten.
    """
    a = optika.systems.SequentialSystem(
        surfaces=_surfaces,
        sensor=_sensor,
        grid_input=_grid_input_wavelength,
    )
    axis_pupil = ("_pupil_x", "_pupil_y")
    shape_pupil = na.shape(a._pupil_vertices_default)
    num_cells = (shape_pupil["_pupil_x"] - 1) * (shape_pupil["_pupil_y"] - 1)

    # a pupil a fifth of the shared box wide which walks across seven tenths
    # of it, so the box moves by a third of its width per cell of the default
    # field grid, and stays inside the shared box at every field position
    lo, hi = a.pupil_min, a.pupil_max
    span = hi - lo
    center = (lo + hi) / 2
    field_center = (a.field_min + a.field_max) / 2
    field_half = (a.field_max - a.field_min) / 2

    def walk(sign):
        def fit(x: optika.vectors.SceneVectorArray) -> na.FunctionArray:
            normalized = (x.field - field_center) / field_half
            box_center = center + 0.35 * span * normalized
            return na.FunctionArray(x, box_center + sign * 0.1 * span)

        return fit

    # `pupil_fit` is a cached property, so this is what `_denormalize_grid` reads
    a.__dict__["pupil_fit"] = (walk(-1), walk(+1))

    captured = {}
    # every trace, public or not, goes through `_rayfunction`
    rayfunction = optika.systems.AbstractSequentialSystem._rayfunction

    def capture(self, **kwargs):
        captured.update(kwargs)
        return rayfunction(self, **kwargs)

    monkeypatch.setattr(
        optika.systems.AbstractSequentialSystem, "_rayfunction", capture
    )
    result = a.area_effective(seed_field=42, seed_pupil=42)
    assert np.all(np.isfinite(result.area))

    field = captured["field"]
    pupil = captured["pupil"]
    area = captured["intensity"]

    # the box at each ray's own field position, from the same calibration
    corners = a._denormalize_grid_from_rays(
        grid=optika.vectors.ObjectVectorArray(
            wavelength=captured["wavelength"],
            field=field,
            pupil=na.Cartesian2dVectorLinearSpace(
                start=-1,
                stop=1,
                axis=na.Cartesian2dVectorArray(*axis_pupil),
                num=2,
            ),
        ),
        rayfunction_stops=a.rayfunction_stops,
        pupil_fit=a.pupil_fit,
        normalized_field=False,
    ).pupil
    box_lo = corners.min(axis_pupil)
    box_hi = corners.max(axis_pupil)

    # the walk is real: the boxes are not all the same
    assert box_lo.x.ptp() > 0.5 * span.x.min()

    # every ray lies inside its own pupil
    assert np.all((box_lo.x <= pupil.x) & (pupil.x <= box_hi.x))
    assert np.all((box_lo.y <= pupil.y) & (pupil.y <= box_hi.y))

    # and is weighted by its share of that pupil and no other box
    box = box_hi - box_lo
    expected = box.x * box.y / num_cells
    assert np.all(np.abs(area - expected) <= 1e-9 * expected)


def test_a_physical_pupil_at_a_new_wavelength_skips_the_pupil_fit(monkeypatch):
    """
    A grid whose pupil is already physical has no use for the entrance pupil
    fit, so at a wavelength the caches were not built for only the stops are
    solved.
    """
    a = dataclasses.replace(_system_newtonian)
    wavelength = 1.01 * a.grid_input.wavelength

    # take the calibration away altogether, so that anything asking for it
    # fails by name rather than through a stub whose body must never run
    monkeypatch.delattr(optika.systems.AbstractSequentialSystem, "_calc_pupil_fit")

    # a grid which does need it now cannot be served, which is the control
    with pytest.raises(AttributeError, match="_calc_pupil_fit"):
        a._stops_and_pupil_fit(wavelength, normalized_pupil=True)

    stops, fit = a._stops_and_pupil_fit(wavelength, normalized_pupil=False)
    assert fit is None

    # the outline alone, as many samples as the outline the system exposes
    axis_edge = a.axis_field_stop
    assert na.shape(stops)[axis_edge] == na.shape(a.rayfunction_stops)[axis_edge]

    # and the same holds all the way through a raytrace
    grid = a.grid_input
    pupil = _pupil_shared_box(a, grid)
    rays = a.raytrace(
        wavelength=wavelength,
        field=grid.field,
        pupil=pupil,
        normalized_pupil=False,
        accumulate=False,
    )
    assert np.any(rays.outputs.unvignetted)


@pytest.mark.parametrize("coordinates_pupil", ["rectangular", "polar"])
def test_vignetting_weights_each_field_point_by_the_size_of_its_pupil(
    coordinates_pupil: str,
):
    """
    A field point which collects the same fraction of a pupil twice as wide
    collects four times the light, and the vignetting model says so.

    :meth:`area_effective` weights by the area of each pupil cell and averages
    the product over the field, so the two models multiply together to give
    the light collected at one field point only if this one carries how large
    that field point's pupil is.  Once the pupil is resolved per field point
    that is no longer shared, which is what makes the weight necessary.

    Every fixture in this module has a pupil whose area is the same across its
    field, so the rays are built here rather than traced.
    """
    a = dataclasses.replace(_system_newtonian, coordinates_pupil=coordinates_pupil)

    axis_wavelength = ("_vw",)
    axis_field = ("_vfx", "_vfy")
    axis_pupil = ("_vpx", "_vpy")

    # the pupil of the second column of the field is twice as wide
    width = na.ScalarArray(np.array([1.0, 2.0]), axes=("_vfx",))
    pupil = (
        na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray(*axis_pupil),
            num=3,
        )
        * width
        * u.mm
    )

    vertices_field = (
        na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray(*axis_field),
            num=3,
        )
        * u.deg
    )

    inputs = optika.vectors.ObjectVectorArray(
        wavelength=na.linspace(500, 600, axis=axis_wavelength[0], num=2) * u.nm,
        field=vertices_field.broadcast_to(na.shape(vertices_field)).cell_centers(
            axis=axis_field,
        ),
        pupil=pupil,
    )
    shape = na.shape_broadcasted(inputs.wavelength, inputs.field, inputs.pupil)
    # every ray lands on the middle of the sensor
    rays = optika.rays.RayFunctionArray(
        inputs=inputs,
        outputs=optika.rays.RayVectorArray(
            position=na.broadcast_to(na.Cartesian3dVectorArray() * u.mm, shape),
            unvignetted=na.broadcast_to(na.ScalarArray(np.array(True)), shape),
        ),
    )

    # one ray per cell, each carrying the area of its own cell, as every
    # model fit to a stratified trace does
    area = np.abs(pupil.volume_cell(axis=axis_pupil))
    rays = rays[{axis_pupil[0]: slice(None, -1), axis_pupil[1]: slice(None, -1)}]
    coordinates_scene = na.SpectralPositionalVectorArray(
        wavelength=inputs.wavelength,
        position=vertices_field,
    )
    model = a._fit_vignetting(
        rays=rays,
        area=area,
        coordinates_scene=coordinates_scene,
        **_domains(
            system=a,
            rays=rays,
            coordinates_scene=coordinates_scene,
            # a field of view which holds every field position
            field_of_view=optika.apertures.CircularAperture(10 * u.deg),
            axis_pupil=axis_pupil,
            axis_field=axis_field,
        ),
        axis_wavelength=axis_wavelength,
        axis_field=axis_field,
        axis_pupil=axis_pupil,
        degree=1,
    )

    # every ray survives, so the whole difference is the size of the pupil
    illumination = model.illumination
    narrow = illumination[{"_vfx": 0}].mean()
    wide = illumination[{"_vfx": 1}].mean()
    assert np.allclose((wide / narrow).ndarray, 4)


def test_vignetting_is_normalized_over_field_positions_off_the_sensor_too():
    """
    Every field position inside the field of view counts toward the
    normalization of the vignetting model, whether or not its light lands on
    the sensor, while only those whose light does are fit.

    A spectrograph can image part of its field of view off the sensor at one
    wavelength and not at another.  Normalizing each wavelength over only the
    field positions it puts on the sensor normalizes them over different
    parts of the field, which shifts one wavelength's illumination against
    the others' wherever the vignetting varies across the field, and a model
    which is a polynomial in wavelength cannot follow the step.  On ESIS it
    doubled the residual of the linear fit at every wavelength.

    Here the illumination falls across the field, and the light of the
    brightest column lands off the sensor.
    """
    a = _system_newtonian

    axis_wavelength = ("_vw",)
    axis_field = ("_vfx", "_vfy")
    axis_pupil = ("_vpx", "_vpy")
    num = 4

    def grid(
        axis: tuple[str, str],
        unit: u.UnitBase,
    ) -> na.AbstractCartesian2dVectorArray:
        vertices = na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray(*axis),
            num=num + 1,
        )
        return vertices * unit

    vertices_field = grid(axis_field, u.deg)
    vertices_pupil = grid(axis_pupil, u.mm)
    inputs = optika.vectors.ObjectVectorArray(
        wavelength=na.linspace(500, 600, axis=axis_wavelength[0], num=2) * u.nm,
        field=vertices_field.broadcast_to(na.shape(vertices_field)).cell_centers(
            axis=axis_field,
        ),
        pupil=vertices_pupil.broadcast_to(na.shape(vertices_pupil)).cell_centers(
            axis=axis_pupil,
        ),
    )

    # column i of the field passes the last num - i columns of its pupil,
    # so the illumination falls across the field, and the light of column 0
    # lands far beyond the edge of the sensor
    shape = dict.fromkeys(axis_field + axis_pupil, num)
    index = na.indices(shape)
    unvignetted = index[axis_pupil[0]] >= index[axis_field[0]]
    unvignetted = na.broadcast_to(unvignetted, shape)
    x = np.where(index[axis_field[0]] == 0, 1e3, 0.0) * u.mm
    position = na.Cartesian3dVectorArray(
        x=na.broadcast_to(x, shape),
        y=0 * u.mm,
        z=0 * u.mm,
    )
    rays = optika.rays.RayFunctionArray(
        inputs=inputs,
        outputs=optika.rays.RayVectorArray(position=position, unvignetted=unvignetted),
    )

    coordinates_scene = na.SpectralPositionalVectorArray(
        wavelength=inputs.wavelength,
        position=vertices_field,
    )
    model = a._fit_vignetting(
        rays=rays,
        area=np.abs(vertices_pupil.volume_cell(axis=axis_pupil)),
        coordinates_scene=coordinates_scene,
        **_domains(
            system=a,
            rays=rays,
            coordinates_scene=coordinates_scene,
            # a field of view which holds every field position
            field_of_view=optika.apertures.CircularAperture(10 * u.deg),
            axis_pupil=axis_pupil,
            axis_field=axis_field,
        ),
        axis_wavelength=axis_wavelength,
        axis_field=axis_field,
        axis_pupil=axis_pupil,
        degree=1,
    )

    # the column whose light misses the sensor is not fit
    where = na.broadcast_to(model.where, model.illumination.shape)
    assert not np.any(where[{"_vfx": 0}])
    assert np.all(where[{"_vfx": slice(1, None)}])

    # but it is normalized over, along with every other field position
    mean = model.illumination.mean(axis_field)
    assert np.allclose(mean, 1)

    # which normalizing over the fitted columns alone would not have given
    mean_fit = model.illumination[{"_vfx": slice(1, None)}].mean(axis_field)
    assert np.all(mean_fit < 0.9)


def test_pupil_fit_is_anchored_at_the_center_of_the_field_at_every_sampling():
    """
    The sample the pupil fit is anchored on sits at the center of the field
    however finely the stops are sampled, and the fit there is the same
    between samplings which resolve the pupil's extent.

    The center is the middle of the field stop's wire, which is exact at every
    sampling. The extent of the pupil found there is read off a polygon with
    `samples_pupil_stop` vertices, like every other sample of the fit, and a
    polygon too coarse to reach the pupil's extrema falls short at the center
    exactly as it does along the edge: an 11-point wire, whose ten distinct
    vertices sit 36 degrees apart and never at 90, misses a circle's extent
    in y. The two samplings compared below both reach it.
    """
    a = _system_newtonian
    wavelength = a.grid_input.wavelength
    zero = optika.vectors.SceneVectorArray(
        wavelength,
        na.Cartesian2dVectorArray(0, 0) * na.unit(a.field_boundary.x),
    )

    fits = {}
    for samples in [11, 21, 41]:
        stops = a._calc_rayfunction_stops(
            wavelength_input=wavelength,
            samples_field_stop=samples,
            samples_pupil_stop=samples,
        )

        # the anchor is at the center of the field at every sampling
        field, _ = a._field_and_pupil(stops.outputs)
        center = field[{a.axis_field_stop: -1}].mean(a.axis_pupil_stop)
        assert np.abs(center.x) < 1e-12 * na.unit(center.x)
        assert np.abs(center.y) < 1e-12 * na.unit(center.y)

        if samples > 11:
            fit_min, fit_max = a._calc_pupil_fit(wavelength, stops)
            fits[samples] = fit_min(zero).outputs, fit_max(zero).outputs

    lo_coarse, hi_coarse = fits[21]
    lo_fine, hi_fine = fits[41]
    width = (hi_fine - lo_fine).length
    assert (lo_coarse - lo_fine).length < 1e-9 * width
    assert (hi_coarse - hi_fine).length < 1e-9 * width


def test_pupil_calibration_does_not_swallow_an_unrelated_error(monkeypatch):
    """
    Only a design matrix which cannot be inverted falls back to the shared
    box.

    A :class:`ValueError` from anywhere else in the fit is a system built
    wrong or a mistake in the fit itself, and turning it into a pupil which
    silently stops being resolved per field point would hide it.
    """
    a = dataclasses.replace(_system_newtonian)

    def fail(*args, **kwargs):
        raise ValueError("this is not a singular matrix")

    monkeypatch.setattr(na.PolynomialFitFunctionArray, "from_degree", fail)

    wavelength = a.grid_input.wavelength
    stops = a._calc_rayfunction_stops(wavelength)
    with pytest.raises(ValueError, match="not a singular matrix"):
        a._calc_pupil_fit(wavelength, stops)


def test_pupil_denormalization_falls_back_when_a_corner_is_not_a_number():
    """
    A pupil corner which is not a number falls back to the box shared by every
    field point, in the same way a collapsed one does.

    Testing the healthy case and negating it, rather than testing for the
    broken one, is what makes this hold: a comparison against a NaN is false
    either way round, so a guard written the other way would pass the NaN
    through and turn every ray at that field point into a NaN silently.
    """
    a = dataclasses.replace(_system_newtonian)

    wavelength = a.grid_input.wavelength
    stops = a._calc_rayfunction_stops(wavelength)
    fit_min, fit_max = a._calc_pupil_fit(wavelength, stops)

    # poison the fit so that it evaluates to NaN at every field point
    nan = np.nan * na.unit(fit_min.outputs.x)
    fit_min = dataclasses.replace(
        fit_min,
        outputs=na.Cartesian2dVectorArray(x=nan, y=nan),
    )
    # `pupil_fit` is a cached property, so this is what `_denormalize_grid` reads
    a.__dict__["pupil_fit"] = (fit_min, fit_max)

    grid = a.grid_input
    result = a._denormalize_grid(grid)

    assert not np.any(np.isnan(result.pupil.x.ndarray))
    assert not np.any(np.isnan(result.pupil.y.ndarray))

    # the fallback is the shared box, exactly as when the fit is singular
    expected = _pupil_shared_box(a, grid)
    assert np.allclose(result.pupil.x, expected.x)
    assert np.allclose(result.pupil.y, expected.y)


def test_pupil_denormalization_falls_back_when_the_fit_is_singular():
    """
    A field stop whose outline is degenerate in one component leaves the
    least-squares fit of the pupil with a singular design matrix.  That is the
    one way the calibration can fail on its own, since the rays through the
    center of the field are solved along with the stops and fail only with
    them, and it falls back to the box shared by every field point rather than
    failing a raytrace which the shared box would have carried out.

    The fit solves for its coefficients lazily, so forcing the solve is what
    keeps this failure inside the fallback.
    """
    base = _system_newtonian
    a = dataclasses.replace(
        base,
        object=dataclasses.replace(
            base.object,
            aperture=optika.apertures.RectangularAperture(
                half_width=na.Cartesian2dVectorArray(
                    x=np.sin(0.05 * u.deg),
                    y=0 * u.dimensionless_unscaled,
                ),
            ),
        ),
    )

    wavelength = a.grid_input.wavelength
    stops = a._calc_rayfunction_stops(wavelength)
    assert a._calc_pupil_fit(wavelength, stops) is None

    # the pupil is the shared box, as it was before the fit existed
    grid = a.grid_input
    result = a._denormalize_grid(grid)
    expected = _pupil_shared_box(a, grid)
    assert np.allclose(result.pupil.x, expected.x)
    assert np.allclose(result.pupil.y, expected.y)

    rays = a.raytrace(accumulate=False)
    assert np.any(rays.outputs.unvignetted)


def test_stops_and_pupil_are_solved_once_at_the_default_wavelength(monkeypatch):
    """
    Denormalizing a grid needs the stop rays and the entrance-pupil fit, and
    both depend on nothing but the wavelength.  A caller working at the
    system's own input wavelengths must pay for each of them once, however
    many times it traces.
    """
    a = dataclasses.replace(_system_newtonian)

    calls = dict(stops=0, fit=0)

    solve_stops = type(a)._calc_rayfunction_stops
    solve_fit = type(a)._calc_pupil_fit

    def count_stops(self, *args, **kwargs):
        calls["stops"] += 1
        return solve_stops(self, *args, **kwargs)

    def count_fit(self, *args, **kwargs):
        calls["fit"] += 1
        return solve_fit(self, *args, **kwargs)

    monkeypatch.setattr(type(a), "_calc_rayfunction_stops", count_stops)
    monkeypatch.setattr(type(a), "_calc_pupil_fit", count_fit)

    grid = a.grid_input
    for _ in range(3):
        a.raytrace(field=grid.field, pupil=grid.pupil, accumulate=False)

    assert calls["stops"] == 1
    assert calls["fit"] == 1

    # a wavelength the caches were not solved at is solved from scratch
    a.raytrace(
        wavelength=grid.wavelength + 1 * u.nm,
        field=grid.field,
        pupil=grid.pupil,
        accumulate=False,
    )

    assert calls["stops"] == 2
    assert calls["fit"] == 2


def test_solve_rays_launches_from_a_translated_surface():
    """
    The rays the stop solver finds are launched from the surface it is given,
    in global coordinates, even when that surface is translated along the
    axis.  The solver fixes them in the local coordinates of that surface, so
    it must carry every trial, and the result, into global coordinates, or a
    translated surface launches them from the wrong depth and a ray with any
    angle to the axis misses the surfaces it should strike.
    """
    base = _system_newtonian
    shift = -500 * u.mm
    a = dataclasses.replace(
        base,
        object=dataclasses.replace(
            base.object,
            transformation=na.transformations.Cartesian3dTranslation(z=shift),
        ),
    )

    surfaces = a.surfaces_all
    subsystem = surfaces[: a.index_pupil_stop + 1]
    obj = subsystem[0]
    pupil_stop = subsystem[~0]

    grid_first = obj.aperture.wire(num=5)
    grid_first = na.Cartesian2dVectorArray(grid_first.x, grid_first.y)
    grid_last = pupil_stop.aperture.wire(num=5)
    grid_last = na.Cartesian2dVectorArray(grid_last.x, grid_last.y)

    rays = a._solve_rays(subsystem, grid_first, grid_last, a.grid_input.wavelength)

    assert np.allclose(rays.position.z, shift)


def test_plot_unit():
    """
    The whole system is drawn in the unit asked for, rays included.

    :func:`astropy.visualization.quantity_support` reconciles units on a 2D
    axes but not on a 3D one, where a part described in microns is drawn a
    thousand times larger than the millimeters around it.
    """

    def extent(unit: u.UnitBase) -> float:
        """The largest magnitude handed to matplotlib, surfaces and rays alike."""
        fig, ax = plt.subplots()
        try:
            _system_newtonian.plot(ax=ax, components=("z", "x"), unit=unit)
            x = np.concatenate(
                [
                    np.asarray(getattr(line.get_xdata(), "value", line.get_xdata()))
                    for line in ax.lines
                ]
            )
            return float(np.max(np.abs(x)))
        finally:
            plt.close(fig)

    assert extent(u.um) == pytest.approx(1000 * extent(u.mm))


def test_plot_kwargs_plot():
    """A system can carry the keywords its surfaces are to be drawn with."""
    color = "tab:red"
    system = dataclasses.replace(
        _system_newtonian,
        kwargs_plot=dict(color=color),
    )

    fig, ax = plt.subplots()
    system.plot(ax=ax, components=("z", "x"), plot_rays=False)
    colors = [line.get_color() for line in ax.lines]
    plt.close(fig)

    assert colors
    assert all(c == color for c in colors)


def test_field_stop_default():
    """
    With no surface marked as the field stop, the first one becomes it.

    A system needs a field stop to define its field of view, so rather than
    refuse to trace a system which does not name one, the object surface is
    taken to be it.
    """
    system = optika.systems.SequentialSystem(
        surfaces=_surfaces,
        sensor=dataclasses.replace(_sensor, is_field_stop=False),
        grid_input=_grid_input,
    )

    assert system.index_field_stop == 0
    assert system.surfaces_all[0].is_field_stop


def test_index_pupil_stop_undefined():
    """
    A system which names no pupil stop cannot say where its pupil is.

    Unlike the field stop there is no sensible surface to fall back on, since
    the pupil is a property of the optics rather than of the frame.
    """
    system = optika.systems.SequentialSystem(
        surfaces=[dataclasses.replace(_surfaces[0], is_pupil_stop=False)],
        sensor=_sensor,
        grid_input=_grid_input,
    )

    with pytest.raises(ValueError, match="Pupil stop is not defined"):
        system.index_pupil_stop


_object_translated = optika.surfaces.Surface(
    aperture=optika.apertures.CircularAperture(10 * u.mm),
    transformation=na.transformations.Cartesian3dTranslation(z=-10 * u.mm),
)
"""An object surface placed away from the origin of the system."""


def test_object_transformation():
    """
    The rays start on the object surface wherever that surface has been put.

    The object carries its own transformation, like any other surface, and the
    rays are given in the coordinates of the system rather than of the object.
    """
    system = optika.systems.SequentialSystem(
        object=_object_translated,
        surfaces=_surfaces,
        sensor=_sensor,
        grid_input=_grid_input,
    )

    raytrace = system.raytrace(axis="surface")
    z = raytrace.outputs.position.z[dict(surface=0)]

    assert np.all(z == _object_translated.transformation.z)


def test_stops_afocal():
    """
    A system whose image is at infinity is solved in angle at the far stop.

    The stop nearer the object is measured in millimeters and the one further
    away in direction cosines, so the rays are matched to the second stop by
    the direction they leave in rather than by where they land.
    """
    system = optika.systems.SequentialSystem(
        object=optika.surfaces.Surface(
            aperture=optika.apertures.CircularAperture(1 * u.mm),
            is_pupil_stop=True,
        ),
        surfaces=[
            optika.surfaces.Surface(
                name="exit",
                aperture=optika.apertures.CircularAperture(0.05),
                is_field_stop=True,
                transformation=na.transformations.Cartesian3dTranslation(
                    z=100 * u.mm,
                ),
            ),
        ],
        grid_input=_grid_input,
    )

    result = system.rayfunction_stops

    # the rays leave at every angle the far stop admits, and from everywhere
    # on the near one
    direction = np.max(np.abs(result.outputs.direction.x))
    position = np.max(np.abs(result.outputs.position.x))

    assert float(na.value(direction).ndarray) == pytest.approx(0.05)
    assert float(na.value(position.to(u.mm)).ndarray) == pytest.approx(1)


def test_plot_rays_3d_is_a_collection():
    """
    On a 3D axes the rays are drawn as collections, one per segment.

    A line is not sorted into a 3D scene at all: it keeps the zorder it was
    given, and at the default that is below every filled surface, so a beam
    disappears behind the first optic it crosses instead of reaching it.
    """
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    result = _system_newtonian.plot(
        ax=ax,
        components=("z", "x", "y"),
        plot_rays=True,
    )

    rays = [a for a in np.atleast_1d(result["rays"].ndarray).flat if a is not None]
    plt.close(fig)

    assert rays
    for artist in rays:
        assert isinstance(artist, mpl_toolkits.mplot3d.art3d.Line3DCollection)

    # a segment for every gap between surfaces
    axis = _system_newtonian.axis_surface
    assert na.shape(result["rays"])[axis] == len(_system_newtonian.surfaces_all) - 1


def test_plot_rays_2d_is_a_line():
    """On a 2D axes the rays are still drawn as ordinary lines."""
    fig, ax = plt.subplots()

    result = _system_newtonian.plot(
        ax=ax,
        components=("z", "x"),
        plot_rays=True,
    )

    rays = [a for a in np.atleast_1d(result["rays"].ndarray).flat if a is not None]
    plt.close(fig)

    assert rays
    for artist in rays:
        assert isinstance(artist, matplotlib.lines.Line2D)


def test_area_effective_is_reproducible_when_seeded():
    """
    The seeds fix the sampling, and so fix the answer, and each of them
    moves it.

    The field and the pupil are sampled at a point drawn inside each cell,
    which keeps the quadrature from aliasing against an edge but leaves the
    result a little different for every sample. Anything which must be
    reproduced, such as a figure in an article, needs to be able to ask for
    the same sample twice.
    """
    system = optika.systems.SequentialSystem(
        surfaces=_surfaces,
        sensor=_sensor,
        grid_input=_grid_input_wavelength,
    )
    wavelength = _grid_input_wavelength.wavelength

    def area(seed_field: int, seed_pupil: int) -> na.AbstractScalar:
        return system.area_effective(
            wavelength=wavelength,
            seed_field=seed_field,
            seed_pupil=seed_pupil,
        )(wavelength)

    a = area(42, 42)
    b = area(42, 42)

    assert np.all(a == b)
    assert np.any(a != area(43, 42))
    assert np.any(a != area(42, 43))


def _spy_results(monkeypatch: pytest.MonkeyPatch, name: str) -> list[Any]:
    """Record what each call to the named method of the system returns."""
    method = getattr(optika.systems.SequentialSystem, name)
    results = []

    def spy(self: optika.systems.SequentialSystem, *args: Any, **kwargs: Any) -> Any:
        result = method(self, *args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(optika.systems.SequentialSystem, name, spy)
    return results


def _spy_arguments(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> list[dict[str, Any]]:
    """Record the keyword arguments of each call to the named method."""
    method = getattr(optika.systems.SequentialSystem, name)
    arguments = []

    def spy(self: optika.systems.SequentialSystem, *args: Any, **kwargs: Any) -> Any:
        arguments.append(kwargs)
        return method(self, *args, **kwargs)

    monkeypatch.setattr(optika.systems.SequentialSystem, name, spy)
    return arguments


def _domains(
    system: optika.systems.AbstractSequentialSystem,
    rays: optika.rays.RayFunctionArray,
    coordinates_scene: na.AbstractSpectralPositionalVectorArray,
    field_of_view: optika.apertures.AbstractAperture,
    axis_pupil: tuple[str, str],
    axis_field: tuple[str, str],
) -> dict[str, na.AbstractScalar]:
    """
    The field cells a fit is fit over and the field positions it is averaged
    over, as the public methods work them out before handing rays to a fit.
    """
    on_sensor = system._on_sensor(rays, axis_pupil)
    return dict(
        where=system._where_fit(
            on_sensor=on_sensor,
            coordinates_scene=coordinates_scene,
            field_of_view=field_of_view,
            axis_field=axis_field,
        ),
        inside=system._inside(
            rays=rays,
            on_sensor=on_sensor,
            field_of_view=field_of_view,
            axis_pupil=axis_pupil,
            axis_field=axis_field,
        ),
    )


def _system_linearize() -> optika.systems.SequentialSystem:
    """The system the `linearize` tests below are run on."""
    return optika.systems.SequentialSystem(
        surfaces=_surfaces,
        sensor=_sensor,
        grid_input=_grid_input_wavelength,
    )


def test_linearize_traces_once(monkeypatch):
    """
    Every model of the linearized system is fit to one set of rays.

    The distortion and vignetting models used to be fit at the cell centers
    and the effective area to a sample drawn inside each cell, which cost a
    second trace and gave the two halves of the system different quadrature
    errors.
    """
    calls = _spy_results(monkeypatch, "_rayfunction")

    _system_linearize().linearize(degree=1)

    assert len(calls) == 1


def test_linearize_draws_the_pupil_at_every_field_point(monkeypatch):
    """
    Each field point of the linearized system gets its own sample of the
    pupil.

    A single sample reused at every field point has a bias which depends on
    where the edge of an aperture falls across it, and in a dispersive
    system that is nearly a function of one field coordinate alone, so every
    field point along the other coordinate inherits the same bias and the
    vignetting model comes out in bands (sun-data/optika#234).

    The assertion is on the *normalized* pupil, before it is mapped onto the
    entrance pupil of each field point.  The physical pupil varies across the
    field whatever the sampling, since each field point has its own entrance
    pupil, so asserting on it would hold even for one shared lattice.
    """
    calls = _spy_arguments(monkeypatch, "_denormalize_grid_from_rays")

    axis_field = ("field_x", "field_y")
    axis_pupil = ("pupil_x", "pupil_y")
    num = 5
    field = na.Cartesian2dVectorLinearSpace(
        start=-1,
        stop=1,
        axis=na.Cartesian2dVectorArray(*axis_field),
        num=num,
    )
    pupil = na.Cartesian2dVectorLinearSpace(
        start=-1,
        stop=1,
        axis=na.Cartesian2dVectorArray(*axis_pupil),
        num=num,
    )

    _system_linearize().linearize(field=field, pupil=pupil, degree=1)

    # the first call is the one which makes the sampled grid physical
    pupil_sampled = calls[0]["grid"].pupil

    # the sampled pupil carries the field axes, and two field points in the
    # same column do not share a lattice
    shape = na.shape(pupil_sampled)
    assert all(ax in shape for ax in axis_field)
    assert np.any((pupil_sampled.x[{"field_y": 0}] != pupil_sampled.x[{"field_y": 1}]))


def test_linearize_is_reproducible():
    """
    Linearizing the same system twice gives the same models.

    Every model is fit to rays drawn at random inside each cell, so without
    a fixed seed a linear system would be a different forward operator on
    every call, and code which builds one to make images and another to
    invert them would silently be using two of them.
    """
    system = _system_linearize()
    wavelength = _grid_input_wavelength.wavelength

    a = system.linearize(degree=1)
    b = system.linearize(degree=1)
    c = system.linearize(degree=1, seed_field=43, seed_pupil=43)

    def models(
        system: optika.systems.LinearSystem,
    ) -> tuple[na.AbstractArray, ...]:
        return (
            system.area_effective(wavelength),
            system.distortion.coordinates_sensor,
            system.vignetting.illumination,
        )

    # the default seed, so two calls agree
    for x, y in zip(models(a), models(b)):
        assert np.all(x == y)

    # every one of the three models follows the seed, so a change to the
    # sampling of any of them cannot hide behind the other two
    for x, z in zip(models(a), models(c)):
        assert np.any(x != z)


def test_vignetting_is_the_model_linearize_fits():
    """
    Handed the same grids, degree, and seeds, :meth:`vignetting` returns the
    model :meth:`linearize` carries.

    The two used to sample differently: one traced the grids as given and the
    other drew a point inside every cell of them, so a vignetting model asked
    for on its own was not the one the linear system was actually using, and
    the figure in a paper could not be the model behind the numbers beside it.
    Both grids are left at their defaults here, which is the sharpest form of
    the claim: the two methods agree on what a grid is down to the one they
    reach for when given none.
    """
    system = _system_linearize()

    a = system.vignetting(degree=1)
    b = system.linearize(degree=1).vignetting

    assert np.all(a.illumination == b.illumination)
    assert np.all(a.where == b.where)
    assert np.all(a.coordinates_scene.position == b.coordinates_scene.position)
    assert np.all(a.coordinates_sample.position == b.coordinates_sample.position)


def test_area_effective_is_the_model_linearize_fits():
    """
    Given no seed, :meth:`area_effective` returns the model :meth:`linearize`
    carries, and returns it every time.

    It used to draw a fresh sample on every call while :meth:`linearize` was
    seeded, so an effective area asked for on its own was neither the one
    the linear system was using nor the one the previous call had returned.
    """
    system = _system_linearize()

    a = system.area_effective()
    b = system.area_effective()
    c = system.linearize(degree=1).area_effective

    assert np.all(a.area == b.area)
    assert np.all(a.area == c.area)
    assert np.all(a.wavelength == c.wavelength)


def test_models_carry_the_cells_they_were_measured_over():
    """
    Every model fit to a stratified trace describes the field cells it was
    measured over, and says where inside each of them the measurement was
    made.

    The measurements are drawn inside their cells rather than at the centers,
    so they are not a mesh, and a model can only be plotted on the cells it
    was measured over if it carries them.  Asked for on its own, each model
    samples the same way, so each of them carries the same pair.
    """
    system = _system_linearize()

    num = 5
    field = na.Cartesian2dVectorLinearSpace(
        start=-1,
        stop=1,
        axis=na.Cartesian2dVectorArray("field_x", "field_y"),
        num=num + 1,
    )

    linear = system.linearize(field=field, degree=1)

    models = (
        linear.vignetting,
        linear.distortion,
        system.vignetting(field=field, degree=1),
        system.distortion(field=field, degree=1),
    )

    for model in models:
        cells = model.coordinates_scene
        samples = model.coordinates_sample

        for ax in model.axis_field:
            assert na.shape(cells.position)[ax] == num + 1
            assert na.shape(samples.position)[ax] == num

        # in the physical coordinates the measurements are in, and bounding
        # them
        assert na.unit(cells.position.x).is_equivalent(na.unit(samples.position.x))
        assert cells.position.x.min() < samples.position.x.min()
        assert samples.position.x.max() < cells.position.x.max()

        # drawn inside their cells rather than taken from the centers, which
        # is the whole reason the cells have to be carried separately
        centers = cells.cell_centers(model.axis_field)
        assert np.any(samples.position.x != centers.position.x)


@pytest.mark.parametrize("method", ["vignetting", "distortion"])
def test_models_are_fit_only_inside_the_field_of_view(monkeypatch, method: str):
    """
    A model is fit over the field cells whose light lands on the sensor and
    whose centers lie inside the half-light outline of the field of view, and
    over no others.

    The field stop is open while the rays are traced, so cells beyond the
    edge of the field of view pass light, and a model fit over them would
    run on past that edge.  Leaving them out of the fit is what lets the
    plots of the model stop there with nothing more than its `where`.
    """
    lit = _spy_results(monkeypatch, "_on_sensor")
    system = _system_linearize()

    # a field grid reaching past the field stop, so that some of it is lit
    # beyond the edge of the field of view
    model = getattr(system, method)(
        field=_grid_vertices("field", 10, span=1.5),
        degree=1,
    )

    center = model.coordinates_scene.cell_centers(model.axis_field).position
    inside = system.field_stop_polygon()(
        na.Cartesian3dVectorArray(x=center.x, y=center.y, z=0 * center.x)
    )

    # the open trace passes light beyond the field of view, which a fit to
    # every lit cell would have included
    assert np.any(lit[0] & ~inside)

    assert np.all(model.where == (lit[0] & inside))


def test_vignetting_follows_its_seeds():
    """
    Fitting the same system twice gives the same vignetting model, and a
    different seed for either grid gives a different one.

    The samples are drawn at random inside each cell, so without a fixed seed
    a model plotted in one place and quoted in another would be two models.
    """
    system = _system_linearize()

    a = system.vignetting(degree=1)
    b = system.vignetting(degree=1)
    c = system.vignetting(degree=1, seed_field=43)
    d = system.vignetting(degree=1, seed_pupil=43)

    assert np.all(a.illumination == b.illumination)
    assert np.any(a.illumination != c.illumination)
    assert np.any(a.illumination != d.illumination)


def test_each_seed_moves_only_its_own_grid(monkeypatch):
    """
    Changing the seed of one grid leaves the samples of the other where they
    were, so that the spread of a model over the sampling of each can be
    measured apart.
    """
    calls = _spy_arguments(monkeypatch, "_denormalize_grid_from_rays")
    system = _system_linearize()

    # the first call of each fit is the one which makes the drawn grid
    # physical
    def grid(**kwargs: None | int) -> optika.vectors.ObjectVectorArray:
        num_calls = len(calls)
        system.vignetting(degree=1, **kwargs)
        return calls[num_calls]["grid"]

    a = grid()
    b = grid(seed_field=43)
    c = grid(seed_pupil=43)

    assert np.any(a.field != b.field)
    assert np.all(a.pupil == b.pupil)

    assert np.all(a.field == c.field)
    assert np.any(a.pupil != c.pupil)


@pytest.mark.parametrize("method", ["vignetting", "distortion"])
def test_no_field_seed_takes_the_field_cell_centers(monkeypatch, method: str):
    """
    Given no seed for the field, every field position is the center of its
    cell, and the pupil is drawn exactly as it would have been.

    The centers are for a model which is going to be looked at, so that the
    edge of the field stop is drawn as the cells it covers rather than as a
    ragged line.  Only the field may change: the pupil has a stream of its
    own, and one which moved with the field would make the two models differ
    by more than where the field was sampled.
    """
    calls = _spy_arguments(monkeypatch, "_denormalize_grid_from_rays")
    system = _system_linearize()

    random = getattr(system, method)(degree=1)
    num_calls = len(calls)
    centers = getattr(system, method)(degree=1, seed_field=None)

    # every measurement sits at the center of its cell, which the default
    # does not
    cells = centers.coordinates_scene.cell_centers(centers.axis_field)
    assert np.allclose(centers.coordinates_sample.position, cells.position)
    assert not np.allclose(random.coordinates_sample.position, cells.position)

    # the first call of each fit is the one which makes the drawn grid
    # physical, and the pupil it was handed is the same in both
    pupil_random = calls[0]["grid"].pupil
    pupil_centers = calls[num_calls]["grid"].pupil
    assert np.all(pupil_random == pupil_centers)


def test_no_pupil_seed_takes_the_pupil_cell_centers(monkeypatch):
    """
    Given no seed for the pupil, every pupil position is the center of its
    cell, the same at every field position, and the field is drawn exactly
    as it would have been.
    """
    calls = _spy_arguments(monkeypatch, "_denormalize_grid_from_rays")
    system = _system_linearize()

    system.vignetting(degree=1)
    num_calls = len(calls)
    system.vignetting(degree=1, seed_pupil=None)

    random = calls[0]["grid"]
    centers = calls[num_calls]["grid"]

    pupil = system._pupil_vertices_default
    cells = pupil.cell_centers(tuple(na.shape(pupil)))
    assert np.all(centers.pupil == cells)
    assert not np.all(random.pupil == cells)

    assert np.all(random.field == centers.field)


def test_vignetting_does_not_accumulate_the_efficiency(monkeypatch):
    """
    The vignetting fit traces without the efficiency of any surface.

    It reads where the rays went and which of them survived, never what they
    carry, and the efficiency of every surface at every ray is the expensive
    part of a trace: the model here is fit to as many rays as
    :meth:`area_effective` uses, and would pay the same price for a number it
    then discards.
    """
    calls = _spy_arguments(monkeypatch, "_rayfunction")

    _system_linearize().vignetting(degree=1)

    (kwargs,) = calls
    assert kwargs["efficiency"] is False


def test_linearize_takes_a_degree_for_each_model():
    """
    The distortion and vignetting models of a linearized system can each
    have a degree of their own, and are then the models that
    :meth:`distortion` and :meth:`vignetting` fit at those degrees.

    The field stop moves with wavelength as the distortion does, and takes
    its degree.
    """
    system = _system_linearize()

    linear = system.linearize(degree_distortion=2, degree_vignetting=1)

    assert linear.distortion.degree == 2
    assert linear.vignetting.degree == 1
    assert linear.field_stop.degree == 2

    distortion = system.distortion(degree=2)
    vignetting = system.vignetting(degree=1)
    assert np.all(linear.distortion.fit.predictions.x == distortion.fit.predictions.x)
    assert np.all(linear.vignetting.fit.predictions == vignetting.fit.predictions)

    # either left out takes `degree`
    linear = system.linearize(degree=1, degree_distortion=2)
    assert linear.distortion.degree == 2
    assert linear.vignetting.degree == 1


def test_linearize_tests_the_sensor_once(monkeypatch):
    """
    Linearizing works out which field positions land on the sensor once,
    and hands that to all three fits.

    It is a masked mean over the pupil of every ray in the trace, which each
    fit used to work out again for itself.
    """
    calls = _spy_results(monkeypatch, "_on_sensor")

    _system_linearize().linearize(degree=1)

    assert len(calls) == 1


def test_linearize_refuses_too_few_wavelengths():
    """
    Linearizing with fewer wavelengths than the polynomial in wavelength has
    terms says so, rather than blaming the sampling of the field.
    """
    system = _system_linearize()
    wavelength = na.linspace(500, 600, axis="wavelength", num=2) * u.nm

    with pytest.raises(ValueError, match="the wavelength grid has 2"):
        system.linearize(wavelength=wavelength, degree=2)


@pytest.mark.parametrize("method", ["vignetting", "distortion", "area_effective"])
def test_sampling_honors_the_wavelength_axis_of_the_system(method: str):
    """
    A system which names the axis its own wavelength grid varies along can
    be sampled over that grid, even where the grid carries another axis
    besides.
    """
    system = _system_linearize()
    wavelength = system.grid_input.wavelength
    wavelength = wavelength + 0 * na.linspace(0, 1, axis="exposure", num=2) * u.nm
    system = dataclasses.replace(
        system,
        grid_input=dataclasses.replace(system.grid_input, wavelength=wavelength),
        axis_wavelength="wavelength",
    )

    kwargs = dict() if method == "area_effective" else dict(degree=1)
    result = getattr(system, method)(**kwargs)

    # each value of the other axis is sampled on its own
    if method == "area_effective":
        assert "exposure" in na.shape(result.area)
    else:
        assert result.axis_wavelength == "wavelength"


def test_linearize_refuses_a_wavelength_with_no_light():
    """
    Linearizing a system whose sampled field admits nothing at too many
    wavelengths raises, rather than returning a model which is silently
    wrong.

    Every model is a polynomial in wavelength and field position, fit only
    to the field positions which admit light.  With light at fewer
    wavelengths than the polynomial has terms in wavelength, the fit does
    not fail: it extrapolates without bound, at the wavelengths which do
    have light as well.
    """
    system = _system_linearize()

    # cells lying entirely beyond the normalized field, so nothing gets through
    field = na.Cartesian2dVectorArray(
        x=na.linspace(5, 7, axis="field_x", num=3),
        y=na.linspace(5, 7, axis="field_y", num=3),
    )

    with pytest.raises(ValueError, match="needs at least 2 wavelengths"):
        system.linearize(field=field, degree=1)

    # and so do the models asked for on their own, which share the fits
    with pytest.raises(ValueError, match="needs at least 2 wavelengths"):
        system.vignetting(field=field, degree=1)
    with pytest.raises(ValueError, match="needs at least 2 wavelengths"):
        system.distortion(field=field, degree=1)


def _field_dark_at_last(num_wavelength: int, num_dark: int) -> tuple:
    """
    Wavelengths and a normalized field grid which lies over the field of
    view at every wavelength but the last `num_dark`, where it lies far
    outside it.
    """
    wavelength = na.linspace(500, 600, axis="wavelength", num=num_wavelength)
    index = na.arange(0, num_wavelength, axis="wavelength")
    offset = np.where(index >= num_wavelength - num_dark, 20, 0)
    field = na.Cartesian2dVectorArray(
        x=na.linspace(-1, 1, axis="field_x", num=9) + offset,
        y=na.linspace(-1, 1, axis="field_y", num=9) + 0 * offset,
    )
    return wavelength * u.nm, field


def test_linearize_fits_around_a_wavelength_with_no_light():
    """
    A wavelength which admits none of the sampled field is harmless while
    the others still determine the polynomial.

    The models fit with it are the models fit without it, at every
    wavelength which has light, since it adds no calibration points.  Only
    too few wavelengths with light leave the fit unconstrained.
    """
    system = _system_vignetted()
    wavelength, field = _field_dark_at_last(num_wavelength=5, num_dark=1)
    degree = 2

    assert isinstance(
        system.linearize(wavelength=wavelength, field=field, degree=degree),
        optika.systems.LinearSystem,
    )

    axis_wavelength = ("wavelength",)
    axis_field = ("field_x", "field_y")
    pupil = system._pupil_vertices_default
    axis_pupil = system._normalize_axis_pupil(
        axis_pupil=None,
        axis_field=axis_field,
        axis_wavelength=axis_wavelength,
        pupil=pupil,
    )
    stops, pupil_fit = system._stops_and_pupil_fit(wavelength, True)
    rays, area = system._rayfunction_stratified(
        wavelength=wavelength,
        field=field,
        pupil=pupil,
        axis_field=axis_field,
        axis_pupil=axis_pupil,
        normalized_field=True,
        normalized_pupil=True,
        seed_field=0,
        seed_pupil=0,
        rayfunction_stops=stops,
        pupil_fit=pupil_fit,
    )

    def fit(
        index: dict[str, slice],
    ) -> tuple[
        optika.radiometry.PolynomialVignettingModel,
        optika.distortion.PolynomialDistortionModel,
    ]:
        cells = system._coordinates_scene_from_rays(
            wavelength=wavelength[index],
            field=field[index],
            rayfunction_stops=stops,
            normalized_field=True,
        )
        kwargs = dict(
            axis_wavelength=axis_wavelength,
            axis_field=axis_field,
            axis_pupil=axis_pupil,
            degree=degree,
        )
        domains = _domains(
            system=system,
            rays=rays[index],
            coordinates_scene=cells,
            field_of_view=system._field_stop_polygon_from_rays(stops[index]),
            axis_pupil=axis_pupil,
            axis_field=axis_field,
        )
        vignetting = system._fit_vignetting(
            rays=rays[index],
            area=area[index],
            coordinates_scene=cells,
            **domains,
            **kwargs,
        )
        distortion = system._fit_distortion(
            rays=rays[index],
            coordinates_scene=cells,
            where=domains["where"],
            **kwargs,
        )
        return vignetting, distortion

    vignetting, distortion = fit(dict(wavelength=slice(None)))
    vignetting_lit, distortion_lit = fit(dict(wavelength=slice(0, 4)))

    scene = vignetting_lit.coordinates_sample
    assert np.allclose(vignetting(scene), vignetting_lit(scene), rtol=0, atol=1e-9)
    shift = distortion.distort(scene).position - distortion_lit.distort(scene).position
    assert np.all(shift.length < 1e-6 * u.pix)

    # with light at only two wavelengths, a quadratic in wavelength is not
    # determined
    wavelength, field = _field_dark_at_last(num_wavelength=5, num_dark=3)
    with pytest.raises(ValueError, match="needs at least 3 wavelengths"):
        system.linearize(wavelength=wavelength, field=field, degree=degree)


def test_linearize_refuses_a_wavelength_with_no_light_when_uncertain():
    """
    The refusal holds for a system with uncertain parameters, and does not
    fire for one which has light at every wavelength.

    The truth value of an uncertain array is not whether any of its samples
    is true, so a check written against one quietly passes; and a message
    which counted the dark wavelengths by reading ``.ndarray`` failed with an
    unrelated error before it could be raised.
    """
    system = _system_vignetted()
    mirror, stop = system.surfaces
    radius = na.NormalUncertainScalarArray(
        nominal=stop.aperture.radius,
        width=0.01 * u.mm,
        num_distribution=3,
        seed=1,
    )
    system = dataclasses.replace(
        system,
        surfaces=[
            mirror,
            dataclasses.replace(
                stop,
                aperture=optika.apertures.CircularAperture(radius),
            ),
        ],
    )

    field = na.Cartesian2dVectorArray(
        x=na.linspace(5, 7, axis="field_x", num=3),
        y=na.linspace(5, 7, axis="field_y", num=3),
    )
    with pytest.raises(ValueError, match="needs at least 2 wavelengths"):
        system.linearize(field=field, degree=1)

    assert isinstance(system.linearize(degree=1), optika.systems.LinearSystem)


def _system_baffled(
    radius: u.Quantity | na.AbstractScalar,
) -> optika.systems.SequentialSystem:
    """
    The system of :func:`_system_vignetted` with a baffle halfway between the
    mirror and its focus, which clips the converging beam without being
    either stop.

    Parameters
    ----------
    radius
        The radius of the baffle.
    """
    system = _system_vignetted()
    mirror, stop = system.surfaces
    baffle = optika.surfaces.Surface(
        name="baffle",
        aperture=optika.apertures.CircularAperture(radius),
        transformation=na.transformations.Cartesian3dTranslation(z=50 * u.mm),
    )
    return dataclasses.replace(system, surfaces=[mirror, baffle, stop])


def _linearized_outputs(
    system: optika.systems.SequentialSystem,
) -> dict[str, na.AbstractScalar]:
    """
    Linearize the given system, and evaluate each of its models over a few
    points of the scene.

    Parameters
    ----------
    system
        The system to linearize.
    """
    linear = system.linearize()
    coordinates = na.SpectralPositionalVectorArray(
        wavelength=na.linspace(500, 600, axis="wavelength", num=4) * u.nm,
        position=na.Cartesian2dVectorArray(
            x=na.linspace(-0.2, 0.2, axis="field_x", num=5) * u.deg,
            y=na.linspace(-0.2, 0.2, axis="field_y", num=5) * u.deg,
        ),
    )
    position = linear.distortion.distort(coordinates).position
    return dict(
        area=linear.area_effective.area,
        vignetting=linear.vignetting(coordinates),
        x=position.x,
        y=position.y,
    )


def test_linearize_a_system_with_an_uncertain_baffle() -> None:
    """
    A baffle whose size is uncertain clips a different part of the beam in
    every sample without moving either stop, so each sample traces the same
    rays and only the light they carry differs.  Each sample of the
    linearized system is the system linearized with that sample's baffle.

    The rays which reach the sensor differ from sample to sample, and
    summing a certain array over them needs named-arrays 2.14.
    """
    radius = na.NormalUncertainScalarArray(
        nominal=9 * u.mm,
        width=0.45 * u.mm,
        num_distribution=3,
        seed=1,
    )
    axis = radius.axis_distribution

    result = _linearized_outputs(_system_baffled(radius))

    nominal = _linearized_outputs(_system_baffled(radius.nominal))
    samples = [
        _linearized_outputs(_system_baffled(radius.distribution[{axis: i}]))
        for i in range(radius.num_distribution)
    ]
    for name in result:
        expected = na.UncertainScalarArray(
            nominal=nominal[name],
            distribution=na.stack([sample[name] for sample in samples], axis=axis),
        )
        tolerance = 1e-9 * np.abs(expected.nominal).max()

        assert isinstance(result[name], na.AbstractUncertainScalarArray)
        assert np.all(np.abs(result[name] - expected) < tolerance), name

        # the baffle moves each model by far more than the tolerance, so the
        # samples can't pass by agreeing with the nominal value
        spread = expected.distribution.max(axis) - expected.distribution.min(axis)
        assert spread.max() > 1000 * tolerance, name


def test_linearize_weights_the_illumination_by_the_pupil_cell_areas(monkeypatch):
    """
    The vignetting model of a linearized system is fit to the unvignetted
    *area* of each field point's pupil.

    :meth:`_fit_vignetting` falls back to the size of the sampled pupil
    times the fraction of rays which survive, which is the same thing only
    while every pupil cell is the same size.  The area is the physical
    quantity, and carrying it is what lets this model and the effective area
    multiply together, so `linearize` has to hand over the one its trace
    measured.
    """
    traces = _spy_results(monkeypatch, "_rayfunction_stratified")
    fits = _spy_arguments(monkeypatch, "_fit_vignetting")

    _system_linearize().linearize(degree=1)

    (trace,) = traces
    (fit,) = fits

    _, area = trace
    assert fit["area"] is area


def test_normalized_axes_do_not_depend_on_set_ordering():
    """
    The field and pupil axes are normalized in the order the grid carries
    them, not the order a :obj:`set` iterates in.

    Set iteration order over strings varies with the interpreter's hash
    seed, so deriving the axes from one made a seeded sample of the grid
    reproducible only within a single process: the axes came back
    transposed, and the sampler drew a different point in each cell.

    A set of two names happens to iterate in grid order about half the time,
    so one field and one pupil let set ordering pass a quarter of the time.
    Twelve of each let it pass about once in :math:`2^{24}` runs.  The names
    are in reverse alphabetical order, so that sorting them fails too.
    """
    system = _system_linearize()

    axis_wavelength_ = system._normalize_axis_wavelength(
        None,
        _grid_input_wavelength.wavelength,
    )

    for i in range(12):
        axis_field = (f"field_{i}_y", f"field_{i}_x")
        axis_pupil = (f"pupil_{i}_y", f"pupil_{i}_x")

        field = na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray(*axis_field),
            num=5,
        )
        pupil = na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray(*axis_pupil),
            num=5,
        )

        axis_field_ = system._normalize_axis_field(None, axis_wavelength_, field)
        axis_pupil_ = system._normalize_axis_pupil(
            axis_pupil=None,
            axis_field=axis_field_,
            axis_wavelength=axis_wavelength_,
            pupil=pupil,
        )

        assert axis_field_ == axis_field
        assert axis_pupil_ == axis_pupil


def _system_with_launch_surface(transformation, fold: bool = False):
    """
    A system whose pupil stop comes first and carries a physical aperture, so
    that the solver's free variable is the launch direction, with that stop
    placed by the given transformation.

    With `fold`, a 45 degree mirror ahead of the stop turns the beam onto the
    world's :math:`x` axis, and the surfaces after the stop are placed along
    that axis instead.
    """
    turn = na.transformations.Cartesian3dRotationY(90 * u.deg)

    mirror = optika.surfaces.Surface(
        name="mirror",
        sag=optika.sags.SphericalSag(radius=-600 * u.mm),
        material=optika.materials.Mirror(),
        aperture=optika.apertures.CircularAperture(60 * u.mm),
        transformation=(
            (na.transformations.Cartesian3dTranslation(x=400 * u.mm) @ turn)
            if fold
            else na.transformations.Cartesian3dTranslation(z=300 * u.mm)
        ),
    )

    stop = optika.surfaces.Surface(
        name="stop",
        aperture=optika.apertures.CircularAperture(15 * u.mm),
        transformation=transformation,
        is_pupil_stop=True,
    )

    fold_mirror = optika.surfaces.Surface(
        name="fold",
        material=optika.materials.Mirror(),
        aperture=optika.apertures.CircularAperture(40 * u.mm),
        transformation=na.transformations.Cartesian3dRotationY(-45 * u.deg),
    )

    return optika.systems.SequentialSystem(
        object=optika.surfaces.Surface(
            name="object",
            aperture=optika.apertures.CircularAperture(np.sin(0.5 * u.deg)),
            transformation=na.transformations.Cartesian3dTranslation(z=-400 * u.mm),
        ),
        surfaces=([fold_mirror] if fold else []) + [stop, mirror],
        sensor=optika.sensors.ImagingSensor(
            name="sensor",
            width_pixel=10 * u.um,
            axis_pixel=na.Cartesian2dVectorArray("detector_x", "detector_y"),
            num_pixel=na.Cartesian2dVectorArray(256, 256),
            transformation=(
                (na.transformations.Cartesian3dTranslation(x=100 * u.mm) @ turn)
                if fold
                else None
            ),
            is_field_stop=True,
        ),
        grid_input=optika.vectors.ObjectVectorArray(
            wavelength=500 * u.nm,
            field=na.Cartesian2dVectorLinearSpace(
                start=-1,
                stop=1,
                axis=na.Cartesian2dVectorArray("field_x", "field_y"),
                num=3,
            ),
            pupil=na.Cartesian2dVectorLinearSpace(
                start=-1,
                stop=1,
                axis=na.Cartesian2dVectorArray("pupil_x", "pupil_y"),
                num=3,
            ),
        ),
    )


def test_stops_solve_with_a_folded_beam():
    """
    A 45 degree fold ahead of the pupil stop, so that the beam reaching it runs
    along the world's :math:`x` axis rather than its :math:`z` axis.

    The launch rays are solved in the local coordinates of the surface they are
    launched from, where that beam runs along the surface's own normal.
    Solving in world coordinates instead puts the parametrization of the free
    direction exactly on its pole here, since the beam is then perpendicular to
    the axis the two free components are measured against.
    """
    a = _system_with_launch_surface(
        na.transformations.Cartesian3dTranslation(x=150 * u.mm)
        @ na.transformations.Cartesian3dRotationY(90 * u.deg),
        fold=True,
    )
    result = a._calc_rayfunction_stops(500 * u.nm)
    assert np.all(np.isfinite(result.outputs.position.length))


@pytest.mark.xfail(
    strict=True,
    reason=(
        "the free direction is charted on the launch surface's transverse "
        "plane, which is singular for a beam grazing that surface (#227)"
    ),
)
def test_stops_solve_when_the_launch_surface_is_nearly_edge_on():
    """
    A launch surface turned nearly edge-on to the beam, as a grazing-incidence
    optic modeled as a tilted segment would be.
    """
    a = _system_with_launch_surface(
        na.transformations.Cartesian3dRotationY(88 * u.deg),
    )
    result = a._calc_rayfunction_stops(500 * u.nm)

    # unreachable until the solve above stops raising, which is the point
    assert np.all(np.isfinite(result.outputs.position.length))  # pragma: nocover


def _system_newtonian_tilted(
    tilt: u.Quantity,
) -> optika.systems.SequentialSystem:
    """The Newtonian telescope, with its sensor tilted about its own y axis."""
    sensor = _system_newtonian.sensor
    return dataclasses.replace(
        _system_newtonian,
        sensor=dataclasses.replace(
            sensor,
            transformation=na.transformations.compose(
                sensor.transformation,
                na.transformations.Cartesian3dRotationY(tilt),
            ),
        ),
    )


def _plate_scale_newtonian() -> u.Quantity:
    """
    The angle the width of a pixel subtends from the primary mirror of the
    Newtonian telescope, which focuses onto its sensor.
    """
    system = _system_newtonian
    focal_length = np.abs(system.surfaces[0].sag.radius) / 2
    angle = system.sensor.width_pixel / focal_length * u.rad
    return angle.to(u.deg) / u.pix


def _system_newtonian_wide() -> optika.systems.SequentialSystem:
    """
    The Newtonian telescope with a field of view three degrees across, wide
    enough for its distortion to change the plate scale across the field by
    a part in two thousand, and a sensor large enough to catch all of it.
    """
    system = _system_newtonian
    return dataclasses.replace(
        system,
        object=dataclasses.replace(
            system.object,
            aperture=optika.apertures.CircularAperture(radius=np.sin(1.5 * u.deg)),
        ),
        sensor=dataclasses.replace(
            system.sensor,
            num_pixel=na.Cartesian2dVectorArray(4096, 4096),
        ),
    )


def _plate_scale_secant(
    system: optika.systems.SequentialSystem,
    wavelength: None | u.Quantity | na.AbstractScalar = None,
    fraction: float = 1,
) -> na.Cartesian2dVectorArray:
    """
    The field of a system divided by the pixels it spans, along the lines
    through the center of the field, worked out component by component.

    This takes the edges of the field of view from :attr:`field_min` and
    :attr:`field_max` rather than from normalized field coordinates, and
    divides the spans component by component rather than as matrices, which
    is right for a sensor which is not rolled against the field.

    Parameters
    ----------
    system
        A system whose sensor is not rolled against its field.
    wavelength
        The wavelengths at which to compute the plate scale.
    fraction
        The fraction of the field of view to span. A small fraction gives the
        plate scale at the center of the field rather than across it.
    """
    center = (system.field_min + system.field_max) / 2
    half = fraction * (system.field_max - system.field_min) / 2

    axis = "_end"
    x = na.ScalarArray(np.array([-1, 1, 0, 0]), axes=axis)
    y = na.ScalarArray(np.array([0, 0, -1, 1]), axes=axis)
    rayfunction = system.rayfunction(
        wavelength=wavelength,
        field=na.Cartesian2dVectorArray(
            x=center.x + x * half.x,
            y=center.y + y * half.y,
        ),
        pupil=na.Cartesian2dVectorArray(0, 0),
        normalized_field=False,
    )
    pixels = system.sensor.pixels(rayfunction.outputs.position.xy)
    span_x = np.abs(pixels.x[{axis: 1}] - pixels.x[{axis: 0}])
    span_y = np.abs(pixels.y[{axis: 3}] - pixels.y[{axis: 2}])
    result = na.Cartesian2dVectorArray(
        x=2 * half.x / span_x,
        y=2 * half.y / span_y,
    )
    return result.to(u.arcsec / u.pix)


def test_plate_scale_is_the_pixel_over_the_focal_length() -> None:
    """
    A mirror focusing onto a sensor images the width of a pixel onto the angle
    it subtends from the mirror, along both axes, across a field small enough
    to be free of distortion.
    """
    result = _system_newtonian.plate_scale()
    expected = _plate_scale_newtonian()
    assert np.allclose(result.x, expected, rtol=1e-5)
    assert np.allclose(result.y, expected, rtol=1e-5)


def test_plate_scale_of_a_tilted_sensor() -> None:
    """
    A sensor tilted about its y axis stretches the image along its x axis by
    the secant of the tilt, so a pixel along x subtends the cosine of the tilt
    times the angle it would subtend untilted, and a pixel along y is the same.
    """
    tilt = 30 * u.deg
    result = _system_newtonian_tilted(tilt).plate_scale()
    expected = _plate_scale_newtonian()
    assert np.allclose(result.x, np.cos(tilt) * expected, rtol=1e-5)
    assert np.allclose(result.y, expected, rtol=1e-5)


def test_plate_scale_is_along_the_axes_of_the_sensor() -> None:
    """
    Rolling the optics and the sensor together about the optical axis turns
    the field against the axes of the sensor, and leaves the plate scale along
    each axis of the sensor where it was.

    The sensor is tilted, so that the two axes differ and an answer which
    followed the axes of the field rather than those of the sensor would mix
    them. The field of view is twice as wide as it is tall, so that its spans
    differ along its two axes as well.
    """
    system = _system_newtonian_tilted(30 * u.deg)
    radius = system.object.aperture.radius
    system = dataclasses.replace(
        system,
        object=dataclasses.replace(
            system.object,
            aperture=optika.apertures.RectangularAperture(
                half_width=na.Cartesian2dVectorArray(radius, radius / 2),
            ),
        ),
    )
    rolled = dataclasses.replace(
        system,
        transformation=na.transformations.Cartesian3dRotationZ(37 * u.deg),
    )
    result = rolled.plate_scale()
    expected = system.plate_scale()
    assert np.allclose(result.x, expected.x, rtol=1e-6)
    assert np.allclose(result.y, expected.y, rtol=1e-6)


def test_plate_scale_of_rectangular_pixels() -> None:
    """A pixel twice as tall as it is wide subtends twice the angle along y."""
    sensor = _system_newtonian.sensor
    system = dataclasses.replace(
        _system_newtonian,
        sensor=dataclasses.replace(
            sensor,
            width_pixel=na.Cartesian2dVectorArray(1, 2) * sensor.width_pixel,
        ),
    )
    result = system.plate_scale()
    expected = _plate_scale_newtonian()
    assert np.allclose(result.x, expected, rtol=1e-5)
    assert np.allclose(result.y, 2 * expected, rtol=1e-5)


def test_plate_scale_of_an_image_off_the_sensor() -> None:
    """
    The image of the field of view is traced whether or not it lands on the
    sensor, so the plate scale is defined at a wavelength whose image misses
    the sensor.

    At twice the wavelength of the grazing spectrograph, its grating throws
    the image of its field stop wholly off its sensor. There, as at the
    wavelength it was built for, the plate scale is the field of view divided
    by the pixels its image spans. The plate scale along the dispersion
    changes with wavelength, and the result keeps the axis of the wavelengths
    rather than averaging over it.
    """
    system = _system_grazing
    wavelength = system.grid_input.wavelength * na.ScalarArray(
        ndarray=np.array([1, 2]),
        axes="wavelength",
    )

    # the premise: no field position reaches the sensor at twice the wavelength
    rayfunction = system.rayfunction(
        wavelength=wavelength,
        field=na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray("field_x", "field_y"),
            num=11,
            centers=True,
        ),
        pupil=na.Cartesian2dVectorArray(0, 0),
    )
    reaches = rayfunction.outputs.unvignetted.any(("field_x", "field_y"))
    assert np.all(reaches == na.ScalarArray(np.array([True, False]), axes="wavelength"))

    result = system.plate_scale(wavelength).to(u.arcsec / u.pix)
    expected = _plate_scale_secant(system, wavelength)
    assert na.shape(result) == {"wavelength": 2}
    assert np.allclose(result.x, expected.x, rtol=1e-6)
    assert np.allclose(result.y, expected.y, rtol=1e-6)

    # a change larger than the tolerance, so that the comparison above would
    # notice two wavelengths swapped or averaged together
    change = result.x[{"wavelength": 1}] / result.x[{"wavelength": 0}] - 1
    assert np.all(np.abs(change) > 1e-4)


def test_plate_scale_of_a_wide_field_is_the_secant() -> None:
    """
    Across a field of view wide enough for distortion to change the plate
    scale, the plate scale is the field of view divided by the pixels it
    spans, rather than the plate scale at the center of the field.
    """
    system = _system_newtonian_wide()
    expected = _plate_scale_secant(system)

    # the premise: at the center of the field the plate scale differs from
    # the secant by much more than the tolerance below
    center = _plate_scale_secant(system, fraction=0.01)
    assert np.all(np.abs(center.x / expected.x - 1) > 1e-4)
    assert np.all(np.abs(center.y / expected.y - 1) > 1e-4)

    result = system.plate_scale().to(u.arcsec / u.pix)
    assert np.allclose(result.x, expected.x, rtol=1e-6)
    assert np.allclose(result.y, expected.y, rtol=1e-6)


def test_plate_scale_without_a_sensor() -> None:
    """There is no plate scale without a sensor to count the pixels of."""
    system = dataclasses.replace(_system_newtonian, sensor=None)
    with pytest.raises(ValueError, match="sensor"):
        system.plate_scale()


_focal_length_paraboloid = 1000 * u.mm
"""The focal length of the mirror of :func:`_system_paraboloid`."""

_radius_paraboloid = 50 * u.mm
"""The radius of the aperture of the mirror of :func:`_system_paraboloid`."""

_axis_pupil_paraboloid = ("pupil_x", "pupil_y")
"""The axes of :func:`_pupil_paraboloid`."""


@dataclasses.dataclass(eq=False, repr=False)
class _RampMirror(optika.materials.Mirror):
    """
    A mirror whose reflectivity rises linearly along its x axis, across the
    mirror of :func:`_system_paraboloid`, from none of the light at one edge
    to all of it at the other.
    """

    def efficiency(
        self,
        rays: optika.rays.RayVectorArray,
        normal: na.AbstractCartesian3dVectorArray,
    ) -> na.ScalarLike:
        return _reflectivity_ramp(rays.position.x)


def _reflectivity_ramp(x: u.Quantity | na.AbstractScalar) -> na.ScalarLike:
    """
    The reflectivity of :class:`_RampMirror` at a distance `x` from its
    center along its x axis.

    Parameters
    ----------
    x
        The distance from the center of the mirror along its x axis.
    """
    return (1 + x / _radius_paraboloid) / 2


def _system_paraboloid(
    defocus: u.Quantity | na.AbstractScalar = 0 * u.mm,
    shift: u.Quantity | na.AbstractScalar = 0 * u.mm,
    material: None | optika.materials.AbstractMaterial = None,
) -> optika.systems.SequentialSystem:
    """
    A paraboloidal mirror, whose aperture is the pupil stop, focusing an
    object at infinity onto a sensor.

    Parameters
    ----------
    defocus
        How far past the focus the sensor is, along the axis.
    shift
        How far the sensor is moved along its own x axis.
    material
        The material of the mirror.
        If :obj:`None` (the default), a perfect mirror.
    """
    if material is None:
        material = optika.materials.Mirror()
    return optika.systems.SequentialSystem(
        object=optika.surfaces.Surface(
            name="source",
            aperture=optika.apertures.CircularAperture(radius=np.sin(0.05 * u.deg)),
            is_field_stop=True,
        ),
        surfaces=[
            optika.surfaces.Surface(
                name="mirror",
                sag=optika.sags.ParabolicSag(focal_length=-_focal_length_paraboloid),
                material=material,
                aperture=optika.apertures.CircularAperture(radius=_radius_paraboloid),
                is_pupil_stop=True,
                transformation=na.transformations.Cartesian3dTranslation(
                    z=_focal_length_paraboloid,
                ),
            ),
        ],
        sensor=optika.sensors.ImagingSensor(
            name="sensor",
            width_pixel=15 * u.um,
            axis_pixel=na.Cartesian2dVectorArray("detector_x", "detector_y"),
            timedelta_exposure=1 * u.s,
            num_pixel=na.Cartesian2dVectorArray(1024, 1024),
            transformation=na.transformations.Cartesian3dTranslation(
                x=shift,
                z=-defocus,
            ),
        ),
        grid_input=optika.vectors.ObjectVectorArray(
            wavelength=500 * u.nm,
            field=0,
            pupil=na.Cartesian2dVectorLinearSpace(
                start=-1,
                stop=1,
                axis=na.Cartesian2dVectorArray(*_axis_pupil_paraboloid),
                num=21,
            ),
        ),
    )


def _pupil_paraboloid() -> na.Cartesian2dVectorArray:
    """
    The vertices of a grid of cells on the mirror of
    :func:`_system_paraboloid`, across the square which bounds its aperture,
    so that the corners of the grid miss the mirror.
    """
    return na.Cartesian2dVectorLinearSpace(
        start=-_radius_paraboloid,
        stop=_radius_paraboloid,
        axis=na.Cartesian2dVectorArray(*_axis_pupil_paraboloid),
        num=21,
    ).explicit


def _centers_paraboloid() -> na.Cartesian2dVectorArray:
    """
    The centers of the cells of :func:`_pupil_paraboloid`, which are equal
    in area, so that the rays through them count equally.
    """
    return _pupil_paraboloid().cell_centers(_axis_pupil_paraboloid)


def _radius_spot_paraboloid(
    defocus: u.Quantity,
    weight: na.ScalarLike = 1,
) -> na.AbstractScalar:
    r"""
    The RMS radius of the spot :func:`_system_paraboloid` makes on axis, from
    the rays of :func:`_centers_paraboloid` which land on the mirror,
    measured from its centroid.

    A paraboloid focuses an object on its axis to a point. The ray which
    strikes it at a height :math:`h` does so a sag :math:`h^2 / 4 f` in front
    of its vertex, and leaves for the focus at an angle whose tangent is
    :math:`h / (f - h^2 / 4 f)`. Past the focus by :math:`\delta`, it lands
    :math:`\delta` times that tangent from the axis, on the far side of the
    axis from where it struck the mirror.

    Parameters
    ----------
    defocus
        How far past the focus the sensor is, along the axis.
    weight
        The weight of each ray, as a function of where it strikes the mirror.
        Equal weights give a spot symmetric about the axis.
    """
    f = _focal_length_paraboloid
    pupil = _centers_paraboloid()
    height = pupil.length
    spot = -defocus * pupil / (f - np.square(height) / (4 * f))
    weight = np.where(height <= _radius_paraboloid, weight, 0)
    total = weight.sum(_axis_pupil_paraboloid)
    centroid = (weight * spot).sum(_axis_pupil_paraboloid) / total
    offset = spot - centroid
    square = np.square(offset.x) + np.square(offset.y)
    return np.sqrt((weight * square).sum(_axis_pupil_paraboloid) / total)


def test_radius_spot_at_a_perfect_focus() -> None:
    """A paraboloid focuses an object on its axis to a point."""
    result = _system_paraboloid().radius_spot()
    assert np.all(result < 1e-9 * u.mm)


@pytest.mark.parametrize("defocus", [1 * u.mm, -2 * u.mm])
def test_radius_spot_of_a_defocused_paraboloid(defocus: u.Quantity) -> None:
    """
    Past or short of the focus of a paraboloid, the spot is the shape of the
    rays which reach the sensor, scaled by the distance from the focus.

    The corners of the grid of positions on the pupil miss the mirror, so the
    expected spot, which leaves them out, is only matched if the vignetted
    rays are left out of the result as well.
    """
    system = _system_paraboloid(defocus)
    pupil = _pupil_paraboloid()

    # the premise: some of the rays miss the mirror, and some don't
    centers = _centers_paraboloid()
    rays = system.rayfunction(pupil=centers, normalized_pupil=False).outputs
    count = rays.unvignetted.sum(_axis_pupil_paraboloid)
    assert np.all((0 < count) & (count < centers.length.size))

    result = system.radius_spot(pupil=pupil, normalized_pupil=False)
    expected = _radius_spot_paraboloid(defocus)
    assert np.allclose(result, expected, rtol=1e-9)


def test_radius_spot_is_measured_from_the_centroid() -> None:
    """
    Moving the sensor sideways moves the spot across it without changing its
    size, since the size is measured from the centroid of the spot rather
    than from the center of the sensor.
    """
    shift = 3 * u.mm
    defocus = 1 * u.mm
    result = _system_paraboloid(defocus, shift=shift).radius_spot(
        pupil=_pupil_paraboloid(),
        normalized_pupil=False,
    )
    expected = _radius_spot_paraboloid(defocus)

    # the premise: the spot is much smaller than the distance it moved
    assert np.all(expected < shift / 10)

    assert np.allclose(result, expected, rtol=1e-9)


def test_radius_spot_is_weighted_by_intensity() -> None:
    """
    Each ray counts in proportion to the light it carries to the sensor. A
    mirror which reflects more of the light on one side than on the other
    moves the centroid of the spot toward the brighter side, and the
    brighter side counts for more of its size.
    """
    defocus = 1 * u.mm
    pupil = _pupil_paraboloid()
    system = _system_paraboloid(defocus, material=_RampMirror())
    result = system.radius_spot(pupil=pupil, normalized_pupil=False)
    expected = _radius_spot_paraboloid(
        defocus,
        weight=_reflectivity_ramp(_centers_paraboloid().x),
    )

    # the premise: weighting the rays changes the size of the spot
    assert np.all(np.abs(expected / _radius_spot_paraboloid(defocus) - 1) > 0.01)

    assert np.allclose(result, expected, rtol=1e-9)


def test_radius_spot_of_a_spot_outside_the_field_of_view() -> None:
    """
    The corner of the box bounding a round field of view is outside it, so
    each of its rays is vignetted, and its spot has no size, which is NaN
    without a warning. The spot at the center of the field still has one.
    """
    system = _system_paraboloid(1 * u.mm)
    field = na.Cartesian2dVectorArray(
        x=na.ScalarArray(np.array([0, 1]), axes="field"),
        y=na.ScalarArray(np.array([0, 1]), axes="field"),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = system.radius_spot(field=field)
    assert np.isfinite(result[{"field": 0}])
    assert np.isnan(result[{"field": 1}])


def test_radius_spot_of_a_spot_on_the_edge_of_the_sensor() -> None:
    """
    A spot which straddles the edge of the sensor is measured whole, since
    the sensor is left open, and kept only if its centroid lands on the
    pixels. The sensor is moved so that the spot lands just inside its edge,
    and then just outside it, by much less than the radius of the spot.
    """
    defocus = 1 * u.mm
    sensor = _system_paraboloid().sensor
    edge = sensor.width_pixel * sensor.num_pixel.x / 2
    margin = na.ScalarArray(np.array([-10, 10]) * u.um, axes="margin")
    system = _system_paraboloid(defocus, shift=edge + margin)
    pupil = _pupil_paraboloid()

    # the premise: either way, the sensor would cut off part of the spot
    unclipped = dataclasses.replace(
        system,
        sensor=dataclasses.replace(system.sensor, clip_rays=False),
    )
    centers = _centers_paraboloid()
    count = system.rayfunction(pupil=centers, normalized_pupil=False)
    count = count.outputs.unvignetted.sum(_axis_pupil_paraboloid)
    count_all = unclipped.rayfunction(pupil=centers, normalized_pupil=False)
    count_all = count_all.outputs.unvignetted.sum(_axis_pupil_paraboloid)
    assert np.all((0 < count) & (count < count_all))

    result = system.radius_spot(pupil=pupil, normalized_pupil=False)
    expected = np.where(margin < 0, _radius_spot_paraboloid(defocus), np.nan)
    assert np.allclose(result, expected, rtol=1e-9, equal_nan=True)


def _halves(
    pupil: na.AbstractCartesian2dVectorArray,
) -> na.Cartesian2dVectorArray:
    """
    The given positions on the pupil, folded onto one half of it or the
    other along a new axis, ``"half"``.

    Parameters
    ----------
    pupil
        Positions on the pupil, symmetric about its center.
    """
    sign = na.ScalarArray(np.array([-1, 1]), axes="half")
    return na.Cartesian2dVectorArray(
        x=sign * np.abs(pupil.x),
        y=pupil.y,
    )


def test_radius_spot_keeps_the_axes_it_does_not_measure_over() -> None:
    """
    The spot is measured over the axes of the pupil only. Given the axes of
    the pupil explicitly, an extra axis of the pupil positions, along which
    each spot is traced through a different half of the mirror, is kept, and
    each half gives the spot that half of the mirror makes.
    """
    defocus = 1 * u.mm
    system = _system_paraboloid(defocus)
    result = system.radius_spot(
        pupil=_halves(_pupil_paraboloid()),
        axis_pupil=_axis_pupil_paraboloid,
        normalized_pupil=False,
    )
    assert na.shape(result) == {"half": 2}

    # the two halves of the mirror are mirror images of each other, so their
    # spots are the same size
    assert np.allclose(result[{"half": 0}], result[{"half": 1}], rtol=1e-9)

    # A half of the mirror makes a spot centered off the axis, so it is
    # smaller than the spot of the whole mirror, measured from the axis.
    assert np.all(result < _radius_spot_paraboloid(defocus))


def test_radius_spot_default_pupil() -> None:
    """
    Given no pupil grid, each spot is traced through the cells of the grid
    :meth:`area_effective` uses when given none, whatever pupil positions
    the system itself carries.
    """
    system = _system_paraboloid(1 * u.mm)
    result = system.radius_spot()
    expected = system.radius_spot(pupil=system._pupil_vertices_default)
    assert na.shape(result) == dict()
    assert np.all(result == expected)


def test_radius_spot_follows_its_seed() -> None:
    """
    A seed draws each ray inside its pupil cell, the same way each time,
    which moves the spot size a little from that of the cell centers.
    """
    system = _system_paraboloid(1 * u.mm)

    def radius(seed: None | int) -> na.AbstractScalar:
        return system.radius_spot(
            pupil=_pupil_paraboloid(),
            normalized_pupil=False,
            seed=seed,
        )

    assert np.all(radius(42) == radius(42))
    assert np.all(radius(42) != radius(None))
    assert np.allclose(radius(42), radius(None), rtol=0.05)


@pytest.mark.parametrize("coordinates_pupil", ["rectangular", "polar"])
def test_radius_spot_does_not_depend_on_the_coordinates_of_the_pupil(
    coordinates_pupil: str,
) -> None:
    """
    The spot is the same size whichever coordinates the pupil is sampled in,
    since each ray counts for the area of the pupil it stands for.
    """
    system = _system_round_pupil(coordinates_pupil)

    result = system.radius_spot(pupil=_grid_vertices("pupil", num=101))

    marginal = system.rayfunction(
        pupil=na.Cartesian2dVectorArray(_radius_round_pupil, 0 * u.mm),
        normalized_pupil=False,
    ).outputs
    assert np.isclose(result, marginal.position.xy.length / 2, rtol=0.02)


@pytest.mark.parametrize(
    argnames="pupil",
    argvalues=[
        _halves(_pupil_paraboloid()),
        na.Cartesian2dVectorArray(0, 0) * u.mm,
    ],
    ids=["extra axis", "chief ray"],
)
def test_radius_spot_of_a_pupil_with_ambiguous_axes(
    pupil: na.AbstractCartesian2dVectorArray,
) -> None:
    """
    Given positions on the pupil and not their axes, the axes are those
    along which the positions vary and the field and the wavelengths do
    not, of which there have to be two. Whether an extra axis is one of the
    pupil's can't be told, and the chief ray alone varies along none.
    """
    system = _system_paraboloid(1 * u.mm)
    with pytest.raises(ValueError, match="the two pupil axes must be unambiguous"):
        system.radius_spot(pupil=pupil, normalized_pupil=False)


def test_radius_spot_without_a_sensor() -> None:
    """There is no spot without a sensor for it to land on."""
    system = dataclasses.replace(_system_paraboloid(), sensor=None)
    with pytest.raises(ValueError, match="sensor"):
        system.radius_spot()


def test_radius_spot_of_an_uncertain_system() -> None:
    """
    The spot size of a system whose sensor is at an uncertain distance from
    the focus is uncertain, and each sample of it is the spot size of the
    sample of that distance.
    """
    defocus = na.UniformUncertainScalarArray(
        nominal=1 * u.mm,
        width=0.5 * u.mm,
        num_distribution=4,
        seed=1,
    )
    pupil = _pupil_paraboloid()
    result = _system_paraboloid(defocus).radius_spot(
        pupil=pupil,
        normalized_pupil=False,
    )
    assert isinstance(result, na.UncertainScalarArray)
    expected = _radius_spot_paraboloid(1 * u.mm) * np.abs(defocus / u.mm)
    assert np.allclose(result.nominal, expected.nominal, rtol=1e-9)
    assert np.allclose(result.distribution, expected.distribution, rtol=1e-9)


def _system_newtonian_with_aperture(
    name: str,
    aperture: optika.apertures.AbstractAperture,
) -> optika.systems.SequentialSystem:
    """:data:`_system_newtonian` with the aperture of the surface `name` replaced."""
    surfaces = [
        dataclasses.replace(s, aperture=aperture) if s.name == name else s
        for s in _system_newtonian.surfaces
    ]
    return dataclasses.replace(_system_newtonian, surfaces=surfaces)


def test_axis_compound_on_a_surface():
    """
    An aperture made of an opening with an obscuration in it vignettes a
    raytrace exactly like the annulus it is equivalent to, and its compound
    axis never reaches the rays.
    """
    compound = _system_newtonian_with_aperture(
        name="primary",
        aperture=optika.apertures.CircularAperture(
            radius=na.ScalarArray([50, 6] * u.mm, axes="piece"),
            inverted=na.ScalarArray(np.array([False, True]), axes="piece"),
            axis_compound="piece",
        ),
    )
    annulus = _system_newtonian_with_aperture(
        name="primary",
        aperture=optika.apertures.AnnularAperture(
            radius_inner=6 * u.mm,
            radius_outer=50 * u.mm,
        ),
    )

    kwargs = dict(
        wavelength=500 * u.nm,
        field=na.Cartesian2dVectorArray(0, 0),
        pupil=na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray("pupil_x", "pupil_y"),
            num=11,
        ),
    )

    result = compound.rayfunction(**kwargs).outputs
    expected = annulus.rayfunction(**kwargs).outputs

    assert "piece" not in compound.shape
    assert "piece" not in result.shape
    # the obscuration takes a real share of the beam, but not all of it
    assert 0 < np.mean(result.unvignetted) < 1
    assert np.all(result.unvignetted == expected.unvignetted)


@pytest.mark.parametrize(
    argnames="name,described",
    argvalues=[
        ("aperture", "'aperture'"),
        (None, "an unnamed Surface"),
    ],
)
def test_axis_compound_cannot_be_a_stop(name: None | str, described: str):
    """A stop is solved from one outline, which a compound aperture lacks."""
    system = _system_newtonian_with_aperture(
        name="aperture",
        aperture=optika.apertures.CircularAperture(
            radius=na.ScalarArray([10, 2] * u.mm, axes="piece"),
            inverted=na.ScalarArray(np.array([False, True]), axes="piece"),
            axis_compound="piece",
        ),
    )
    surfaces = [
        dataclasses.replace(s, name=name) if s.is_pupil_stop else s
        for s in system.surfaces
    ]
    system = dataclasses.replace(system, surfaces=surfaces)
    with pytest.raises(ValueError, match=f"surface {described} is a stop"):
        system.rayfunction_stops


# the field stop is decentered so that a mirrored field frame is observable:
# rays aimed using global-frame field bounds miss the aperture entirely


def test_polar_pupil_of_a_stop_without_a_hole_fills_it():
    """
    A round pupil stop with no hole is swept out from its center, so polar
    coordinates land every ray the field stop admits on it, where
    rectangular coordinates lose the corners of the box around it.
    """
    grid = optika.vectors.ObjectVectorArray(
        wavelength=_grid_input.wavelength,
        field=na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray("field_x", "field_y"),
            num=5,
            centers=True,
        ),
        pupil=na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray("pupil_x", "pupil_y"),
            num=11,
            centers=True,
        ),
    )
    survival = dict()
    for coordinates in ("rectangular", "polar"):
        a = dataclasses.replace(
            _system_grazing,
            grid_input=grid,
            coordinates_pupil=coordinates,
        )
        unvignetted = a.raytrace().outputs.unvignetted
        at_object = unvignetted[{a.axis_surface: 0}]
        at_stop = unvignetted[{a.axis_surface: a.index_pupil_stop}]
        survival[coordinates] = at_stop.sum() / at_object.sum()

    assert survival["polar"] == 1
    assert survival["rectangular"] < 0.9


def test_polar_pupil_without_a_fit_takes_the_average_edge():
    """
    Where the polar fit is singular, every field point takes the edge of the
    pupil averaged along the edge of the field, which lies inside the shared
    pupil.
    """
    a = _system_wolter
    wavelength = a.grid_input.wavelength
    stops = a._calc_rayfunction_stops(wavelength)

    result = a._denormalize_grid_from_rays(
        grid=a.grid_input,
        rayfunction_stops=a._without_center(stops),
        pupil_fit=None,
    )
    pupil = result.pupil

    assert np.all(pupil.x >= a.pupil_min.x)
    assert np.all(pupil.y >= a.pupil_min.y)
    assert np.all(pupil.x <= a.pupil_max.x)
    assert np.all(pupil.y <= a.pupil_max.y)

    # the same edge at every field point
    center = pupil[dict(field_x=0, field_y=0)]
    assert np.all(pupil.x == center.x)
    assert np.all(pupil.y == center.y)


def test_denormalize_polar_interpolates_the_rings_in_polar_coordinates():
    """
    Between the samples of a ring, the map interpolates the radius and the
    azimuth about the center of the ring rather than the position along a
    chord, so a round ring stays round, including across the branch cut of
    the azimuth.
    """
    axis = "_edge"
    azimuth = na.linspace(0, 360, axis=axis, num=9) * u.deg

    def ring(radius: u.Quantity) -> na.Cartesian2dVectorArray:
        return na.Cartesian2dVectorArray(
            x=radius * np.cos(azimuth),
            y=radius * np.sin(azimuth),
        )

    edge = np.concatenate([ring(2 * u.mm), ring(1 * u.mm)], axis=axis)

    # the first point of the outer ring, the last of the inner, the middle
    # of the annulus opposite the first point, a point halfway between the
    # first two samples of the outer ring, and one halfway between the
    # samples on either side of the branch cut
    normalized = na.Cartesian2dVectorArray(
        x=na.ScalarArray(np.array([-1, 1, 0, -0.875, 0.125]), axes=("_n",)),
        y=na.ScalarArray(np.array([1, -1, 0, 1, 0]), axes=("_n",)),
    )

    result = optika.systems.AbstractSequentialSystem._denormalize_polar(
        normalized=normalized,
        edge=edge,
        axis=axis,
    )

    radius = na.ScalarArray(np.array([2, 1, 1.5, 2, 1.5]) * u.mm, axes=("_n",))
    angle = na.ScalarArray(np.array([0, 0, 180, 22.5, 202.5]) * u.deg, axes=("_n",))

    assert np.allclose(result.x, radius * np.cos(angle))
    assert np.allclose(result.y, radius * np.sin(angle))


def test_denormalize_polar_keeps_a_sector_of_an_annulus_round():
    """
    The rings of a sector of an annulus do not close on themselves, so the
    mean of their samples lies near the samples and not at the center of
    the annulus.  The map interpolates about the center of the circle
    fitted to the outer ring instead, so both edges stay round wherever the
    annulus is centered.
    """
    axis = "_edge"
    center = na.Cartesian2dVectorArray(x=4, y=-3) * u.mm
    half_width = 20 * u.deg
    azimuth = 180 * u.deg + na.linspace(-1, 1, axis=axis, num=21) * half_width

    def ring(radius: u.Quantity) -> na.Cartesian2dVectorArray:
        return center + na.Cartesian2dVectorArray(
            x=radius * np.cos(azimuth),
            y=radius * np.sin(azimuth),
        )

    edge = np.concatenate([ring(75 * u.mm), ring(73 * u.mm)], axis=axis)

    normalized = na.Cartesian2dVectorArray(
        x=na.linspace(-1, 1, axis="_azimuth", num=201),
        y=na.linspace(-1, 1, axis="_radius", num=3),
    )

    result = optika.systems.AbstractSequentialSystem._denormalize_polar(
        normalized=normalized,
        edge=edge,
        axis=axis,
    )

    radius = 74 * u.mm + normalized.y * u.mm
    angle = 180 * u.deg + normalized.x * half_width

    assert np.allclose(result.x, center.x + radius * np.cos(angle))
    assert np.allclose(result.y, center.y + radius * np.sin(angle))


def test_center_ring_of_a_straight_edge_is_its_mean():
    """
    A straight edge has no circle to fit, so its center falls back to the
    mean of its samples, without disturbing the center of a curved edge in
    the same array.  The edge of a field position outside the field of view
    can be straight, where it is held inside the box shared by every field
    position.
    """
    axis = "_edge"
    azimuth = na.linspace(160, 200, axis=axis, num=5) * u.deg
    arc = na.Cartesian2dVectorArray(
        x=4 * u.mm + 75 * u.mm * np.cos(azimuth),
        y=-3 * u.mm + 75 * u.mm * np.sin(azimuth),
    )
    line = na.Cartesian2dVectorArray(
        x=-71 * u.mm + 0 * arc.x,
        y=arc.y,
    )
    ring = na.stack([arc, line], axis="_field")

    result = optika.systems.AbstractSequentialSystem._center_ring(
        ring=ring,
        axis=axis,
    )

    mean = line[{axis: slice(None, -1)}].mean(axis)

    assert np.allclose(result.x, na.stack([4 * u.mm, mean.x], axis="_field"))
    assert np.allclose(result.y, na.stack([-3 * u.mm, mean.y], axis="_field"))


def test_coordinates_pupil_must_be_rectangular_or_polar():
    a = dataclasses.replace(_system_newtonian, coordinates_pupil="cylindrical")
    with pytest.raises(ValueError, match="coordinates_pupil"):
        a.rayfunction_stops


def _scene_normalized(
    wavelength: na.AbstractScalar,
    num: int = 11,
) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:
    """A uniform-ish scene on a normalized field, for :meth:`image`."""
    return na.FunctionArray(
        inputs=na.SpectralPositionalVectorArray(
            wavelength=wavelength,
            position=na.Cartesian2dVectorLinearSpace(
                start=-1,
                stop=+1,
                axis=na.Cartesian2dVectorArray("field_x", "field_y"),
                num=num,
            ),
        ),
        outputs=na.random.uniform(
            low=0 * u.photon / u.cm**2 / u.arcsec**2 / u.s / u.nm,
            high=100 * u.photon / u.cm**2 / u.arcsec**2 / u.s / u.nm,
            shape_random=dict(field_x=num - 1, field_y=num - 1),
        ),
    )


def test_image_in_polar_coordinates_with_a_finite_object():
    """
    With the object at a finite distance the pupil is angular and the extent
    of a field cell is an area rather than a solid angle; the polar image
    path handles both.
    """
    a = dataclasses.replace(_system_rotated_object, coordinates_pupil="polar")
    assert not a.object_is_at_infinity

    scene = _scene_normalized(
        wavelength=na.linspace(530, 531, axis="wavelength", num=3) * u.nm,
    )
    result = a.image(scene, noise=False)
    assert result.outputs.sum() != 0 * u.electron


def test_image_in_polar_coordinates_with_grids_which_share_axes():
    """
    The field vertices may carry the wavelength axis and the pupil vertices
    the field axes; each is reduced to its cell centers along the axes it
    shares before the rays are drawn in it.
    """
    a = _system_wolter
    num = 11

    scene = _scene_normalized(
        wavelength=na.linspace(15, 20, axis="wavelength", num=3) * u.AA,
        num=num,
    )
    scene.inputs.position = scene.inputs.position * na.ScalarArray(
        np.ones(3),
        axes=("wavelength",),
    )
    pupil = na.Cartesian2dVectorLinearSpace(
        start=-1,
        stop=+1,
        axis=na.Cartesian2dVectorArray("pupil_x", "pupil_y"),
        num=3,
    ) * na.ScalarArray(np.ones(num), axes=("field_x",))

    result = a.image(scene, pupil=pupil, noise=False)
    assert "wavelength" not in result.outputs.shape
    assert result.outputs.sum() != 0 * u.electron


@pytest.mark.parametrize("axis_pupil", [("pupil_x", "pupil_y"), ("pupil_y", "pupil_x")])
def test_area_of_polar_cells_does_not_depend_on_the_order_of_the_axes(
    axis_pupil: tuple[str, str],
):
    """
    One cell spanning the whole ring has the area of the annulus, whichever
    order its two axes are named in: the cells are cut along the axis the
    azimuth varies along, not the first one given.
    """
    a = _system_wolter
    wavelength = a.grid_input.wavelength
    stops, fit = a._stops_and_pupil_fit(wavelength)
    field, pupil = a._field_and_pupil(stops.outputs)

    grid = na.Cartesian2dVectorLinearSpace(
        start=-1,
        stop=+1,
        axis=na.Cartesian2dVectorArray("pupil_x", "pupil_y"),
        num=2,
    )
    area = a._area_pupil_cells(
        wavelength=wavelength,
        field=a.field_boundary.mean(a.axis_stops),
        pupil=grid,
        axis_pupil=axis_pupil,
        rayfunction_stops=stops,
        pupil_fit=fit,
        normalized_pupil=True,
    )

    # the area of the annulus, from the stop rays at the center of the field
    edge = pupil[{a.axis_field_stop: ~0}]
    num = edge.shape[a.axis_pupil_stop] // 2
    axis = a.axis_pupil_stop

    def shoelace(ring: na.AbstractCartesian2dVectorArray) -> na.AbstractScalar:
        ring = ring[{axis: slice(None, -1)}]
        other = np.roll(ring, -1, axis=axis)
        return np.abs((ring.x * other.y - other.x * ring.y).sum(axis)) / 2

    expected = shoelace(edge[{axis: slice(None, num)}])
    expected = expected - shoelace(edge[{axis: slice(num, None)}])

    assert np.allclose(area.sum(axis_pupil), expected, rtol=1e-2)


def test_inferred_axes_follow_the_order_of_the_grid():
    """
    The field and pupil axes inferred from a grid come in the order the grid
    carries them, so that nothing drawn along them changes from one process
    to the next with the hash seed.
    """
    a = _system_newtonian
    axis_wavelength = ("wavelength",)

    for axes in (("_a", "_b"), ("_b", "_a")):
        field = na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=+1,
            axis=na.Cartesian2dVectorArray(*axes),
            num=3,
        )
        pupil = na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=+1,
            axis=na.Cartesian2dVectorArray(*reversed(axes)),
            num=3,
        )
        axis_field = a._normalize_axis_field(
            axis_field=None,
            axis_wavelength=axis_wavelength,
            field=field,
        )
        assert axis_field == tuple(field.shape)
        axis_pupil = a._normalize_axis_pupil(
            axis_pupil=None,
            axis_field=("_c", "_d"),
            axis_wavelength=axis_wavelength,
            pupil=pupil,
        )
        assert axis_pupil == tuple(pupil.shape)
