from typing import Sequence, Callable, Any, ClassVar, Literal, NamedTuple
import abc
import collections.abc
import dataclasses
import pathlib
import functools
import itertools
import ezdxf.layouts
import astropy.units as u
import astropy.visualization
import numpy as np
import numpy.typing as npt
import matplotlib.axes
import matplotlib.cm
import matplotlib.pyplot as plt
import named_arrays as na
import optika
from optika.sensors._sensors import _collapse_wavelength
from . import AbstractSystem
from . import LinearSystem
from ._linear import _check_cells, _check_chunk_size, _chunks

PupilFit = (
    tuple[na.PolynomialFitFunctionArray, na.PolynomialFitFunctionArray]
    | na.PolynomialFitFunctionArray
)
"""
The entrance pupil fit as a function of field: a pair of fits of the corners
of its box in rectangular pupil coordinates, or one fit of every point along
its edge in polar coordinates.
"""

__all__ = [
    "StopSolveError",
    "AbstractSequentialSystem",
    "SequentialSystem",
]


class StopSolveError(ValueError):
    """
    The Newton solve for the rays which graze both stops did not converge.

    It is a :class:`ValueError`, so ``except ValueError`` catches it together
    with the errors a badly built system raises from the same call; catch
    this to handle only a solve which did not converge.
    """


def _described(surface: optika.surfaces.AbstractSurface) -> str:
    """
    The name of `surface` for an error message, or its kind if it has none.

    Parameters
    ----------
    surface
        The surface to describe.
    """
    if surface.name is not None:
        return repr(surface.name)
    return f"an unnamed {type(surface).__name__}"


def _normalize_chunk_size(
    chunk_size: None | int | collections.abc.Mapping[str, None | int],
    axis_wavelength: str,
    axes: tuple[str, ...],
) -> dict[str, int]:
    """
    The number of cells in each chunk along each axis which is cut into
    chunks, the others left out.

    An integer is the number of wavelength bins in each chunk, as in
    :meth:`optika.systems.LinearSystem.image`.
    The axes are put in the order of `axes`, so that the order of the chunks,
    and so the seed each one draws from, doesn't depend on the order of a
    dictionary.

    Parameters
    ----------
    chunk_size
        The `chunk_size` argument of :meth:`SequentialSystem.image`.
    axis_wavelength
        The logical axis of the wavelength grid.
    axes
        The logical axes of the wavelength, field, and pupil grids, the only
        ones which can be cut into chunks.
    """
    if chunk_size is None:
        return dict()
    if not isinstance(chunk_size, collections.abc.Mapping):
        _check_chunk_size(chunk_size)
        return {axis_wavelength: chunk_size}
    for axis, size in chunk_size.items():
        if axis not in axes:
            raise ValueError(
                f"`chunk_size` can only cut the wavelength, field, and pupil "
                f"axes {axes} into chunks, got {axis!r}."
            )
        _check_chunk_size(size, name=f"`chunk_size[{axis!r}]`")
    sizes = {axis: chunk_size.get(axis) for axis in axes}
    return {axis: size for axis, size in sizes.items() if size is not None}


def _chunk(
    a: Any,
    item: dict[str, tuple[int, int]],
    cells: bool = False,
) -> Any:
    """
    The part of a grid, or of a quantity defined on its cells, which belongs to
    one chunk.

    A chunk of cells has one more vertex than it has cells.
    An axis along which `a` doesn't vary broadcasts against every chunk, so
    `a` is only cut along the axes where it has a value for each cell or
    vertex.

    Parameters
    ----------
    a
        The vertices of a grid, or a quantity defined on its cells.
    item
        The first cell and one past the last cell of the chunk along each
        axis which is cut into chunks.
    cells
        Whether `a` is defined on the cells of the grid instead of on its
        vertices.
    """
    shape = na.shape(a)
    index = {
        axis: slice(start, stop if cells else stop + 1)
        for axis, (start, stop) in item.items()
        if shape.get(axis, 1) != 1
    }
    if not index:
        return a
    return a[index]


def _seeds_polar(seed: None | int) -> tuple[int, int, int]:
    """
    The seeds of the draws which place the wavelength, field, and pupil
    positions of the rays traced through a normalized polar pupil, all derived
    from `seed`.

    The wavelengths are drawn by
    :meth:`AbstractSequentialSystem._solve_stops`, once for every chunk of the
    field and pupil within a chunk of wavelength, and the field and pupil
    positions by
    :meth:`AbstractSequentialSystem._rayfunction_from_vertices_polar`, in each
    chunk.

    Parameters
    ----------
    seed
        The seed of the trace, or :obj:`None` to draw different positions
        every time.
    """
    seeds = np.random.SeedSequence(seed).generate_state(3)
    seed_wavelength, seed_field, seed_pupil = (int(s) for s in seeds)
    return seed_wavelength, seed_field, seed_pupil


class _SolvedStops(NamedTuple):
    """
    The stops of a system solved for one chunk of the wavelength grid of
    :meth:`AbstractSequentialSystem.image`, which every chunk of the field and
    pupil within it shares, since the stops depend only on the wavelength.

    See :meth:`AbstractSequentialSystem._solve_stops`.
    """

    wavelength: None | na.AbstractScalar
    """
    The wavelength drawn in each wavelength cell, at which the stops were
    solved and which every ray of the cell takes, for a normalized polar
    pupil, or :obj:`None` for any other grid, whose stops are solved at the
    vertices of the wavelength grid.
    """

    rayfunction_stops: None | optika.rays.RayFunctionArray
    """
    The stop rays, or :obj:`None` if neither the field nor the pupil is
    normalized.
    """

    pupil_fit: None | PupilFit
    """The entrance-pupil fit, or :obj:`None` if the pupil isn't normalized."""


def _derivative(
    a: na.AbstractCartesian3dVectorArray,
    axis: str,
) -> na.AbstractCartesian3dVectorArray:
    """
    The derivative of the given vectors with respect to their index along the
    given axis.

    It is the central difference where both neighbors are finite and the
    one-sided difference where only one of them is, so that a ray next to one
    which missed a surface keeps a finite derivative.

    Parameters
    ----------
    a
        The vectors to differentiate, sampled along `axis`.
    axis
        The logical axis along which to differentiate.
    """
    difference = a[{axis: slice(1, None)}] - a[{axis: slice(None, ~0)}]
    nan = np.nan * difference[{axis: slice(0, 1)}]
    backward = na.concatenate([nan, difference], axis=axis)
    forward = na.concatenate([difference, nan], axis=axis)
    finite_backward = np.isfinite(backward.length)
    finite_forward = np.isfinite(forward.length)
    return np.where(
        finite_backward & finite_forward,
        (backward + forward) / 2,
        np.where(finite_backward, backward, forward),
    )


class _MeshDiffraction(NamedTuple):
    """
    The mesh which supports a thin-film filter of a system, with where its
    diffraction orders land on the sensor.

    See :func:`_mesh_diffraction` and :func:`_diffract_mesh`.
    """

    mesh: optika.materials.meshes.AbstractMesh
    """The mesh."""

    shift_x: na.AbstractCartesian2dVectorArray
    """
    The shift on the sensor, in sensor coordinates, of the image which the
    mesh diffracts into the first order along its :math:`x` axis.
    """

    shift_y: na.AbstractCartesian2dVectorArray
    """
    The shift on the sensor, in sensor coordinates, of the image which the
    mesh diffracts into the first order along its :math:`y` axis.
    """


def _mesh_diffraction(
    surfaces: Sequence[optika.surfaces.AbstractSurface],
    index: int,
    rays: optika.rays.RayVectorArray,
    position: na.AbstractCartesian2dVectorArray,
    wavelength: na.AbstractScalar,
    weight: na.AbstractScalar,
    axis_pupil: tuple[str, str],
) -> _MeshDiffraction:
    """
    Find where the first diffraction orders of the mesh which supports the
    thin-film filter on one surface of a system land on its sensor.

    The rays leaving the surface are deflected into the first order along
    each axis of the mesh, as by a grating whose rulings are the wires
    across that axis, and traced through the rest of the system to the
    sensor.
    The shift of each order is the mean of the shifts of the rays, weighted
    by their power.
    The deflections are so small that the shift of the order :math:`(m, n)`
    is :math:`m` times the shift of the first order along :math:`x` plus
    :math:`n` times that along :math:`y`.

    Parameters
    ----------
    surfaces
        All the surfaces of the system, ending with the sensor.
    index
        The index in `surfaces` of the surface with the thin-film filter.
    rays
        The rays leaving that surface, in global coordinates.
    position
        Where the same rays, undeflected, land on the sensor, in sensor
        coordinates.
    wavelength
        The vacuum wavelength of the rays.
    weight
        The power of each ray, zero where it is vignetted.
    axis_pupil
        The two logical axes of the grid of rays.
    """
    surface = surfaces[index]
    sensor = surfaces[~0]
    mesh = surface.material.mesh
    period = (1 / mesh.pitch).to(u.mm)
    transformation = surface.transformation

    rays_local = rays
    if transformation is not None:
        rays_local = transformation.inverse(rays_local)
    normal = surface.sag.normal(rays_local.position)
    index_refraction = rays_local.index_refraction

    def land(
        direction: na.AbstractCartesian3dVectorArray,
    ) -> na.AbstractCartesian2dVectorArray:
        """
        Where the rays leaving the surface in the given directions land on
        the sensor, in sensor coordinates.

        Parameters
        ----------
        direction
            The direction of each ray leaving the surface, in the coordinates
            of the surface.
        """
        rays_order = rays_local.replace(direction=direction)
        if transformation is not None:
            rays_order = transformation(rays_order)
        rays_order = optika.propagators.propagate_rays(
            propagators=surfaces[index + 1 :],
            rays=rays_order,
            efficiency=False,
        )
        if sensor.transformation is not None:
            rays_order = sensor.transformation.inverse(rays_order)
        return rays_order.position.xy

    zero = na.Cartesian2dVectorArray(0, 0) * u.mm
    unit_weight = na.unit(weight)

    shifts = []
    for normal_rulings in (
        na.Cartesian3dVectorArray(1, 0, 0),
        na.Cartesian3dVectorArray(0, 1, 0),
    ):
        direction = optika.rulings.incident_effective(
            wavelength=wavelength,
            direction=rays_local.direction,
            index_refraction=index_refraction,
            normal=normal,
            diffraction_order=1,
            spacing_rulings=period,
            normal_rulings=normal_rulings,
        )
        direction = optika.materials.snells_law(
            direction=direction,
            index_refraction=index_refraction,
            index_refraction_new=index_refraction,
            normal=normal,
        )
        shift = land(direction) - position
        finite = np.isfinite(shift.x) & np.isfinite(shift.y)
        weight_shift = np.where(finite, weight, 0 * unit_weight)
        weight_total = weight_shift.sum(axis_pupil)
        shift = np.where(finite, shift, zero)
        shift = (shift * weight_shift).sum(axis_pupil)
        shift = np.where(
            weight_total > 0,
            shift / np.where(weight_total > 0, weight_total, 1 * unit_weight),
            zero,
        )
        shifts.append(shift.to(u.mm))

    return _MeshDiffraction(
        mesh=mesh,
        shift_x=shifts[0],
        shift_y=shifts[1],
    )


def _transfer_mesh_axis(
    phase: na.AbstractScalar,
    mesh: optika.materials.meshes.AbstractMesh,
    num: None | int,
    axis_order: int,
) -> na.AbstractScalar:
    r"""
    The transfer function of the diffraction orders of a mesh along one of
    its axes: the sum over the orders :math:`m` of
    :math:`w_m \cos(2 \pi m \phi)`, where :math:`w_m` is the fraction of the
    light along that axis which the order carries, and :math:`\phi` is the
    phase, in cycles, of a frequency across the shift of the first order.

    The weights :math:`w_m` are those of
    :meth:`~optika.materials.meshes.AbstractMesh.efficiency_order` along one
    axis, normalized to sum to one over all the orders, so the weight of the
    order :math:`(m, n)` is :math:`w_m w_n`.

    Parameters
    ----------
    phase
        The phase :math:`\phi` of each frequency, in cycles.
    mesh
        The mesh.
    num
        The highest order to sum, or :obj:`None` to sum all the orders, in
        closed form: the autocorrelation of a square wave which is one over
        the fraction :math:`a = \sqrt{\eta}` of each period, at a lag of
        :math:`\phi` periods, over its value at zero lag,
        where :math:`\eta` is the efficiency of the mesh.
    axis_order
        Which axis of the mesh, zero for :math:`x` and one for :math:`y`.
    """
    efficiency = na.as_named_array(mesh.efficiency)

    if num is None:
        fraction = np.sqrt(efficiency)
        lag = np.abs(phase - np.round(phase))
        autocorrelation = np.maximum(fraction - lag, 0)
        autocorrelation = autocorrelation + np.maximum(lag - (1 - fraction), 0)
        return np.where(
            fraction > 0,
            autocorrelation / np.where(fraction > 0, fraction, 1),
            1,
        )

    def weight(m: int) -> na.AbstractScalar:
        """
        The fraction of the light along this axis in the order `m`.

        Parameters
        ----------
        m
            The order.
        """
        order = [0, 0]
        order[axis_order] = m
        result = mesh.efficiency_order(na.Cartesian2dVectorArray(*order))
        # For a separable mesh, the zeroth order along both axes carries
        # w_0^2 eta, and the order (m, 0) carries w_m w_0 eta.
        zeroth = mesh.efficiency_order(na.Cartesian2dVectorArray(0, 0))
        normalization = np.sqrt(zeroth * efficiency)
        return np.where(
            normalization > 0,
            result / np.where(normalization > 0, normalization, 1),
            1 if m == 0 else 0,
        )

    # The orders are symmetric, so the sum is real.
    factor = np.exp(2j * np.pi * phase)
    term = factor
    result = weight(0)
    for m in range(1, num + 1):
        result = result + 2 * weight(m) * np.real(term)
        term = term * factor
    return result


def _diffract_mesh(
    intensity: na.AbstractScalar,
    position: na.AbstractCartesian2dVectorArray,
    axis: tuple[str, str],
    diffraction: _MeshDiffraction,
    num_order_max: int = 1024,
) -> na.AbstractScalar:
    r"""
    Spread a point-spread function on a regular grid into the diffraction
    orders of a mesh.

    The result is the sum over the orders :math:`(m, n)` of the
    point-spread function shifted by :math:`m` times
    :attr:`_MeshDiffraction.shift_x` plus :math:`n` times
    :attr:`_MeshDiffraction.shift_y`, weighted by the fraction of the light
    which passes the mesh that the order carries, from
    :meth:`~optika.materials.meshes.AbstractMesh.efficiency_order`.

    The shifts are applied in the Fourier domain, on a grid zero-padded to a
    few times the width of the given one, which the point-spread function
    sampled finely enough to resolve it, and nearly zero at the edges of the
    grid, is band-limited on.
    The sum is the product of a sum along each axis of the mesh, over the
    orders whose images may overlap the grid, and the grid is padded enough
    that the images of the other orders in those sums land on the padding.
    Those, and the orders shifted off the grid, are left out, and their light
    lands off the grid.
    The light of the point-spread function which lands off the grid is not
    diffracted onto it.

    If the orders are so close together that more than `num_order_max` of
    them along an axis of the mesh may overlap the grid, the sum along that
    axis is over all the orders, in closed form, and the faint orders which
    land beyond the padding alias onto the grid, carrying a fraction of the
    light of about :math:`1 / (\pi^2 a N)`, where :math:`a` is the square
    root of the efficiency of the mesh and :math:`N` is `num_order_max`.
    If the shifts do not span the plane, as when the filter is on the sensor
    and the orders all land in the same place, the point-spread function is
    unchanged, and so it is for an opaque mesh, which passes no light.

    The positions where the point-spread function is not finite are left out
    of the sum, and are not finite in the result.

    Parameters
    ----------
    intensity
        The point-spread function at each position of the grid.
    position
        The positions of the grid on the sensor.
    axis
        The two logical axes of the grid.
    diffraction
        The mesh, with where its first orders land on the sensor.
    num_order_max
        The most orders along an axis of the mesh to sum one by one.

    Raises
    ------
    ValueError
        If the positions are not a regular grid along `axis`.
    """
    mesh = diffraction.mesh
    shift_x = diffraction.shift_x
    shift_y = diffraction.shift_y

    shape = na.shape_broadcasted(intensity, position.x, position.y)
    spacing = _spacing_mesh(position, shape, axis)
    num_x = shape[axis[0]]
    num_y = shape[axis[1]]
    width_x = num_x * np.abs(spacing.x)
    width_y = num_y * np.abs(spacing.y)

    # The orders whose images may overlap the grid are inside the
    # parallelogram of orders which would land on its corners.
    determinant = shift_x.x * shift_y.y - shift_x.y * shift_y.x
    valid = np.isfinite(determinant) & (determinant != 0)
    determinant = np.where(valid, determinant, 1 * na.unit(determinant))
    bound_m = 0.0
    bound_n = 0.0
    for corner_y in (width_y, -width_y):
        m = (shift_y.y * width_x - shift_y.x * corner_y) / determinant
        n = (shift_x.x * corner_y - shift_x.y * width_x) / determinant
        m = np.where(valid, np.abs(m), 0).to(u.dimensionless_unscaled)
        n = np.where(valid, np.abs(n), 0).to(u.dimensionless_unscaled)
        bound_m = max(bound_m, float(m.max().ndarray.value))
        bound_n = max(bound_n, float(n.max().ndarray.value))
    num_m = None
    num_n = None
    if bound_m <= num_order_max:
        num_m = int(np.ceil(bound_m))
    if bound_n <= num_order_max:
        num_n = int(np.ceil(bound_n))

    # Pad the grid so the images of the orders summed one by one which miss
    # the grid land on the padding, rather than wrap around onto the grid.
    num_m_pad = num_order_max if num_m is None else num_m
    num_n_pad = num_order_max if num_n is None else num_n
    extent_x = num_m_pad * np.abs(shift_x.x) + num_n_pad * np.abs(shift_y.x)
    extent_y = num_m_pad * np.abs(shift_x.y) + num_n_pad * np.abs(shift_y.y)
    extent_x = np.where(valid, extent_x / width_x, 0).to(u.dimensionless_unscaled)
    extent_y = np.where(valid, extent_y / width_y, 0).to(u.dimensionless_unscaled)
    pad_x = int(np.floor(extent_x.max().ndarray.value)) + 2
    pad_y = int(np.floor(extent_y.max().ndarray.value)) + 2

    unit = na.unit(intensity)
    if unit is not None:
        intensity = intensity.to(unit).value
    intensity = na.broadcast_to(intensity, shape)
    finite = np.isfinite(intensity)
    intensity = np.where(finite, intensity, 0)

    axes = {axis[0]: axis[0], axis[1]: axis[1]}
    num_pad = {axis[0]: pad_x * num_x, axis[1]: pad_y * num_y}
    spectrum = np.fft.fftn(intensity, s=num_pad, axes=axes)

    index_x = na.arange(0, num_pad[axis[0]], axis=axis[0])
    index_y = na.arange(0, num_pad[axis[1]], axis=axis[1])
    half_x = num_pad[axis[0]] // 2
    half_y = num_pad[axis[1]] // 2
    index_x = np.where(index_x < half_x, index_x, index_x - num_pad[axis[0]])
    index_y = np.where(index_y < half_y, index_y, index_y - num_pad[axis[1]])
    frequency_x = index_x / (num_pad[axis[0]] * spacing.x)
    frequency_y = index_y / (num_pad[axis[1]] * spacing.y)

    # The phase, in cycles, of each frequency across the shift of the first
    # order along each axis of the mesh.
    phase_x = frequency_x * shift_x.x + frequency_y * shift_x.y
    phase_y = frequency_x * shift_y.x + frequency_y * shift_y.y
    phase_x = np.where(valid, phase_x.to(u.dimensionless_unscaled).value, 0)
    phase_y = np.where(valid, phase_y.to(u.dimensionless_unscaled).value, 0)

    transfer = _transfer_mesh_axis(phase_x, mesh, num_m, axis_order=0)
    transfer = transfer * _transfer_mesh_axis(phase_y, mesh, num_n, axis_order=1)
    transfer = np.where(valid, transfer, 1)

    result = np.fft.ifftn(spectrum * transfer, axes=axes)
    result = result[{axis[0]: slice(0, num_x), axis[1]: slice(0, num_y)}]
    result = np.real(result)
    result = np.where(finite, result, np.nan)

    if unit is not None:
        result = result << unit

    return result


def _spacing_mesh(
    position: na.AbstractCartesian2dVectorArray,
    shape: dict[str, int],
    axis: tuple[str, str],
) -> na.Cartesian2dVectorArray:
    """
    The spacing of the regular grid of sensor positions which the diffraction
    by a mesh needs, with an error which says how to leave it out.

    Parameters
    ----------
    position
        The sensor positions.
    shape
        The shape of the sensor positions, broadcast against the
        point-spread function.
    axis
        The two logical axes of the grid.

    Raises
    ------
    ValueError
        If the positions are not a regular grid of at least two along each of
        `axis`.
    """
    try:
        return optika.wavefields._metrics._spacing(position, shape, axis)
    except ValueError as error:
        raise ValueError(
            f"the diffraction by the mesh of a thin-film filter needs a regular "
            f"grid of sensor positions, at least two along each of {axis}; "
            f"pass `mesh=False` to leave it out. {error}"
        ) from error


class _Wavefield(NamedTuple):
    """
    The wavefield on the sensor of a system, with what is needed to turn it
    into the irradiance on the sensor per unit power of the beam.

    See :meth:`AbstractSequentialSystem._wavefield`.
    """

    wavefield: optika.wavefields.WavefieldFunctionArray
    """The wavefield on the sensor, as returned by ``wavefield()``."""

    power: na.AbstractScalar
    r"""
    The power of the beam leaving the last surface before the sensor, in the
    units of :math:`|E|^2` times area, so that :math:`|E|^2` divided by it is
    the irradiance per unit power.
    For an object at infinity, it is the area of a beam with
    :math:`|E|^2 = 1` which carries the same power.
    For an object at a finite distance, :math:`|E|^2` is the irradiance per
    unit radiant intensity of the source, and this is the power per unit
    radiant intensity: the solid angle of the beam, in steradians, weighted
    by the transmission of the system.
    """

    flux: None | na.AbstractScalar
    r"""
    The flux of the wavefield through the sensor at each position of the
    wavefield, in the units of :math:`|E|^2`, or :obj:`None` if it was not
    asked for.
    Unlike the wavefield, it is not zero outside the aperture of the sensor.
    """

    meshes: list[_MeshDiffraction]
    """
    The meshes which support the thin-film filters of the system, in order,
    with where their diffraction orders land on the sensor, or an empty list
    if they were not asked for.
    """


class _Sampling(NamedTuple):
    """
    One stratified trace of a system, and which of its field positions the
    models fit to it are fit and averaged over.

    See :meth:`AbstractSequentialSystem._sample`.
    """

    wavelength: na.AbstractScalar
    """The wavelengths traced."""

    rays: optika.rays.RayFunctionArray
    """The rays, traced with the field stop and the sensor left open."""

    area: na.AbstractScalar
    """The area of the pupil cell each ray stands for."""

    coordinates_scene: na.AbstractSpectralPositionalVectorArray
    """The cells the rays were drawn from, at each wavelength."""

    field_of_view: optika.apertures.PolygonalAperture
    """The half-light outline of the field of view."""

    where: na.AbstractScalar
    """The field cells the models are fit over."""

    inside: na.AbstractScalar
    """The field positions the models are averaged over."""

    axis_wavelength: tuple[str, ...]
    """The logical axis of the wavelengths."""

    axis_field: tuple[str, str]
    """The logical axes of the field grid."""

    axis_pupil: tuple[str, str]
    """The logical axes of the pupil grid."""


def _extremes(points: np.ndarray, directions: np.ndarray) -> list[int]:
    """
    The indices of the point nearest the centroid of some points, and of the
    point furthest from it along each of several directions.

    Of the points that lie within a twentieth of their extent of the furthest
    along a direction, the one nearest the line through the centroid along
    that direction is taken. The edge of a flat side, which a grid of rays
    reaches only roughly after it has passed through the optics, is then
    sampled near its middle rather than at a corner.

    Parameters
    ----------
    points
        The points, with the components of each along the last axis.
    directions
        The unit vectors to look along, one per row.
    """
    offset = points - points.mean(axis=0)
    result = [int(np.argmin(np.square(offset).sum(~0)))]
    for direction in directions:
        along = offset @ direction
        across = np.linalg.norm(offset - along[..., np.newaxis] * direction, axis=~0)
        far = along >= along.max() - (along.max() - along.min()) / 20
        index = int(np.flatnonzero(far)[np.argmin(across[far])])
        if index not in result:
            result.append(index)
    return result


def _directions(num: int) -> np.ndarray:
    """``num`` unit vectors in the plane, evenly spaced in angle from ``+x``."""
    angle = 2 * np.pi * np.arange(num) / num
    return np.stack([np.cos(angle), np.sin(angle)], axis=~0)


def _where_rays_sparse(
    system: "AbstractSequentialSystem",
    rays: optika.rays.AbstractRayVectorArray,
    vignetted: bool = False,
) -> na.ScalarArray:
    """
    Pick out a few of the rays traced through a system which together show
    the path of its beam.

    For each wavelength, and each index of the system along its own logical
    axes, such as the channels of an instrument, the field points at the
    middle and at the edges of the field of view are taken, and for each of
    those, the rays at the middle of the beam and around its edge.
    The edges are found from where the rays which pass through the whole
    system cross the field stop and the pupil stop, in the coordinates of
    each stop. So they are found the same way whatever the grid of the
    system, whether its coordinates are normalized or polar, and whatever the
    shape of its stops.

    Parameters
    ----------
    system
        The system the rays were traced through.
    rays
        The rays traced through every surface of the system, along
        :attr:`~AbstractSequentialSystem.axis_surface`, in global coordinates.
    vignetted
        If :obj:`True`, the edges are found from every ray of the grid, so
        that the rays at the edges of the beam which are stopped on the way
        are picked out as well.
    """
    axis = system.axis_surface

    shape = {a: n for a, n in na.shape(rays).items() if a != axis}

    # The axes along which the field and the pupil vary are those the system
    # declares, so that any other axis of the grid, even one the field or
    # the pupil varies along, is told apart as the rest of the system does.
    axes_field = [a for a in system.axis_field_ if a in shape]
    axes_pupil = [a for a in system.axis_pupil_ if a in shape]
    axes_rest = [a for a in shape if a not in axes_field + axes_pupil]
    axes = axes_rest + axes_field + axes_pupil

    num_rest = int(np.prod([shape[a] for a in axes_rest]))
    num_field = int(np.prod([shape[a] for a in axes_field]))
    num_pupil = int(np.prod([shape[a] for a in axes_pupil]))

    def numpy(a: na.AbstractScalar) -> np.ndarray:
        a = na.as_named_array(a).broadcast_to(shape).ndarray_aligned(axes)
        a = getattr(a, "value", a)
        return np.asarray(a).reshape(num_rest, num_field, num_pupil)

    def on_stop(index: int) -> np.ndarray:
        position = rays.position[{axis: index}]
        transformation = system.surfaces_all[index].transformation
        if transformation is not None:
            position = transformation.inverse(position)
        x, y = position.x, position.y
        if na.unit(x) is not None:
            y = y.to(na.unit(x))
        return np.stack([numpy(x), numpy(y)], axis=~0)

    unvignetted = numpy(rays.unvignetted[{axis: ~0}]).astype(bool)
    field = on_stop(system.index_field_stop)
    pupil = on_stop(system.index_pupil_stop)
    if vignetted:
        unvignetted = np.isfinite(field).all(~0) & np.isfinite(pupil).all(~0)

    result = np.zeros((num_rest, num_field, num_pupil), dtype=bool)
    for i in range(num_rest):
        passes = unvignetted[i]
        index_field = np.flatnonzero(passes.any(~0))
        if index_field.size == 0:
            continue
        # The field point of each grid point is where its rays cross the
        # field stop on average, which is the same point for every ray if
        # the field stop is in focus.
        field_i = field[i, index_field]
        passes_field = passes[index_field, :, np.newaxis]
        field_i = np.where(passes_field, field_i, 0).sum(1) / passes_field.sum(1)
        for f in index_field[_extremes(field_i, _directions(4))]:
            index_pupil = np.flatnonzero(passes[f])
            pupil_f = pupil[i, f, index_pupil]
            result[i, f, index_pupil[_extremes(pupil_f, _directions(8))]] = True

    return na.ScalarArray(
        ndarray=result.reshape([shape[a] for a in axes]),
        axes=tuple(axes),
    )


@dataclasses.dataclass(eq=False, repr=False)
class AbstractSequentialSystem(
    optika.mixins.DxfWritable,
    optika.mixins.Plottable,
    AbstractSystem,
):
    """
    An interface describing a sequential optical system.

    A sequential optical system is a system where the ordering of the optical
    surfaces is known in advance.

    Notes
    -----
    The expensive results of a system are cached on it: the stop rays
    (:attr:`rayfunction_stops`), the entrance-pupil fit (:attr:`pupil_fit`),
    and the default raytrace (:attr:`rayfunction_default`).  Nothing detects
    a system which is changed in place after they are filled, and
    :meth:`raytrace` and :meth:`image` read them.  Make a new system to
    change one; if a system must be changed in place, clear the three with
    ``del`` in that order.
    """

    @property
    @abc.abstractmethod
    def object(self) -> optika.surfaces.AbstractSurface:
        """
        The external object being imaged or illuminated by this system.

        If :obj:`None`, the external object is assumed to be at infinity.
        """

    @property
    def object_is_at_infinity(self) -> bool:
        """
        A boolean flag indicating if the object is at infinity.

        If :attr:`object` doesn't have an aperture,
        it is assumed that the object is at infinity.
        """
        aperture_obj = self.object.aperture
        if aperture_obj is not None:
            unit_obj = na.unit_normalized(aperture_obj.bound_lower)
            if unit_obj.is_equivalent(u.mm):
                result = False
            elif unit_obj.is_equivalent(u.dimensionless_unscaled):
                result = True
            else:  # pragma: nocover
                raise ValueError(f"Unrecognized unit for object aperture, {unit_obj}")
        else:
            result = True
        return result

    @property
    @abc.abstractmethod
    def surfaces(self) -> Sequence[optika.surfaces.AbstractSurface]:
        """
        A sequence of surfaces representing this optical system.

        At least one of these surfaces needs to be marked as the pupil surface,
        and if the object surface is not marked as the field stop, one of these
        surfaces needs to be marked as the field stop.
        """

    @property
    @abc.abstractmethod
    def sensor(self) -> None | optika.sensors.AbstractImagingSensor:
        """
        The imaging sensor that measures the light captured by this system.

        This is the last surface in the optical system.
        """

    @property
    @abc.abstractmethod
    def axis_surface(self) -> str:
        """
        The name of the logical axis representing the sequence of surfaces.
        """

    @property
    def surfaces_all(self) -> list[optika.surfaces.AbstractSurface]:
        """
        Concatenate :attr:`object` with :attr:`surfaces` into a single list of
        surfaces.

        The object surface defines the reference frame of the system and so is
        left untouched, while :attr:`transformation` is composed onto every
        other surface. Setting :attr:`transformation` therefore repositions the
        optics relative to a fixed object, instead of moving the object and the
        optics together as a rigid whole.
        """
        obj = self.object
        if obj is not None:
            result = [obj]
        else:  # pragma: nocover
            # every concrete system fills in an object surface if it is given
            # none, so this is here for the sake of a subclass which does not
            result = []

        surfaces = list(self.surfaces)

        sensor = self.sensor
        if sensor is not None:
            surfaces += [sensor]

        transformation = self.transformation
        result += [
            dataclasses.replace(
                surface,
                transformation=na.transformations.compose(
                    transformation,
                    surface.transformation,
                ),
            )
            for surface in surfaces
        ]

        if not any(s.is_field_stop for s in result):
            result[0] = dataclasses.replace(result[0], is_field_stop=True)
        return result

    @property
    @abc.abstractmethod
    def grid_input(self) -> optika.vectors.ObjectVectorArray:
        """
        The input grid to sample with rays.

        This grid is simultaneously projected onto both the field stop and the
        pupil stop.

        Positions on the stop can be specified in either absolute or normalized
        coordinates. Using normalized coordinates allows for injecting different
        grid types (cylindrical, stratified random, etc.) without specifying the
        scale of the stop surface.

        If positions are specified in absolute units, they are measured in the
        coordinate system of the corresponding stop surface.
        """

    @property
    @abc.abstractmethod
    def axis_wavelength(self) -> None | str:
        """
        The logical axis of :attr:`grid_input` corresponding to changing wavelength.

        If :obj:`None` (the default),
        ``grid_input.wavelength`` should have at most one logical
        axis other than the axes in :attr:`shape`.
        """

    @property
    @abc.abstractmethod
    def axis_field(self) -> None | tuple[str, str]:
        """
        The logical axes of :attr:`grid_input` corresponding to changing field coordinate.

        If :obj:`None` (the default),
        ``grid_input.field`` should have only two axes other than those
        in :attr:`shape` and :attr:`axis_wavelength`.
        """

    @property
    @abc.abstractmethod
    def axis_pupil(self) -> None | tuple[str, str]:
        """
        The logical axes of :attr:`grid_input` corresponding to changing pupil coordinate.

        If :obj:`None` (the default),
        ``grid_input.pupil`` should have only two axes other than those
        in :attr:`shape`, :attr:`axis_wavelength`, and :attr:`axis_field`.
        """

    @property
    @abc.abstractmethod
    def coordinates_pupil(self) -> Literal["rectangular", "polar"]:
        """
        The coordinate system a normalized pupil is read in.

        ``"rectangular"`` maps the normalized pupil onto the box around the
        entrance pupil of each field point, component by component.
        ``"polar"`` maps its first component onto the azimuth around the
        outer edge of that entrance pupil and its second onto the distance
        from the inner edge to the outer, so that every ray lands inside the
        pupil stop.  It takes each of those edges to be an arc of a circle,
        as the edges of an annulus or of a sector of one are.
        Which to use depends on the shape of the pupil stop:
        a pupil which fills its box, such as a rectangle, is sampled evenly
        by the first, while a thin annulus, such as the pupil of a grazing
        incidence telescope, is almost entirely missed by it and is
        resolved by the second.  See :doc:`/stop_finding`.
        """

    @property
    def _pupil_is_polar(self) -> bool:
        """
        Whether :attr:`coordinates_pupil` is polar, checking that it is one
        of the two coordinate systems on the way.
        """
        coordinates = self.coordinates_pupil
        if coordinates == "polar":
            return True
        if coordinates == "rectangular":
            return False
        raise ValueError(
            f"`coordinates_pupil` must be 'rectangular' or 'polar', "
            f"got {coordinates!r}."
        )

    axis_pupil_stop: ClassVar[str] = "_stop_pupil"
    """
    The axis along the edge of the pupil stop.

    This system names the axis rather than taking a name for it, since it is
    swept internally and not by the caller. The leading underscore marks it as
    such, and keeps it from colliding with an axis somebody else named.
    """

    axis_field_stop: ClassVar[str] = "_stop_field"
    """
    The axis along the edge of the field stop.

    Named by this system, in the same way and for the same reason as
    :attr:`axis_pupil_stop`.
    """

    @property
    def axis_stops(self) -> tuple[str, str]:
        """
        The axes along the edges of the two stop surfaces.

        These are the axes of :attr:`field_boundary` and
        :attr:`pupil_boundary`, and so the ones to reduce over to turn either
        outline into a measurement of the system.
        """
        return (self.axis_field_stop, self.axis_pupil_stop)

    def _normalize_axis_wavelength(
        self,
        axis_wavelength: None | str,
        wavelength: na.AbstractScalar,
    ) -> tuple[str, ...]:
        """
        Normalize the wavelength axis to a :obj:`tuple` of :obj:`str`
        with at most one element.

        Parameters
        ----------
        axis_wavelength
            The wavelength axis to be normalized.
            If :obj:`None`, `wavelength` should have at most one logical axis
            other than those in :attr:`shape`, and the result is an empty
            :obj:`tuple` if it has none.
        wavelength
            A grid of wavelength coordinates.
        """
        if axis_wavelength is None:
            # in the order the grid itself carries them, not the order a set
            # happens to iterate in, which varies between interpreters and
            # would make a seeded sample of this grid irreproducible
            axis_wavelength = tuple(
                ax for ax in wavelength.shape if ax not in self.shape
            )
            if len(axis_wavelength) > 1:  # pragma: nocover
                raise ValueError(
                    "if `axis_wavelength` is `None`, "
                    f"the wavelength axis must be unambiguous, "
                    f"got {axis_wavelength} as possibilities."
                )
        else:
            axis_wavelength = (axis_wavelength,)
        return axis_wavelength

    def _normalize_axis_field(
        self,
        axis_field: None | tuple[str, str],
        axis_wavelength: tuple[str, ...],
        field: na.AbstractCartesian2dVectorArray,
    ) -> tuple[str, str]:
        """
        Normalize the field axes to a :obj:`tuple` of :obj:`str`.

        Parameters
        ----------
        axis_field
            The field axes to be normalized.
            If :obj:`None`, `field` should have only two axes other
            than those in :attr:`shape` and `axis_wavelength`.
        axis_wavelength
            The normalized logical axis representing changes in wavelength.
        field
            A grid of field coordinates.
        """
        if axis_field is None:
            # in the order the grid itself carries them; see
            # :meth:`_normalize_axis_wavelength`
            axis_field = tuple(
                ax
                for ax in field.shape
                if ax not in self.shape and ax not in axis_wavelength
            )
            if len(axis_field) != 2:  # pragma: nocover
                raise ValueError(
                    "if `axis_field` is `None`, "
                    "the two field axes must be unambiguous, "
                    f"got {axis_field} as possibilities."
                )
        return axis_field

    def _normalize_axis_pupil(
        self,
        axis_pupil: None | tuple[str, str],
        axis_field: tuple[str, ...],
        axis_wavelength: tuple[str, ...],
        pupil: na.AbstractCartesian2dVectorArray,
    ) -> tuple[str, str]:
        """
        Normalize the pupil axes to a :obj:`tuple` of :obj:`str`.

        Parameters
        ----------
        axis_pupil
            The pupil axes to be normalized.
            If :obj:`None`, `pupil` should have only two axes other
            than those in :attr:`shape`, `axis_field`, and `axis_wavelength`.
        axis_field
            The logical axes representing changing field coordinates.
        axis_wavelength
            The normalized logical axis representing changes in wavelength.
        pupil
            A grid of pupil coordinates.
        """
        if axis_pupil is None:
            # in the order the grid itself carries them; see
            # :meth:`_normalize_axis_wavelength`
            axis_pupil = tuple(
                ax
                for ax in pupil.shape
                if ax not in self.shape
                and ax not in axis_wavelength
                and ax not in axis_field
            )
            if len(axis_pupil) != 2:
                raise ValueError(
                    "if `axis_pupil` is `None`, "
                    "the two pupil axes must be unambiguous, "
                    f"got {axis_pupil} as possibilities."
                )
        return axis_pupil

    @property
    def axis_wavelength_(self) -> tuple[str, ...]:
        """
        Normalized version of :attr:`axis_wavelength`.

        An empty :obj:`tuple` if ``grid_input.wavelength`` does not vary
        along its own logical axis.
        """
        return self._normalize_axis_wavelength(
            axis_wavelength=self.axis_wavelength,
            wavelength=self.grid_input.wavelength,
        )

    @property
    def axis_field_(self) -> tuple[str, str]:
        """Normalized version of :attr:`axis_field`."""
        return self._normalize_axis_field(
            axis_field=self.axis_field,
            axis_wavelength=self.axis_wavelength_,
            field=self.grid_input.field,
        )

    @property
    def axis_pupil_(self) -> tuple[str, str]:
        """Normalized version of :attr:`axis_pupil`."""
        return self._normalize_axis_pupil(
            axis_pupil=self.axis_pupil,
            axis_field=self.axis_field_,
            axis_wavelength=self.axis_wavelength_,
            pupil=self.grid_input.pupil,
        )

    @property
    def _indices_field_stop(self) -> list[int]:
        return [i for i, s in enumerate(self.surfaces_all) if s.is_field_stop]

    @property
    def _indices_pupil_stop(self) -> list[int]:
        return [i for i, s in enumerate(self.surfaces_all) if s.is_pupil_stop]

    @property
    def index_field_stop(self) -> int:
        """
        The index of the field stop in :attr:`surfaces_all`.
        """
        indices = self._indices_field_stop
        if not indices:  # pragma: nocover
            raise ValueError(
                "Field stop is not defined for this system."
                "Set `is_field_stop=True` for at least one surface in this system."
            )
        return indices[~0]

    @property
    def index_pupil_stop(self) -> int:
        """
        The index of the pupil stop in :attr:`surfaces_all`.
        """
        indices = self._indices_pupil_stop
        if not indices:
            raise ValueError(
                "Pupil stop is not defined for this system."
                "Set `is_pupil_stop=True` for at least one surface in this "
                "system."
            )
        return indices[~0]

    @property
    def field_stop(self) -> optika.surfaces.AbstractSurface:
        """
        The field stop surface.
        """
        return self.surfaces_all[self.index_field_stop]

    @property
    def pupil_stop(self) -> optika.surfaces.AbstractSurface:
        """
        The pupil stop surface.
        """
        return self.surfaces_all[self.index_pupil_stop]

    @staticmethod
    def _anchor_surface(
        subsystem: list[optika.surfaces.AbstractSurface],
    ) -> optika.surfaces.AbstractSurface:
        """
        Return the first surface after the launch surface with optical power
        (a mirror, a curved sag, or rulings), or the last surface of
        `subsystem` if none has any.

        The seed of the stop solve is aimed at it.
        """
        for surface in subsystem[1:]:
            material = surface.material
            if material is not None and material.is_mirror:
                return surface
            sag = surface.sag
            if sag is not None and not isinstance(sag, optika.sags.NoSag):
                return surface
            if surface.rulings is not None:
                return surface
        return subsystem[~0]

    @classmethod
    def _ray_error(
        cls,
        a: na.Cartesian2dVectorArray,
        rays: optika.rays.RayVectorArray,
        subsystem: list[optika.surfaces.AbstractSurface],
        grid_last: na.Cartesian2dVectorArray,
        component_variable: str,
        component_target: str,
        zfunc: Callable[[na.Cartesian2dVectorArray], na.ScalarLike],
    ):
        rays_component_variable = getattr(rays, component_variable)
        rays_component_variable.x = a.x
        rays_component_variable.y = a.y
        rays_component_variable.z = zfunc(a)

        # the trial ray is in the launch surface's local frame, and the trace
        # below is global, so carry it there first
        transformation_first = subsystem[0].transformation
        if transformation_first is not None:
            rays = transformation_first(rays)

        # only the geometry of these rays is used, and the objective is
        # evaluated once per iteration of the solver, so the efficiency of
        # each surface would be by far the most expensive part of finding
        # the stops and is skipped
        rays = optika.propagators.propagate_rays(
            propagators=subsystem[1:],
            rays=rays,
            efficiency=False,
        )

        transformation_last = subsystem[~0].transformation
        if transformation_last is not None:
            rays = transformation_last.inverse(rays)

        rays_component_target = getattr(rays, component_target)
        grid_last_trial = na.Cartesian2dVectorArray(
            x=rays_component_target.x,
            y=rays_component_target.y,
        )
        result = grid_last_trial - grid_last
        return result

    @staticmethod
    def _coordinate_of(grid: na.AbstractCartesian2dVectorArray) -> str:
        """
        Which component of a ray a grid on a surface fixes.

        ``"position"`` for a grid in units of length, ``"direction"`` for one
        in direction cosines.
        """
        unit = na.unit(grid)
        if unit.is_equivalent(u.mm):
            return "position"
        if unit.is_equivalent(u.dimensionless_unscaled):
            return "direction"
        raise ValueError(f"unrecognized grid unit, {unit}")  # pragma: nocover

    def _aim_point(
        self,
        subsystem: list[optika.surfaces.AbstractSurface],
        grid_last: na.AbstractCartesian2dVectorArray,
    ) -> na.AbstractCartesian3dVectorArray:
        """
        The point, in the launch surface's local coordinates, to aim the seed
        of each ray of the stop solve at.

        Each ray is aimed at its own target point on the last surface when no
        surface with optical power lies between the two, where that seed is
        nearly exact, and otherwise at the center of the first powered
        surface, so that the solve starts inside its basin of convergence even
        for a surface far off the launch surface's axis, such as an off-axis
        fold or feed mirror.
        """
        surface_first = subsystem[0]
        surface_last = subsystem[~0]
        anchor = self._anchor_surface(subsystem)
        if anchor is surface_last and self._coordinate_of(grid_last) == "position":
            aim = na.Cartesian3dVectorArray(
                x=grid_last.x,
                y=grid_last.y,
                z=0 * na.unit_normalized(grid_last.x),
            )
            aim.z = surface_last.sag(aim)
            if surface_last.transformation is not None:
                aim = surface_last.transformation(aim)
        else:
            aim = na.Cartesian3dVectorArray() * u.mm
            if anchor.transformation is not None:
                aim = anchor.transformation(aim)
        if surface_first.transformation is not None:
            aim = surface_first.transformation.inverse(aim)
        return aim

    def _solve_rays(
        self,
        subsystem: list[optika.surfaces.AbstractSurface],
        grid_first: na.AbstractCartesian2dVectorArray,
        grid_last: na.AbstractCartesian2dVectorArray,
        wavelength: na.ScalarLike,
    ) -> optika.rays.RayVectorArray:
        """
        Solve for the rays launched from `grid_first` on the first surface of
        `subsystem` which land on `grid_last` on its last surface.

        The grid on the first surface fixes one component of each ray and the
        solve finds the other: a grid in units of length fixes the launch
        position and the direction is solved for, and a grid in direction
        cosines fixes the launch direction and the position is solved for.

        Parameters
        ----------
        subsystem
            The consecutive surfaces to trace through, starting at the launch
            surface and ending at the target surface.
        grid_first
            The launch grid, in the local coordinates of the first surface.
        grid_last
            The target grid, in the local coordinates of the last surface.
        wavelength
            The wavelength of the rays.

        Returns
        -------
            The solved launch rays, in global coordinates.

        Raises
        ------
        StopSolveError
            If the solve does not converge.
        """
        surface_first = subsystem[0]
        surface_last = subsystem[~0]

        rays = optika.rays.RayVectorArray(wavelength=wavelength)

        # the launch grid fixes one component of each ray, and the other is
        # the free variable of the solve, parametrized by its two transverse
        # components in the launch surface's local frame
        if self._coordinate_of(grid_first) == "position":
            grid_first = na.Cartesian3dVectorArray(
                x=grid_first.x,
                y=grid_first.y,
                z=0 * u.mm,
            )
            rays.position = grid_first.replace(z=surface_first.sag(grid_first))
            rays.direction = na.Cartesian3dVectorArray(0, 0, 1)
            component_variable = "direction"

            def zfunc(xy: na.AbstractCartesian2dVectorArray):
                return np.sqrt(1 - np.square(xy.length))

        else:
            rays.direction = na.Cartesian3dVectorArray(
                x=grid_first.x,
                y=grid_first.y,
                z=np.sqrt(1 - np.square(grid_first.length)),
            )
            rays.position = na.Cartesian3dVectorArray() * u.mm
            component_variable = "position"

            def zfunc(xy: na.AbstractCartesian2dVectorArray):
                position = na.Cartesian3dVectorArray(
                    x=xy.x,
                    y=xy.y,
                    z=0 * na.unit_normalized(xy.x),
                )
                return surface_first.sag(position)

        component_target = self._coordinate_of(grid_last)

        # seed the free component by aiming each ray at a point the solve can
        # converge from
        aim = self._aim_point(subsystem, grid_last)
        if component_variable == "direction":
            d = aim - rays.position
            d = d / d.length
            # the sign of the seed direction is irrelevant to the solve, since
            # a surface intercept may lie at negative distance, but its
            # z-component must be positive to agree with `zfunc`
            flip = np.sign(d.z)
            where = d.z != 0
            rays.direction = na.Cartesian3dVectorArray(
                x=np.where(where, flip * d.x, 0),
                y=np.where(where, flip * d.y, 0),
                z=np.where(where, flip * d.z, 1),
            )
        else:
            d = rays.direction
            t = aim.z / d.z
            position_seed = na.Cartesian3dVectorArray(
                x=aim.x - d.x * t,
                y=aim.y - d.y * t,
                z=0 * u.mm,
            )
            position_seed.z = surface_first.sag(position_seed)
            rays.position = position_seed

        # The residual has the units of the target grid, so both the
        # convergence tolerance and the Jacobian's finite-difference step are
        # scaled by the size of the target aperture, floored at one unit so
        # that a dimensionless grid is not scaled to nothing.
        scale = np.maximum(grid_last.x.ptp(), grid_last.y.ptp())
        scale = np.maximum(scale, 1 * na.unit_normalized(scale))
        max_abs_error = 1e-9 * scale
        dx = 1e-6 if component_variable == "direction" else 1e-6 * scale

        variables = getattr(rays, component_variable)
        function = functools.partial(
            self._ray_error,
            rays=rays,
            subsystem=subsystem,
            grid_last=grid_last,
            component_variable=component_variable,
            component_target=component_target,
            zfunc=zfunc,
        )

        def jacobian(x, _function=function, _dx=dx):
            return na.jacobian(function=_function, x=x, dx=_dx)

        try:
            root = na.optimize.root_newton(
                function=function,
                guess=na.Cartesian2dVectorArray(
                    x=variables.x,
                    y=variables.y,
                ),
                jacobian=jacobian,
                max_abs_error=max_abs_error,
            )
        except ValueError as e:  # pragma: nocover
            raise StopSolveError(
                f"Could not solve for the rays connecting the surfaces "
                f"{_described(surface_first)} and {_described(surface_last)}. "
                "If the field stop is only partially reachable at a single "
                "wavelength (e.g. a spectrograph sensor), consider marking the "
                "object surface, with an angular (dimensionless, sine of the "
                "half-angle) aperture, as the field stop instead."
            ) from e

        variables.x = root.x
        variables.y = root.y
        variables.z = zfunc(root)

        # the rays were solved in the launch surface's local frame
        if surface_first.transformation is not None:
            rays = surface_first.transformation(rays)

        return rays

    @staticmethod
    def _with_center(
        wire: na.AbstractCartesian2dVectorArray,
        axis: str,
    ) -> na.AbstractCartesian2dVectorArray:
        """
        Append the center of a wire's extent to it as one more point along
        `axis`.
        """
        center = (wire.min(axis) + wire.max(axis)) / 2
        center = center.broadcast_to(na.broadcast_shapes(na.shape(center), {axis: 1}))
        return np.concatenate([wire, center], axis=axis)

    @staticmethod
    def _pairs_stops(
        surfaces: Sequence[optika.surfaces.AbstractSurface],
    ) -> list[tuple[int, int]]:
        """
        The pairs of a pupil stop and a field stop which
        :meth:`_calc_rayfunction_stops_only` solves between, in the order it
        solves them, as their indices in `surfaces`.

        Each pair after the first replaces whichever stop of the last comes
        first in the system with the next stop of its kind, until there is
        none.  The rays the solve returns connect the edges of the last pair,
        which with a single surface marked as each stop is the only one.

        Parameters
        ----------
        surfaces
            The surfaces of the system, as :attr:`surfaces_all` gives them.
        """
        indices_pupil_stop = [i for i, s in enumerate(surfaces) if s.is_pupil_stop]
        indices_field_stop = [i for i, s in enumerate(surfaces) if s.is_field_stop]
        result = []
        while indices_pupil_stop and indices_field_stop:
            index_pupil_stop = indices_pupil_stop[0]
            index_field_stop = indices_field_stop[0]
            result.append((index_pupil_stop, index_field_stop))
            if index_pupil_stop <= index_field_stop:
                indices_pupil_stop.pop(0)
            else:
                indices_field_stop.pop(0)
        return result

    def _calc_rayfunction_stops_only(
        self,
        wavelength_input: na.ScalarLike,
        axis_pupil_stop: str,
        axis_field_stop: str,
        samples_pupil_stop: int = 101,
        samples_field_stop: int = 101,
    ) -> optika.rays.RayFunctionArray:
        """
        Solve for the rays which connect the edge of the pupil stop to the
        edge of the field stop, and to its center.

        The solve runs from whichever stop comes first in the system to the
        other.  Whichever that is, the pupil stop's wire lies along
        `axis_pupil_stop` and the field stop's along `axis_field_stop`.

        The center of the field stop rides along as one more point after the
        last on its wire.  The rays through it are the entrance pupil at the
        center of the field, which :meth:`_calc_pupil_fit` needs to tell the
        pupil's size from its walk, and which cost one more sample of this
        solve here, against a solve of their own from the object through every
        surface between.  They are not part of the field's outline, so
        :attr:`rayfunction_stops` leaves them out.
        """
        result = optika.rays.RayFunctionArray(
            inputs=optika.vectors.ObjectVectorArray(wavelength=wavelength_input),
            outputs=optika.rays.RayVectorArray(wavelength=wavelength_input),
        )

        surfaces = self.surfaces_all
        pairs = self._pairs_stops(surfaces)
        # both stops have been looked up by the caller, which raises a
        # fuller message of its own if either is missing
        if not pairs:  # pragma: nocover
            raise ValueError("pupil or field stop not defined")

        for index_pupil_stop, index_field_stop in pairs:
            pupil_stop = surfaces[index_pupil_stop]
            field_stop = surfaces[index_field_stop]

            # a stop is solved from the one outline of its aperture, which an
            # aperture made of several pieces does not have
            for stop in (pupil_stop, field_stop):
                if stop.aperture.axis_compound is not None:
                    raise ValueError(
                        f"surface {_described(stop)} is a stop, but its "
                        f"aperture has a compound axis, "
                        f"{stop.aperture.axis_compound!r}, which a stop cannot "
                        f"have yet"
                    )

            if self._pupil_is_polar:
                # the outer ring first, then the inner, so that the point
                # `i` of one pairs with the point `i + num` of the other
                grid_pupil = np.concatenate(
                    pupil_stop.aperture.rings(num=samples_pupil_stop),
                    axis="wire",
                )
            else:
                grid_pupil = pupil_stop.aperture.wire(num=samples_pupil_stop)
            grid_pupil = np.moveaxis(
                a=grid_pupil,
                source="wire",
                destination=axis_pupil_stop,
            )
            grid_pupil = na.Cartesian2dVectorArray(grid_pupil.x, grid_pupil.y)

            grid_field = np.moveaxis(
                a=field_stop.aperture.wire(num=samples_field_stop),
                source="wire",
                destination=axis_field_stop,
            )
            grid_field = na.Cartesian2dVectorArray(grid_field.x, grid_field.y)
            grid_field = self._with_center(grid_field, axis_field_stop)

            result.inputs.pupil = grid_pupil
            result.inputs.field = grid_field

            if index_pupil_stop <= index_field_stop:
                subsystem = surfaces[index_pupil_stop : index_field_stop + 1]
                grid_first, grid_last = grid_pupil, grid_field
            else:
                subsystem = surfaces[index_field_stop : index_pupil_stop + 1]
                grid_first, grid_last = grid_field, grid_pupil

            result.outputs = self._solve_rays(
                subsystem=subsystem,
                grid_first=grid_first,
                grid_last=grid_last,
                wavelength=wavelength_input,
            )

        return result

    def _calc_rayfunction_stops(
        self,
        wavelength_input: na.ScalarLike,
        axis_pupil_stop: None | str = None,
        axis_field_stop: None | str = None,
        samples_pupil_stop: int = 21,
        samples_field_stop: int = 81,
    ) -> optika.rays.RayFunctionArray:
        """
        Solve for the rays which graze the edges of both stops, plus those
        through the center of the field stop, and carry them back to the
        object surface, expressed in its frame.

        See :meth:`_calc_rayfunction_stops_only` for the solve and for the
        center sample, which is the last along `axis_field_stop`.

        Parameters
        ----------
        wavelength_input
            The wavelengths to solve at.
        axis_pupil_stop
            The axis along the edge of the pupil stop.
        axis_field_stop
            The axis along the edge of the field stop.
        samples_pupil_stop
            The number of points along the edge of the pupil stop, or along
            each of its two rings if :attr:`coordinates_pupil` is polar.
        samples_field_stop
            The number of points along the edge of the field stop, not
            counting its center.

            These are the vertices of :meth:`field_stop_polygon`, so a round
            field stop is outlined by the polygon inscribed in it, which
            falls short of it by about 0.1% in area at this many.  At 21 it
            fell 1.6% short of FURST's solar disk, its field stop, cutting
            up to 12 arcsec inside the limb.
            A polygonal field stop with fewer corners than this is sampled
            at every one of them, so its outline is exact.  The solve costs
            about the same either way.
        """
        if axis_pupil_stop is None:
            axis_pupil_stop = self.axis_pupil_stop
        if axis_field_stop is None:
            axis_field_stop = self.axis_field_stop

        surfaces = self.surfaces_all

        index_pupil_stop = self.index_pupil_stop
        index_field_stop = self.index_field_stop

        index_stop = min(index_pupil_stop, index_field_stop)

        subsystem = surfaces[index_stop::-1]

        rays_stop = self._calc_rayfunction_stops_only(
            wavelength_input=wavelength_input,
            axis_pupil_stop=axis_pupil_stop,
            axis_field_stop=axis_field_stop,
            samples_pupil_stop=samples_pupil_stop,
            samples_field_stop=samples_field_stop,
        )

        result = rays_stop.copy_shallow()
        result.outputs = optika.propagators.propagate_rays(
            propagators=subsystem,
            rays=rays_stop.outputs,
            efficiency=False,
        )

        obj = subsystem[~0]
        rays = result.outputs
        if obj.transformation is not None:
            # the object's frame is the one the field and pupil of the input
            # grid are read in
            rays = obj.transformation.inverse(rays)

        where = rays.direction @ obj.sag.normal(rays.position) > 0
        rays.direction[where] = -rays.direction[where]
        result.outputs = rays

        # If the first stop is the object surface, the solved variable is the
        # position and the direction retains only the field-stop axis, so
        # broadcast both components against each other to guarantee that
        # reductions over both stop axes are well-defined downstream.
        shape = na.shape_broadcasted(
            result.outputs.position,
            result.outputs.direction,
        )
        result.outputs.position = result.outputs.position.broadcast_to(shape)
        result.outputs.direction = result.outputs.direction.broadcast_to(shape)

        return result

    @functools.cached_property
    def rayfunction_stops(self) -> optika.rays.RayFunctionArray:
        """
        The rays which graze the edges of both the field stop and the pupil
        stop, expressed in the frame of the object surface.

        They trace the outline of the field and of the entrance pupil, along
        :attr:`axis_field_stop` and :attr:`axis_pupil_stop`.  Cached; see the
        notes on :class:`AbstractSequentialSystem` before changing a system in
        place.
        """
        return self._without_center(self._rayfunction_stops_with_center)

    @functools.cached_property
    def pupil_fit(self) -> None | PupilFit:
        """
        The entrance pupil of the system, fit as a function of field position
        at the wavelengths of :attr:`grid_input`.

        A pair of fits, of the lower-left and upper-right corners of the
        pupil, if :attr:`coordinates_pupil` is rectangular, or one fit of
        every point along its edge if polar.  :obj:`None` if the fit is
        singular, in which case the pupil shared by every field point is
        used instead.  Cached; see the notes on
        :class:`AbstractSequentialSystem` before changing a system in place.
        """
        return self._calc_pupil_fit(
            self.grid_input.wavelength,
            self._rayfunction_stops_with_center,
        )

    @functools.cached_property
    def _rayfunction_stops_with_center(self) -> optika.rays.RayFunctionArray:
        """
        The solve behind :attr:`rayfunction_stops`, with one more sample after
        the last along :attr:`axis_field_stop`: the rays through the center of
        the field stop, which :attr:`pupil_fit` reads.

        See :meth:`_calc_rayfunction_stops_only`.
        """
        return self._calc_rayfunction_stops(self.grid_input.wavelength)

    def _without_center(
        self,
        rayfunction_stops: optika.rays.RayFunctionArray,
    ) -> optika.rays.RayFunctionArray:
        """
        Drop the sample at the center of the field stop from stop rays solved
        with it, leaving the outline of the field.
        """
        return rayfunction_stops[{self.axis_field_stop: slice(None, -1)}]

    def _stops_and_pupil_fit(
        self,
        wavelength: na.ScalarLike,
        normalized_pupil: bool = True,
    ) -> tuple[optika.rays.RayFunctionArray, None | PupilFit]:
        """
        Return the stop rays at `wavelength` and the entrance-pupil fit made
        from them.

        Both depend only on the wavelength, so at the wavelengths of
        :attr:`grid_input` they are read from :attr:`rayfunction_stops` and
        :attr:`pupil_fit`, and at any other wavelength both are solved here.
        The fit is skipped when `normalized_pupil` is :obj:`False`, since a
        grid whose pupil is already physical has no use for it.
        """
        if self._wavelength_is_default(wavelength):
            return self.rayfunction_stops, self.pupil_fit if normalized_pupil else None

        rayfunction_stops = self._calc_rayfunction_stops(wavelength)
        fit = None
        if normalized_pupil:
            fit = self._calc_pupil_fit(wavelength, rayfunction_stops)
        return self._without_center(rayfunction_stops), fit

    def _wavelength_is_default(self, wavelength: na.ScalarLike) -> bool:
        """
        Whether the given wavelength is the one :attr:`grid_input` carries, and
        so the one the cached stop rays and pupil calibration were solved at.

        Parameters
        ----------
        wavelength
            The wavelength to compare against :attr:`grid_input`.
        """
        wavelength_default = self.grid_input.wavelength

        if wavelength is wavelength_default:
            return True

        if na.shape(wavelength) != na.shape(wavelength_default):
            return False

        return bool(np.all(wavelength == wavelength_default))

    def _field_of_stop_samples(
        self,
        field: na.AbstractCartesian2dVectorArray,
    ) -> na.AbstractCartesian2dVectorArray:
        """
        The field of each sample along the edge of the field stop, from the
        field of the stop rays through it.

        Those rays share a point of the field stop and differ in their point
        on the pupil stop, so their field is one field position to the extent
        the two stops are conjugate, and is averaged along the edge of the
        pupil stop where they are not.  In polar coordinates the average is
        over the outer ring alone: the inner ring of a pupil stop with no
        hole is its center repeated, which would weigh the ray through the
        center as much as the whole edge.

        Parameters
        ----------
        field
            The field of the stop rays, from :meth:`_field_and_pupil`.
        """
        axis = self.axis_pupil_stop
        if self._pupil_is_polar:
            field = field[{axis: slice(None, field.shape[axis] // 2)}]
        return field.mean(axis)

    def _calc_pupil_fit(
        self,
        wavelength: na.ScalarLike,
        rayfunction_stops: optika.rays.RayFunctionArray,
    ) -> None | PupilFit:
        """
        Fit the entrance pupil as a quadratic in field, or return :obj:`None`
        if the fit is singular.

        In rectangular coordinates the lower-left and upper-right corners of
        the pupil are fit, as a pair; in polar coordinates every point along
        the edge of the pupil is fit on its own, since the rays are mapped
        onto the edge itself rather than onto its box, and the fit keeps the
        edge along :attr:`axis_pupil_stop`.

        The samples are the stop rays: the pupil along the edge of the field,
        and at its center.  The center matters because the edge of a round
        field lies on one conic, along which a quadratic cannot tell a
        constant from a radial term.  See :doc:`/stop_finding` for why the
        pupil is resolved per field point at all.

        Parameters
        ----------
        wavelength
            The wavelengths at which to calibrate the pupil.
        rayfunction_stops
            The result of :meth:`_calc_rayfunction_stops` on `wavelength`,
            with its center sample, which is the last along
            :attr:`axis_field_stop`.
        """
        field, pupil = self._field_and_pupil(rayfunction_stops.outputs)

        # one sample per point along the field stop's wire, its center last:
        # the field is constant along the pupil stop's wire, and the pupil's
        # extent along it is the pupil at that field point
        field = self._field_of_stop_samples(field)

        # The wavelength rides along as a broadcast axis, since the fit is
        # only ever evaluated at the wavelengths it was made at.
        kwargs = dict(
            inputs=optika.vectors.SceneVectorArray(wavelength, field),
            degree=2,
            components=("field.x", "field.y"),
            axis_polynomial=self.axis_field_stop,
        )

        if self._pupil_is_polar:
            # the edge of the pupil rides along as a broadcast axis of the
            # outputs, so this is one fit per point along it
            fits = (na.PolynomialFitFunctionArray.from_degree(outputs=pupil, **kwargs),)
        else:
            fits = (
                na.PolynomialFitFunctionArray.from_degree(
                    outputs=pupil.min(self.axis_pupil_stop),
                    **kwargs,
                ),
                na.PolynomialFitFunctionArray.from_degree(
                    outputs=pupil.max(self.axis_pupil_stop),
                    **kwargs,
                ),
            )

        try:
            # the least-squares solve is lazy, and it is what can be singular
            for fit in fits:
                fit.coefficients
        except np.linalg.LinAlgError:
            # singular design matrix: no per-field pupil, use the shared one
            return None

        if self._pupil_is_polar:
            (fit,) = fits
            return fit
        return fits

    def _field_and_pupil(
        self,
        rays: optika.rays.AbstractRayVectorArray,
    ) -> tuple[na.AbstractCartesian2dVectorArray, na.AbstractCartesian2dVectorArray]:
        """
        Read the field and pupil coordinates a set of rays represents.

        Which of a ray's position and direction is its field and which is its
        pupil depends on where the object is: an object at infinity has no
        position to speak of, so its field is the direction the ray arrives
        from and its pupil is where on the object surface it crosses, and an
        object at a finite distance is the other way round.

        Parameters
        ----------
        rays
            Rays in the frame of the object surface, as
            :meth:`_calc_rayfunction_stops`
            returns them.

        Returns
        -------
            The field and the pupil coordinates, in that order.
        """
        position = rays.position.xy
        direction = optika.angles(rays.direction)
        if self.object_is_at_infinity:
            return direction, position
        else:
            return position, direction

    @property
    def field_boundary(self) -> na.AbstractCartesian2dVectorArray:
        """
        The field coordinates at the edge of this optical system's field of view.

        These are the rays which graze the edges of both stops, so they trace
        the outline of the field rather than filling it. In angle if the object
        is at infinity, and in position if it is not.

        How wide a field of view this outline represents is a question the
        outline alone does not answer, and different instruments answer it
        differently. For a field stop which is not a circle, the extent of the
        field depends on the direction it is measured along, and on how the
        system is rolled about its optical axis. An octagonal stop, for
        instance, is wider corner to corner than edge to edge by a factor of
        :math:`1 / \\cos(22.5^\\circ)`. Reduce this outline in whichever way
        the instrument at hand takes to be its field of view;
        :attr:`field_min` and :attr:`field_max` are two such reductions.
        """
        field, _ = self._field_and_pupil(self.rayfunction_stops.outputs)
        return field

    def field_stop_polygon(
        self,
        wavelength: None | u.Quantity | na.AbstractScalar = None,
    ) -> optika.apertures.PolygonalAperture:
        """
        The field of view of this system as a polygon in field coordinates:
        its half-light outline.

        Each vertex is the average of the rays through one point on the edge
        of the field stop from around the edge of the pupil stop, in angle if
        the object is at infinity and in position if it is not.

        A field stop at an image of the object passes a field position
        whole or not at all, and every ray through a point on its edge lands
        at the same place, so the polygon is then the image of the stop.
        One which is not at an image has a soft edge: a field position a
        little outside the image of the stop still passes the part of its
        pupil which clears it, and one a little inside loses the part which
        does not.  The polygon runs through the middle of that falloff, where
        half of the pupil clears the stop, which is where a measured edge of
        the field of view sits.  :meth:`linearize` blocks the scene there,
        and the models it fits are normalized over the field positions inside
        it.

        A field stop ahead of every dispersive element gives the same polygon
        at every wavelength.  One behind a dispersive element gives a
        different polygon at each, and the vertices then vary along the
        wavelength axis: vertex for vertex, since each is the same point on
        the edge of the stop at every wavelength.  :meth:`linearize` fits
        them in wavelength with
        :class:`~optika.radiometry.PolynomialFieldStopModel`.

        Parameters
        ----------
        wavelength
            The wavelengths at which to solve for the stop rays.
            If :obj:`None` (the default), ``self.grid_input.wavelength``
            is used, and the cached :attr:`rayfunction_stops` are read.
        """
        if wavelength is None:
            wavelength = self.grid_input.wavelength
        rayfunction_stops, _ = self._stops_and_pupil_fit(
            wavelength,
            normalized_pupil=False,
        )
        return self._field_stop_polygon_from_rays(rayfunction_stops)

    def _field_stop_polygon_from_rays(
        self,
        rayfunction_stops: optika.rays.RayFunctionArray,
    ) -> optika.apertures.PolygonalAperture:
        """
        Build :meth:`field_stop_polygon` from stop rays already solved.

        Parameters
        ----------
        rayfunction_stops
            The rays grazing the edges of both stops, in the frame of the
            object surface, as :attr:`rayfunction_stops` gives them.
        """
        axis_field_stop = self.axis_field_stop
        axis_pupil_stop = self.axis_pupil_stop

        field, _ = self._field_and_pupil(rayfunction_stops.outputs)

        # In polar coordinates the stops are solved from the outer ring of
        # the pupil stop followed by its inner ring, and the inner ring of a
        # pupil stop with no hole is its center repeated, which would weigh
        # the ray through the center as much as the whole edge.  The average
        # is over the outer ring alone, as the fit of the pupil takes it; see
        # :meth:`_field_of_stop_samples`.
        if self._pupil_is_polar:
            num = field.shape[axis_pupil_stop] // 2
            field = field[{axis_pupil_stop: slice(None, num)}]

        # the wire of every aperture closes on itself, so its last sample is
        # its first again; averaging over it would count that ray twice and
        # pull every vertex toward it.  The outer ring closes too, unless the
        # pupil stop is a sector, whose outer ring is an arc: leaving out its
        # last sample then moves the average by half a sample along the arc.
        field = field[{axis_pupil_stop: slice(None, -1)}].mean(axis_pupil_stop)

        # :class:`~optika.apertures.PolygonalAperture` reads its vertices
        # along an axis named ``vertex``.  Combining the one axis into it
        # renames it for any kind of array, uncertain ones included.
        x = field.x.combine_axes(axes=(axis_field_stop,), axis_new="vertex")
        y = field.y.combine_axes(axes=(axis_field_stop,), axis_new="vertex")
        return optika.apertures.PolygonalAperture(
            vertices=na.Cartesian3dVectorArray(x=x, y=y, z=0 * x),
        )

    def plate_scale(
        self,
        wavelength: None | u.Quantity | na.AbstractScalar = None,
    ) -> na.Cartesian2dVectorArray:
        """
        Compute the field of view divided by the pixels it spans.

        The plate scale is reported along each axis of the sensor, in field
        coordinates per pixel: in angle if the object is at infinity, and in
        position if it is not.

        It is measured along the two lines through the center of the field,
        one along each axis of the field. The chief rays of the field
        positions at either end of each line, at -1 and 1 in normalized field
        coordinates, give the span of the field along each line, and the span
        of its image on the sensor in pixels. The spans of the field, over the
        spans of the image, give the field per pixel along each axis of the
        sensor.

        The ends of the lines are where they meet the edges of the box which
        bounds the field of view. For a field of view which is symmetric about
        its center and aligned with the axes of the field, such as a circle,
        a regular polygon, or a rectangle, that is the edge of the field of
        view itself. For one which is not, such as a rotated rectangle, the
        lines run past the field of view, and the plate scale is measured
        across more of the field than the system passes.

        The spans are divided as matrices, one column for each axis of the
        field, rather than component by component. This keeps the result
        along the axes of the sensor however the sensor is rolled against the
        field, and lets the two axes differ, as they do behind a grating,
        which magnifies the image along its dispersion, or on a tilted sensor.

        The plate scale varies across the field of view with the distortion of
        the system, and dividing the spans averages it along each line: the
        span of the image is the integral of its derivative with respect to
        the field, so the result is the plate scale of the mean derivative
        along each line. It does not average how the plate scale along one
        axis varies along the other. The plate scale also varies with
        wavelength behind a dispersive element, which is why it is computed at
        a wavelength.

        The image is traced whether or not it lands on the sensor, so the
        plate scale is defined at wavelengths whose image falls partly or
        wholly off the sensor. It is NaN where the chief rays do not reach the
        sensor at all, such as at a wavelength whose order of diffraction does
        not propagate.

        If :attr:`coordinates_pupil` is polar, the pupil may have a hole at
        its center, as the pupil of a grazing-incidence telescope does, and no
        ray passes the center to serve as the chief ray. Each chief ray is then
        the centroid of a ring of rays halfway across the pupil.

        For an object at infinity, the field is in the azimuth and elevation
        of :func:`optika.angles`, which are angles on the sky only near the
        axis of the object. A step in azimuth at an elevation covers the
        cosine of that elevation times as much sky, so the plate scale of a
        field of view centered far from the axis is not its angle on the sky
        per pixel.

        Parameters
        ----------
        wavelength
            The wavelengths at which to compute the plate scale.
            If :obj:`None` (the default), ``self.grid_input.wavelength`` is
            used. Several wavelengths are given as a named array, along an
            axis which the result keeps.

        Examples
        --------
        The plate scale of a spherical mirror focusing onto a sensor at its
        focus, which is the width of a pixel over the focal length.

        .. jupyter-execute::

            import astropy.units as u
            import named_arrays as na
            import optika

            system = optika.systems.SequentialSystem(
                surfaces=[
                    optika.surfaces.Surface(
                        name="mirror",
                        sag=optika.sags.SphericalSag(-200 * u.mm),
                        material=optika.materials.Mirror(),
                        aperture=optika.apertures.CircularAperture(20 * u.mm),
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
            )

            system.plate_scale().to(u.arcsec / u.pix)
        """
        sensor = self.sensor
        if sensor is None:
            raise ValueError(
                "the plate scale is per pixel of a sensor, and this system has none"
            )

        axis_end = "_end_plate_scale"

        # Either end of the line through the center of the field along x, then
        # either end of the line along y, traced together.
        field = na.Cartesian2dVectorArray(
            x=na.ScalarArray(np.array([-1, 1, 0, 0]), axes=axis_end),
            y=na.ScalarArray(np.array([0, 0, -1, 1]), axes=axis_end),
        )
        # The chief ray, through the center of the pupil.  In polar
        # coordinates the pupil may have a hole at its center which no ray
        # passes, as the pupil of a grazing-incidence telescope does, so the
        # chief ray is replaced there by the centroid of a ring of rays
        # halfway across the pupil, one at the middle of each of a number of
        # equal steps around it.
        axis_ring = "_ring_plate_scale"
        if self._pupil_is_polar:
            azimuth = na.linspace(-1, 1, axis=axis_ring, num=17)
            pupil = na.Cartesian2dVectorArray(azimuth.cell_centers(axis_ring), 0)
        else:
            pupil = na.Cartesian2dVectorArray(0, 0)
        rayfunction = self.rayfunction(
            wavelength=wavelength,
            field=field,
            pupil=pupil,
            efficiency=False,
        )
        field = rayfunction.inputs.field
        position = rayfunction.outputs.position.xy
        if axis_ring in na.shape(position):
            position = position.mean(axis_ring)

        def span(
            a: na.AbstractCartesian2dVectorArray,
        ) -> na.Cartesian2dMatrixArray:
            """
            Take the span of an array between the ends of each line.

            The result has one column for each line, which is to say for each
            axis of the field.
            """
            along_x = a[{axis_end: 1}] - a[{axis_end: 0}]
            along_y = a[{axis_end: 3}] - a[{axis_end: 2}]
            return na.Cartesian2dMatrixArray(
                x=na.Cartesian2dVectorArray(along_x.x, along_y.x),
                y=na.Cartesian2dVectorArray(along_x.y, along_y.y),
            )

        # The field per pixel. Its rows are the axes of the field and its
        # columns the axes of the sensor, so each column is the step in the
        # field which moves the image one pixel along that axis of the sensor.
        span_field = span(field)
        span_image = span(sensor.pixels(position))
        inverse = span_field @ span_image.inverse

        result = na.Cartesian2dVectorArray(
            x=na.Cartesian2dVectorArray(inverse.x.x, inverse.y.x).length,
            y=na.Cartesian2dVectorArray(inverse.x.y, inverse.y.y).length,
        )

        unit_field = na.unit_normalized(field.x)
        return result.to(unit_field / u.pix)

    def radius_spot(
        self,
        wavelength: None | u.Quantity | na.AbstractScalar = None,
        field: None | na.AbstractCartesian2dVectorArray = None,
        pupil: None | na.AbstractCartesian2dVectorArray = None,
        axis_pupil: None | tuple[str, str] = None,
        normalized_field: bool = True,
        normalized_pupil: bool = True,
        seed: None | int = None,
    ) -> na.AbstractScalar:
        """
        Compute the RMS radius of the spot which each field position makes on
        the sensor.

        Each spot is traced through the cells of a grid on the pupil, by
        :meth:`rayfunction_from_pupil_vertices`, and its radius is measured
        from its centroid, so that the result is the size of the spot and not
        where it lands. The rays are weighted by their intensity on the
        sensor, the area of the pupil cell each stands for times the
        throughput of the system along it, so that a part of the pupil which
        is sampled more densely does not count for more, and a part which
        passes less light counts for less, in the centroid as well as in the
        radius. The result is the geometric size of the spot, without
        diffraction.

        The rays are traced with the sensor left open, so that a spot which
        straddles the edge of the sensor is measured whole rather than by the
        part of it which lands on the pixels. A spot whose centroid misses the
        pixels is NaN. So is a spot which the rest of the system vignettes
        wholly, such as one from a field position outside the field of view,
        or none of whose light reaches the sensor, and a spot which it
        vignettes in part is measured over the rays which pass.

        The radius is in the units of position on the sensor. Divide it by
        ``sensor.width_pixel / u.pix`` to have it in pixels.

        Parameters
        ----------
        wavelength
            The wavelengths of the spots.
            If :obj:`None` (the default), ``self.grid_input.wavelength`` is
            used.
        field
            The field positions of the spots, in either normalized or physical
            units.
            If :obj:`None` (the default), ``self.grid_input.field`` is used.
        pupil
            The **vertices** of the grid of pupil cells to trace each spot
            through, in either normalized or physical units.
            If :obj:`None` (the default), :math:`12 \\times 12` vertices
            spanning the normalized pupil, so :math:`11 \\times 11` cells,
            which is the grid :meth:`area_effective` uses when given none.
        axis_pupil
            The two logical axes of the pupil grid to measure each spot
            over.
            If :obj:`None` (the default), the pupil grid should vary along
            only two axes other than those of :attr:`shape`, the
            wavelengths, and the field positions.
        normalized_field
            A boolean flag indicating whether the `field` parameter is given
            in normalized or physical units.
        normalized_pupil
            A boolean flag indicating whether the `pupil` parameter is given
            in normalized or physical units.
        seed
            The seed of the draw which places a ray at a point drawn
            uniformly inside each pupil cell, drawn afresh at every
            wavelength and field position.
            If :obj:`None` (the default), each ray is traced through the
            center of its cell instead.

        Examples
        --------
        The RMS spot size of a spherical mirror focusing onto a sensor at its
        paraxial focus, which is the spherical aberration of the mirror.

        .. jupyter-execute::

            import astropy.units as u
            import named_arrays as na
            import optika

            system = optika.systems.SequentialSystem(
                surfaces=[
                    optika.surfaces.Surface(
                        name="mirror",
                        sag=optika.sags.SphericalSag(-200 * u.mm),
                        material=optika.materials.Mirror(),
                        aperture=optika.apertures.CircularAperture(20 * u.mm),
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
            )

            system.radius_spot(
                pupil=na.Cartesian2dVectorLinearSpace(
                    start=-1,
                    stop=1,
                    axis=na.Cartesian2dVectorArray("pupil_x", "pupil_y"),
                    num=22,
                ),
            ).to(u.um)
        """
        if self.sensor is None:
            raise ValueError(
                "the spot radius is measured on a sensor, and this system has none"
            )

        grid = self.grid_input

        if pupil is None:
            pupil = self._pupil_vertices_default

        # The field and the wavelengths are often a single point or a line,
        # which :meth:`_normalize_axis_field` would reject for not varying
        # along two axes, so all of their axes are passed, which are only
        # needed to tell which axes of the pupil grid are not their own.
        axis_pupil = self._normalize_axis_pupil(
            axis_pupil=axis_pupil,
            axis_field=tuple(na.shape(grid.field if field is None else field)),
            axis_wavelength=tuple(
                na.shape(grid.wavelength if wavelength is None else wavelength)
            ),
            pupil=pupil,
        )

        surfaces = self.surfaces_all
        rays = self._rayfunction_from_pupil_vertices(
            surfaces=self._surfaces_with_open(surfaces, {len(surfaces) - 1}),
            wavelength=wavelength,
            field=field,
            pupil=pupil,
            axis_pupil=axis_pupil,
            normalized_field=normalized_field,
            normalized_pupil=normalized_pupil,
            seed=seed,
        ).outputs

        position = rays.position.xy
        where = rays.unvignetted
        weight = np.where(where, rays.intensity, 0)

        # The sums are over the rays which pass the rest of the system, and
        # divided by their total intensity, which is NaN where there is none,
        # so that such a spot is NaN without the warning that the mean of
        # nothing raises.
        total = weight.sum(axis_pupil)
        total = np.where(total > 0, total, np.nan)

        centroid = (weight * position).sum(axis_pupil, where=where) / total
        offset = position - centroid
        square = np.square(offset.x) + np.square(offset.y)
        result = np.sqrt((weight * square).sum(axis_pupil, where=where) / total)

        return np.where(self._on_pixels(centroid), result, np.nan)

    @property
    def pupil_boundary(self) -> na.AbstractCartesian2dVectorArray:
        """
        The coordinates at the edge of this optical system's entrance pupil.

        The counterpart of :attr:`field_boundary`, in position if the object is
        at infinity and in angle if it is not.
        """
        _, pupil = self._field_and_pupil(self.rayfunction_stops.outputs)
        return pupil

    @property
    def field_min(self) -> na.AbstractCartesian2dVectorArray:
        """
        The lower left corner of this optical system's field of view.
        """
        return self.field_boundary.min(self.axis_stops)

    @property
    def field_max(self) -> na.AbstractCartesian2dVectorArray:
        """
        The upper right corner of this optical system's field of view.
        """
        return self.field_boundary.max(self.axis_stops)

    @property
    def pupil_min(self) -> na.AbstractCartesian2dVectorArray:
        """
        The lower left corner of this optical system's entrance pupil in
        physical units.
        """
        return self.pupil_boundary.min(self.axis_stops)

    @property
    def pupil_max(self):
        """
        The upper right corner of this optical system's entrance pupil in
        physical units.
        """
        return self.pupil_boundary.max(self.axis_stops)

    def _denormalize_grid(
        self,
        grid: optika.vectors.ObjectVectorArray,
        normalized_field: bool = True,
        normalized_pupil: bool = True,
    ) -> optika.vectors.ObjectVectorArray:

        if (not normalized_field) and (not normalized_pupil):
            return grid

        rayfunction_stops, pupil_fit = self._stops_and_pupil_fit(
            grid.wavelength,
            normalized_pupil,
        )

        return self._denormalize_grid_from_rays(
            grid=grid,
            rayfunction_stops=rayfunction_stops,
            pupil_fit=pupil_fit,
            normalized_field=normalized_field,
            normalized_pupil=normalized_pupil,
        )

    @staticmethod
    def _denormalize_interval(
        normalized: na.AbstractCartesian2dVectorArray,
        lower: na.AbstractCartesian2dVectorArray,
        upper: na.AbstractCartesian2dVectorArray,
    ) -> na.AbstractCartesian2dVectorArray:
        """
        Map normalized coordinates in :math:`[-1, 1]` onto the interval
        `lower` to `upper`, component by component.
        """
        return (upper - lower) * (normalized + 1) / 2 + lower

    @staticmethod
    def _center_ring(
        ring: na.AbstractCartesian2dVectorArray,
        axis: str,
    ) -> na.AbstractCartesian2dVectorArray:
        """
        The center of the circle which a ring of samples lies along.

        For a ring which closes on itself, with its last sample repeating its
        first, this is the mean of the samples.  For a ring which does not
        close, such as the edge of a sector of an annulus, the mean lies near
        the samples themselves and not near the center of their curvature,
        so the center is that of the circle fitted to the samples by
        least squares instead.

        Samples along a straight line have no such circle and keep the mean.
        The edge of a field position outside the field of view can be one,
        where :meth:`_edge_polar` holds it inside the box shared by every
        field position, and the rays of such a position are vignetted
        wherever they are mapped to.

        Parameters
        ----------
        ring
            The samples of the ring.
        axis
            The axis of `ring` along the samples.
        """
        mean = ring.mean(axis)
        p = ring - mean
        xx = (p.x * p.x).mean(axis)
        xy = (p.x * p.y).mean(axis)
        yy = (p.y * p.y).mean(axis)
        scale = xx + yy
        det = xx * yy - xy * xy

        gap = ring[{axis: -1}] - ring[{axis: 0}]
        closed = np.square(gap.length) <= 1e-12 * scale
        straight = det <= 1e-12 * np.square(scale)
        fit = ~closed & ~straight

        # the circle |p - offset|^2 = constant is linear in `offset`, and
        # the constant drops out of the normal equations since the mean of
        # `p` is zero
        r2 = np.square(p.x) + np.square(p.y)
        xr = (p.x * r2).mean(axis)
        yr = (p.y * r2).mean(axis)
        det = np.where(fit, det, 1 * na.unit_normalized(det))
        offset = na.Cartesian2dVectorArray(
            x=(yy * xr - xy * yr) / (2 * det),
            y=(xx * yr - xy * xr) / (2 * det),
        )

        # the last sample of a closed ring repeats the first, so it is left
        # out of the mean
        center_mean = ring[{axis: slice(None, -1)}].mean(axis)

        return np.where(fit, mean + offset, center_mean)

    @classmethod
    def _denormalize_polar(
        cls,
        normalized: na.AbstractCartesian2dVectorArray,
        edge: na.AbstractCartesian2dVectorArray,
        axis: str,
    ) -> na.AbstractCartesian2dVectorArray:
        """
        Map normalized polar coordinates in :math:`[-1, 1]^2` onto the region
        between the inner and outer rings of an edge.

        The first component is the position along the rings: :math:`-1` is
        their first point and :math:`+1` their last, which is the first
        again for a ring which closes on itself, and the values between run
        once along them.  The second is the distance across: :math:`-1` is
        the inner ring and :math:`+1` the outer.

        Between the samples of a ring, the ring is interpolated in polar
        coordinates about the center of the outer one, so that a round ring
        stays round between its samples.  The center is that of the circle
        which the outer ring lies along, see :meth:`_center_ring`, so each
        ring is taken to be an arc of a circle about it, whether or not it
        closes on itself.  Interpolated along a chord instead,
        a ring sampled every 18 degrees would sag by more than half
        the width of the annulus of a grazing-incidence telescope, and the
        rays mapped onto it would miss the pupil stop.

        Parameters
        ----------
        normalized
            The normalized coordinates to map.
        edge
            The outer ring followed by the inner, along `axis`, as
            :meth:`optika.apertures.AbstractAperture.rings` lays them out.
            Its other axes broadcast against those of `normalized`.
        axis
            The axis of `edge` along the rings.
        """
        num = edge.shape[axis] // 2
        outer = edge[{axis: slice(None, num)}]
        inner = edge[{axis: slice(num, None)}]

        center = cls._center_ring(outer, axis=axis)

        # the position along the rings, in units of their samples, split into
        # the sample before it and the fraction of the way to the next
        t = (num - 1) * np.clip(normalized.x + 1, 0, 2) / 2
        index = np.clip(np.floor(t).astype(int), 0, num - 2)
        weight = t - index

        def along(
            ring: na.AbstractCartesian2dVectorArray,
        ) -> na.AbstractCartesian2dVectorArray:
            """
            The point of `ring` at `t`, interpolated in polar coordinates
            about `center` between the samples on either side of `t`.
            """
            ring = ring - center

            radius = ring.length
            azimuth = np.arctan2(ring.y, ring.x)

            def gather(a: na.AbstractScalar, offset: int) -> na.AbstractScalar:
                indices = na.indices(a.shape)
                indices[axis] = index + offset
                return a[indices]

            radius_0 = gather(radius, 0)
            radius_1 = gather(radius, 1)
            azimuth_0 = gather(azimuth, 0)
            azimuth_1 = gather(azimuth, 1)

            # the shorter way round between the two samples, so that a ring
            # which crosses the branch cut of `arctan2` does not unwind
            delta = (azimuth_1 - azimuth_0 + np.pi * u.rad) % (2 * np.pi * u.rad)
            delta = delta - np.pi * u.rad

            radius = (1 - weight) * radius_0 + weight * radius_1
            azimuth = azimuth_0 + weight * delta

            return center + na.Cartesian2dVectorArray(
                x=radius * np.cos(azimuth),
                y=radius * np.sin(azimuth),
            )

        return cls._denormalize_interval(
            normalized.y,
            lower=along(inner),
            upper=along(outer),
        )

    def _edge_polar(
        self,
        wavelength: na.AbstractScalar,
        field: na.AbstractCartesian2dVectorArray,
        rayfunction_stops: optika.rays.RayFunctionArray,
        pupil_fit: None | PupilFit,
    ) -> na.AbstractCartesian2dVectorArray:
        """
        The edge of the entrance pupil at the given field positions, in the
        layout :meth:`_denormalize_polar` takes.

        Parameters
        ----------
        wavelength
            The wavelengths of the field positions.
        field
            The physical field positions to evaluate the edge at.
        rayfunction_stops
            The result of :meth:`_calc_rayfunction_stops` on `wavelength`,
            which bounds the shared pupil.
        pupil_fit
            The result of :meth:`_calc_pupil_fit` on `wavelength`.  If
            :obj:`None`, every field position takes the edge averaged along
            the edge of the field.
        """
        axis_stops = self.axis_stops
        _, pupil = self._field_and_pupil(rayfunction_stops.outputs)

        if pupil_fit is None:
            edge = pupil.mean(self.axis_field_stop)
        else:
            x = optika.vectors.SceneVectorArray(wavelength, field)
            edge = pupil_fit(x).outputs

        # the box shared by every field point still bounds the edge, so a fit
        # which extrapolates cannot send rays outside the pupil the stops
        # actually admit
        edge = np.maximum(edge, pupil.min(axis_stops))
        edge = np.minimum(edge, pupil.max(axis_stops))
        return edge

    @staticmethod
    def _area_quadrilateral(
        a: na.AbstractCartesian2dVectorArray,
        b: na.AbstractCartesian2dVectorArray,
        c: na.AbstractCartesian2dVectorArray,
        d: na.AbstractCartesian2dVectorArray,
    ) -> na.AbstractScalar:
        """
        The unsigned area of the quadrilateral with the given corners, taken
        in order around it.
        """
        result = a.x * b.y - b.x * a.y
        result = result + b.x * c.y - c.x * b.y
        result = result + c.x * d.y - d.x * c.y
        result = result + d.x * a.y - a.x * d.y
        return np.abs(result) / 2

    def _area_pupil_cells(
        self,
        wavelength: na.AbstractScalar,
        field: na.AbstractCartesian2dVectorArray,
        pupil: na.AbstractCartesian2dVectorArray,
        axis_pupil: tuple[str, str],
        rayfunction_stops: optika.rays.RayFunctionArray,
        pupil_fit: None | PupilFit,
        normalized_pupil: bool,
    ) -> na.AbstractScalar:
        """
        The area of each cell of a grid of pupil vertices, mapped onto the
        entrance pupil of the field position it is given at.

        In rectangular coordinates, and for a physical pupil, each cell is
        the quadrilateral of its four vertices.  In polar coordinates it is
        not: a cell spans an arc of the ring, and one cell spanning the whole
        ring has corners which coincide and no area at all as a
        quadrilateral.  Each cell is therefore cut into as many pieces along
        the ring as it spans intervals between the samples of the ring, and
        the pieces, which are quadrilaterals to the accuracy the ring is
        known to, are summed.

        Parameters
        ----------
        wavelength
            The wavelengths of the cells.
        field
            The physical field position each cell is mapped at, which for
            :meth:`area_effective` is the field position of its own ray.
        pupil
            The vertices of the pupil grid, normalized if
            `normalized_pupil`.
        axis_pupil
            The logical axes of the pupil grid.
        rayfunction_stops
            The result of :meth:`_calc_rayfunction_stops` on `wavelength`.
        pupil_fit
            The result of :meth:`_calc_pupil_fit` on `wavelength`.
        normalized_pupil
            Whether `pupil` is normalized.
        """
        if not (normalized_pupil and self._pupil_is_polar):
            vertices = self._denormalize_grid_from_rays(
                grid=optika.vectors.ObjectVectorArray(
                    wavelength=wavelength,
                    field=field,
                    pupil=pupil,
                ),
                rayfunction_stops=rayfunction_stops,
                pupil_fit=pupil_fit,
                normalized_field=False,
                normalized_pupil=normalized_pupil,
            )
            return np.abs(vertices.pupil.volume_cell(axis=axis_pupil))

        edge = self._edge_polar(
            wavelength=wavelength,
            field=field,
            rayfunction_stops=rayfunction_stops,
            pupil_fit=pupil_fit,
        )
        axis_edge = self.axis_pupil_stop

        # the axis the azimuth varies along is the one to cut the cells
        # along, whichever order the two were given in
        def extent(axis: str) -> float:
            lower = pupil.x[{axis: slice(None, -1)}]
            upper = pupil.x[{axis: slice(1, None)}]
            return float(np.abs(upper - lower).max().ndarray)

        axis_azimuth, axis_radius = sorted(axis_pupil, key=extent, reverse=True)

        lower = pupil[{axis_azimuth: slice(None, -1)}]
        upper = pupil[{axis_azimuth: slice(1, None)}]

        # enough pieces that none spans more than one interval between the
        # samples of the ring, which run from -1 to +1 along the azimuth
        num_samples = edge.shape[axis_edge] // 2
        width = np.abs(upper.x - lower.x).max().ndarray
        num_pieces = max(int(np.ceil(width * (num_samples - 1) / 2)), 1)

        area = 0
        for i in range(num_pieces):
            a = lower + (upper - lower) * (i / num_pieces)
            b = lower + (upper - lower) * ((i + 1) / num_pieces)
            a = self._denormalize_polar(a, edge=edge, axis=axis_edge)
            b = self._denormalize_polar(b, edge=edge, axis=axis_edge)
            area = area + self._area_quadrilateral(
                a[{axis_radius: slice(None, -1)}],
                b[{axis_radius: slice(None, -1)}],
                b[{axis_radius: slice(1, None)}],
                a[{axis_radius: slice(1, None)}],
            )
        return area

    def _denormalize_grid_from_rays(
        self,
        grid: optika.vectors.ObjectVectorArray,
        rayfunction_stops: optika.rays.RayFunctionArray,
        pupil_fit: None | PupilFit = None,
        normalized_field: bool = True,
        normalized_pupil: bool = True,
    ) -> optika.vectors.ObjectVectorArray:
        """
        Convert the normalized field and pupil of a grid to physical
        coordinates in the frame of the object surface.

        Parameters
        ----------
        grid
            The grid to denormalize.
        rayfunction_stops
            The result of :meth:`_calc_rayfunction_stops` on the wavelengths
            of `grid`, which bounds the field and the shared pupil.
        pupil_fit
            The result of :meth:`_calc_pupil_fit` on the wavelengths of
            `grid`, which gives each field point its own pupil.  If
            :obj:`None`, every field point takes the shared pupil.
        normalized_field
            Whether the field of `grid` is normalized.
        normalized_pupil
            Whether the pupil of `grid` is normalized.
        """
        axis_stops = self.axis_stops
        result = grid.copy_shallow()

        field, pupil = self._field_and_pupil(rayfunction_stops.outputs)

        if normalized_field:
            result.field = self._denormalize_interval(
                result.field,
                lower=field.min(axis_stops),
                upper=field.max(axis_stops),
            )

        if normalized_pupil and self._pupil_is_polar:
            result.pupil = self._denormalize_polar(
                result.pupil,
                edge=self._edge_polar(
                    wavelength=result.wavelength,
                    field=result.field,
                    rayfunction_stops=rayfunction_stops,
                    pupil_fit=pupil_fit,
                ),
                axis=self.axis_pupil_stop,
            )

        elif normalized_pupil:
            # the box shared by every field point: the union of every ray
            # which passes both stops
            pupil_min_shared = pupil.min(axis_stops)
            pupil_max_shared = pupil.max(axis_stops)

            if pupil_fit is None:
                pupil_min = pupil_min_shared
                pupil_max = pupil_max_shared
            else:
                # The box of each field point, from the fit, held inside the
                # shared box.  Where the fit's box collapses, inverts, or is
                # not a number, which a system limited by its field stop can
                # make it, that field point takes the shared box instead;
                # `~(hi > lo)` is true in all three cases.
                fit_min, fit_max = pupil_fit
                x = optika.vectors.SceneVectorArray(result.wavelength, result.field)
                lo = np.maximum(fit_min(x).outputs, pupil_min_shared)
                hi = np.minimum(fit_max(x).outputs, pupil_max_shared)
                bad = ~(hi > lo)
                pupil_min = np.where(bad, pupil_min_shared, lo)
                pupil_max = np.where(bad, pupil_max_shared, hi)

            result.pupil = self._denormalize_interval(
                result.pupil,
                lower=pupil_min,
                upper=pupil_max,
            )

        return result

    def _coordinates_scene_from_rays(
        self,
        wavelength: na.AbstractScalar,
        field: na.AbstractCartesian2dVectorArray,
        rayfunction_stops: optika.rays.RayFunctionArray,
        normalized_field: bool,
    ) -> na.SpectralPositionalVectorArray:
        """
        The wavelengths, and the vertices of the field grid in the physical
        coordinates of the object surface.

        This is the `coordinates_scene` of every model fit below: the cells
        the rays were drawn from, in the same coordinates as the rays.
        Only the field has to be placed, and each field position's pupil is
        the expensive half of :meth:`_denormalize_grid_from_rays`, so this
        asks for the field alone.

        Parameters
        ----------
        wavelength
            The wavelengths the grid is placed at.
        field
            The vertices of the field grid, normalized or physical.
        rayfunction_stops
            The result of :meth:`_calc_rayfunction_stops` on `wavelength`.
        normalized_field
            Whether `field` is normalized.
        """
        grid = self._denormalize_grid_from_rays(
            grid=optika.vectors.ObjectVectorArray(
                wavelength=wavelength,
                field=field,
            ),
            rayfunction_stops=rayfunction_stops,
            normalized_field=normalized_field,
            normalized_pupil=False,
        )
        return na.SpectralPositionalVectorArray(
            wavelength=grid.wavelength,
            position=grid.field,
        )

    def _calc_rayfunction_input(
        self,
        grid_input: optika.vectors.ObjectVectorArray,
        normalized_field: bool = True,
        normalized_pupil: bool = True,
    ) -> optika.rays.RayFunctionArray:

        grid_input = self._denormalize_grid(
            grid=grid_input,
            normalized_field=normalized_field,
            normalized_pupil=normalized_pupil,
        )

        if self.object_is_at_infinity:
            position = grid_input.pupil
            direction = optika.direction(grid_input.field)
        else:
            position = grid_input.field
            direction = optika.direction(grid_input.pupil)

        position = na.Cartesian3dVectorArray(
            x=position.x,
            y=position.y,
            z=0 * position.x.unit,
        )

        # The rays from an object at infinity are a plane wave, so they start
        # in phase on the plane through the origin perpendicular to them.
        # The rays from an object at a finite distance all start at the same
        # point, and so in phase.
        if self.object_is_at_infinity:
            optical_path = direction @ position
        else:
            optical_path = 0 * position.x.unit

        rays = optika.rays.RayVectorArray(
            wavelength=grid_input.wavelength,
            position=position,
            direction=direction,
            optical_path=optical_path,
        )

        obj = self.object
        if obj is not None:
            if obj.transformation is not None:
                rays = obj.transformation(rays)

        result = optika.rays.RayFunctionArray(inputs=grid_input, outputs=rays)

        return result

    @functools.cached_property
    def _rayfunction_input(self) -> optika.rays.RayFunctionArray:
        return self._calc_rayfunction_input(
            grid_input=self.grid_input,
        )

    def raytrace(
        self,
        intensity: None | float | u.Quantity | na.AbstractScalar = None,
        wavelength: None | u.Quantity | na.AbstractScalar = None,
        field: None | na.AbstractCartesian2dVectorArray = None,
        pupil: None | na.AbstractCartesian2dVectorArray = None,
        axis: None | str = None,
        normalized_field: bool = True,
        normalized_pupil: bool = True,
        accumulate: bool = True,
        efficiency: bool = True,
        optical_path: bool = False,
    ) -> optika.rays.RayFunctionArray:
        """
        Given the wavelength, field position, and pupil position of some input
        rays, trace those rays through the system and return the result in
        global coordinates, optionally including all intermediate rays.

        Parameters
        ----------
        intensity
            The energy density of the input rays.
        wavelength
            The wavelengths of the input rays.
            If :obj:`None` (the default), ``self.grid_input.wavelength``
            will be used.
        field
            The field positions of the input rays, in either normalized or physical units.
            If :obj:`None` (the default), ``self.grid_input.field``
            will be used.
        pupil
            The pupil positions of the input rays, in either normalized or physical units.
            If :obj:`None` (the default), ``self.grid_input.pupil``
            will be used.
        axis
            The axis along which the rays are accumulated.
            If :obj:`None` (the default), :attr:`axis_surface` will be used.
        normalized_field
            A boolean flag indicating whether the `field` parameter is given
            in normalized or physical units.
        normalized_pupil
            A boolean flag indicating whether the `pupil` parameter is given
            in normalized or physical units.
        accumulate
            Whether to include intermediate rays in the result.
        efficiency
            A boolean flag indicating whether to accumulate the efficiency of
            each surface into
            :attr:`~optika.rays.AbstractRayVectorArray.intensity`.
            If :obj:`False`, the intensity of the result is meaningless, but
            the geometry and
            :attr:`~optika.rays.AbstractRayVectorArray.unvignetted` are
            unchanged and much cheaper to compute.
        optical_path
            A boolean flag indicating whether to accumulate the optical path
            length of the rays through each surface into
            :attr:`~optika.rays.AbstractRayVectorArray.optical_path`.
            If :obj:`False` (the default), the optical path of the result is
            meaningless, but the rest of the result is unchanged and, through
            rulings with a variable spacing, much cheaper to compute.

        See Also
        --------
        rayfunction : Similar to `raytrace` except it only returns the rays at
            the last surface in local coordinates.
        """
        return self._raytrace(
            surfaces=self.surfaces_all,
            intensity=intensity,
            wavelength=wavelength,
            field=field,
            pupil=pupil,
            axis=axis,
            normalized_field=normalized_field,
            normalized_pupil=normalized_pupil,
            accumulate=accumulate,
            efficiency=efficiency,
            optical_path=optical_path,
        )

    def _raytrace(
        self,
        surfaces: Sequence[optika.propagators.AbstractRayPropagator],
        intensity: None | float | u.Quantity | na.AbstractScalar = None,
        wavelength: None | u.Quantity | na.AbstractScalar = None,
        field: None | na.AbstractCartesian2dVectorArray = None,
        pupil: None | na.AbstractCartesian2dVectorArray = None,
        axis: None | str = None,
        normalized_field: bool = True,
        normalized_pupil: bool = True,
        accumulate: bool = True,
        efficiency: bool = True,
        optical_path: bool = False,
    ) -> optika.rays.RayFunctionArray:
        """
        :meth:`raytrace` through the given sequence of surfaces rather than
        through :attr:`surfaces_all`.

        :meth:`_rayfunction_stratified` traces through
        :attr:`_surfaces_open`, and every other step of its trace has to be
        the one :meth:`raytrace` takes.

        Parameters
        ----------
        surfaces
            The surfaces to propagate the rays through, in order.

        See :meth:`raytrace` for the others.
        """

        if axis is None:
            axis = self.axis_surface

        if (wavelength is None) and (field is None) and (pupil is None):
            result = self._rayfunction_input.copy_shallow()
        else:
            grid_input = self.grid_input.copy_shallow()
            if wavelength is not None:
                grid_input.wavelength = wavelength
            if field is not None:
                grid_input.field = field
            if pupil is not None:
                grid_input.pupil = pupil
            result = self._calc_rayfunction_input(
                grid_input,
                normalized_field=normalized_field,
                normalized_pupil=normalized_pupil,
            )

        rays = result.outputs
        if intensity is not None:
            rays.intensity = intensity

        if accumulate:
            result.outputs = optika.propagators.accumulate_rays(
                propagators=surfaces,
                rays=rays,
                axis=axis,
                efficiency=efficiency,
                optical_path=optical_path,
            )
        else:
            result.outputs = optika.propagators.propagate_rays(
                propagators=surfaces,
                rays=rays,
                efficiency=efficiency,
                optical_path=optical_path,
            )

        return result

    @property
    def _surfaces_open(self) -> list[optika.surfaces.AbstractSurface]:
        """
        :attr:`surfaces_all`, with the field stop and the sensor left open.

        Each keeps the shape of its aperture and bends the rays exactly as it
        would have, and only no longer vignettes them; see :meth:`vignetting`
        for why the models are fit to rays traced this way.  The aperture of
        the field stop is deactivated, see
        :attr:`~optika.apertures.AbstractAperture.active`.  That of the
        sensor, the last surface if there is one, is derived from its pixels,
        and is switched off through
        :attr:`~optika.sensors.AbstractImagingSensor.clip_rays` instead.
        """
        surfaces = self.surfaces_all
        indices = {i for i, surface in enumerate(surfaces) if surface.is_field_stop}
        if self.sensor is not None:
            indices.add(len(surfaces) - 1)
        return self._surfaces_with_open(surfaces, indices)

    def _surfaces_with_open(
        self,
        surfaces: list[optika.surfaces.AbstractSurface],
        indices: set[int],
    ) -> list[optika.surfaces.AbstractSurface]:
        """
        A copy of the surfaces of this system, with those at the given indices
        left open, the way :attr:`_surfaces_open` leaves them.

        Parameters
        ----------
        surfaces
            The surfaces of this system, as :attr:`surfaces_all` gives them,
            which the caller has already built.
        indices
            The indices in `surfaces` of the surfaces which no longer
            vignette.
        """
        index_sensor = len(surfaces) - 1 if self.sensor is not None else None
        result = []
        for i, surface in enumerate(surfaces):
            if i in indices:
                if i == index_sensor:
                    surface = dataclasses.replace(surface, clip_rays=False)
                elif surface.aperture is not None:
                    aperture = dataclasses.replace(surface.aperture, active=False)
                    surface = dataclasses.replace(surface, aperture=aperture)
            result.append(surface)
        return result

    def beam_footprint(
        self,
        index: int,
        wavelength: None | u.Quantity | na.AbstractScalar = None,
        samples_field_stop: int = 401,
        samples_pupil_stop: int = 401,
    ) -> optika.apertures.PolygonalAperture:
        """
        The outline of the beam on one surface of this system: the convex hull
        of the points where the light which reaches the end of the system
        crosses that surface.

        The hull is that of two sets of rays, each traced through the whole
        system, of which only those which reach its end are kept:

        - the rays which graze the edges of both stops, solved for as they
          are for :attr:`rayfunction_stops`;
        - the rays of :attr:`grid_input`, traced at `wavelength` as
          :meth:`raytrace` traces them.

        Where the stops bound the beam, every ray which reaches the end of the
        system passes inside both stops, and the outermost of them pass
        through the edges of both: as long as the system carries its stops
        onto the surface nearly linearly, a ray through the inside of either
        stop lands between rays through its edge.  Where another aperture
        cuts the beam, the corners it makes where its edge crosses the
        outline of the beam it cuts are found from these rays too, to within
        the spacing of the samples along the edges.

        A grid of rays over the field and the pupil finds the corners of the
        hull only to within the spacing of the grid, which shrinks as the
        fourth root of the number of rays traced.  Along the edges of the
        stops the spacing shrinks as the square root, so the hull of the rays
        along them is much sharper for the same number.

        The rays of the grid fill in what the rays along the edges of the
        stops miss, to within the spacing of the grid: a corner of another
        aperture which lies inside the beam, and a beam which another
        aperture, smaller than it everywhere, bounds instead of the stops,
        so that it blocks every ray along their edges.  So the outline holds
        every ray of the grid which reaches the end of the system, but where
        the stops do not bound the beam, it is only as close to the beam as
        the grid is fine.

        Each ray along the edges lies on the edge of both stops, where
        rounding would block about half of them, so both stops are left open
        for their trace, the way :attr:`_surfaces_open` leaves the field
        stop.  If more than one surface is marked as either stop, these are
        the pair the solve finishes on, see :meth:`_pairs_stops`, and the
        others vignette the rays like any other aperture.

        The outline is convex, so where an obscuration cuts a notch into the
        beam, the outline spans it.

        Parameters
        ----------
        index
            The index in :attr:`surfaces_all` of the surface to outline the
            beam on.
        wavelength
            The wavelengths of the beam.
            If :obj:`None` (the default), ``self.grid_input.wavelength``
            is used.
        samples_field_stop
            The number of points along the edge of the field stop.
            A polygonal stop with fewer corners than this is sampled at every
            one of them.
        samples_pupil_stop
            The number of points along the edge of the pupil stop, sampled the
            same way.

        Returns
        -------
            The outline of the beam, in the local coordinates of the surface.
            An aperture with a transformation of its own gives its vertices
            before that transformation, so on a stop the outline matches
            ``aperture.transformation(aperture.vertices)`` rather than
            ``aperture.vertices``.  The vertices of the outline vary along an
            axis named ``vertex``, as :func:`named_arrays.geometry.convex_hull`
            gives them, and every other axis of the system, of `wavelength` and
            of :attr:`grid_input` other than its field and pupil gets an
            outline of its own.  The vertices of an outline which no ray
            reaches are all NaN.
        """
        surfaces = self.surfaces_all
        transformation = surfaces[index].transformation

        points = []
        for rays, axis in self._rays_beam(
            surfaces=surfaces,
            wavelength=wavelength,
            samples_field_stop=samples_field_stop,
            samples_pupil_stop=samples_pupil_stop,
        ):
            position = rays.position[{self.axis_surface: index}]
            if transformation is not None:
                position = transformation.inverse(position)
            where = rays.unvignetted[{self.axis_surface: ~0}]
            points.append((position.xy, axis, where))

        return self._outline_beam(points)

    def beam_section(
        self,
        transformation: None | na.transformations.AbstractTransformation = None,
        wavelength: None | u.Quantity | na.AbstractScalar = None,
        samples_field_stop: int = 401,
        samples_pupil_stop: int = 401,
    ) -> optika.apertures.PolygonalAperture:
        """
        The outline of the beam where it crosses a plane, for each leg of its
        path through this system: the convex hull of the points where the
        light which reaches the end of the system crosses the plane on its way
        from one surface to the next.

        This is what a plate placed across the beam, such as a
        :class:`~optika.baffles.Baffle`, has to leave open.  Where the path of
        the light folds back on itself, the beam crosses the same plane
        several times, and each crossing is a leg of its own with its own
        outline.

        The outline is the hull of the same rays that :meth:`beam_footprint`
        is made of, and is as sharp.

        Light from an object at infinity comes from all the way upstream, so
        the first leg crosses any plane upstream of the first surface.
        A leg which runs against the light, to a surface placed upstream of
        the one before it, is not a place the light goes, so it crosses
        nothing, and neither does the start of the leg after it, up to where
        the light was before it ran backward.

        Parameters
        ----------
        transformation
            The transformation from the coordinates of the plane, where it is
            :math:`z=0`, to the global coordinates.
            If :obj:`None` (the default), the plane is :math:`z=0` in global
            coordinates.
        wavelength
            The wavelengths of the beam.
            If :obj:`None` (the default), ``self.grid_input.wavelength``
            is used.
        samples_field_stop
            The number of points along the edge of the field stop,
            see :meth:`beam_footprint`.
        samples_pupil_stop
            The number of points along the edge of the pupil stop,
            see :meth:`beam_footprint`.

        Returns
        -------
            The outlines of the beam, in the coordinates of the plane.
            They vary along :attr:`axis_surface`, which here has one element
            fewer than there are surfaces, since its :math:`i`-th element is
            the leg from the :math:`i`-th surface in :attr:`surfaces_all` to
            the next.  The vertices of each vary along an axis named
            ``vertex``, and every other axis is that of the result of
            :meth:`beam_footprint`.  The vertices of the outline of a leg
            which does not cross the plane are all NaN.
        """
        axis_surface = self.axis_surface

        points = []
        for rays, axis in self._rays_beam(
            surfaces=self.surfaces_all,
            wavelength=wavelength,
            samples_field_stop=samples_field_stop,
            samples_pupil_stop=samples_pupil_stop,
        ):
            where = rays.unvignetted[{axis_surface: ~0}]

            if transformation is not None:
                rays = transformation.inverse(rays)

            before = {axis_surface: slice(None, ~0)}
            after = {axis_surface: slice(1, None)}
            direction = rays.direction[before]
            position = rays.position[after]

            # how far upstream each leg starts of the surface it ends on,
            # which is negative if the leg runs against the light
            length = (position - rays.position[before]) @ direction
            if self.object_is_at_infinity:
                index = na.arange(0, na.shape(length)[axis_surface], axis=axis_surface)
                length = np.where(index == 0, np.inf * length.unit, length)

            # A leg which runs against the light ends upstream of where the
            # light is, so the leg after it starts there, and the light is on
            # that leg only once it has made up the difference.
            lengths = []
            behind = 0 * length.unit
            for i in range(na.shape(length)[axis_surface]):
                length_i = length[{axis_surface: i}] + behind
                behind = np.minimum(length_i, 0 * length.unit)
                lengths.append(length_i)
            length = na.stack(lengths, axis=axis_surface)

            # how far upstream the plane is of the surface each leg ends on,
            # which is not a number, or infinite, for a ray along the plane
            with np.errstate(divide="ignore", invalid="ignore"):
                distance = position.z / direction.z
                crossing = position - distance * direction

            # a plane through a surface is at the end of two legs, to within
            # rounding, and crosses both of them
            rounding = 1 * u.nm
            where = where & (-rounding <= distance) & (distance <= length + rounding)
            where = where & np.isfinite(distance)
            points.append((crossing.xy, axis, where))

        return self._outline_beam(points)

    def _rays_beam(
        self,
        surfaces: list[optika.surfaces.AbstractSurface],
        wavelength: None | u.Quantity | na.AbstractScalar,
        samples_field_stop: int,
        samples_pupil_stop: int,
    ) -> list[tuple[optika.rays.RayVectorArray, tuple[str, ...]]]:
        """
        The two sets of rays that :meth:`beam_footprint` and
        :meth:`beam_section` outline the beam with.

        Each is in global coordinates, accumulated along
        :attr:`axis_surface`, and comes with the axes along which the rays of
        a single beam vary.

        Parameters
        ----------
        surfaces
            The surfaces of this system, as :attr:`surfaces_all` gives them,
            which the caller has already built.
        wavelength
            The wavelengths of the beam, see :meth:`beam_footprint`.
        samples_field_stop
            The number of points along the edge of the field stop,
            see :meth:`beam_footprint`.
        samples_pupil_stop
            The number of points along the edge of the pupil stop,
            see :meth:`beam_footprint`.
        """
        rays_grid = self._raytrace(
            surfaces=surfaces,
            wavelength=wavelength,
            efficiency=False,
        ).outputs

        if wavelength is None:
            wavelength = self.grid_input.wavelength

        rayfunction_stops = self._without_center(
            self._calc_rayfunction_stops(
                wavelength_input=wavelength,
                samples_pupil_stop=samples_pupil_stop,
                samples_field_stop=samples_field_stop,
            )
        )
        field, pupil = self._field_and_pupil(rayfunction_stops.outputs)

        rays_edge = self._raytrace(
            surfaces=self._surfaces_with_open(
                surfaces=surfaces,
                indices=set(self._pairs_stops(surfaces)[~0]),
            ),
            wavelength=wavelength,
            field=field,
            pupil=pupil,
            normalized_field=False,
            normalized_pupil=False,
            efficiency=False,
        ).outputs

        return [
            (rays_edge, self.axis_stops),
            (rays_grid, self.axis_field_ + self.axis_pupil_),
        ]

    @staticmethod
    def _outline_beam(
        points: list[
            tuple[na.AbstractCartesian2dVectorArray, tuple[str, ...], na.AbstractScalar]
        ],
    ) -> optika.apertures.PolygonalAperture:
        """
        The convex hull of several sets of points taken together.

        The hull of all the sets is the hull of the vertices of the hull of
        each.  Vertices which are not a number, of a hull which no ray
        reaches, are left out of it.

        Parameters
        ----------
        points
            The sets of points, each with the axes along which the points of a
            single beam vary, and which of the points are part of the beam.
        """
        axis = "vertex"
        hulls = [
            na.geometry.convex_hull(points=p, axis=axis_points, where=where)
            for p, axis_points, where in points
        ]
        shape = na.broadcast_shapes(
            *[{a: n for a, n in na.shape(h).items() if a != axis} for h in hulls]
        )
        hulls = [h.broadcast_to(shape | {axis: na.shape(h)[axis]}) for h in hulls]
        hull = na.geometry.convex_hull(
            points=np.concatenate(hulls, axis=axis),
            axis=axis,
        )

        return optika.apertures.PolygonalAperture(
            vertices=na.Cartesian3dVectorArray(
                x=hull.x,
                y=hull.y,
                z=0 * hull.x,
            ),
        )

    def rayfunction(
        self,
        intensity: None | float | u.Quantity | na.AbstractScalar = None,
        wavelength: None | u.Quantity | na.AbstractScalar = None,
        field: None | na.AbstractCartesian2dVectorArray = None,
        pupil: None | na.AbstractCartesian2dVectorArray = None,
        normalized_field: bool = True,
        normalized_pupil: bool = True,
        efficiency: bool = True,
    ) -> optika.rays.RayFunctionArray:
        """
        Given the wavelength, field position, and pupil position of some input
        rays, trace those rays through the system and return the resulting
        rays in local coordinates of the sensor (if it exists).

        Parameters
        ----------
        intensity
            The energy density of the input rays.
        wavelength
            The wavelengths of the input rays.
            If :obj:`None` (the default), ``self.grid_input.wavelength``
            will be used.
        field
            The field positions of the input rays, in either normalized or physical units.
            If :obj:`None` (the default), ``self.grid_input.field``
            will be used.
        pupil
            The pupil positions of the input rays, in either normalized or physical units.
            If :obj:`None` (the default), ``self.grid_input.pupil``
            will be used.
        normalized_field
            A boolean flag indicating whether the `field` parameter is given
            in normalized or physical units.
        normalized_pupil
            A boolean flag indicating whether the `pupil` parameter is given
            in normalized or physical units.
        efficiency
            A boolean flag indicating whether to accumulate the efficiency of
            each surface into
            :attr:`~optika.rays.AbstractRayVectorArray.intensity`.
            If :obj:`False`, the intensity of the result is meaningless, but
            the geometry and
            :attr:`~optika.rays.AbstractRayVectorArray.unvignetted` are
            unchanged and much cheaper to compute.

        See Also
        --------
        raytrace : Similar to `rayfunction` except it can compute all the
            intermediate rays, and it returns results in global coordinates.
        """
        return self._rayfunction(
            surfaces=self.surfaces_all,
            intensity=intensity,
            wavelength=wavelength,
            field=field,
            pupil=pupil,
            normalized_field=normalized_field,
            normalized_pupil=normalized_pupil,
            efficiency=efficiency,
        )

    def _rayfunction(
        self,
        surfaces: Sequence[optika.propagators.AbstractRayPropagator],
        intensity: None | float | u.Quantity | na.AbstractScalar = None,
        wavelength: None | u.Quantity | na.AbstractScalar = None,
        field: None | na.AbstractCartesian2dVectorArray = None,
        pupil: None | na.AbstractCartesian2dVectorArray = None,
        normalized_field: bool = True,
        normalized_pupil: bool = True,
        efficiency: bool = True,
    ) -> optika.rays.RayFunctionArray:
        """
        :meth:`rayfunction` through the given sequence of surfaces rather
        than through :attr:`surfaces_all`; see :meth:`_raytrace`.

        Parameters
        ----------
        surfaces
            The surfaces to propagate the rays through, in order.

        See :meth:`rayfunction` for the others.
        """

        axis = "_dummy"
        raytrace = self._raytrace(
            surfaces=surfaces,
            intensity=intensity,
            wavelength=wavelength,
            field=field,
            pupil=pupil,
            axis=axis,
            normalized_field=normalized_field,
            normalized_pupil=normalized_pupil,
            efficiency=efficiency,
        )
        rayfunction = raytrace[{axis: ~0}]
        rays = rayfunction.outputs

        # the sensor sits where `surfaces_all` puts it: its own transformation
        # with `transformation` composed on top
        transformation = na.transformations.compose(
            self.transformation,
            self.sensor.transformation,
        )
        if transformation is not None:
            rays = transformation.inverse(rays)

        rayfunction.outputs = rays

        return rayfunction

    def rayfunction_from_pupil_vertices(
        self,
        intensity: None | float | u.Quantity | na.AbstractScalar = None,
        wavelength: None | u.Quantity | na.AbstractScalar = None,
        field: None | na.AbstractCartesian2dVectorArray = None,
        pupil: None | na.AbstractCartesian2dVectorArray = None,
        axis_pupil: None | tuple[str, str] = None,
        normalized_field: bool = True,
        normalized_pupil: bool = True,
        seed: None | int = None,
        efficiency: bool = True,
    ) -> optika.rays.RayFunctionArray:
        """
        Similar to :meth:`rayfunction`, except that `pupil` is the vertices
        of a grid of cells, one ray is traced through each cell, and every
        ray carries the area of its own cell.

        :meth:`rayfunction` traces exactly the pupil positions it is given
        and gives every ray the same intensity, which is the right weight
        only if the positions are spread evenly over the entrance pupil.
        A normalized pupil seldom is: it is stretched onto the entrance pupil
        of each field position, and a grid which is uniform in normalized
        coordinates is denser wherever the pupil is narrower, most of all in
        polar coordinates.
        Here each ray is weighted by the physical area of the cell it stands
        for, so that a sum over the pupil axes of any quantity times
        :attr:`~optika.rays.AbstractRayVectorArray.intensity` is an integral
        over the entrance pupil, however the grid was laid out.

        If the object is at a finite distance, the pupil coordinates are the
        directions of the rays leaving it, and the area of a cell is its
        extent in those two angles instead.

        The wavelengths and the field positions are points, as they are for
        :meth:`rayfunction`.
        The result has one element fewer than `pupil` along each of the two
        pupil axes.

        Parameters
        ----------
        intensity
            The irradiance of the input rays, the energy per unit area of
            the entrance pupil, or per unit of its angular extent if the
            object is at a finite distance.
            The intensity of each ray is this times the area of its pupil
            cell, times the throughput of the system if `efficiency` is set.
            If :obj:`None` (the default), the irradiance is unity, and the
            intensity of each ray is an area.
        wavelength
            The wavelengths of the input rays.
            If :obj:`None` (the default), ``self.grid_input.wavelength``
            will be used.
        field
            The field positions of the input rays, in either normalized or
            physical units.
            If :obj:`None` (the default), ``self.grid_input.field``
            will be used.
        pupil
            The **vertices** of the pupil grid, in either normalized or
            physical units.
            If :obj:`None` (the default), :math:`12 \\times 12` vertices
            spanning the normalized pupil, so :math:`11 \\times 11` cells,
            which is the grid :meth:`area_effective` uses when given none.
        axis_pupil
            The two logical axes of the pupil grid.
            If :obj:`None` (the default), `pupil` should vary along only two
            axes other than those of :attr:`shape`, the wavelengths, and the
            field positions.
        normalized_field
            A boolean flag indicating whether the `field` parameter is given
            in normalized or physical units.
        normalized_pupil
            A boolean flag indicating whether the `pupil` parameter is given
            in normalized or physical units.
            If neither it nor `normalized_field` is set, the stops are not
            solved for, and the system does not need to have any.
        seed
            The seed of the draw which places a ray at a point drawn
            uniformly inside each pupil cell, drawn afresh at every
            wavelength and field position.
            If :obj:`None` (the default), each ray is traced through the
            center of its cell instead, which is the same pupil position at
            every field position.
        efficiency
            A boolean flag indicating whether to accumulate the efficiency of
            each surface into
            :attr:`~optika.rays.AbstractRayVectorArray.intensity`.
            If :obj:`False`, the intensity of each ray is the irradiance
            times the area of its pupil cell and nothing else.

        Raises
        ------
        ValueError
            If `axis_pupil` is not two different axes of `pupil`.

        See Also
        --------
        rayfunction : Traces exactly the given pupil positions, with every
            ray given the same intensity.
        area_effective : The integral of these intensities over the pupil,
            fit as a function of wavelength.

        Examples
        --------
        The centroid and RMS radius of the spot which a spherical mirror
        makes at its paraxial focus, with each ray weighted by the area of
        the pupil it stands for.

        .. jupyter-execute::

            import numpy as np
            import astropy.units as u
            import named_arrays as na
            import optika

            system = optika.systems.SequentialSystem(
                surfaces=[
                    optika.surfaces.Surface(
                        name="mirror",
                        sag=optika.sags.SphericalSag(-200 * u.mm),
                        material=optika.materials.Mirror(),
                        aperture=optika.apertures.CircularAperture(20 * u.mm),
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
            )

            axis_pupil = ("pupil_x", "pupil_y")

            rays = system.rayfunction_from_pupil_vertices(
                pupil=na.Cartesian2dVectorLinearSpace(
                    start=-1,
                    stop=1,
                    axis=na.Cartesian2dVectorArray(*axis_pupil),
                    num=22,
                ),
            ).outputs

            weight = np.where(rays.unvignetted, rays.intensity, 0)

            # The sum of the weights is the area of the entrance pupil
            area = weight.sum(axis_pupil)

            position = rays.position.xy
            centroid = (weight * position).sum(axis_pupil) / area
            offset = position - centroid
            radius = np.sqrt((weight * offset.length**2).sum(axis_pupil) / area)

            area.to(u.mm**2), radius.to(u.um)
        """
        return self._rayfunction_from_pupil_vertices(
            surfaces=self.surfaces_all,
            intensity=intensity,
            wavelength=wavelength,
            field=field,
            pupil=pupil,
            axis_pupil=axis_pupil,
            normalized_field=normalized_field,
            normalized_pupil=normalized_pupil,
            seed=seed,
            efficiency=efficiency,
        )

    def _rayfunction_from_pupil_vertices(
        self,
        surfaces: Sequence[optika.propagators.AbstractRayPropagator],
        intensity: None | float | u.Quantity | na.AbstractScalar = None,
        wavelength: None | u.Quantity | na.AbstractScalar = None,
        field: None | na.AbstractCartesian2dVectorArray = None,
        pupil: None | na.AbstractCartesian2dVectorArray = None,
        axis_pupil: None | tuple[str, str] = None,
        normalized_field: bool = True,
        normalized_pupil: bool = True,
        seed: None | int = None,
        efficiency: bool = True,
    ) -> optika.rays.RayFunctionArray:
        """
        :meth:`rayfunction_from_pupil_vertices` through the given sequence
        of surfaces rather than through :attr:`surfaces_all`; see
        :meth:`_raytrace`.

        Parameters
        ----------
        surfaces
            The surfaces to propagate the rays through, in order.

        See :meth:`rayfunction_from_pupil_vertices` for the others.
        """
        grid_input = self.grid_input

        if wavelength is None:
            wavelength = grid_input.wavelength
        if field is None:
            field = grid_input.field
        if pupil is None:
            pupil = self._pupil_vertices_default

        # The field and the wavelengths are often a single point or a line,
        # so all of their axes are passed, which are only needed to tell
        # which axes of the pupil grid are not their own.
        axis_pupil = self._normalize_axis_pupil(
            axis_pupil=axis_pupil,
            axis_field=tuple(na.shape(field)),
            axis_wavelength=tuple(na.shape(wavelength)),
            pupil=pupil,
        )

        # A name the grid does not carry would be dropped without a word,
        # and leave cells with no area.
        axes = set(axis_pupil)
        if len(axis_pupil) != 2 or len(axes) != 2 or not axes <= set(pupil.shape):
            raise ValueError(
                "`axis_pupil` must be two different axes of `pupil`, "
                f"got {axis_pupil} for a grid with axes {tuple(pupil.shape)}."
            )

        # A random position is drawn in every cell at every wavelength and
        # field position, for the reasons given in
        # :meth:`_rayfunction_stratified`.  The centers are the same
        # everywhere, so they are left with the shape of the grid.
        samples = pupil
        if seed is not None:
            samples = samples.broadcast_to(
                na.broadcast_shapes(
                    self.shape,
                    na.shape(wavelength),
                    na.shape(field),
                    na.shape(pupil),
                ),
            )
        samples = samples.cell_centers(
            axis=axis_pupil,
            random=seed is not None,
            seed=seed,
        )

        if normalized_field or normalized_pupil:
            rayfunction_stops, pupil_fit = self._stops_and_pupil_fit(
                wavelength,
                normalized_pupil,
            )

            # The samples are placed in the coordinates the grid was given
            # in and only then made physical, so that a normalized pupil is
            # mapped onto the entrance pupil of each ray's own field
            # position.
            grid = self._denormalize_grid_from_rays(
                grid=optika.vectors.ObjectVectorArray(
                    wavelength=wavelength,
                    field=field,
                    pupil=samples,
                ),
                rayfunction_stops=rayfunction_stops,
                pupil_fit=pupil_fit,
                normalized_field=normalized_field,
                normalized_pupil=normalized_pupil,
            )
            wavelength = grid.wavelength
            field = grid.field
            samples = grid.pupil

            # the vertices of every pupil cell, mapped onto that same
            # entrance pupil, give the area each ray stands for
            area = self._area_pupil_cells(
                wavelength=wavelength,
                field=field,
                pupil=pupil,
                axis_pupil=axis_pupil,
                rayfunction_stops=rayfunction_stops,
                pupil_fit=pupil_fit,
                normalized_pupil=normalized_pupil,
            )

        else:
            # A grid which is physical already needs neither stop, so they
            # are not solved for, as :meth:`rayfunction` does not, and a
            # system without them can still be traced.
            area = np.abs(pupil.volume_cell(axis=axis_pupil))

        if intensity is not None:
            area = intensity * area

        return self._rayfunction(
            surfaces=surfaces,
            intensity=area,
            wavelength=wavelength,
            field=field,
            pupil=samples,
            normalized_field=False,
            normalized_pupil=False,
            efficiency=efficiency,
        )

    @functools.cached_property
    def rayfunction_default(self) -> optika.rays.RayFunctionArray:
        """
        Computes the rays in local coordinates at the last surface in the system
        as a function of input wavelength and position using :attr:`grid_input`.

        Cached; see the notes on :class:`AbstractSequentialSystem` before
        changing a system in place.
        """
        return self.rayfunction()

    def _solve_stops(
        self,
        wavelength: na.AbstractScalar,
        axis_wavelength: str,
        normalized_field: bool,
        normalized_pupil: bool,
        seed: None | int,
    ) -> _SolvedStops:
        """
        Solve the stops for one chunk of the wavelength grid of :meth:`image`,
        once for every chunk of the field and pupil within it, since the stops
        depend only on the wavelength.

        Parameters
        ----------
        wavelength
            The vertices of the wavelength grid of the chunk.
        axis_wavelength
            The logical axis corresponding to changing wavelength.
        normalized_field
            A boolean flag indicating if the field grid is in normalized units.
        normalized_pupil
            A boolean flag indicating if the pupil grid is in normalized units.
        seed
            The seed of the draw which places a wavelength at a random
            position inside each wavelength cell, for a normalized polar
            pupil, or :obj:`None` to draw a different one every time.
        """
        if normalized_pupil and self._pupil_is_polar:
            # a polar pupil is solved at a wavelength drawn in each cell,
            # which every ray of the cell then takes
            seed_wavelength, _, _ = _seeds_polar(seed)
            wavelength = wavelength.broadcast_to(
                na.broadcast_shapes(self.shape, wavelength.shape),
            ).cell_centers(axis=axis_wavelength, random=True, seed=seed_wavelength)
            rayfunction_stops, pupil_fit = self._stops_and_pupil_fit(
                wavelength,
                normalized_pupil=True,
            )
            return _SolvedStops(wavelength, rayfunction_stops, pupil_fit)

        if (not normalized_field) and (not normalized_pupil):
            return _SolvedStops(None, None, None)

        rayfunction_stops, pupil_fit = self._stops_and_pupil_fit(
            wavelength,
            normalized_pupil,
        )
        return _SolvedStops(None, rayfunction_stops, pupil_fit)

    def wavefield(
        self,
        wavelength: None | u.Quantity | na.AbstractScalar = None,
        field: None | na.AbstractCartesian2dVectorArray = None,
        position_sensor: None | na.AbstractCartesian2dVectorArray = None,
        width_sensor: None | u.Quantity | na.AbstractScalar = None,
        num_pupil: int = 151,
        num_sensor: int = 101,
        axis: tuple[str, str] = ("wavefield_x", "wavefield_y"),
        chunk_size: int = 2**24,
        normalized_field: bool = True,
    ) -> optika.wavefields.WavefieldFunctionArray:
        r"""
        The wavefield on the sensor of this system, from a raytrace of a
        regular grid of rays across the beam followed by one evaluation of
        the Rayleigh-Sommerfeld diffraction integral,
        :func:`optika.wavefields.rayleigh_sommerfeld`.

        This is the method of the Huygens point-spread function of optical
        design programs.
        The rays are traced through the whole system as it is, carrying their
        :attr:`~optika.rays.AbstractRayVectorArray.optical_path`, and each
        ray which reaches the last surface before the sensor stands for a
        patch of the wavefield there, which is then propagated to the sensor.

        Parameters
        ----------
        wavelength
            The vacuum wavelength of the wavefield.
            If :obj:`None` (the default), ``self.grid_input.wavelength``
            will be used.
        field
            The field positions of the incident light, in either normalized
            or physical units.
            If :obj:`None` (the default), ``self.grid_input.field``
            will be used.
        position_sensor
            The sensor-local positions at which to evaluate the wavefield.
            If :obj:`None` (the default), a grid of `num_sensor` positions
            along each axis, spanning `width_sensor` and centered on the
            centroid on the sensor of the rays which reach the last surface
            before it, will be used.
            The grid is centered on the origin of the sensor for a field from
            which no ray reaches that surface.
        width_sensor
            The width of the automatic grid of sensor positions.
            Only used if `position_sensor` is :obj:`None`.
        num_pupil
            The number of rays along each axis of the regular grid of rays
            across the beam.
        num_sensor
            The number of sensor positions along each axis.
            Only used if `position_sensor` is :obj:`None`.
        axis
            The two logical axes of the grid of sensor positions.
        chunk_size
            The maximum number of terms of the diffraction integral to
            evaluate at once, which bounds its memory usage to about 16 bytes
            per term.
            See :func:`optika.wavefields.rayleigh_sommerfeld`.
        normalized_field
            A boolean flag indicating whether the `field` parameter is given
            in normalized or physical units.

        Notes
        -----
        The grid of rays is regular in the physical pupil coordinates of the
        rays, across a box around the rays which reach the last surface
        before the sensor, found with a coarser trace.
        If no ray of the coarser trace reaches that surface, the wavefield of
        that field is zero.
        On the last surface before the sensor, each ray which is not
        vignetted stands for a patch of the wavefield with the complex
        amplitude

        .. math::

            E = \sqrt{\frac{I \, A_0}{A \, |\cos \theta|}}
                \exp \left( \frac{2 \pi i L}{\lambda} \right),

        where :math:`I` is the intensity of the ray,
        :math:`L` is its optical path,
        :math:`\lambda` is the vacuum wavelength,
        :math:`A` is the area of the patch, from the distances to the
        neighboring rays,
        :math:`\theta` is the angle between the ray and the normal to the
        surface,
        and :math:`A_0` is the area of the incident beam that the ray
        carries, perpendicular to the beam, for an object at infinity, or the
        solid angle of the ray, for an object at a finite distance.
        So, for an object at infinity, :math:`|E|^2` is the irradiance of
        the wavefield across the beam relative to the intensity of the
        incident rays, and for an object at a finite distance it is the
        irradiance per unit radiant intensity, in steradians per square
        millimeter.

        The rulings and the figure errors of the surfaces enter through the
        optical path of the rays, and the apertures before the last surface
        through the vignetting of the rays.
        So diffraction by those apertures is left out, which is accurate as
        long as the image of the source is far from their edges, as it is
        away from the edges of a field stop.
        The wavefield is zero at the positions outside the aperture of the
        sensor.
        The diffraction by the meshes which support thin-film filters is left
        out, since it depends on where their wires cross the beam;
        :meth:`psf` adds it averaged over the position of the wires.

        The rays sample the wavefield on the last surface at an interval
        :math:`\Delta`, so the integral aliases the image at a distance of
        about :math:`\lambda z / \Delta` from it, where :math:`z` is the
        distance from the last surface to the sensor.
        Choose `num_pupil` so that this distance is much larger than the
        region of the sensor of interest, and check that the result has
        converged by increasing it.
        """
        return self._wavefield(
            wavelength=wavelength,
            field=field,
            position_sensor=position_sensor,
            width_sensor=width_sensor,
            num_pupil=num_pupil,
            num_sensor=num_sensor,
            axis=axis,
            chunk_size=chunk_size,
            normalized_field=normalized_field,
        ).wavefield

    def _wavefield(
        self,
        wavelength: None | u.Quantity | na.AbstractScalar = None,
        field: None | na.AbstractCartesian2dVectorArray = None,
        position_sensor: None | na.AbstractCartesian2dVectorArray = None,
        width_sensor: None | u.Quantity | na.AbstractScalar = None,
        num_pupil: int = 151,
        num_sensor: int = 101,
        axis: tuple[str, str] = ("wavefield_x", "wavefield_y"),
        chunk_size: int = 2**24,
        normalized_field: bool = True,
        flux: bool = False,
        mesh: bool = False,
    ) -> _Wavefield:
        """
        The wavefield of :meth:`wavefield`, with the power of the beam and,
        optionally, the flux of the wavefield through the sensor and where
        the diffraction orders of the meshes of the thin-film filters land,
        which :meth:`psf` needs to find the irradiance on the sensor per unit
        power.

        The other parameters and their defaults are those of :meth:`wavefield`.

        Parameters
        ----------
        flux
            Whether to find the flux of the wavefield through the sensor,
            which takes a second diffraction integral.
        mesh
            Whether to find where the diffraction orders of the meshes which
            support the thin-film filters of this system land on the sensor,
            which takes two more traces of the rays after each filter, one
            for the first order along each axis of its mesh.
        """
        if wavelength is None:
            wavelength = self.grid_input.wavelength
        if field is None:
            field = self.grid_input.field

        if not any(s.aperture is not None for s in self.surfaces):
            raise ValueError(
                "at least one surface in this system must have an aperture "
                "to bound the beam of a wavefield."
            )

        if self.sensor is None:
            raise ValueError("this system must have a sensor to propagate a wavefield.")

        if (position_sensor is None) and (width_sensor is None):
            raise ValueError(
                "either `position_sensor` or `width_sensor` must be specified."
            )

        grid = optika.vectors.ObjectVectorArray(
            wavelength=wavelength,
            field=field,
            pupil=na.Cartesian2dVectorArray(0, 0),
        )
        grid = self._denormalize_grid(
            grid=grid,
            normalized_field=normalized_field,
            normalized_pupil=False,
        )
        wavelength = grid.wavelength
        field = grid.field

        axis_surface = f"_{axis[0]}_{axis[1]}_surface"
        axis_pupil = (f"_{axis[0]}_pupil", f"_{axis[1]}_pupil")

        surfaces = self.surfaces_all
        surface = surfaces[~1]
        sensor = surfaces[~0]

        # A box in the physical pupil coordinates around the rays which reach
        # the last surface before the sensor, from a coarse trace of the
        # normalized pupil.
        # The edge of the beam is somewhere between the last coarse ray which
        # passes and the first which does not, so the box is padded by the
        # spacing of the coarse rays.
        # If no coarse ray passes, the box is the whole coarse grid, whose
        # rays are all vignetted, and the wavefield is zero.
        num_coarse = 41
        raytrace = self.raytrace(
            wavelength=wavelength,
            field=field,
            pupil=na.Cartesian2dVectorLinearSpace(
                start=-1,
                stop=1,
                axis=na.Cartesian2dVectorArray(*axis_pupil),
                num=num_coarse,
                centers=True,
            ),
            axis=axis_surface,
            normalized_field=False,
            efficiency=False,
        )
        rays_coarse = raytrace.outputs[{axis_surface: ~1}]
        where = rays_coarse.unvignetted & np.isfinite(rays_coarse.position.length)
        passes = where.sum(axis_pupil) > 0
        pupil = raytrace.inputs.pupil
        pupil = na.Cartesian2dVectorArray(
            x=na.broadcast_to(pupil.x, where.shape),
            y=na.broadcast_to(pupil.y, where.shape),
        )
        inf_x = np.inf * na.unit_normalized(pupil.x)
        inf_y = np.inf * na.unit_normalized(pupil.y)
        spacing_x = pupil.x.ptp(axis_pupil) / (num_coarse - 1)
        spacing_y = pupil.y.ptp(axis_pupil) / (num_coarse - 1)
        lower = na.Cartesian2dVectorArray(
            x=np.where(
                passes,
                np.where(where, pupil.x, inf_x).min(axis_pupil) - spacing_x,
                pupil.x.min(axis_pupil),
            ),
            y=np.where(
                passes,
                np.where(where, pupil.y, inf_y).min(axis_pupil) - spacing_y,
                pupil.y.min(axis_pupil),
            ),
        )
        upper = na.Cartesian2dVectorArray(
            x=np.where(
                passes,
                np.where(where, pupil.x, -inf_x).max(axis_pupil) + spacing_x,
                pupil.x.max(axis_pupil),
            ),
            y=np.where(
                passes,
                np.where(where, pupil.y, -inf_y).max(axis_pupil) + spacing_y,
                pupil.y.max(axis_pupil),
            ),
        )

        raytrace = self.raytrace(
            wavelength=wavelength,
            field=field,
            pupil=na.Cartesian2dVectorLinearSpace(
                start=lower,
                stop=upper,
                axis=na.Cartesian2dVectorArray(*axis_pupil),
                num=num_pupil,
                centers=True,
            ),
            axis=axis_surface,
            normalized_field=False,
            normalized_pupil=False,
            optical_path=True,
        )
        rays = raytrace.outputs

        # The area of the incident beam that each ray carries, perpendicular
        # to the beam, or its solid angle for an object at a finite distance.
        rays_0 = rays[{axis_surface: 0}]
        direction_0 = rays_0.direction
        if self.object_is_at_infinity:
            start = rays_0.position
            unit_0 = u.dimensionless_unscaled
        else:
            start = direction_0
            unit_0 = 1 / u.mm**2
        area_0 = np.abs(
            direction_0
            @ _derivative(start, axis_pupil[0]).cross(_derivative(start, axis_pupil[1]))
        )

        rays_surface = rays[{axis_surface: ~1}]
        position = rays_surface.position
        area = (
            _derivative(position, axis_pupil[0])
            .cross(_derivative(position, axis_pupil[1]))
            .length
        )

        rays_local = rays_surface
        if surface.transformation is not None:
            rays_local = surface.transformation.inverse(rays_local)
        normal = surface.sag.normal(rays_local.position)
        cos_theta = np.abs(rays_local.direction @ normal)

        where = (
            rays_surface.unvignetted
            & np.isfinite(area)
            & np.isfinite(cos_theta)
            & np.isfinite(rays_surface.optical_path)
        )
        num_where = where.sum(axis_pupil)

        optical_path = np.where(where, rays_surface.optical_path, 0 * u.mm)
        optical_path_mean = optical_path.sum(axis_pupil) / np.maximum(num_where, 1)
        phase = (optical_path - optical_path_mean) / wavelength
        phase = phase.to(u.dimensionless_unscaled).value

        magnitude = rays_surface.intensity * area_0 / (area * cos_theta)
        magnitude = np.sqrt(np.where(where, magnitude, 0 * unit_0).to(unit_0).value)

        # The power of each ray, as the area of a beam with |E|^2 = 1 which
        # carries the same power, so that it is in the units of |E|^2 times
        # the area of the patch of the ray across the beam.
        power = rays_surface.intensity * area_0 / unit_0
        power = np.where(where, power, 0 * u.mm**2).to(u.mm**2)

        # The rays on the sensor, in sensor coordinates.
        rays_sensor = rays[{axis_surface: ~0}]
        if sensor.transformation is not None:
            rays_sensor = sensor.transformation.inverse(rays_sensor)

        # The meshes which support the thin-film filters of the system, with
        # where their diffraction orders land on the sensor.
        meshes = []
        if mesh:
            for index_surface, surface_filter in enumerate(surfaces):
                material = surface_filter.material
                if isinstance(material, optika.materials.AbstractThinFilmFilter):
                    meshes.append(
                        _mesh_diffraction(
                            surfaces=surfaces,
                            index=index_surface,
                            rays=rays[{axis_surface: index_surface}],
                            position=rays_sensor.position.xy,
                            wavelength=wavelength,
                            weight=power,
                            axis_pupil=axis_pupil,
                        )
                    )

        # The index of the medium after the last surface is the same for every
        # ray, but it may be broadcast along the axes of the grid, and it is
        # one where no ray reaches the surface.
        index_refraction = np.abs(rays_surface.index_refraction)
        index_refraction = na.broadcast_to(index_refraction, where.shape)
        index_refraction = np.where(where, index_refraction, 0).sum(axis_pupil)
        index_refraction = np.where(
            num_where > 0,
            index_refraction / np.maximum(num_where, 1),
            1,
        )

        origin = na.Cartesian3dVectorArray(0, 0, 0) * u.mm

        wavefield = optika.wavefields.WavefieldVectorArray(
            wavelength=wavelength,
            position=np.where(where, rays_local.position, origin),
            amplitude=magnitude * np.exp(2j * np.pi * phase),
            normal=np.where(where, normal, na.Cartesian3dVectorArray(0, 0, 1)),
            area=np.where(where, area, 0 * u.mm**2),
            index_refraction=index_refraction,
            unvignetted=where,
        )
        if surface.transformation is not None:
            wavefield = surface.transformation(wavefield)

        if position_sensor is None:
            # The centroid on the sensor of the rays which reach the last
            # surface before it, whether or not they land inside the aperture
            # of the sensor, or the origin of the sensor if none do.
            position_rays = rays_sensor.position.xy
            where_sensor = (
                where & np.isfinite(position_rays.x) & np.isfinite(position_rays.y)
            )
            intensity = rays_sensor.intensity
            weight = np.where(
                where_sensor,
                intensity,
                0 * na.unit_normalized(intensity),
            )
            weight_total = weight.sum(axis_pupil)
            position_rays = np.where(
                where_sensor,
                position_rays,
                0 * na.unit_normalized(position_rays),
            )
            centroid = (position_rays * weight).sum(axis_pupil)
            centroid = centroid / np.where(weight_total > 0, weight_total, 1)
            position_sensor = na.Cartesian2dVectorLinearSpace(
                start=centroid - width_sensor / 2,
                stop=centroid + width_sensor / 2,
                axis=na.Cartesian2dVectorArray(*axis),
                num=num_sensor,
            ).explicit

        sag_sensor = sensor.sag

        position = na.Cartesian3dVectorArray(
            x=position_sensor.x,
            y=position_sensor.y,
            z=0 * na.unit_normalized(position_sensor.x),
        )
        position.z = sag_sensor(position)

        position_global = position
        if sensor.transformation is not None:
            position_global = sensor.transformation(position)

        # The normal to the sensor at each position, in global coordinates,
        # through which the flux of the wavefield is found.
        normal_global = None
        if flux:
            normal_global = sag_sensor.normal(position)
            if sensor.transformation is not None:
                tip = sensor.transformation(position + normal_global * u.mm)
                normal_global = (tip - position_global) / u.mm
                normal_global = normal_global.to(u.dimensionless_unscaled)

        amplitude, amplitude_normal = (
            optika.wavefields._propagation._rayleigh_sommerfeld(
                wavefield=wavefield,
                position=position_global,
                axis=axis_pupil,
                chunk_size=chunk_size,
                normal_destination=normal_global,
            )
        )

        # The flux through the sensor is the real part of E^* F, where i k F
        # is the derivative of the field along the normal to the sensor.
        # It is not cut off at the edge of the sensor, so that the light
        # which a mesh diffracts across the edge is not lost.
        result_flux = None
        if flux:
            result_flux = np.real(np.conj(amplitude) * amplitude_normal)

        if sensor.aperture is not None:
            amplitude = amplitude * sensor.aperture(position)

        shape_sensor = na.shape(position_sensor)
        num_x = shape_sensor.get(axis[0], 1)
        num_y = shape_sensor.get(axis[1], 1)
        if (num_x > 1) and (num_y > 1):
            area_sensor = position_sensor.x.ptp(axis[0]) / (num_x - 1)
            area_sensor = area_sensor * position_sensor.y.ptp(axis[1]) / (num_y - 1)
        else:
            area_sensor = 0 * u.mm**2

        outputs = optika.wavefields.WavefieldVectorArray(
            wavelength=wavelength,
            position=position,
            amplitude=amplitude,
            normal=sag_sensor.normal(position),
            area=area_sensor,
            index_refraction=wavefield.index_refraction,
        )

        result = optika.wavefields.WavefieldFunctionArray(
            inputs=optika.vectors.SceneVectorArray(
                wavelength=wavelength,
                field=field,
            ),
            outputs=outputs,
        )

        return _Wavefield(
            wavefield=result,
            power=power.sum(axis_pupil),
            flux=result_flux,
            meshes=meshes,
        )

    def psf(
        self,
        axis: tuple[str, str] = ("wavefield_x", "wavefield_y"),
        mesh: bool = True,
        **kwargs,
    ) -> na.FunctionArray[optika.vectors.ImageVectorArray, na.AbstractScalar]:
        r"""
        The Huygens point-spread function of this system: the irradiance on
        the sensor of the wavefield computed by :meth:`wavefield`, per unit
        power of the beam, on a grid of sensor positions.

        Its inputs are the wavelength and the field of each point of the
        scene, and the positions on the sensor.
        Its outputs are the irradiance per unit area, normalized to the power
        of the beam which leaves the last surface before the sensor, so the
        integral of the point-spread function over the whole sensor is one.
        Its integral over the grid, the sum of the outputs times the area of a
        cell of the grid, is the fraction of the light which lands on the
        grid, which is less than one if the grid leaves out the faint wings
        of the image, or the light which the figure errors of the surfaces
        scatter far from it.
        The metrics of :mod:`optika.wavefields`, such as
        :func:`~optika.wavefields.mtf`, normalize the point-spread function to
        the light on the grid by default, or count the light which lands off
        the grid against the image with ``normalize=False``.

        The irradiance is the flux of the wavefield through the sensor,
        :math:`\text{Re} [E^* (\partial E / \partial n) / (i k)]`,
        where :math:`\partial / \partial n` is the derivative along the
        normal to the sensor and :math:`k` the wavenumber.
        Where the light arrives along the normal it is :math:`|E|^2`, the
        irradiance across the beam, and where it arrives at an angle it is
        smaller by the cosine of the angle, so it is the irradiance on a
        tilted or curved sensor, and on a sensor out of focus, whose every
        position is lit from a different direction.
        It takes a second diffraction integral, so this method is two to three
        times slower than :meth:`wavefield`.
        It is zero everywhere for a field from which no ray reaches the last
        surface before the sensor.
        Positions outside the aperture of the sensor have no intensity, so
        near the edge of the sensor the point-spread function is the part of
        it which lands on the sensor.

        The mesh which supports a thin-film filter
        (:attr:`optika.materials.AbstractThinFilmFilter.mesh`) diffracts the
        light like a crossed grating, into orders which land on the sensor as
        copies of the image, a distance :math:`\lambda z / d` apart along each
        axis of the mesh, where :math:`d` is the period of the mesh and
        :math:`z` its distance from the image.
        The wavefield of :meth:`wavefield` leaves the mesh out, since how the
        orders interfere depends on where the wires cross the beam, which is
        not known and changes across the field.
        Averaged over the position of the wires, the orders add incoherently,
        so with ``mesh=True`` this method adds up copies of the point-spread
        function shifted to where each order of
        :meth:`~optika.materials.meshes.AbstractMesh.efficiency_order` lands,
        weighted by the fraction of the light it carries.
        The shifts are found by deflecting the rays which leave the filter
        into the first order along each axis of the mesh and tracing them to
        the sensor.
        The orders are not vignetted by the apertures after the filter, and
        each is a copy of the point-spread function of the zeroth order,
        leaving out how the aberrations change with the small deflection.
        The copies are shifted on the grid of sensor positions, which must be
        regular, so the orders which miss the grid land off it, and the light
        which lands off the grid is not diffracted onto it, though the light
        diffracted across the edge of the sensor is.
        The shifts are applied in the Fourier domain, so the grid must resolve
        the point-spread function, which must be nearly zero at its edges;
        otherwise the copies ring, and the result can be slightly negative.

        Parameters
        ----------
        axis
            The two logical axes of the grid of sensor positions.
        mesh
            Whether to include the diffraction by the meshes which support the
            thin-film filters of this system.
            If :obj:`True` (the default), the sensor positions must be a
            regular grid.
        kwargs
            Additional keyword arguments passed to :meth:`wavefield`.

        Raises
        ------
        ValueError
            If `mesh` is :obj:`True`, this system has a thin-film filter, and
            the sensor positions are not a regular grid of at least two along
            each of `axis`, before the diffraction integral is evaluated.

        Examples
        --------
        The point-spread function at the center of the field of a parabolic
        mirror is an Airy pattern, whose first dark ring has a radius of
        :math:`1.22 \lambda N`, where :math:`N` is the focal length over the
        diameter of the mirror.
        See the :doc:`prime focus tutorial </tutorials/prime_focus>` for
        point-spread functions across the field, with their encircled energy
        and MTF.

        .. jupyter-execute::

            import matplotlib.pyplot as plt
            import matplotlib.colors
            import astropy.units as u
            import astropy.visualization
            import named_arrays as na
            import optika

            wavelength = 500 * u.nm
            focal_length = 200 * u.mm
            diameter = 40 * u.mm

            system = optika.systems.SequentialSystem(
                surfaces=[
                    optika.surfaces.Surface(
                        name="primary",
                        sag=optika.sags.ParabolicSag(-focal_length),
                        material=optika.materials.Mirror(),
                        aperture=optika.apertures.CircularAperture(diameter / 2),
                        is_pupil_stop=True,
                        transformation=na.transformations.Cartesian3dTranslation(
                            z=focal_length,
                        ),
                    ),
                ],
                sensor=optika.sensors.ImagingSensor(
                    name="sensor",
                    width_pixel=20 * u.um,
                    axis_pixel=na.Cartesian2dVectorArray("detector_x", "detector_y"),
                    num_pixel=na.Cartesian2dVectorArray(128, 128),
                    is_field_stop=True,
                ),
                grid_input=optika.vectors.ObjectVectorArray(
                    wavelength=wavelength,
                    field=0,
                    pupil=0,
                ),
            )

            psf = system.psf(width_sensor=20 * u.um, num_sensor=101)

            radius_airy = 1.22 * wavelength * focal_length / diameter

            with astropy.visualization.quantity_support():
                fig, ax = plt.subplots(constrained_layout=True)
                mappable = na.plt.pcolormesh(
                    psf.inputs.position.to(u.um),
                    C=psf.outputs / psf.outputs.max(),
                    ax=ax,
                    norm=matplotlib.colors.LogNorm(vmin=1e-4, vmax=1),
                )
                ax.add_patch(
                    plt.Circle(
                        xy=(0, 0),
                        radius=radius_airy.to_value(u.um),
                        fill=False,
                        color="white",
                        linestyle="--",
                        label="first dark ring of the Airy pattern",
                    )
                )
                ax.set_aspect("equal")
                ax.set_xlabel("$x$ (μm)")
                ax.set_ylabel("$y$ (μm)")
                ax.legend()
                fig.colorbar(
                    mappable=mappable.ndarray.item(),
                    ax=ax,
                    label="intensity relative to the peak",
                )
        """
        mesh = mesh and any(
            isinstance(surface.material, optika.materials.AbstractThinFilmFilter)
            for surface in self.surfaces_all
        )

        # Check that the sensor positions are a regular grid before the
        # diffraction integral, which may take minutes.
        position_sensor = kwargs.get("position_sensor")
        if mesh and position_sensor is not None:
            _spacing_mesh(position_sensor, na.shape(position_sensor), axis)

        result = self._wavefield(axis=axis, flux=True, mesh=mesh, **kwargs)
        wavefield = result.wavefield
        power = result.power
        position = wavefield.outputs.position

        intensity = result.flux / np.where(power > 0, power, 1 * u.mm**2)

        for diffraction in result.meshes:
            intensity = _diffract_mesh(
                intensity=intensity,
                position=position.xy,
                axis=axis,
                diffraction=diffraction,
            )

        aperture = self.sensor.aperture
        if aperture is not None:
            intensity = intensity * aperture(position)

        return na.FunctionArray(
            inputs=optika.vectors.ImageVectorArray(
                wavelength=wavefield.inputs.wavelength,
                field=wavefield.inputs.field,
                position=wavefield.outputs.position.xy,
            ),
            outputs=intensity,
        )

    def _rayfunction_from_vertices(
        self,
        radiance: na.AbstractScalar,
        wavelength: na.AbstractScalar,
        field: na.AbstractCartesian2dVectorArray,
        pupil: na.AbstractCartesian2dVectorArray,
        axis_wavelength: str,
        axis_field: tuple[str, str],
        axis_pupil: tuple[str, str],
        stops: _SolvedStops,
        normalized_field: bool = True,
        normalized_pupil: bool = True,
        seed: None | int = None,
    ) -> optika.rays.RayFunctionArray:
        """
        Similar to :meth:`rayfunction` except that the wavelength, field, and
        pupil positions are specified on cell vertices instead of cell centers.

        This function uses the vertices to compute both the area and centroid of
        each cell before calling :meth:`rayfunction` and returning the result.

        Parameters
        ----------
        radiance
            The <spectral radiance https://en.wikipedia.org/wiki/Spectral_radiance>_
            of each cell.
            This will be converted into an energy flux before being passed into
            :meth:`rayfunction`.
        wavelength
            The vertices of the wavelength grid.
        field
            The vertices of the field grid (in either normalized or physical units).
        pupil
            The vertices of the pupil grid (in either normalized or physical units).
        axis_wavelength
            The logical axis corresponding to changing wavelength.
            This axis should only be present in the `wavelength` and `pupil`
            parameters.
        axis_field
            The two logical axes corresponding to changing field positions.
            These axes should only be present in the `field` and `pupil`
            parameters.
        axis_pupil
            The two logical axes corresponding to changing pupil positions.
            These axes should only be present in the `pupil` parameter.
        stops
            The stops solved by :meth:`_solve_stops` for the wavelength grid.
        normalized_field
            A boolean flag indicating if the `field` parameter is in normalized
            units.
        normalized_pupil
            A boolean flag indicating if the `pupil` parameter is in normalized
            units.
        seed
            The seed of the draw which places a ray at a random position inside
            each cell, or :obj:`None` to draw different positions every time.
        """

        grid = optika.vectors.ObjectVectorArray(
            wavelength=wavelength,
            field=field,
            pupil=pupil,
        )

        if normalized_pupil and self._pupil_is_polar:
            return self._rayfunction_from_vertices_polar(
                radiance=radiance,
                grid=grid,
                axis_wavelength=axis_wavelength,
                axis_field=axis_field,
                axis_pupil=axis_pupil,
                stops=stops,
                normalized_field=normalized_field,
                seed=seed,
            )

        if normalized_field or normalized_pupil:
            grid = self._denormalize_grid_from_rays(
                grid=grid,
                rayfunction_stops=stops.rayfunction_stops,
                pupil_fit=stops.pupil_fit,
                normalized_field=normalized_field,
                normalized_pupil=normalized_pupil,
            )

        shape = na.broadcast_shapes(self.shape, grid.shape)
        grid_centered = grid.broadcast_to(shape).cell_centers(
            axis=(axis_wavelength,) + axis_field + axis_pupil,
            random=True,
            seed=seed,
        )

        area = grid.cell_area(
            axis_wavelength=axis_wavelength,
            axis_field=axis_field,
            axis_pupil=axis_pupil,
        )

        flux = radiance * area

        return self.rayfunction(
            intensity=flux,
            wavelength=grid_centered.wavelength,
            field=grid_centered.field,
            pupil=grid_centered.pupil,
            normalized_field=False,
            normalized_pupil=False,
        )

    def _rayfunction_from_vertices_polar(
        self,
        radiance: na.AbstractScalar,
        grid: optika.vectors.ObjectVectorArray,
        axis_wavelength: str,
        axis_field: tuple[str, str],
        axis_pupil: tuple[str, str],
        stops: _SolvedStops,
        normalized_field: bool,
        seed: None | int,
    ) -> optika.rays.RayFunctionArray:
        """
        :meth:`_rayfunction_from_vertices` for a normalized pupil in polar
        coordinates.

        A polar pupil cell is an arc of the ring rather than the
        quadrilateral of its four corners, so the corners cannot be made
        physical first and the rays read off them afterwards.  The rays are
        instead drawn in normalized coordinates and made physical one by one,
        as :meth:`area_effective` draws them, and the area of each pupil cell
        is integrated around the ring at the field position of its own ray.
        The stops are solved once by :meth:`_solve_stops`, at the wavelength
        drawn in each wavelength cell, which every ray of the cell takes.

        Parameters
        ----------
        radiance
            The spectral radiance of each cell.
        grid
            The vertices of the wavelength, field, and pupil grids, the pupil
            normalized.
        axis_wavelength
            The logical axis corresponding to changing wavelength.
        axis_field
            The two logical axes corresponding to changing field positions.
        axis_pupil
            The two logical axes corresponding to changing pupil positions.
        stops
            The stops solved by :meth:`_solve_stops` for the wavelength grid
            of `grid`, and the wavelength drawn in each of its cells.
        normalized_field
            Whether the field of `grid` is normalized.
        seed
            The seed of the random position of each ray within its field and
            pupil cells.
        """
        _, seed_field, seed_pupil = _seeds_polar(seed)

        # the width of each wavelength cell, and the wavelength drawn in it
        area_wavelength = grid.wavelength.volume_cell(axis_wavelength)
        wavelength = stops.wavelength
        rayfunction_stops = stops.rayfunction_stops
        pupil_fit = stops.pupil_fit

        # the field vertices at the wavelength of each ray, made physical
        field = grid.field
        if axis_wavelength in field.shape:
            field = field.cell_centers(axis=axis_wavelength)
        field = field.broadcast_to(
            na.broadcast_shapes(self.shape, na.shape(wavelength), field.shape),
        )
        if normalized_field:
            field = self._denormalize_grid_from_rays(
                grid=optika.vectors.ObjectVectorArray(
                    wavelength=wavelength,
                    field=field,
                    pupil=grid.pupil,
                ),
                rayfunction_stops=rayfunction_stops,
                pupil_fit=pupil_fit,
                normalized_field=True,
                normalized_pupil=False,
            ).field

        # the extent of each field cell, as `ObjectVectorArray.cell_area`
        # reads it, and a field position drawn in it
        if na.unit_normalized(field).is_equivalent(u.deg):
            area_field = optika.direction(field).solid_angle_cell(axis_field)
        else:
            area_field = field.volume_cell(axis_field)
        area_field = np.abs(area_field)
        field = field.cell_centers(axis=axis_field, random=True, seed=seed_field)

        # the pupil vertices, still normalized, at the field of each ray
        pupil = grid.pupil
        for axis in (axis_wavelength,) + axis_field:
            if axis in pupil.shape:
                pupil = pupil.cell_centers(axis=axis)
        pupil = pupil.broadcast_to(
            na.broadcast_shapes(
                self.shape,
                na.shape(wavelength),
                na.shape(field),
                pupil.shape,
            ),
        )

        # the area of each pupil cell in the entrance pupil of its own ray,
        # and a pupil position drawn in it
        area_pupil = self._area_pupil_cells(
            wavelength=wavelength,
            field=field,
            pupil=pupil,
            axis_pupil=axis_pupil,
            rayfunction_stops=rayfunction_stops,
            pupil_fit=pupil_fit,
            normalized_pupil=True,
        )
        pupil = pupil.cell_centers(axis=axis_pupil, random=True, seed=seed_pupil)
        pupil = self._denormalize_grid_from_rays(
            grid=optika.vectors.ObjectVectorArray(
                wavelength=wavelength,
                field=field,
                pupil=pupil,
            ),
            rayfunction_stops=rayfunction_stops,
            pupil_fit=pupil_fit,
            normalized_field=False,
            normalized_pupil=True,
        ).pupil

        flux = radiance * area_wavelength * area_field * area_pupil

        return self.rayfunction(
            intensity=flux,
            wavelength=wavelength,
            field=field,
            pupil=pupil,
            normalized_field=False,
            normalized_pupil=False,
        )

    def image(
        self,
        scene: na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar],
        *,
        axis_wavelength: None | str = None,
        axis_field: None | tuple[str, str] = None,
        integrate: bool = True,
        noise: bool = True,
        pupil: None | na.AbstractCartesian2dVectorArray = None,
        axis_pupil: None | tuple[str, str] = None,
        seed: None | int = None,
        chunk_size: None | int | collections.abc.Mapping[str, None | int] = None,
    ) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:
        """
        Forward model of the optical system.
        Maps the given spectral radiance of a scene to detector counts.

        Every ray of the wavelength, field, and pupil grids is traced at once,
        so the memory taken grows with the number of cells in all three.
        Setting `chunk_size` traces them a few cells at a time instead, so that
        a scene can be sampled with more rays than fit in memory at once.

        Parameters
        ----------
        scene
            The spectral radiance of the scene as a function of wavelength
            and field position.
            The inputs must be cell vertices.
        axis_wavelength
            The logical axis of `scene` corresponding to changing wavelength coordinate.
            If :obj:`None`,
            ``set(scene.inputs.wavelength.shape) - set(self.shape)``,
            should have only one element.
        axis_field
            The two logical axes of `scene` corresponding to changing field coordinate.
            If :obj:`None`,
            ``set(scene.inputs.position.shape) - set(self.shape) - {axis_wavelength}``,
            should have exactly two elements.
        integrate
            Whether to integrate the wavelength axis.
            Real images usually have the wavelength axis integrated since they use
            a black/white sensor, but it can be useful to leave the wavelengths
            separate for introspective purposes.
        noise
            Whether to add noise to the result.
        pupil
            The vertices of the pupil grid in either normalized or physical
            coordinates.
            If :obj:`None` (the default), the pupil grid will only have one cell.
        axis_pupil
            The two logical axes of `pupil` corresponding to changing pupil coordinate.
            If :obj:`None`,
            ``set(pupil.shape) - set(self.shape) - {axis_wavelength,} - set(axis_field)``,
            should have exactly two elements.
            If `pupil` is :obj:`None`, this parameter is ignored.
        seed
            The seed of the draw which places a ray at a random position inside
            each cell of the wavelength, field, and pupil grids, or :obj:`None`
            to draw different positions every time.
            The noise is not seeded.
        chunk_size
            The number of cells to trace at once along some of the axes of the
            wavelength, field, and pupil grids.
            An integer is the number of wavelength bins of `scene` in each
            chunk, as in :meth:`optika.systems.LinearSystem.image`.
            A dictionary maps any of `axis_wavelength`, `axis_field`, and
            `axis_pupil` to the number of cells along it in each chunk, and
            :obj:`None` leaves that axis whole, so that, for example,
            ``{"field_x": 10}`` traces ten columns of the field at a time.
            If :obj:`None` (the default), the whole scene is traced at once.

            Within each wavelength chunk, the photons collected on the sensor
            from every chunk of the field and pupil are summed before the
            sensor converts them to electrons, so the shot, Fano, and
            charge-diffusion noise are drawn once from the sum, as they are
            without chunking.
            As in :meth:`optika.systems.LinearSystem.image`, the electrons are
            then summed over the wavelength chunks (or joined along
            `axis_wavelength` if `integrate` is :obj:`False`) and the read
            noise is added once, to the sum.

            Each chunk draws the positions of its rays from its own seed,
            derived from `seed`, so a seeded image is reproducible for a
            given `chunk_size`, but chunking it differently draws other
            positions, which differ from the unchunked image by the sampling
            noise of the grid.
            A chunk which covers the whole grid draws the same positions as
            no chunking at all.

            The stops, and the fit of the entrance pupil to the field, are
            solved for each wavelength chunk on its own.
            A fit which is singular at any of the wavelengths it is solved at
            falls back to the pupil shared by every field point at all of them
            (see :doc:`/stop_finding`), so if the fit is singular at some
            wavelengths and not others, an image chunked along
            `axis_wavelength` can fall back in some chunks only, where the
            unchunked image falls back at every wavelength.
        """

        scene = scene.explicit

        wavelength = scene.inputs.wavelength
        field = scene.inputs.position

        if pupil is None:
            axis_pupil = ("_pupil_x", "_pupil_y")
            pupil = na.Cartesian2dVectorLinearSpace(
                start=-1,
                stop=1,
                axis=na.Cartesian2dVectorArray(*axis_pupil),
                num=2,
            )

        unit_field = na.unit_normalized(field)
        unit_pupil = na.unit_normalized(pupil)

        normalized_field = unit_field.is_equivalent(u.dimensionless_unscaled)
        normalized_pupil = unit_pupil.is_equivalent(u.dimensionless_unscaled)

        axis_wavelength = self._normalize_axis_wavelength(
            axis_wavelength=axis_wavelength,
            wavelength=wavelength,
        )
        if len(axis_wavelength) != 1:  # pragma: nocover
            raise ValueError(
                "`scene` must vary along exactly one wavelength axis, "
                f"got {axis_wavelength} as possibilities."
            )
        axis_field = self._normalize_axis_field(
            axis_field=axis_field,
            axis_wavelength=axis_wavelength,
            field=field,
        )
        axis_pupil = self._normalize_axis_pupil(
            axis_pupil=axis_pupil,
            axis_field=axis_field,
            axis_wavelength=axis_wavelength,
            pupil=pupil,
        )
        (axis_wavelength,) = axis_wavelength

        chunk_size = _normalize_chunk_size(
            chunk_size=chunk_size,
            axis_wavelength=axis_wavelength,
            axes=(axis_wavelength,) + axis_field + axis_pupil,
        )

        return self._image_chunked(
            radiance=scene.outputs,
            wavelength=wavelength,
            field=field,
            pupil=pupil,
            axis_wavelength=axis_wavelength,
            axis_field=axis_field,
            axis_pupil=axis_pupil,
            normalized_field=normalized_field,
            normalized_pupil=normalized_pupil,
            integrate=integrate,
            noise=noise,
            seed=seed,
            chunk_size=chunk_size,
        )

    def _image_chunked(
        self,
        radiance: na.AbstractScalar,
        wavelength: na.AbstractScalar,
        field: na.AbstractCartesian2dVectorArray,
        pupil: na.AbstractCartesian2dVectorArray,
        axis_wavelength: str,
        axis_field: tuple[str, str],
        axis_pupil: tuple[str, str],
        normalized_field: bool,
        normalized_pupil: bool,
        integrate: bool,
        noise: bool,
        seed: None | int,
        chunk_size: dict[str, int],
    ) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:
        """
        Image the cells of the wavelength, field, and pupil grids `chunk_size`
        at a time, or all at once if `chunk_size` is empty.

        Every call to :meth:`image` comes through here, so that the chunks are
        read out the same way whether there is one of them or many.
        See :meth:`image` for the meaning of each parameter.
        """
        sensor = self.sensor
        axis = (axis_wavelength,) + axis_field + axis_pupil

        # the number of vertices along each axis of the grids
        shape = na.broadcast_shapes(
            na.shape(wavelength),
            na.shape(field),
            na.shape(pupil),
        )

        _check_cells(
            a=radiance,
            shape=shape,
            axes=axis,
            name="The radiance of `scene`",
        )

        # the chunks of wavelength bins, each exposed on its own, and the
        # chunks of every other axis, whose photons are summed within a
        # wavelength chunk before it is exposed
        chunks_wavelength = _chunks(
            shape[axis_wavelength] - 1,
            chunk_size.get(axis_wavelength),
        )
        chunks_other = list(
            itertools.product(
                *[
                    [{a: chunk} for chunk in _chunks(shape[a] - 1, chunk_size[a])]
                    for a in chunk_size
                    if a != axis_wavelength
                ]
            )
        )

        # a single chunk draws its rays from `seed` itself, so that it gives
        # the same image as no chunking at all
        num_other = len(chunks_other)
        num_chunks = len(chunks_wavelength) * num_other
        if num_chunks == 1 or seed is None:
            seeds = [seed] * num_chunks
        else:
            seeds = np.random.SeedSequence(seed).generate_state(num_chunks)
            seeds = [int(s) for s in seeds]

        electrons_total = None
        results = []

        for i, chunk_wavelength in enumerate(chunks_wavelength):

            item_wavelength = {axis_wavelength: chunk_wavelength}
            seeds_wavelength = seeds[i * num_other : (i + 1) * num_other]

            # the stops depend only on the wavelength, so they are solved once
            # for every chunk of the field and pupil within this one, at the
            # wavelengths drawn from the seed of its first chunk
            stops = self._solve_stops(
                wavelength=_chunk(wavelength, item_wavelength),
                axis_wavelength=axis_wavelength,
                normalized_field=normalized_field,
                normalized_pupil=normalized_pupil,
                seed=seeds_wavelength[0],
            )

            photons = None
            moment = None

            for chunk_other, seed_chunk in zip(chunks_other, seeds_wavelength):

                item = item_wavelength | {
                    a: c for chunk in chunk_other for a, c in chunk.items()
                }

                rayfunction = self._rayfunction_from_vertices(
                    radiance=_chunk(radiance, item, cells=True),
                    wavelength=_chunk(wavelength, item),
                    field=_chunk(field, item),
                    pupil=_chunk(pupil, item),
                    axis_wavelength=axis_wavelength,
                    axis_field=axis_field,
                    axis_pupil=axis_pupil,
                    stops=stops,
                    normalized_field=normalized_field,
                    normalized_pupil=normalized_pupil,
                    seed=seed_chunk,
                )

                image, direction = sensor.collect(
                    rays=rayfunction.outputs,
                    wavelength=_chunk(wavelength, item),
                    axis=axis,
                )

                # the rays of this chunk are released before those of the
                # next one are traced, so that only one chunk is held at a time
                del rayfunction

                # the photons of each chunk are summed, and the refracted
                # cosine, a mean weighted by the photons, through its moment
                if photons is None:
                    photons = image.outputs
                    moment = image.outputs * direction
                else:
                    photons = photons + image.outputs
                    moment = moment + image.outputs * direction

            if len(chunks_other) > 1:
                nonempty = photons > 0
                with np.errstate(invalid="ignore", divide="ignore"):
                    direction = np.where(nonempty, moment / photons, 1)
                image = na.FunctionArray(
                    inputs=na.SpectralPositionalVectorArray(
                        wavelength=_chunk(wavelength, item_wavelength),
                        position=image.inputs.position,
                    ),
                    outputs=photons,
                )

            # the read noise is left out here and added once below, to the sum
            # of every chunk, since the sensor is read out only once
            result = sensor.expose(
                image,
                direction=direction,
                axis_wavelength=axis_wavelength,
                noise=noise,
                integrate=False,
            )

            if not integrate:
                results.append(result)
                continue

            electrons = result.outputs.sum(axis_wavelength)
            if electrons_total is None:
                electrons_total = electrons
            else:
                electrons_total = electrons_total + electrons

        if not integrate and len(results) == 1:
            (result,) = results
            return result

        inputs = na.SpectralPositionalVectorArray(
            wavelength=wavelength,
            position=result.inputs.position,
        )

        if integrate:
            return na.FunctionArray(
                inputs=_collapse_wavelength(inputs, axis_wavelength),
                outputs=sensor.readout(electrons_total, noise),
            )

        return na.FunctionArray(
            inputs=inputs,
            outputs=na.concatenate(
                arrays=[r.outputs for r in results],
                axis=axis_wavelength,
            ),
        )

    def backproject(
        self,
        image: na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar],
        coordinates: na.SpectralPositionalVectorArray,
        *,
        axis_wavelength: None | str = None,
        axis_field: None | tuple[str, str] = None,
        integrate: bool = True,
        **kwargs: Any,
    ) -> na.FunctionArray[na.SpectralPositionalVectorArray, na.AbstractScalar]:
        """
        Not implemented: a ray-traced :class:`SequentialSystem` is not a linear
        operator, so it has no transpose. Build a
        :class:`~optika.systems.LinearSystem` (for example with
        :meth:`linearize`) to backproject.
        """
        raise NotImplementedError(  # pragma: nocover
            "`SequentialSystem` does not support backprojection; "
            "use a `LinearSystem` instead."
        )

    def distortion(
        self,
        wavelength: None | u.Quantity | na.AbstractScalar = None,
        field: None | na.AbstractCartesian2dVectorArray = None,
        pupil: None | na.AbstractCartesian2dVectorArray = None,
        normalized_field: bool = True,
        normalized_pupil: bool = True,
        degree: int = 2,
        seed_field: None | int = 0,
        seed_pupil: None | int = 0,
    ) -> optika.distortion.PolynomialDistortionModel:
        """
        Fit a polynomial distortion model to the rays traced through this
        system.

        The components of `field` and `pupil` are interpreted as the vertices
        of a grid of cells, and one ray is traced per cell at a point drawn
        uniformly inside it, which is how :meth:`vignetting`,
        :meth:`area_effective`, and :meth:`linearize` trace as well.  Handed
        the same grids, degree, and seeds, :meth:`linearize` returns this very
        model as its :attr:`~optika.systems.LinearSystem.distortion`.

        As in :meth:`vignetting`, the field stop and the sensor are left open
        while the rays are traced, and the model is fit over the field cells
        whose centers lie inside the field of view and whose light lands on
        the sensor.

        Parameters
        ----------
        wavelength
            The wavelengths at which to sample the system.
            If :obj:`None` (the default), ``self.grid_input.wavelength``
            will be used.
        field
            The **vertices** of the field grid, in either normalized or
            physical units.  One ray is traced per cell, at a point drawn
            uniformly inside it.
            If :obj:`None` (the default), :math:`12 \\times 12` vertices
            spanning the normalized field, so :math:`11 \\times 11` cells.
        pupil
            The **vertices** of the pupil grid, in either normalized or
            physical units.  One ray is traced per cell, at a point drawn
            uniformly inside it, and the sensor position of each field cell
            is the mean over them.
            If :obj:`None` (the default), :math:`12 \\times 12` vertices
            spanning the normalized pupil, so :math:`11 \\times 11` cells.

            Both grids are the ones :meth:`area_effective` uses when given
            none, so passing these defaults back describes the same grid as
            leaving them out.
        normalized_field
            A boolean flag indicating whether the `field` parameter is given
            in normalized or physical units.
        normalized_pupil
            A boolean flag indicating whether the `pupil` parameter is given
            in normalized or physical units.
        degree
            The degree of the polynomial distortion model.
        seed_field
            The seed of the draw which places a field position inside each
            field cell, as described above, or :obj:`None` to take the center
            of each cell instead.
            Zero by default, so that fitting the same system twice gives the
            same model, and so that this method and :meth:`linearize` agree
            when neither is given a seed.  Any other integer gives a
            different fixed sample, and the spread of the model over several
            of them is its spread over the sampling.

            The centers lay the measurements out on a regular grid, which is
            the clearer way to show the model.  Whether the light of a cell
            lands on the sensor is decided at the field position drawn in it,
            so only at the centers is the edge of the sensor drawn as the
            cells it covers, as the edge of the field stop always is.
        seed_pupil
            The seed of the draw which places a pupil position inside each
            pupil cell, drawn afresh at every field position, or :obj:`None`
            to take the center of each cell instead.
            Zero by default, for the same reasons as `seed_field`.  The two
            seeds drive separate streams, so either can be changed while the
            samples of the other grid stay where they were, and the same
            integer handed to both still draws the two grids independently.

            The centers are the same pupil positions at every field
            position, so where the edge of an aperture falls between two of
            them is decided once for a whole row of the field rather than
            averaged over it, and the model comes out in bands.

        Raises
        ------
        ValueError
            If the wavelength grid does not vary along a single logical axis,
            or if fewer than ``degree + 1`` of its wavelengths bring any of
            the sampled field positions onto the sensor.
        """
        sampling = self._sample(
            wavelength=wavelength,
            field=field,
            pupil=pupil,
            normalized_field=normalized_field,
            normalized_pupil=normalized_pupil,
            seed_field=seed_field,
            seed_pupil=seed_pupil,
            # this fit reads where the rays landed and which of them were
            # vignetted, never what they carry, so the efficiency of each
            # surface is not computed
            efficiency=False,
        )

        return self._fit_distortion(
            rays=sampling.rays,
            coordinates_scene=sampling.coordinates_scene,
            where=sampling.where,
            axis_wavelength=sampling.axis_wavelength,
            axis_field=sampling.axis_field,
            axis_pupil=sampling.axis_pupil,
            degree=degree,
        )

    def vignetting(
        self,
        wavelength: None | u.Quantity | na.AbstractScalar = None,
        field: None | na.AbstractCartesian2dVectorArray = None,
        pupil: None | na.AbstractCartesian2dVectorArray = None,
        normalized_field: bool = True,
        normalized_pupil: bool = True,
        degree: int = 2,
        seed_field: None | int = 0,
        seed_pupil: None | int = 0,
    ) -> optika.radiometry.PolynomialVignettingModel:
        """
        Fit a polynomial vignetting model to the rays traced through this
        system.

        The relative illumination at each scene coordinate is estimated from
        the unvignetted area of that field position's entrance pupil,
        normalized so that its average over the field of view is unity.

        The field stop and the sensor are left open while the rays are
        traced.  Both sit at or near an image of the object, where each cuts
        across the field in a step which no polynomial can follow, and a
        field position drawn inside that step would otherwise be fit with
        whatever part of its beam got through, depending on where in its cell
        it happened to fall.  With both open, the illumination is the
        vignetting by the rest of the system, which is smooth.  The model is
        fit over the field cells whose centers lie inside the half-light
        outline of the field of view, :meth:`field_stop_polygon`, and whose
        light lands on the sensor, and it is normalized over every field
        position inside that outline,
        whether or not its light lands on the sensor, so that every
        wavelength is normalized over the same part of the field.  The
        field stop is applied on its own by :meth:`linearize`, as that
        polygon, and the edge of the sensor by the pixels the light lands on.
        The plots of the model draw the cells it was fit over, so they stop
        at both edges.

        Carrying the size of the pupil, rather than the bare fraction of it
        which survives, is what lets this model and :meth:`area_effective` be
        multiplied together; see the latter for why.

        The components of `field` and `pupil` are interpreted as the vertices
        of a grid of cells, and one ray is traced per cell at a point drawn
        uniformly inside it, which is how :meth:`area_effective` and
        :meth:`linearize` trace as well.  Handed the same grids, degree, and
        seeds, :meth:`linearize` returns this very model as its
        :attr:`~optika.systems.LinearSystem.vignetting`.

        Parameters
        ----------
        wavelength
            The wavelengths at which to sample the system.
            If :obj:`None` (the default), ``self.grid_input.wavelength``
            will be used.
        field
            The **vertices** of the field grid, in either normalized or
            physical units.  One ray is traced per cell, at a point drawn
            uniformly inside it.
            If :obj:`None` (the default), :math:`12 \\times 12` vertices
            spanning the normalized field, so :math:`11 \\times 11` cells.
        pupil
            The **vertices** of the pupil grid, in either normalized or
            physical units.  The area of each pupil cell is computed from these
            vertices and summed over the unvignetted cells, and one ray is
            traced per cell, at a point drawn uniformly inside it.
            If :obj:`None` (the default), :math:`12 \\times 12` vertices
            spanning the normalized pupil, so :math:`11 \\times 11` cells.

            Both grids are the ones :meth:`area_effective` uses when given
            none, so passing these defaults back describes the same grid as
            leaving them out.
        normalized_field
            A boolean flag indicating whether the `field` parameter is given
            in normalized or physical units.
        normalized_pupil
            A boolean flag indicating whether the `pupil` parameter is given
            in normalized or physical units.
        degree
            The degree of the polynomial vignetting model.
        seed_field
            The seed of the draw which places a field position inside each
            field cell, as described above, or :obj:`None` to take the center
            of each cell instead.
            Zero by default, so that fitting the same system twice gives the
            same model, and so that this method and :meth:`linearize` agree
            when neither is given a seed.  Any other integer gives a
            different fixed sample, and the spread of the model over several
            of them is its spread over the sampling.

            A cell counts toward the average over the field of view if its
            field position lies inside the field stop, which one drawn at
            random does with a probability equal to the fraction of the cell
            inside it, so the average carries none of the bias a fixed rule
            has wherever the edge of the field crosses a cell.
            The centers lay the measurements out on a regular grid, which is
            the clearer way to show the model.  Whether the light of a cell
            lands on the sensor is decided at the field position drawn in it,
            so only at the centers is the edge of the sensor drawn as the
            cells it covers, as the edge of the field stop always is.
        seed_pupil
            The seed of the draw which places a pupil position inside each
            pupil cell, drawn afresh at every field position, or :obj:`None`
            to take the center of each cell instead.
            Zero by default, for the same reasons as `seed_field`.  The two
            seeds drive separate streams, so either can be changed while the
            samples of the other grid stay where they were, and the same
            integer handed to both still draws the two grids independently.

            The centers are the same pupil positions at every field
            position, so where the edge of an aperture falls between two of
            them is decided once for a whole row of the field rather than
            averaged over it, and the model comes out in bands.

        Raises
        ------
        ValueError
            If the wavelength grid does not vary along a single logical axis,
            or if fewer than ``degree + 1`` of its wavelengths bring any of
            the sampled field positions onto the sensor.
        """
        sampling = self._sample(
            wavelength=wavelength,
            field=field,
            pupil=pupil,
            normalized_field=normalized_field,
            normalized_pupil=normalized_pupil,
            seed_field=seed_field,
            seed_pupil=seed_pupil,
            # this fit reads the geometry of the rays and which of them were
            # vignetted, never what they carry, so the efficiency of each
            # surface is not computed
            efficiency=False,
        )

        return self._fit_vignetting(
            rays=sampling.rays,
            area=sampling.area,
            coordinates_scene=sampling.coordinates_scene,
            where=sampling.where,
            inside=sampling.inside,
            axis_wavelength=sampling.axis_wavelength,
            axis_field=sampling.axis_field,
            axis_pupil=sampling.axis_pupil,
            degree=degree,
        )

    def _fit_distortion(
        self,
        rays: optika.rays.RayFunctionArray,
        coordinates_scene: na.AbstractSpectralPositionalVectorArray,
        where: na.AbstractScalar,
        axis_wavelength: tuple[str, ...],
        axis_field: tuple[str, str],
        axis_pupil: tuple[str, str],
        degree: int,
    ) -> optika.distortion.PolynomialDistortionModel:
        """
        Fit a polynomial distortion model to rays which have already been traced.

        Separated from :meth:`distortion` so that a caller needing both models,
        such as :meth:`linearize`, can trace once and fit twice.

        Parameters
        ----------
        rays
            The traced rays, from :meth:`_rayfunction_stratified`.
        coordinates_scene
            The cells the rays were drawn from, from
            :meth:`_coordinates_scene_from_rays`.
        where
            The field cells the model is fit over, from :meth:`_where_fit`.
        axis_wavelength
            The normalized wavelength axis of `rays`.
        axis_field
            The normalized field axes of `rays`.
        axis_pupil
            The normalized pupil axes of `rays`.
        degree
            The degree of the polynomial model.
        """
        self._check_axis_wavelength(axis_wavelength)
        (axis_wavelength,) = axis_wavelength
        self._check_lit_wavelengths(
            lit=where,
            wavelength=rays.inputs.wavelength,
            axis_wavelength=axis_wavelength,
            axis_field=axis_field,
            degree=degree,
        )

        coordinates_sample = na.SpectralPositionalVectorArray(
            wavelength=rays.inputs.wavelength,
            position=rays.inputs.field,
        )

        unvignetted = rays.outputs.unvignetted

        # average only the unvignetted rays, falling back to all of the rays
        # for field points excluded from the fit so that the mean is never
        # empty. The sensor-plane positions are expressed in pixel coordinates,
        # so the fitted distortion maps the scene onto the pixel grid.
        coordinates_sensor = np.mean(
            self.sensor.pixels(rays.outputs.position.xy),
            axis=axis_pupil,
            where=unvignetted | ~where,
        )

        return optika.distortion.PolynomialDistortionModel(
            coordinates_scene=coordinates_scene,
            coordinates_sample=coordinates_sample,
            coordinates_sensor=coordinates_sensor,
            axis_wavelength=axis_wavelength,
            axis_field=axis_field,
            degree=degree,
            where=where,
        )

    @staticmethod
    def _check_axis_wavelength(axis_wavelength: tuple[str, ...]) -> None:
        """
        Check that the wavelength grid varies along exactly one logical axis.

        Every model built by sampling this system is a function of a single
        wavelength.  The public methods check this before they solve for the
        stops, which is the expensive half of the work they would otherwise
        throw away, and the fits check it again, since each can be handed
        rays on its own.

        Parameters
        ----------
        axis_wavelength
            The normalized wavelength axis.

        Raises
        ------
        ValueError
            If `axis_wavelength` does not have exactly one element.
        """
        if len(axis_wavelength) != 1:
            raise ValueError(
                "Sampling this system requires that the wavelength grid vary "
                f"along exactly one logical axis, got {axis_wavelength}"
            )

    def _on_sensor(
        self,
        rays: optika.rays.RayFunctionArray,
        axis_pupil: tuple[str, str],
    ) -> na.AbstractScalar:
        """
        The field positions whose light lands on the sensor.

        :meth:`_rayfunction_stratified` leaves the field stop and the sensor
        open, so neither cuts the rays here.  A field position is on the
        sensor if any of its rays gets through the rest of the system and the
        point its light lands on, averaged over those rays, falls on the
        pixels.  That is a test of one point, so a field position whose beam
        straddles the edge of the sensor is on it or not as a whole rather
        than by the part of the beam which happens to land on it.  It is a
        test of the pixels rather than of
        :attr:`~optika.sensors.AbstractImagingSensor.aperture`, which passes
        every point once :attr:`~optika.sensors.AbstractImagingSensor.clip_rays`
        is off.

        A field position whose light misses the sensor is never fit, see
        :meth:`_where_fit`.  It is seen by no pixel, and on its way past the
        sensor its light can be cut by an aperture which none of the light
        landing on the sensor reaches, so the vignetting there need not
        continue the vignetting on the sensor.  On ESIS the edge of the
        filter in front of the detector does this, and fitting those field
        positions doubles the residual of the vignetting model at the
        wavelength whose image runs off the detector, and raises it at the
        others, which share the fit.

        Parameters
        ----------
        rays
            The traced rays, in the coordinates of the sensor.
        axis_pupil
            The logical axes of the pupil grid.
        """
        unvignetted = rays.outputs.unvignetted
        lit = unvignetted.any(axis_pupil)
        position = np.mean(
            rays.outputs.position,
            axis=axis_pupil,
            where=unvignetted | ~lit,
        )
        return lit & self._on_pixels(position.xy)

    def _on_pixels(
        self,
        position: na.AbstractCartesian2dVectorArray,
    ) -> na.AbstractScalar:
        """
        Whether the given points fall on the pixels of the sensor.

        This is the test :meth:`_on_sensor` makes of the point a field
        position's light lands on, and :meth:`radius_spot` of the centroid of
        a spot. A point which is NaN is on no pixel.

        Parameters
        ----------
        position
            The points, in the coordinates of the sensor.
        """
        pixel = self.sensor.pixels(position)
        num = self.sensor.num_pixel * u.pix
        inside_x = (0 * u.pix <= pixel.x) & (pixel.x <= num.x)
        inside_y = (0 * u.pix <= pixel.y) & (pixel.y <= num.y)
        return inside_x & inside_y

    @staticmethod
    def _where_fit(
        on_sensor: na.AbstractScalar,
        coordinates_scene: na.AbstractSpectralPositionalVectorArray,
        field_of_view: optika.apertures.AbstractAperture,
        axis_field: tuple[str, str],
    ) -> na.AbstractScalar:
        """
        The field cells a model fit to a stratified trace is fit over: those
        whose light lands on the sensor, see :meth:`_on_sensor`, and whose
        centers lie inside the field of view.

        The field stop is open while the rays are traced, so the model would
        run on smoothly past the edge of the field of view, but the system
        never sees those field positions, and the linear system blocks them
        before it reads the model.  On ESIS, leaving them out of the fit
        leaves its residual inside the field of view where it was, and it
        means the cells a model was fit over are the cells worth drawing, so
        the plots of the model stop at the edge of the field of view by
        drawing only the cells it was fit over.
        The test is of the center of each cell rather than of the point its
        rays were drawn from, so that which cells are drawn does not depend
        on where inside them those points happened to fall.  The field stop
        is open, so a cell whose center lies inside it but whose rays were
        drawn from just outside it is measured as well as any other.

        Where no lit cell has its center inside the field of view, every lit
        cell is taken instead, as :meth:`_inside` does, see there.

        Parameters
        ----------
        on_sensor
            The field positions whose light lands on the sensor, from
            :meth:`_on_sensor`.
        coordinates_scene
            The cells the rays were drawn from, from
            :meth:`_coordinates_scene_from_rays`.
        field_of_view
            The half-light outline of the field of view, from
            :meth:`_field_stop_polygon_from_rays`.
        axis_field
            The logical axes of the field grid.
        """
        field_stop = optika.radiometry.ApertureFieldStopModel(aperture=field_of_view)
        center = coordinates_scene.cell_centers(axis_field)
        inside = on_sensor & field_stop(center)
        return np.where(inside.any(axis_field), inside, on_sensor)

    @staticmethod
    def _inside(
        rays: optika.rays.RayFunctionArray,
        on_sensor: na.AbstractScalar,
        field_of_view: optika.apertures.AbstractAperture,
        axis_pupil: tuple[str, str],
        axis_field: tuple[str, str],
    ) -> na.AbstractScalar:
        """
        The field positions inside the field of view which pass any light,
        which the vignetting model is normalized over and the effective area
        averaged over.

        Whether their light lands on the sensor does not matter here, though
        it decides which of them are fit, see :meth:`_where_fit`.  A
        spectrograph can image part of its field of view off the edge of the
        sensor at some wavelengths and not at others, and normalizing each
        wavelength over only the field positions it puts on the sensor
        normalizes them over different parts of the field.  Where the
        vignetting varies across the field, that shifts one wavelength's
        illumination against the others', and a model which is a polynomial in
        wavelength cannot follow the step.  On ESIS, whose image runs off the
        detector at the shortest of its three wavelengths, the step was 2.9%
        and it doubled the residual of the linear fit at every wavelength.

        Where no such field position falls inside the field of view, every
        field position whose light lands on the sensor is taken instead, see
        :meth:`_on_sensor`, the set :meth:`_where_fit` falls back to as well.
        A field stop far from focus has a field of view much smaller than the
        blur of light around it, which the normalized field spans, and a
        coarse grid can miss it altogether.  The linear system
        multiplies the two models together, and any set of field positions
        the two share divides out of that product, so it stays right; only
        the reading of the effective area as an average over the field of
        view lapses, and only for a grid too coarse to support it.  Light
        which passes neither the field stop nor reaches the sensor is never
        counted, so a grid which samples none of the field has no effective
        area.

        Parameters
        ----------
        rays
            The traced rays, from :meth:`_rayfunction_stratified`, whose
            field stop and sensor were left open.
        on_sensor
            The field positions whose light lands on the sensor, from
            :meth:`_on_sensor`, taken where none falls inside the field of
            view.
        field_of_view
            The half-light outline of the field of view, from
            :meth:`_field_stop_polygon_from_rays`.
        axis_pupil
            The logical axes of the pupil grid.
        axis_field
            The logical axes of the field grid.
        """
        field_stop = optika.radiometry.ApertureFieldStopModel(aperture=field_of_view)
        sample = na.SpectralPositionalVectorArray(
            wavelength=rays.inputs.wavelength,
            position=rays.inputs.field,
        )
        passes = rays.outputs.unvignetted.any(axis_pupil)
        inside = passes & field_stop(sample)
        return np.where(inside.any(axis_field), inside, on_sensor)

    @staticmethod
    def _check_lit_wavelengths(
        lit: na.AbstractScalar,
        wavelength: na.AbstractScalar,
        axis_wavelength: str,
        axis_field: tuple[str, str],
        degree: int,
    ) -> None:
        """
        Check that enough wavelengths admit light to fit a polynomial of the
        given degree in wavelength.

        The distortion and vignetting models are polynomials in wavelength
        and field position, fit only to the field positions which admit
        light.  A polynomial of degree :math:`n` in wavelength needs light at
        :math:`n + 1` wavelengths.  Given fewer, the fit does not fail: it
        returns an arbitrarily large extrapolation, at the wavelengths which
        have light as well as at the ones which do not.  Given enough, a
        wavelength without light is harmless, since the others determine the
        polynomial and the effective area there is zero.

        Checked separately along every other axis, such as the channels of an
        instrument, since each is fit on its own, and for every sample of a
        system with uncertain parameters.

        Parameters
        ----------
        lit
            The field positions the models are fit over, from
            :meth:`_where_fit`.
        wavelength
            The wavelengths of the traced rays.
        axis_wavelength
            The logical axis of changing wavelength.
        axis_field
            The logical axes of the field grid.
        degree
            The degree of the polynomial to be fit.

        Raises
        ------
        ValueError
            If the wavelength grid has fewer than ``degree + 1`` wavelengths,
            or if fewer than that bring any of the sampled field positions
            onto the sensor, see :meth:`_where_fit`.
        """
        num = na.shape(wavelength).get(axis_wavelength, 1)
        if num <= degree:
            raise ValueError(
                f"Fitting a polynomial of degree {degree} in wavelength needs "
                f"at least {degree + 1} wavelengths, and the wavelength grid "
                f"has {num}.  Sample more wavelengths, or lower the degree."
            )

        # a system whose geometry does not depend on wavelength traces rays
        # which do not vary along it, but each wavelength still counts
        lit = na.broadcast_to(lit, na.shape_broadcasted(lit, wavelength))
        lit = lit.any(axis_field)
        short = lit.sum(axis_wavelength) <= degree

        # the truth value of an uncertain array is not whether any of its
        # samples is true, so the nominal value and the distribution are
        # checked one at a time
        if isinstance(short, na.AbstractUncertainScalarArray):
            short = (short.nominal, short.distribution)
        else:
            short = (short,)

        if any(bool(np.any(s)) for s in short):
            raise ValueError(
                f"Fitting a polynomial of degree {degree} in wavelength needs "
                f"at least {degree + 1} wavelengths which bring some of the "
                "sampled field positions onto the sensor, and fewer do.  "
                "Sample the field more finely, or over the field of view of "
                "every wavelength, choose wavelengths whose light reaches the "
                "sensor, or lower the degree."
            )

    @staticmethod
    def _mean_over_field(
        x: na.AbstractScalar,
        where: na.AbstractScalar,
        axis_field: tuple[str, str],
    ) -> na.AbstractScalar:
        """
        Average a quantity over the field positions inside the field of view.

        :meth:`_fit_vignetting` normalizes its illumination by this and
        :meth:`_fit_area_effective` returns it, and the two have to be the
        same average: :class:`~optika.systems.LinearSystem` multiplies those
        models together, so an average taken over a different set of field
        positions than the other is normalized over would rescale the result
        by the ratio of the two sets.

        Written as a sum over a count rather than as a mean with `where`, so
        that a wavelength which no sampled field position admits comes out as
        zero rather than as the undefined average of an empty set.  That is
        reachable whenever the field is sampled coarsely enough, and a `nan`
        there would carry silently into whatever is built from it.

        Parameters
        ----------
        x
            The quantity to average.
        where
            Which field positions lie inside the field of view.
        axis_field
            The logical axes of the field grid.
        """
        num = where.sum(axis_field)
        return x.sum(axis=axis_field, where=where) / np.where(num > 0, num, 1)

    def _fit_vignetting(
        self,
        rays: optika.rays.RayFunctionArray,
        area: na.AbstractScalar,
        coordinates_scene: na.AbstractSpectralPositionalVectorArray,
        where: na.AbstractScalar,
        inside: na.AbstractScalar,
        axis_wavelength: tuple[str, ...],
        axis_field: tuple[str, str],
        axis_pupil: tuple[str, str],
        degree: int,
    ) -> optika.radiometry.PolynomialVignettingModel:
        """
        Fit a polynomial vignetting model to rays which have already been traced.

        Separated from :meth:`vignetting` so that a caller needing both models,
        such as :meth:`linearize`, can trace once and fit twice.

        Parameters
        ----------
        rays
            The traced rays, from :meth:`_rayfunction_stratified`.
        area
            The area of the pupil cell each ray stands for, from the same.
        coordinates_scene
            The cells the rays were drawn from, from
            :meth:`_coordinates_scene_from_rays`.
        where
            The field cells the model is fit over, from :meth:`_where_fit`.
        inside
            The field positions the illumination is normalized over, from
            :meth:`_inside`.
        axis_wavelength
            The normalized wavelength axis of `rays`.
        axis_field
            The normalized field axes of `rays`.
        axis_pupil
            The normalized pupil axes of `rays`.
        degree
            The degree of the polynomial model.
        """
        self._check_axis_wavelength(axis_wavelength)
        (axis_wavelength,) = axis_wavelength
        self._check_lit_wavelengths(
            lit=where,
            wavelength=rays.inputs.wavelength,
            axis_wavelength=axis_wavelength,
            axis_field=axis_field,
            degree=degree,
        )

        coordinates_sample = na.SpectralPositionalVectorArray(
            wavelength=rays.inputs.wavelength,
            position=rays.inputs.field,
        )

        unvignetted = rays.outputs.unvignetted

        # The illumination is weighted by the size of each field position's
        # pupil, so that this model and `area_effective` multiply together;
        # see the latter.  It is the unvignetted area of the pupil, up to a
        # constant which divides out below.  The area of each cell is
        # integrated around the ring in polar coordinates, by
        # :meth:`_area_pupil_cells`, so the same sum serves both.
        shape = na.shape_broadcasted(area, unvignetted)
        illumination = na.broadcast_to(area, shape).sum(
            axis=axis_pupil,
            where=unvignetted,
        )

        # Normalized over the field positions inside the field of view, the
        # same ones :meth:`_fit_area_effective` averages over.  A wavelength
        # which no sampled field position admits leaves the illumination at
        # zero rather than at `nan`, which the mean of an empty set would
        # give.  The polynomial fit below is a separate matter: it reads
        # nothing at such a wavelength, and is determined there by the
        # others, so long as enough of them admit light, which
        # :meth:`_check_lit_wavelengths` has already checked.
        mean = self._mean_over_field(illumination, inside, axis_field)
        illumination = illumination / np.where(
            mean != 0,
            mean,
            1 * na.unit_normalized(mean),
        )

        return optika.radiometry.PolynomialVignettingModel(
            coordinates_scene=coordinates_scene,
            coordinates_sample=coordinates_sample,
            illumination=illumination,
            axis_wavelength=axis_wavelength,
            axis_field=axis_field,
            degree=degree,
            where=where,
        )

    @property
    def _field_vertices_default(self) -> na.Cartesian2dVectorArray:
        """
        The field grid :meth:`area_effective` and :meth:`linearize` use when
        given none.

        Its components are cell *vertices*, not the points rays are traced
        at, which lie inside the cells these bound.
        """
        return na.Cartesian2dVectorArray(
            x=na.linspace(-1, 1, axis="_field_x", num=12),
            y=na.linspace(-1, 1, axis="_field_y", num=12),
        )

    @property
    def _pupil_vertices_default(self) -> na.Cartesian2dVectorArray:
        """
        The pupil grid :meth:`area_effective` and :meth:`linearize` use when
        given none.

        Its components are cell *vertices*, since the effective area weights
        each ray by the area of its pupil cell.
        """
        return na.Cartesian2dVectorArray(
            x=na.linspace(-1, 1, axis="_pupil_x", num=12),
            y=na.linspace(-1, 1, axis="_pupil_y", num=12),
        )

    def area_effective(
        self,
        wavelength: None | u.Quantity | na.AbstractScalar = None,
        field: None | na.AbstractCartesian2dVectorArray = None,
        pupil: None | na.AbstractCartesian2dVectorArray = None,
        normalized_field: bool = True,
        normalized_pupil: bool = True,
        seed_field: None | int = 0,
        seed_pupil: None | int = 0,
    ) -> optika.radiometry.InterpolatedEffectiveAreaModel:
        """
        Estimate the wavelength-dependent effective area of this system by
        tracing rays through it.

        For each wavelength and field position, rays are traced across the
        pupil and the throughput of each ray (the product of the efficiency of
        every surface it encounters: reflectivity, transmissivity, diffraction
        efficiency, and the absorbance of the sensor) is weighted by the area
        of its pupil cell and summed, giving the effective area at that field
        position. Rays blocked by an aperture are excluded from the sum,
        except by the field stop and the sensor, which are left open as
        :meth:`vignetting` leaves them. The result is then averaged over the
        field positions inside the half-light outline of the field of view,
        whether or not their light lands on the sensor, and returned
        as an :class:`~optika.radiometry.InterpolatedEffectiveAreaModel`,
        which linearly interpolates in wavelength.

        The average is taken over the same field positions that
        :meth:`vignetting` normalizes its illumination over, and that model
        carries the size of each field position's entrance pupil, so that the
        two can be multiplied together to recover the effective area at a
        given field position.  Both halves of that are needed: an average over
        one set of field positions and a normalization over another would
        rescale the result by the ratio of the two, and an illumination which
        left out the size of its pupil would be wrong wherever the pupil is
        not the same size across the field.

        The components of `pupil` are interpreted as the vertices of a grid of
        cells, and one ray is traced per cell, so that each ray can be weighted
        by the physical area of its cell.  A normalized pupil is mapped onto
        the entrance pupil of each ray's own field position, which is where
        the cell's area is measured, so a pupil which walks across the field
        is sampled in full at every field position.

        The throughput includes the absorbance of the sensor but not its charge
        collection efficiency, which is applied separately, so this is the
        effective area up to the absorption of photons in the detector.

        If the object is at infinity, the pupil is measured in units of length
        and the effective area has units of area (such as :math:`cm^2`). If the
        object is at a finite distance, the pupil is measured in units of angle
        and the result instead has units of solid angle (such as
        :math:`deg^2`).

        Parameters
        ----------
        wavelength
            The wavelengths at which to evaluate the effective area, which must
            vary along a single logical axis.
            If :obj:`None` (the default), ``self.grid_input.wavelength``
            will be used.
        field
            The **vertices** of the field grid, in either normalized or
            physical units.  One ray is traced per cell, at a point drawn
            uniformly inside it, and the result is averaged over the cells
            which lie in the field of view.
            If :obj:`None` (the default), :math:`12 \\times 12` vertices
            spanning the normalized field, so :math:`11 \\times 11` cells.
        pupil
            The **vertices** of the pupil grid, in either normalized or physical
            units. The area of each pupil cell is computed from these vertices
            and used to weight the throughput, and one ray is traced per cell, at
            a point drawn uniformly inside it.
            If :obj:`None` (the default), :math:`12 \\times 12` vertices
            spanning the normalized pupil, so :math:`11 \\times 11` cells.
        normalized_field
            A boolean flag indicating whether the `field` parameter is given
            in normalized or physical units.
        normalized_pupil
            A boolean flag indicating whether the `pupil` parameter is given
            in normalized or physical units.
        seed_field
            The seed of the draw which places a field position inside each
            field cell, or :obj:`None` to take the center of each cell
            instead, see :meth:`vignetting`.
            Zero by default, so that estimating the same system twice gives
            the same effective area, and so that this method and
            :meth:`linearize` agree when neither is given a seed.  Any other
            integer gives a different fixed sample, and the spread of the
            estimate over several of them is its spread over the sampling.
        seed_pupil
            The seed of the draw which places a pupil position inside each
            pupil cell, drawn afresh at every field position, or :obj:`None`
            to take the center of each cell instead, see :meth:`vignetting`.
            Zero by default, for the same reasons as `seed_field`.

        Raises
        ------
        ValueError
            If the wavelength grid does not vary along a single logical axis.
        """
        sampling = self._sample(
            wavelength=wavelength,
            field=field,
            pupil=pupil,
            normalized_field=normalized_field,
            normalized_pupil=normalized_pupil,
            seed_field=seed_field,
            seed_pupil=seed_pupil,
            efficiency=True,
        )

        return self._fit_area_effective(
            rays=sampling.rays,
            inside=sampling.inside,
            axis_wavelength=sampling.axis_wavelength,
            axis_field=sampling.axis_field,
            axis_pupil=sampling.axis_pupil,
        )

    def _sample(
        self,
        wavelength: None | u.Quantity | na.AbstractScalar,
        field: None | na.AbstractCartesian2dVectorArray,
        pupil: None | na.AbstractCartesian2dVectorArray,
        normalized_field: bool,
        normalized_pupil: bool,
        seed_field: None | int,
        seed_pupil: None | int,
        efficiency: bool,
    ) -> _Sampling:
        """
        Trace the stratified rays behind :meth:`distortion`,
        :meth:`vignetting`, :meth:`area_effective`, and :meth:`linearize`,
        and work out which field positions their models are fit and averaged
        over.

        All four begin here, so that each returns exactly the model the
        others would given the same arguments.

        Parameters
        ----------
        wavelength
            The wavelengths at which to sample the system, or :obj:`None`
            for ``self.grid_input.wavelength``.
        field
            The vertices of the field grid, or :obj:`None` for the default.
        pupil
            The vertices of the pupil grid, or :obj:`None` for the default.
        normalized_field
            Whether `field` is normalized.
        normalized_pupil
            Whether `pupil` is normalized.
        seed_field
            The seed of the draw inside each field cell, see
            :meth:`vignetting`.
        seed_pupil
            The seed of the draw inside each pupil cell, see
            :meth:`vignetting`.
        efficiency
            Whether to accumulate the efficiency of each surface into the
            rays, which only the effective area reads.

        Raises
        ------
        ValueError
            If the wavelength grid does not vary along a single logical axis.
        """
        # the system names the axis of its own wavelength grid, which may
        # carry others besides; a grid passed in is read from its shape
        axis_wavelength = None
        if wavelength is None:
            wavelength = self.grid_input.wavelength
            axis_wavelength = self.axis_wavelength
        if field is None:
            field = self._field_vertices_default
        if pupil is None:
            pupil = self._pupil_vertices_default

        # named explicitly rather than taken from the shape of each grid, which
        # would also collapse any axis the grid carries beyond the two being
        # sampled, such as one of :attr:`shape`
        axis_wavelength = self._normalize_axis_wavelength(axis_wavelength, wavelength)
        axis_field = self._normalize_axis_field(None, axis_wavelength, field)
        axis_pupil = self._normalize_axis_pupil(
            axis_pupil=None,
            axis_field=axis_field,
            axis_wavelength=axis_wavelength,
            pupil=pupil,
        )

        # checked before the stops are solved for, which is the expensive half
        # of the work this would otherwise throw away
        self._check_axis_wavelength(axis_wavelength)

        # Solving for the stops and calibrating the entrance pupil depend on
        # nothing but the wavelengths, so solve once and hand the result to
        # the trace.
        rayfunction_stops, pupil_fit = self._stops_and_pupil_fit(
            wavelength,
            normalized_pupil,
        )

        rays, area = self._rayfunction_stratified(
            wavelength=wavelength,
            field=field,
            pupil=pupil,
            axis_field=axis_field,
            axis_pupil=axis_pupil,
            normalized_field=normalized_field,
            normalized_pupil=normalized_pupil,
            seed_field=seed_field,
            seed_pupil=seed_pupil,
            rayfunction_stops=rayfunction_stops,
            pupil_fit=pupil_fit,
            efficiency=efficiency,
        )

        # the cells the rays were drawn from, which the fitted models carry
        coordinates_scene = self._coordinates_scene_from_rays(
            wavelength=wavelength,
            field=field,
            rayfunction_stops=rayfunction_stops,
            normalized_field=normalized_field,
        )

        # the half-light outline bounds the fits and their averages, and, fit
        # in wavelength, blocks the light of a linear system
        field_of_view = self._field_stop_polygon_from_rays(rayfunction_stops)

        # which field positions each model is fit and averaged over, from one
        # test of which of them land on the sensor
        on_sensor = self._on_sensor(rays, axis_pupil)

        return _Sampling(
            wavelength=wavelength,
            rays=rays,
            area=area,
            coordinates_scene=coordinates_scene,
            field_of_view=field_of_view,
            where=self._where_fit(
                on_sensor=on_sensor,
                coordinates_scene=coordinates_scene,
                field_of_view=field_of_view,
                axis_field=axis_field,
            ),
            inside=self._inside(
                rays=rays,
                on_sensor=on_sensor,
                field_of_view=field_of_view,
                axis_pupil=axis_pupil,
                axis_field=axis_field,
            ),
            axis_wavelength=axis_wavelength,
            axis_field=axis_field,
            axis_pupil=axis_pupil,
        )

    def _rayfunction_stratified(
        self,
        wavelength: na.AbstractScalar,
        field: na.AbstractCartesian2dVectorArray,
        pupil: na.AbstractCartesian2dVectorArray,
        axis_field: tuple[str, str],
        axis_pupil: tuple[str, str],
        normalized_field: bool,
        normalized_pupil: bool,
        seed_field: None | int,
        seed_pupil: None | int,
        rayfunction_stops: optika.rays.RayFunctionArray,
        pupil_fit: None | PupilFit,
        efficiency: bool = True,
    ) -> tuple[optika.rays.RayFunctionArray, na.AbstractScalar]:
        """
        Trace one ray through every cell of the field and pupil grids, at a
        point drawn uniformly inside it or at its center, with each ray
        carrying the area of its pupil cell.

        This is the trace behind :meth:`distortion`, :meth:`vignetting`,
        :meth:`area_effective`, and :meth:`linearize`, which fit every one of
        their models to the rays it returns.
        The intensity of each ray on return is the area of its pupil cell
        times its throughput, and the area alone is returned alongside, for
        the models which weight by it but do not read the throughput.

        The field stop and the sensor are left open; see :meth:`vignetting`.
        Which field positions each of them passes is decided afterward, for
        each field position as a whole, by :meth:`_where_fit` and
        :meth:`_inside`.

        Parameters
        ----------
        wavelength
            The wavelengths at which to trace.
        field
            The vertices of the field grid.
        pupil
            The vertices of the pupil grid.
        axis_field
            The logical axes of the field grid.
        axis_pupil
            The logical axes of the pupil grid.
        normalized_field
            Whether `field` is normalized.
        normalized_pupil
            Whether `pupil` is normalized.
        seed_field
            The seed of the draw inside each field cell, or :obj:`None` for
            the center of each, see :meth:`vignetting`.
        seed_pupil
            The seed of the draw inside each pupil cell, or :obj:`None` for
            the center of each, see :meth:`vignetting`.
        rayfunction_stops
            The result of :meth:`_calc_rayfunction_stops` on `wavelength`.
        pupil_fit
            The result of :meth:`_calc_pupil_fit` on `wavelength`, or
            :obj:`None` if `pupil` is physical.
        efficiency
            A boolean flag indicating whether to accumulate the efficiency of
            each surface into the intensity of the rays.
            :meth:`vignetting` reads only which rays survived, so it turns
            this off and saves itself the efficiency of every surface at
            every ray.

        Returns
        -------
        rays
            The traced rays, whose intensity is the area of each ray's pupil
            cell, times its throughput if `efficiency` is set.
        area
            The area of the pupil cell each ray stands for, for the models
            which weight by it but do not read the throughput.
        """
        # Both grids are sampled once per cell, at a point drawn uniformly
        # inside it.  Stratifying this way rather than taking the cell centers
        # keeps the quadrature from aliasing against the edge of the field
        # stop or of the pupil, which a fixed grid does at a rate depending on
        # where that edge happens to fall between samples.
        #
        # The field is drawn once per cell per wavelength, and the pupil once
        # per cell for every field position, and both independently along
        # every axis of the system itself, such as its channels, so that no
        # two rays share an offset and the errors average down instead of
        # accumulating.  A pupil shared between field positions would not:
        # where the edge of an aperture falls across it is nearly a function
        # of one field coordinate alone in a dispersive system, so every
        # field position along the other coordinate would inherit the same
        # bias, and a model fit to those rays would come out in bands.
        # The two grids are sampled from two streams rather than one, since
        # a seed shared between them would offset a field cell and a pupil
        # cell by the same fraction wherever the two grids happen to agree
        # in shape.  Each grid takes its own word of the state its seed
        # generates, so the streams stay apart when both are handed the same
        # seed, as they are by default.
        #
        # Either grid may instead be taken at the centers of its cells, by
        # handing it no seed, for a model which is going to be drawn rather
        # than integrated; see :meth:`vignetting`.
        if seed_field is not None:
            seed_field = int(np.random.SeedSequence(seed_field).generate_state(2)[0])
        if seed_pupil is not None:
            seed_pupil = int(np.random.SeedSequence(seed_pupil).generate_state(2)[1])

        field_samples = field.broadcast_to(
            na.broadcast_shapes(self.shape, na.shape(wavelength), na.shape(field)),
        ).cell_centers(
            axis=axis_field,
            random=seed_field is not None,
            seed=seed_field,
        )

        pupil_samples = pupil.broadcast_to(
            na.broadcast_shapes(
                self.shape,
                na.shape(wavelength),
                na.shape(field_samples),
                na.shape(pupil),
            ),
        ).cell_centers(
            axis=axis_pupil,
            random=seed_pupil is not None,
            seed=seed_pupil,
        )

        # The samples are drawn in the coordinates the grids were given in
        # and only then made physical, so that a normalized pupil is mapped
        # onto the entrance pupil of each ray's own field position, wherever
        # in its field cell that ray was drawn.  The entrance pupil walks
        # across the field, and a ray handed the pupil of any other point,
        # such as the center of its cell, would miss part of its own.
        grid = self._denormalize_grid_from_rays(
            grid=optika.vectors.ObjectVectorArray(
                wavelength=wavelength,
                field=field_samples,
                pupil=pupil_samples,
            ),
            rayfunction_stops=rayfunction_stops,
            pupil_fit=pupil_fit,
            normalized_field=normalized_field,
            normalized_pupil=normalized_pupil,
        )

        # the vertices of every pupil cell, mapped onto that same entrance
        # pupil, give the area each ray stands for
        area = self._area_pupil_cells(
            wavelength=grid.wavelength,
            field=grid.field,
            pupil=pupil,
            axis_pupil=axis_pupil,
            rayfunction_stops=rayfunction_stops,
            pupil_fit=pupil_fit,
            normalized_pupil=normalized_pupil,
        )

        rays = self._rayfunction(
            surfaces=self._surfaces_open,
            intensity=area,
            wavelength=grid.wavelength,
            field=grid.field,
            pupil=grid.pupil,
            normalized_field=False,
            normalized_pupil=False,
            efficiency=efficiency,
        )

        return rays, area

    def _fit_area_effective(
        self,
        rays: optika.rays.RayFunctionArray,
        inside: na.AbstractScalar,
        axis_wavelength: tuple[str, ...],
        axis_field: tuple[str, str],
        axis_pupil: tuple[str, str],
    ) -> optika.radiometry.InterpolatedEffectiveAreaModel:
        """
        Estimate the effective area from rays which have already been traced.

        Separated from :meth:`area_effective` so that a caller needing the
        other models as well, such as :meth:`linearize`, can trace once and
        fit each of them to the same rays.

        Parameters
        ----------
        rays
            The traced rays, from :meth:`_rayfunction_stratified`, whose
            intensity is the area of each ray's pupil cell times its
            throughput.
        inside
            The field positions the effective area is averaged over, from
            :meth:`_inside`.
        axis_wavelength
            The normalized wavelength axis of `rays`, which must have exactly
            one element.
        axis_field
            The normalized field axes of `rays`.
        axis_pupil
            The normalized pupil axes of `rays`.

        Returns
        -------
        The effective area, interpolated over wavelength.

        Notes
        -----
        `axis_wavelength` must have exactly one element, which the public
        methods check before they solve for the stops.
        """
        self._check_axis_wavelength(axis_wavelength)
        (axis_wavelength,) = axis_wavelength

        unvignetted = rays.outputs.unvignetted

        area_eff = rays.outputs.intensity.sum(
            axis=axis_pupil,
            where=unvignetted,
        )

        # Averaged over the lit field positions inside the field of view,
        # exactly those :meth:`_fit_vignetting` normalizes its illumination
        # over; see :meth:`_mean_over_field` for why the two have to agree.
        area_eff = self._mean_over_field(area_eff, inside, axis_field)

        return optika.radiometry.InterpolatedEffectiveAreaModel(
            wavelength=rays.inputs.wavelength,
            area=area_eff,
            axis_wavelength=axis_wavelength,
        )

    def linearize(
        self,
        wavelength: None | u.Quantity | na.AbstractScalar = None,
        field: None | na.AbstractCartesian2dVectorArray = None,
        pupil: None | na.AbstractCartesian2dVectorArray = None,
        normalized_field: bool = True,
        normalized_pupil: bool = True,
        degree: int = 2,
        degree_distortion: None | int = None,
        degree_vignetting: None | int = None,
        seed_field: None | int = 0,
        seed_pupil: None | int = 0,
        field_stop: bool = True,
    ) -> LinearSystem:
        """
        Construct a linear approximation of this system by fitting its
        distortion, vignetting, and effective area models.

        The result is an :class:`~optika.systems.LinearSystem`, a fast forward
        model which images scenes by conservative regridding instead of
        raytracing each one.

        All three models are fit to one set of rays, traced the way
        :meth:`area_effective` traces them: one ray per cell of the field
        and pupil grids, at a point drawn uniformly inside it, with the pupil
        drawn afresh at every field position.
        The distortion model reads where those rays land, the vignetting
        model which of them survive, and the effective area what they carry.

        The field of view is carried on the result as a
        :class:`~optika.radiometry.PolynomialFieldStopModel`: the half-light
        outline of :meth:`field_stop_polygon` at each sampled wavelength, fit
        in wavelength so that it can be evaluated at any other.  Every scene cell outside it is
        blocked before the wavelengths are summed, which keeps one line's
        light out of the field of another's in a slitless spectrograph.  The
        field stop is left open while the rays are traced, see
        :meth:`vignetting`, so the vignetting model does not fall off at the
        edge of the field of view, and without the field stop light from
        beyond that edge gets through.

        The field of view is taken to be bounded by the field stop alone.
        Another aperture which cuts the field with a hard edge of its own,
        such as an object surface with an aperture when some other surface
        is the field stop, is not carried by the linear system: the field
        positions it blocks pass no light, so they are not fit, and the
        vignetting model runs on across them at full strength.  Mark such an
        aperture as the field stop, or keep it clear of the field of view.

        The half-light outline is where an edge measured in an image sits.
        Across a soft edge, a field stop cut there blocks the light just
        outside it and passes the unattenuated light just inside it, and the
        two balance to first order, so the light collected is right.  What
        it cannot keep is where that light is: it images a soft edge as a
        hard one.  It is also the edge
        :meth:`~optika.systems.LinearSystem.footprint` maps onto the sensor.

        Parameters
        ----------
        wavelength
            The wavelengths at which to sample the system.
            If :obj:`None` (the default), ``self.grid_input.wavelength``
            will be used.
        field
            The **vertices** of the field grid, in either normalized or
            physical units.  One ray is traced per cell, at a point drawn
            uniformly inside it.
            If :obj:`None` (the default), :math:`12 \\times 12` vertices
            spanning the normalized field, so :math:`11 \\times 11` cells.
        pupil
            The **vertices** of the pupil grid, in either normalized or physical
            units.  The area of each pupil cell is computed from these vertices
            and used to weight the throughput, and one ray is traced per cell,
            at a point drawn uniformly inside it.
            If :obj:`None` (the default), :math:`12 \\times 12` vertices
            spanning the normalized pupil, so :math:`11 \\times 11` cells.

            Both grids are the ones :meth:`area_effective` uses when given
            none, so passing these defaults back describes the same grid as
            leaving them out.
        normalized_field
            A boolean flag indicating whether the `field` parameter is given
            in normalized or physical units.
        normalized_pupil
            A boolean flag indicating whether the `pupil` parameter is given
            in normalized or physical units.
        degree
            The degree of the polynomial distortion and vignetting models,
            unless either is given one of its own.
        degree_distortion
            The degree of the polynomial distortion model, and of the
            polynomials in wavelength which carry the field stop, whose
            vertices move with wavelength as the distortion does.
            If :obj:`None` (the default), `degree`.
        degree_vignetting
            The degree of the polynomial vignetting model.
            If :obj:`None` (the default), `degree`.

            The two need not agree, and the distortion of a spectrograph can
            need a higher degree than its vignetting.  On ESIS, with
            :math:`11 \\times 11` field and pupil cells, a quadratic
            distortion is accurate to 0.01 pixels, while a quadratic
            vignetting model fits the noise of the sampling, with an error of
            up to 2.8% against 1.1% for a linear one.
        seed_field
            The seed of the draw which places a field position inside each
            field cell, or :obj:`None` to take the center of each cell
            instead, see :meth:`vignetting`.
            Zero by default, so that linearizing the same system twice gives
            the same forward model: code which builds one linear system to
            make images and another to invert them would otherwise be using
            two different operators.  Any other integer gives a different
            fixed sample, and the spread of these models over several of
            them is their spread over the sampling.
        seed_pupil
            The seed of the draw which places a pupil position inside each
            pupil cell, drawn afresh at every field position, or :obj:`None`
            to take the center of each cell instead, see :meth:`vignetting`.
            Zero by default, for the same reasons as `seed_field`.
        field_stop
            Whether to carry the field of view on the result, see above.
            Fit with `degree_distortion`, held one below the number of
            wavelengths sampled.

        Raises
        ------
        ValueError
            If the wavelength grid does not vary along a single logical axis,
            or if fewer of its wavelengths than one more than either degree
            bring any of the sampled field positions onto the sensor.
        """
        if degree_distortion is None:
            degree_distortion = degree
        if degree_vignetting is None:
            degree_vignetting = degree

        # every model below reads the same rays, and so does `direction`,
        # so trace them once
        sampling = self._sample(
            wavelength=wavelength,
            field=field,
            pupil=pupil,
            normalized_field=normalized_field,
            normalized_pupil=normalized_pupil,
            seed_field=seed_field,
            seed_pupil=seed_pupil,
            efficiency=True,
        )
        axis_wavelength = sampling.axis_wavelength
        axis_field = sampling.axis_field
        axis_pupil = sampling.axis_pupil

        # the cosine of the refracted angle at which light strikes the sensor,
        # computed the same way as
        # :meth:`~optika.sensors.AbstractImagingSensor.collect`.
        outputs = sampling.rays.outputs
        direction = self.sensor.material.direction_refracted(
            wavelength=outputs.wavelength,
            direction=outputs.direction,
            n=outputs.n,
            normal=self.sensor.sag.normal(outputs.position),
        )

        # averaged over the whole grid, wavelength included.  It has to end up
        # a scalar: `AbstractImagingSensor.expose` indexes `direction` by the
        # cell centers of the *scene's* wavelength grid, which has nothing to
        # do with the grid being linearized, so an array would either fail to
        # broadcast or pair up wavelengths which are not the same.
        axis_grid = axis_wavelength + axis_field + axis_pupil
        direction = direction.mean(
            axis=tuple(ax for ax in axis_grid if ax in na.shape(direction)),
        )

        if field_stop:
            model_field_stop = optika.radiometry.PolynomialFieldStopModel(
                wavelength=sampling.wavelength,
                vertices=sampling.field_of_view.vertices.xy,
                axis_wavelength=axis_wavelength[0],
                degree=degree_distortion,
            )
        else:
            model_field_stop = None

        return LinearSystem(
            field_stop=model_field_stop,
            area_effective=self._fit_area_effective(
                rays=sampling.rays,
                inside=sampling.inside,
                axis_wavelength=axis_wavelength,
                axis_field=axis_field,
                axis_pupil=axis_pupil,
            ),
            distortion=self._fit_distortion(
                rays=sampling.rays,
                coordinates_scene=sampling.coordinates_scene,
                where=sampling.where,
                axis_wavelength=axis_wavelength,
                axis_field=axis_field,
                axis_pupil=axis_pupil,
                degree=degree_distortion,
            ),
            sensor=self.sensor,
            direction=direction,
            vignetting=self._fit_vignetting(
                rays=sampling.rays,
                area=sampling.area,
                coordinates_scene=sampling.coordinates_scene,
                where=sampling.where,
                inside=sampling.inside,
                axis_wavelength=axis_wavelength,
                axis_field=axis_field,
                axis_pupil=axis_pupil,
                degree=degree_vignetting,
            ),
        )

    def plot(
        self,
        ax: None | matplotlib.axes.Axes | na.ScalarArray[npt.NDArray] = None,
        transformation: None | na.transformations.AbstractTransformation = None,
        components: None | tuple[str, ...] = None,
        plot_rays: bool = True,
        plot_rays_vignetted: bool = False,
        kwargs_rays: None | dict[str, Any] = None,
        unit: None | u.UnitBase = None,
        **kwargs,
    ) -> na.AbstractScalar | dict[str, na.AbstractScalar]:
        """
        Plot the surfaces of the system and the default raytrace.

        Parameters
        ----------
        ax
            The matplotlib axes on which to plot the system
        transformation
            Any additional transformation to apply to the system before plotting.
        components
            The vector components to plot if `ax` is 2-dimensional.
        plot_rays
            Boolean flag indicating whether to plot the rays.
        plot_rays_vignetted
            Boolean flag indicating whether to plot the vignetted rays.
        kwargs_rays
            Any additional keyword arguments to use when plotting the rays.
        unit
            The unit to express every plotted length in.

            A system is free to describe its parts in whichever units suit
            them, and a detector measured in microns alongside optics measured
            in millimeters is quite normal. Matplotlib is told about units by
            :func:`astropy.visualization.quantity_support`, which reconciles
            them on a 2D axes but not on a 3D one, where a surface given in
            microns is drawn a thousand times too large.

            Giving a unit here converts everything to it first, so the system
            is drawn to one scale whatever the axes. Leaving it as
            :obj:`None`, the default, passes the lengths through as they are.
        kwargs
            Any additional keyword arguments to use when plotting the surfaces.
        """

        surfaces = self.surfaces_all
        kwargs_plot = self.kwargs_plot

        # `surfaces_all` already carries `self.transformation` on the optics,
        # so only the caller's transformation is applied here on top of each
        # surface's own placement.
        if kwargs_plot is not None:
            kwargs = kwargs | kwargs_plot

        result = dict()

        result["surfaces"] = []
        for surface in surfaces:
            result["surfaces"].append(
                surface.plot(
                    ax=ax,
                    transformation=transformation,
                    components=components,
                    unit=unit,
                    **kwargs,
                )
            )

        if plot_rays:
            raytrace = self.raytrace()

            if kwargs_rays is None:
                kwargs_rays = dict()

            where = True
            if not plot_rays_vignetted:
                where = raytrace.outputs.unvignetted[{self.axis_surface: ~0}]

            position = raytrace.outputs.position
            if unit is not None:
                position = position.to(unit)

            # On a 3D axes the rays are drawn as collections, which the axes
            # sorts into the scene by depth. A line is not sorted at all: it
            # keeps the zorder it was given, which puts it either in front of
            # every optic or, at the default, behind all of them.
            plot = na.plt.line_collection if optika.plot.is_3d(ax) else na.plt.plot

            result["rays"] = plot(
                position,
                ax=ax,
                axis=self.axis_surface,
                where=where,
                transformation=transformation,
                components=components,
                **kwargs_rays,
            )

        return result

    def spot_diagram(
        self,
        figsize: tuple[float, float] = (8, 6),
        s: float = 5,
        cmap: None | str | plt.Colormap = None,
        pupil: None | na.AbstractCartesian2dVectorArray = None,
        normalized_pupil: bool = True,
        seed: None | int = None,
    ) -> tuple[
        plt.Figure,
        plt.Axes,
    ]:
        """
        Create a spot diagram of the rays at each field point to inspect
        the performance of this optical system.

        Each spot is traced through the cells of a grid on the pupil, by
        :meth:`rayfunction_from_pupil_vertices`, at the wavelengths and
        field positions of :attr:`grid_input`.
        The area of each marker is proportional to the intensity of its ray,
        the area of the pupil cell it stands for times the throughput of the
        system along it, so that a part of the pupil which is sampled more
        densely is drawn with smaller markers rather than more ink.
        Each spot is drawn about its centroid, weighted the same way.

        Parameters
        ----------
        figsize
            The size of the returned figure in inches.
        s
            The marker size in points squared, of the brightest ray of each
            spot.
        cmap
            The colormap used to map scalar data to colors.
        pupil
            The **vertices** of the grid of pupil cells to trace each spot
            through, in either normalized or physical units.
            If :obj:`None` (the default), :math:`12 \\times 12` vertices
            spanning the normalized pupil, so :math:`11 \\times 11` cells,
            which is the grid :meth:`area_effective` uses when given none.
        normalized_pupil
            A boolean flag indicating whether the `pupil` parameter is given
            in normalized or physical units.
        seed
            The seed of the draw which places a ray at a point drawn
            uniformly inside each pupil cell, drawn afresh at every
            wavelength and field position.
            If :obj:`None` (the default), each ray is traced through the
            center of its cell instead.
        """
        grid = self.grid_input

        wavelength = na.as_named_array(grid.wavelength)
        field = grid.field
        if pupil is None:
            pupil = self._pupil_vertices_default

        axis_wavelength = self.axis_wavelength_

        axis_field_x = tuple(field.x.shape)
        if len(axis_field_x) != 1:  # pragma: nocover
            raise ValueError(
                "The horizontal field array must be one-dimensional, "
                f"got {self.grid_input.field.x.shape=}."
            )
        axis_field_x = axis_field_x[0]

        axis_field_y = tuple(field.y.shape)
        if len(axis_field_y) != 1:  # pragma: nocover
            raise ValueError(
                "The vertical field array must be one-dimensional, "
                f"got {self.grid_input.field.y.shape=}."
            )
        axis_field_y = axis_field_y[0]

        axis_field = (axis_field_x, axis_field_y)

        axis_pupil = self._normalize_axis_pupil(
            axis_pupil=None,
            axis_field=axis_field,
            axis_wavelength=axis_wavelength,
            pupil=pupil,
        )

        rayfunction = self.rayfunction_from_pupil_vertices(
            pupil=pupil,
            axis_pupil=axis_pupil,
            normalized_pupil=normalized_pupil,
            seed=seed,
        )
        rays = rayfunction.outputs
        position = rays.position.to(u.um)

        # The centroid of a spot none of whose rays pass is NaN, as it is
        # for :meth:`radius_spot`, and nothing of it is drawn.
        weight = np.where(rays.unvignetted, rays.intensity, 0)
        total = weight.sum(axis_pupil)
        total = np.where(total > 0, total, np.nan)
        centroid = (weight * position).sum(axis_pupil) / total
        position_relative = position - centroid

        brightest = weight.max(axis_pupil)
        brightest = np.where(brightest > 0, brightest, np.nan)
        size = s * na.value(weight / brightest)

        with astropy.visualization.quantity_support():
            fig, ax = na.plt.subplots(
                axis_rows=axis_field_y,
                axis_cols=axis_field_x,
                nrows=field.y.shape[axis_field_y],
                ncols=field.x.shape[axis_field_x],
                sharex=True,
                sharey=True,
                figsize=figsize,
                constrained_layout=True,
                origin="lower",
            )

            colorizer = plt.Colorizer(
                cmap=cmap,
                norm=plt.Normalize(
                    vmin=wavelength.ndarray.value.min(),
                    vmax=wavelength.ndarray.value.max(),
                ),
            )

            na.plt.scatter(
                position_relative.x,
                position_relative.y,
                ax=ax,
                s=size,
                where=rays.unvignetted,
                c=self.grid_input.wavelength.value,
                colorizer=colorizer,
            )

            ax_lower = ax[{axis_field_y: +0}]
            ax_upper = ax[{axis_field_y: ~0}]
            ax_left = ax[{axis_field_x: +0}]
            ax_right = ax[{axis_field_x: ~0}]

            na.plt.set_xlabel(f"$x$ ({position.x.unit:latex_inline})", ax=ax_lower)
            na.plt.set_ylabel(f"$y$ ({position.y.unit:latex_inline})", ax=ax_left)

            angle = rayfunction.inputs.field

            angle_x = angle.x
            angle_y = angle.y

            na.plt.text(
                x=0.5,
                y=1,
                s=angle_x.to_string_array(),
                ax=ax_upper,
                transform=na.plt.transAxes(ax_upper),
                ha="center",
                va="bottom",
            )
            na.plt.text(
                x=1.05,
                y=0.5,
                s=angle_y.to_string_array(),
                ax=ax_right,
                transform=na.plt.transAxes(ax_right),
                ha="left",
                va="center",
            )

            plt.colorbar(
                mappable=matplotlib.cm.ScalarMappable(colorizer=colorizer),
                ax=ax.ndarray,
                label=f"wavelength ({wavelength.unit:latex_inline})",
            )

        return fig, ax

    def to_dxf(
        self,
        file: pathlib.Path,
        unit: u.Unit,
        transformation: None | na.transformations.AbstractTransformation = None,
        length_axes: u.Quantity = 10 * u.mm,
        rays: bool | Literal["sparse"] = True,
        vignetted: bool = False,
    ) -> None:
        """
        Write a drawing of this system, its surfaces and its rays, to a DXF file.

        A DXF file cannot represent uncertainty, so if this system has any
        uncertain parameters, the drawing is of its nominal value.

        The file's header records `unit`, so a CAD program can place the
        drawing at its true size without being told the units.
        Each surface is drawn on its own layers, named after the surface:
        its clear aperture on ``<name>_clear``, its mechanical aperture on
        ``<name>_mechanical``, the back of its substrate on
        ``<name>_substrate``, and the vertex of its sag, with the sag's axes,
        on ``<name>_vertex``. Rays are drawn on ``rays``.
        If a surface stands for several, such as the channels of an
        instrument, each is drawn on its own layers, named after its index
        along each logical axis, like ``<name>_channel0_clear``, and so are
        the rays through each, like ``rays_channel0``.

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
            The length of the axes drawn at the vertex of each surface.
        rays
            Which of the rays which pass the system to draw. :obj:`True` (the
            default) draws every one, :obj:`False` leaves the rays out, and
            ``"sparse"`` draws just enough of them to show the path of the
            beam. At each wavelength, and through each channel, those are the
            rays through the middle and the four edges of the field of view,
            each at the middle of the beam and at eight points around its
            edge, which is few enough for a CAD program to handle in a model
            of the mounts.
        vignetted
            If :obj:`True`, the rays which are stopped on the way are drawn
            too, each up to where it meets the surface which stops it, on
            layers of their own, ``rays_vignetted`` or
            ``rays_vignetted_channel0`` and so on. With ``"sparse"``, the
            rays at the edges of the whole grid of rays are then drawn as
            well as those at the edges of the beam which passes.
        """
        self._to_dxf(
            file=file,
            unit=unit,
            transformation=transformation,
            length_axes=length_axes,
            rays=rays,
            vignetted=vignetted,
        )

    def _write_to_dxf(
        self,
        dxf: ezdxf.layouts.Modelspace,
        unit: u.Unit,
        transformation: None | na.transformations.AbstractTransformation = None,
        rays: bool | Literal["sparse"] = True,
        vignetted: bool = False,
        **kwargs,
    ) -> None:

        if rays not in (True, False, "sparse"):
            raise ValueError(f"`rays` must be True, False or 'sparse', got {rays!r}.")

        # `surfaces_all` already carries `self.transformation` on the optics,
        # so only the caller's transformation is applied here on top of each
        # surface's own placement.
        surfaces = self.surfaces_all

        # Each surface gets its own layers, so two surfaces with the same
        # name, or none, are told apart by their position in the system.
        names = [
            surface.name if isinstance(surface.name, str) else "surface"
            for surface in surfaces
        ]
        for i, surface in enumerate(surfaces):
            layer = names[i]
            if names.count(layer) > 1:
                layer = f"{layer}_{i}"
            surface._write_to_dxf(
                dxf=dxf,
                unit=unit,
                transformation=transformation,
                layer=layer,
                **kwargs,
            )

        # The rays can number in the tens of thousands, too many for a CAD
        # program to handle comfortably in a model of the mounts, so they can
        # be left out, or thinned to the few that show the path of the beam.
        if rays is False:
            return

        # Only the paths of the rays are drawn, so their intensity is left
        # uncomputed.
        traced = self.raytrace(efficiency=False).outputs

        where = None
        if rays == "sparse":
            where = _where_rays_sparse(self, traced)
            if vignetted:
                where = where | _where_rays_sparse(self, traced, vignetted=True)

        # Like the surfaces, the rays through each index of the system along
        # its own logical axes, such as each channel, are drawn on a layer of
        # their own.
        axes = tuple(self.shape)

        def layer(index: dict[str, int], name: str = "rays") -> str:
            for axis in axes:
                if axis in index:
                    name = f"{name}_{axis}{index[axis]}"
            return name

        def layer_vignetted(index: dict[str, int]) -> str:
            return layer(index, name="rays_vignetted")

        traced._write_to_dxf(
            dxf=dxf,
            unit=unit,
            transformation=transformation,
            axis=self.axis_surface,
            layer=layer,
            where=where,
            vignetted=vignetted,
            layer_vignetted=layer_vignetted,
            **kwargs,
        )


@dataclasses.dataclass(eq=False, repr=False)
class SequentialSystem(
    AbstractSequentialSystem,
):
    """
    A sequential optical system is a composition of a sequence of
    :class:`optika.surfaces.AbstractSurface` instances and a default
    grid to sample them with.

    Examples
    --------

    Here is an example of a simple Newtonian telescope, with a parabolic
    primary mirror, a 45 degree fold mirror, and a detector.

    .. jupyter-execute::

        import dataclasses
        import matplotlib.pyplot as plt
        import astropy.units as u
        import astropy.visualization
        import named_arrays as na
        import optika

        # store the coordinates of the primary mirror, fold mirror,
        # and sensor, so we can determine the focal length of the
        # primary mirror.
        primary_mirror_z = 200 * u.mm
        fold_mirror_z = 50 * u.mm
        sensor_x = 50 * u.mm

        # Define the front aperture surface.
        front = optika.surfaces.Surface(
            name="front",
        )

        # Define the parabolic primary mirror.
        primary_mirror = optika.surfaces.Surface(
            name="mirror",
            sag=optika.sags.ParabolicSag(
                focal_length=-(primary_mirror_z - fold_mirror_z + sensor_x),
            ),
            aperture=optika.apertures.RectangularAperture(40 * u.mm),
            material=optika.materials.Mirror(),
            is_pupil_stop=True,
            transformation=na.transformations.Cartesian3dTranslation(
                z=primary_mirror_z,
            ),
        )

        # Define the flat fold mirror which directs light
        # to the detector surface.
        fold_mirror = optika.surfaces.Surface(
            name="fold_mirror",
            aperture=optika.apertures.RectangularAperture(25 * u.mm),
            material=optika.materials.Mirror(),
            transformation=na.transformations.TransformationList([
                na.transformations.Cartesian3dRotationY((90 + 45) * u.deg),
                na.transformations.Cartesian3dTranslation(
                    z=fold_mirror_z,
                ),
            ]),
        )

        # Define the central obscuration, the back face
        # of the fold mirror which blocks some of the
        # incoming light.
        obscuration = optika.surfaces.Surface(
            name="obscuration",
            aperture=dataclasses.replace(fold_mirror.aperture, inverted=True),
            transformation=fold_mirror.transformation,
        )

        # define the imaging sensor surface
        sensor = optika.sensors.ImagingSensor(
            name="sensor",
            width_pixel=20 * u.um,
            axis_pixel=na.Cartesian2dVectorArray("detector_x", "detector_y"),
            num_pixel=na.Cartesian2dVectorArray(128, 128),
            timedelta_exposure=1 * u.s,
            transformation=na.transformations.TransformationList([
                na.transformations.Cartesian3dRotationY(-90 * u.deg),
                na.transformations.Cartesian3dTranslation(
                    x=-sensor_x,
                    z=fold_mirror_z,
                ),
            ]),
            is_field_stop=True,
        )

        # Define the grid of normalized field coordinates,
        field = na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray("field_x", "field_y"),
            num=5,
            centers=True,
        )

        # Define the grid of normalized pupil coordinates
        # in a similar fashion to the normalized field
        # coordinates
        pupil = na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray("pupil_x", "pupil_y"),
            num=5,
            centers=True,
        )

        # define the optical system using the surfaces
        # and the normalized field/pupil coordinates
        system = optika.systems.SequentialSystem(
            surfaces=[
                front,
                obscuration,
                primary_mirror,
                fold_mirror,
            ],
            sensor=sensor,
            grid_input=optika.vectors.ObjectVectorArray(
                wavelength=500 * u.nm,
                field=field,
                pupil=pupil,
            ),
        )

        # plot the system
        with astropy.visualization.quantity_support():
            fig, ax = plt.subplots(constrained_layout=True)
            ax.set_aspect("equal")
            system.plot(
                ax=ax,
                components=("z", "x"),
                kwargs_rays=dict(
                    color="tab:blue",
                ),
                color="black",
                zorder=10,
            )

    |

    Using this model, we can simulate an image of an airforce target

    .. jupyter-execute::

        # Define the number of points to sample
        num_field = 2 * system.sensor.num_pixel

        # Define the scene as an airforce target.
        # Note how the coordinates (inputs) are defined on
        # cell vertices and the values (outputs) are
        # defined on cell centers.
        scene = na.FunctionArray(
            inputs=na.SpectralPositionalVectorArray(
                wavelength=na.linspace(530, 531, axis="wavelength", num=2) * u.nm,
                position=na.Cartesian2dVectorLinearSpace(
                    start=system.field_min,
                    stop=system.field_max,
                    axis=na.Cartesian2dVectorArray("field_x", "field_y"),
                    num=num_field + 1,
                ),
            ),
            outputs=optika.targets.airforce(
                axis_x="field_x",
                axis_y="field_y",
                num_x=num_field.x,
                num_y=num_field.y,
            ) * 100 * u.photon / u.s / u.m ** 2 / u.arcsec ** 2 / u.nm,
        )

        # Simulate an image of the scene using the optical system
        image = system.image(scene)

        # Plot the original scene and the simulated image
        with astropy.visualization.quantity_support():
            fig, ax = plt.subplots(
                ncols=2,
                figsize=(8, 5),
                constrained_layout=True,
            )
            mappable_scene = na.plt.pcolormesh(
                scene.inputs.position,
                C=scene.outputs.value,
                ax=ax[0],
            )
            mappable_image = na.plt.pcolormesh(
                image.inputs.position,
                C=image.outputs.value,
                ax=ax[1],
            )
            cbar_0 = fig.colorbar(
                mappable=mappable_scene.ndarray.item(),
                ax=ax[0],
                location="top",
            )
            cbar_0.set_label(f"radiance ({scene.outputs.unit:latex_inline})")
            cbar_1 = fig.colorbar(
                mappable=mappable_image.ndarray.item(),
                ax=ax[1],
                location="top",
            )
            cbar_1.set_label(f"measured charge ({image.outputs.unit:latex_inline})")
            ax[0].set_aspect("equal")
            ax[1].set_aspect("equal")

    The result is flipped vertically and horizontally due to the layout
    of the optical system.
    The noise on the image is from the stratified random sampling used to
    generate the grid of rays traced through the system, there is no
    additional noise sources, such as photon shot noise in this simulation.
    """

    surfaces: Sequence[optika.surfaces.AbstractSurface] = dataclasses.MISSING
    """
    A sequence of surfaces representing this optical system.

    At least one of these surfaces needs to be marked as the pupil surface,
    and if the object surface is not marked as the field stop, one of these
    surfaces needs to be marked as the field stop.
    """

    object: optika.surfaces.AbstractSurface = None
    """
    The external object being imaged or illuminated by this system.

    If :obj:`None`, the object is assumed to be an empty surface at the origin.
    """

    sensor: optika.sensors.AbstractImagingSensor = None
    """
    The imaging sensor that measures the light captured by this system.

    This is the last surface in the optical system.
    """

    grid_input: optika.vectors.ObjectVectorArray = None
    """
    The input grid to sample with rays.

    This grid is simultaneously projected onto both the field stop and the
    pupil stop.

    Positions on the stop can be specified in either absolute or normalized
    coordinates. Using normalized coordinates allows for injecting different
    grid types (cylindrical, stratified random, etc.) without specifying the
    scale of the stop surface.

    If positions are specified in absolute units, they are measured in the
    coordinate system of the corresponding stop surface.
    """

    axis_surface: str = "surface"
    """
    The name of the logical axis representing the sequence of surfaces.
    """

    axis_wavelength: None | str = None
    """
    The logical axis of :attr:`grid_input` corresponding to changing wavelength.

    If :obj:`None` (the default),
    ``grid_input.wavelength`` should have at most one logical
    axis other than the axes in :attr:`shape`.
    """

    axis_field: None | tuple[str, str] = None
    """
    The logical axes of :attr:`grid_input` corresponding to changing field coordinate.

    If :obj:`None` (the default),
    ``grid_input.field`` should have only two axes other than those
    in :attr:`shape` and :attr:`axis_wavelength`.
    """

    axis_pupil: None | tuple[str, str] = None
    """
    The logical axes of :attr:`grid_input` corresponding to changing pupil coordinate.

    If :obj:`None` (the default),
    ``grid_input.pupil`` should have only two axes other than those
    in :attr:`shape`, :attr:`axis_wavelength`, and :attr:`axis_field`.
    """

    transformation: None | na.transformations.AbstractTransformation = None
    """
    A optional coordinate transformation to apply to the entire optical system.
    """

    coordinates_pupil: Literal["rectangular", "polar"] = "rectangular"
    """
    The coordinate system a normalized pupil is read in.

    ``"rectangular"`` maps the normalized pupil onto the box around the
    entrance pupil of each field point, component by component.
    ``"polar"`` maps its first component onto the azimuth around the
    outer edge of that entrance pupil and its second onto the distance
    from the inner edge to the outer, so that every ray lands inside the
    pupil stop.  It takes each of those edges to be an arc of a circle,
    as the edges of an annulus or of a sector of one are.
    Which to use depends on the shape of the pupil stop:
    a pupil which fills its box, such as a rectangle, is sampled evenly
    by the first, while a thin annulus, such as the pupil of a grazing
    incidence telescope, is almost entirely missed by it and is
    resolved by the second.  See :doc:`/stop_finding`.
    """

    kwargs_plot: None | dict[str, Any] = None
    """
    Additional keyword arguments used by default in :meth:`plot`.
    """

    def __post_init__(self):
        if self.object is None:
            self.object = optika.surfaces.Surface()

    @property
    def shape(self) -> dict[str, int]:
        return na.broadcast_shapes(
            *[optika.shape(surface) for surface in self.surfaces],
            optika.shape(self.object),
            optika.shape(self.sensor),
            optika.shape(self.transformation),
        )
