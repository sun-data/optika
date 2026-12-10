import pytest
import abc
import dataclasses
import pathlib
import numpy as np
import matplotlib.axes
import matplotlib.pyplot as plt
import astropy.units as u
import named_arrays as na
import ezdxf
import optika

transformation_parameterization = [
    None,
    na.transformations.Cartesian3dTranslation(x=5 * u.mm),
    # A translation along z. Every other entry leaves z unchanged, which is
    # what let a sag intercept solved in the wrong frame go unnoticed.
    na.transformations.Cartesian3dTranslation(z=7 * u.mm),
    na.transformations.TransformationList(
        [
            na.transformations.Cartesian3dTranslation(x=5 * u.mm),
            na.transformations.Cartesian3dRotationZ(53 * u.deg),
            na.transformations.Cartesian3dTranslation(x=6 * u.mm),
        ]
    ),
    na.transformations.Cartesian3dRotationZ(
        na.ScalarLinearSpace(0 * u.deg, 90 * u.deg, axis="transformation", num=3)
    ),
    na.transformations.Cartesian3dRotationZ(
        na.NormalUncertainScalarArray(53 * u.deg, width=5 * u.deg)
    ),
]

kwargs_plot_parameterization = [
    dict(),
    dict(color="red"),
]


class AbstractTestShaped(
    abc.ABC,
):
    def test_shape(self, a: optika.mixins.Shaped):
        result = a.shape
        assert isinstance(result, dict)
        for k in result:
            assert isinstance(k, str)
            assert isinstance(result[k], int)


class AbstractTestReplaceable(
    abc.ABC,
):
    def test_replace(self, a: optika.mixins.Replaceable):
        # replacing nothing is a copy
        result = a.replace()
        assert isinstance(result, type(a))
        assert result is not a

        fields = dataclasses.fields(a)
        if not fields:  # pragma: nocover
            return

        # every field is carried over, and by reference, since the copy is
        # shallow
        for f in fields:
            assert getattr(result, f.name) is getattr(a, f.name)

        # and a field which is named is the one thing which differs
        name = fields[0].name
        sentinel = object()
        result = a.replace(**{name: sentinel})
        assert getattr(result, name) is sentinel
        assert getattr(a, name) is not sentinel


class AbstractTestPrintable(
    abc.ABC,
):
    @pytest.mark.parametrize(
        argnames="prefix",
        argvalues=[None, "   "],
    )
    def test_to_string(
        self,
        a: optika.mixins.Printable,
        prefix: None | str,
    ):
        result = a.to_string(prefix=prefix)
        assert isinstance(result, str)


class AbstractTestPlottable(abc.ABC):
    @pytest.mark.parametrize(
        argnames="ax",
        argvalues=[
            None,
            plt.subplots()[1],
        ],
    )
    @pytest.mark.parametrize(
        argnames="transformation",
        argvalues=transformation_parameterization[:2],
    )
    class TestPlot(abc.ABC):
        def test_plot(
            self,
            a: optika.mixins.Plottable,
            ax: None | matplotlib.axes.Axes | na.ScalarArray,
            transformation: None | na.transformations.AbstractTransformation,
        ):
            result = a.plot(
                ax=ax,
                transformation=transformation,
            )

            if ax is None or ax is np._NoValue:
                ax_normalized = plt.gca()
            else:
                ax_normalized = ax
            ax_normalized = na.as_named_array(ax_normalized)

            for index in ax_normalized.ndindex():
                assert ax_normalized[index].ndarray.has_data()

            assert isinstance(result, (na.AbstractScalar, dict))


class AbstractTestTransformable:
    def test_transformation(self, a: optika.mixins.Transformable):
        t = a.transformation
        if t is not None:
            assert isinstance(t, na.transformations.AbstractTransformation)


class AbstractTestTranslatable(
    AbstractTestTransformable,
):
    def test_translation(
        self,
        a: optika.mixins.Translatable,
    ):
        result = a.translation
        assert na.unit_normalized(result).is_equivalent(u.mm)


@dataclasses.dataclass(eq=False, repr=False)
class Translatable(
    optika.mixins.Translatable,
):
    translation: u.Quantity | na.AbstractCartesian3dVectorArray = 0 * u.mm


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        Translatable(),
        Translatable(na.Cartesian3dVectorArray(1, 2, 3) * u.mm),
    ],
)
class TestTranslatable(
    AbstractTestTranslatable,
):
    pass


class AbstractTestPitchable(
    AbstractTestTransformable,
):
    def test_pitch(
        self,
        a: optika.mixins.Pitchable,
    ):
        result = a.pitch
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert na.unit_normalized(result).is_equivalent(u.deg)


@dataclasses.dataclass(eq=False, repr=False)
class Pitchable(
    optika.mixins.Pitchable,
):
    pitch: u.Quantity | na.AbstractScalar = 0 * u.deg


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        Pitchable(),
        Pitchable(10 * u.deg),
    ],
)
class TestPitchable(
    AbstractTestPitchable,
):
    pass


class AbstractTestYawable(
    AbstractTestTransformable,
):
    def test_yaw(
        self,
        a: optika.mixins.Yawable,
    ):
        result = a.yaw
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert na.unit_normalized(result).is_equivalent(u.deg)


@dataclasses.dataclass(eq=False, repr=False)
class Yawable(
    optika.mixins.Yawable,
):
    yaw: u.Quantity | na.AbstractScalar = 0 * u.deg


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        Yawable(),
        Yawable(10 * u.deg),
    ],
)
class TestYawable(
    AbstractTestYawable,
):
    pass


class AbstractTestRollable(
    AbstractTestTransformable,
):
    def test_roll(
        self,
        a: optika.mixins.Rollable,
    ):
        result = a.roll
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert na.unit_normalized(result).is_equivalent(u.deg)


@dataclasses.dataclass(eq=False, repr=False)
class Rollable(
    optika.mixins.Rollable,
):
    roll: u.Quantity | na.AbstractScalar = 0 * u.deg


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        Rollable(),
        Rollable(10 * u.deg),
    ],
)
class TestRollable(
    AbstractTestRollable,
):
    pass


def dxf_entities(file: pathlib.Path) -> list[tuple]:
    """
    The entities drawn in a DXF file, each as its type, layer, color and
    coordinates.

    The bytes of two files drawing the same entities can still differ, since
    a DXF file records when it was written.
    """
    result = []
    for entity in ezdxf.readfile(file).modelspace():
        kind = entity.dxftype()
        if kind == "POLYLINE":
            points = [tuple(v) for v in entity.points()]
            points.append(entity.is_closed)
        elif kind == "LINE":
            points = [tuple(entity.dxf.start), tuple(entity.dxf.end)]
        elif kind == "POINT":
            points = [tuple(entity.dxf.location)]
        else:  # pragma: nocover
            points = []
        result.append((kind, entity.dxf.layer, entity.dxf.color, points))
    return result


class AbstractTestDxfWritable(
    abc.ABC,
):

    @pytest.mark.parametrize(
        argnames="unit",
        argvalues=[
            u.mm,
        ],
    )
    @pytest.mark.parametrize(
        argnames="transformation",
        argvalues=[
            None,
            na.transformations.Cartesian3dRotationY(23 * u.deg),
        ],
    )
    def test_to_dxf(
        self,
        a: optika.mixins.DxfWritable,
        unit: u.Unit,
        transformation: None | na.transformations.AbstractTransformation,
        tmp_path: pathlib.Path,
    ):
        # a file of its own, so that tests run at once do not write over
        # each other
        file = tmp_path / "test_dwg.dxf"
        a.to_dxf(
            file=file,
            unit=unit,
            transformation=transformation,
        )

        assert file.is_file()

        assert file.stat().st_size > 0

        doc = ezdxf.readfile(file)
        assert doc.units == optika.mixins._dxf_units(unit)
        for entity in doc.modelspace():
            assert entity.dxf.layer in doc.layers

        # A DXF file cannot represent uncertainty, so an object is drawn
        # exactly like its nominal value.
        file_nominal = file.with_stem(f"{file.stem}_nominal")
        na.nominal(a).to_dxf(
            file=file_nominal,
            unit=unit,
            transformation=na.nominal(transformation),
        )
        assert dxf_entities(file) == dxf_entities(file_nominal)

        file.unlink()
        file_nominal.unlink()
