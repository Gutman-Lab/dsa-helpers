"""Area components for polygon Dice, including background from unions."""

import pytest
from shapely.geometry import Polygon, box
from shapely.geometry import mapping
from shapely.ops import unary_union

from dsa_helpers.girder_utils import (
    calculate_dice_components,
    calculate_dice_from_annotations,
)

CLASSES = ["gray_matter", "white_matter", "leptomeninges"]


def _feature(geom, label: str) -> dict:
    return {
        "type": "Feature",
        "geometry": mapping(geom),
        "properties": {"label": {"value": label}},
    }


def _doc(*pairs: tuple) -> dict:
    return {
        "type": "FeatureCollection",
        "features": [_feature(geom, label) for geom, label in pairs],
    }


def test_per_class_areas_and_missing_class():
    gt = _doc(
        (box(0, 0, 50, 20), "gray_matter"),  # 1000
        (box(0, 0, 10, 10), "white_matter"),  # 100
    )
    inf = _doc(
        (box(40, 0, 80, 20), "gray_matter"),  # overlap 10x20 = 200
        (box(0, 0, 4, 10), "white_matter"),  # overlap 40
    )

    components = calculate_dice_components(gt, inf, CLASSES)

    assert list(components) == CLASSES
    assert components["gray_matter"] == pytest.approx(
        {"intersection": 200.0, "gt_area": 1000.0, "inf_area": 800.0}
    )
    assert components["white_matter"] == pytest.approx(
        {"intersection": 40.0, "gt_area": 100.0, "inf_area": 40.0}
    )
    assert components["leptomeninges"] == pytest.approx(
        {"intersection": 0.0, "gt_area": 0.0, "inf_area": 0.0}
    )
    assert "background" not in components


def test_ignore_pixels_drop_out_of_every_class_area():
    # Overlap is x=0..50. Ignore removes x=0..10 from both sides.
    gt = _doc(
        (box(0, 0, 50, 100), "gray_matter"),
        (box(0, 0, 10, 100), "ignore"),
    )
    inf = _doc((box(0, 0, 60, 100), "gray_matter"))

    components = calculate_dice_components(
        gt, inf, ["gray_matter"], ignore_class="ignore"
    )

    assert components["gray_matter"] == pytest.approx(
        {"intersection": 4000.0, "gt_area": 4000.0, "inf_area": 5000.0}
    )


def test_foreground_dice_matches_existing_scores():
    gt = _doc(
        (box(0, 0, 50, 100), "gray_matter"),
        (box(0, 80, 20, 100), "white_matter"),
        (box(0, 0, 10, 100), "ignore"),
    )
    inf = _doc(
        (box(0, 0, 60, 100), "gray_matter"),
        (box(0, 90, 30, 100), "white_matter"),
    )
    classes = ["gray_matter", "white_matter", "leptomeninges"]

    components = calculate_dice_components(gt, inf, classes)
    scores, weighted = calculate_dice_from_annotations(
        gt, inf, classes, ignore_class="ignore"
    )

    weights = []
    dice_values = []
    for label in classes:
        part = components[label]
        total = part["gt_area"] + part["inf_area"]
        dice = 1.0 if total == 0 else 2 * part["intersection"] / total
        assert scores[label] == pytest.approx(dice)
        weights.append(part["gt_area"])
        dice_values.append(dice)

    weight_sum = sum(weights)
    expected = sum(d * w for d, w in zip(dice_values, weights)) / weight_sum
    assert weighted == pytest.approx(expected)


def test_background_matches_complement_and_union_formula():
    image = box(0, 0, 100, 80)
    gt_gray = box(0, 0, 40, 80)
    gt_white = box(10, 10, 70, 50)
    pred_gray = box(30, 0, 90, 80)
    ignore = box(0, 0, 100, 10)
    gt = _doc(
        (gt_gray, "gray_matter"),
        (gt_white, "white_matter"),
        (ignore, "ignore"),
    )
    inf = _doc((pred_gray, "gray_matter"))

    gt_union = unary_union([gt_gray, gt_white]).difference(ignore)
    pred_union = pred_gray.difference(ignore)
    valid = image.difference(ignore)
    bg_gt = valid.difference(gt_union)
    bg_pred = valid.difference(pred_union)
    complement = {
        "intersection": bg_gt.intersection(bg_pred).area,
        "gt_area": bg_gt.area,
        "inf_area": bg_pred.area,
    }
    valid_area = image.area - ignore.area
    covered = unary_union([gt_union, pred_union]).area
    formula = {
        "intersection": valid_area - covered,
        "gt_area": valid_area - gt_union.area,
        "inf_area": valid_area - pred_union.area,
    }

    components = calculate_dice_components(
        gt,
        inf,
        ["gray_matter", "white_matter"],
        background=True,
        image_shape=(100, 80),
    )

    assert components["background"] == pytest.approx(complement)
    assert components["background"] == pytest.approx(formula)


def test_overlapping_classes_count_once_in_background():
    # Each class is 6000, but their union is the whole 100x100 slide.
    gt = _doc(
        (box(0, 0, 60, 100), "gray_matter"),
        (box(40, 0, 100, 100), "white_matter"),
    )
    inf = _doc()

    components = calculate_dice_components(
        gt,
        inf,
        ["gray_matter", "white_matter"],
        background=True,
        image_shape=(100, 100),
    )

    assert components["gray_matter"]["gt_area"] == pytest.approx(6000.0)
    assert components["white_matter"]["gt_area"] == pytest.approx(6000.0)
    assert components["background"] == pytest.approx(
        {"intersection": 0.0, "gt_area": 0.0, "inf_area": 10000.0}
    )


def test_hole_in_foreground_is_background():
    ring = Polygon(
        [(0, 0), (100, 0), (100, 100), (0, 100)],
        [[(40, 40), (60, 40), (60, 60), (40, 60)]],
    )
    components = calculate_dice_components(
        _doc((ring, "gray_matter")),
        _doc(),
        ["gray_matter"],
        background=True,
        image_shape=(100, 100),
    )

    assert components["gray_matter"]["gt_area"] == pytest.approx(9600.0)
    assert components["background"] == pytest.approx(
        {"intersection": 400.0, "gt_area": 400.0, "inf_area": 10000.0}
    )


def test_ignore_is_not_background():
    gt = _doc(
        (box(0, 0, 50, 100), "gray_matter"),
        (box(0, 0, 10, 100), "ignore"),
    )
    inf = _doc((box(10, 0, 60, 100), "gray_matter"))

    components = calculate_dice_components(
        gt,
        inf,
        ["gray_matter"],
        background=True,
        image_shape=(100, 100),
    )

    # Valid area is 9000. Remaining foreground is x=10..50 (gt) and
    # x=10..60 (pred), so the union is 5000 and background is x=60..100.
    assert components["gray_matter"] == pytest.approx(
        {"intersection": 4000.0, "gt_area": 4000.0, "inf_area": 5000.0}
    )
    assert components["background"] == pytest.approx(
        {"intersection": 4000.0, "gt_area": 5000.0, "inf_area": 4000.0}
    )


def test_labels_outside_classes_are_dropped():
    gray = box(0, 0, 50, 100)
    other = box(50, 0, 100, 100)
    without = calculate_dice_components(
        _doc((gray, "gray_matter")),
        _doc(),
        ["gray_matter"],
        background=True,
        image_shape=(100, 100),
    )
    with_other = calculate_dice_components(
        _doc((gray, "gray_matter"), (other, "artifact")),
        _doc((other, "artifact")),
        ["gray_matter"],
        background=True,
        image_shape=(100, 100),
    )

    assert with_other == pytest.approx(without)
    assert with_other["background"]["gt_area"] == pytest.approx(5000.0)


def test_empty_slide_background_is_the_whole_image():
    components = calculate_dice_components(
        _doc(),
        _doc(),
        CLASSES,
        background=True,
        image_shape=(20, 30),
    )

    assert components["background"] == pytest.approx(
        {"intersection": 600.0, "gt_area": 600.0, "inf_area": 600.0}
    )


def test_background_requires_shape_and_cannot_be_a_class():
    gt = _doc()
    inf = _doc()
    with pytest.raises(ValueError, match="image_shape"):
        calculate_dice_components(gt, inf, CLASSES, background=True)
    with pytest.raises(ValueError, match="positive"):
        calculate_dice_components(
            gt, inf, CLASSES, background=True, image_shape=(0, 10)
        )
    with pytest.raises(ValueError, match="background"):
        calculate_dice_components(
            gt,
            inf,
            ["gray_matter", "background"],
            background=True,
            image_shape=(10, 10),
        )
    with pytest.raises(ValueError, match="ignore_class"):
        calculate_dice_components(gt, inf, ["gray_matter", "ignore"])
