import pickle

import numpy as np
import pytest

from bbo.neuraldata import (PIXEL_MASK_DTYPE, AmbiguousSelectionError, NotFoundError, Region, Roi, RoiMask,
                            find_roi, select_rois, weighted_means)


def square(shape=(8, 10), rows=slice(2, 5), cols=slice(3, 7)):
    mask = np.zeros(shape, bool)
    mask[rows, cols] = True
    return mask


def test_region_basics():
    region = Region(2, 5, 3, 7)
    assert region.shape == (3, 4) and region.slices == (slice(2, 5), slice(3, 7))
    assert Region.from_slices(slice(2, 5), slice(3, None), (8, 7)) == region
    assert Region.from_list(region.to_list()) == region
    assert Region.full((8, 10)).contains(region) and not region.contains(Region.full((8, 10)))
    assert region.union(Region(0, 1, 9, 10)) == Region(0, 5, 3, 10)
    assert region.fits((5, 7)) and not region.fits((4, 7))
    for wrong in ((3, 3, 0, 1), (-1, 2, 0, 1), (0, 1, 2, 1)):
        with pytest.raises(ValueError):
            Region(*wrong)
    with pytest.raises(TypeError):
        Region(0.0, 1, 0, 1)
    with pytest.raises(ValueError):
        Region.from_slices(slice(0, 4, 2), slice(None), (8, 8))


def test_region_around():
    box = Region(10, 20, 10, 14)  # 10 x 4, centre (15, 12)
    assert Region.around(box, 0.5) == Region(10, 20, 7, 17)  # the square hull
    assert Region.around(box, 1.0) == Region(5, 25, 2, 22)  # twice the size
    assert Region.around(box, 1.0, (22, 18)) == Region(5, 22, 2, 18)  # clipped
    assert Region.around(box, 0.0) == box  # never smaller than the box
    assert Region.around(box, 0.5, margin=2) == Region(8, 22, 5, 19)
    assert Region.around(Region(0, 2, 0, 2), 2.0) == Region(0, 5, 0, 5)  # clipped at 0
    with pytest.raises(ValueError):
        Region.around(box, -1)
    with pytest.raises(ValueError):
        Region.around(box, 1, (15, 15))  # the box is not in the frame


def test_mask_constructors_agree():
    image = square()
    mask = RoiMask.from_bool(image)
    assert mask.n_pixels == 12 and mask.is_binary and mask.shape == (8, 10)
    assert np.array_equal(mask.boolean(), image) and np.array_equal(mask.dense(), image)
    assert RoiMask.from_indices(np.flatnonzero(image)[::-1], (8, 10)) == mask  # sorted
    assert RoiMask.from_image(image * 1.0) == mask
    assert RoiMask.from_pixel_mask(mask.to_pixel_mask(), (8, 10)) == mask
    assert mask.to_pixel_mask().dtype == PIXEL_MASK_DTYPE
    records = mask.to_pixel_mask()
    assert np.array_equal(records["x"], mask.cols) and np.array_equal(records["y"], mask.rows)  # x is the column
    triples = np.column_stack([mask.cols, mask.rows, np.ones(12)])
    assert RoiMask.from_pixel_mask(triples, (8, 10)) == mask
    assert RoiMask.from_pixel_mask(triples[:, :2], (8, 10)) == mask
    empty = RoiMask.from_bool(np.zeros((3, 3)))
    assert empty.n_pixels == 0 and empty.effective_area == 0
    assert RoiMask.from_pixel_mask(np.empty((0, 3)), (3, 3)) == empty


def test_weighted_mask():
    weights = np.zeros((6, 6))
    weights[2, 2], weights[2, 3], weights[3, 3] = 4.0, 2.0, np.nan
    weights[0, 0] = -1.0  # not a weight
    mask = RoiMask.from_image(weights)
    assert mask.n_pixels == 2 and not mask.is_binary
    assert mask.center() == pytest.approx((2.0, 2 + 1 / 3))
    assert mask.effective_area == pytest.approx(36 / 20)
    assert mask.bounding_box() == Region(2, 3, 2, 4)
    assert RoiMask.from_image(weights, threshold=3).n_pixels == 1
    assert mask.thresholded(0.6).n_pixels == 1 and mask.binarized().is_binary
    records = mask.to_pixel_mask()
    assert RoiMask.from_pixel_mask(records, (6, 6)) == mask  # weights survive float32 here


def test_mask_validation():
    with pytest.raises(ValueError):
        RoiMask((4, 4), [0, 0], [1, 1], [1, 1])  # duplicate
    with pytest.raises(ValueError):
        RoiMask((4, 4), [0], [4], [1])  # outside
    with pytest.raises(ValueError):
        RoiMask((4, 4), [0], [1], [0])  # weight 0
    with pytest.raises(ValueError):
        RoiMask((4, 4), [0], [1], [np.inf])
    with pytest.raises(TypeError):
        RoiMask((4, 4), [0.5], [1], [1])
    with pytest.raises(ValueError):
        RoiMask.from_indices([16], (4, 4))
    mask = RoiMask((4, 4), [0], [1], [2])
    with pytest.raises(ValueError):
        mask.weights[0] = 3  # read-only


def test_crop_and_uncrop():
    mask = RoiMask.from_image(square() * np.arange(1, 11)[None, :])
    region = Region(1, 6, 4, 9)
    cropped = mask.cropped(region)
    assert cropped.shape == (5, 5)
    assert np.array_equal(cropped.dense(), mask.dense()[region.slices])
    back = cropped.uncropped(region, (8, 10))
    assert np.array_equal(back.dense(), np.where(_inside(region), mask.dense(), 0))
    with pytest.raises(ValueError):
        cropped.uncropped(Region(0, 4, 0, 4), (8, 10))
    with pytest.raises(ValueError):
        mask.cropped(Region(0, 9, 0, 3))


def _inside(region, shape=(8, 10)):
    inside = np.zeros(shape, bool)
    inside[region.slices] = True
    return inside


def test_weighted_means():
    rng = np.random.default_rng(0)
    frames = rng.normal(size=(5, 8, 10))
    binary = RoiMask.from_bool(square())
    weights = np.zeros((8, 10))
    weights[1, 1], weights[4, 6] = 1.0, 3.0
    weighted = RoiMask.from_image(weights)
    means = weighted_means(frames, [binary, weighted, RoiMask.from_bool(np.zeros((8, 10)))])
    assert np.allclose(means[:, 0], frames[:, 2:5, 3:7].mean(axis=(1, 2)))
    assert np.allclose(means[:, 1], (frames[:, 1, 1] + 3 * frames[:, 4, 6]) / 4)
    assert np.isnan(means[:, 2]).all()
    frames[0, 4, 6] = np.nan  # left out with its weight
    frames[1, 1, 1] = frames[1, 4, 6] = np.nan  # no finite pixel
    means = weighted_means(frames, [weighted])
    assert means[0, 0] == pytest.approx(frames[0, 1, 1]) and np.isnan(means[1, 0])
    assert np.allclose(weighted_means(frames[2], [weighted]), means[2])  # a single frame
    with pytest.raises(ValueError):
        weighted_means(frames[:, :4], [weighted])


def test_roi_identity_and_edit():
    mask = RoiMask.from_bool(square())
    roi = Roi(mask=mask, name="cell", type="Neuron", tags=[" cell-attached ", "x", "x"], plane=2,
              outline=[(3, 2), (7, 2), (7, 5), (3, 5)], source={"method": "drawn", "nested": [1]})
    assert roi.tags == ("cell-attached", "x") and roi.has_tag("Cell-Attached")
    assert roi.outline[0] == (3.0, 2.0) and not roi.is_weighted and roi.shape == (8, 10)
    edited = roi.edited(mask=RoiMask.from_bool(square(rows=slice(1, 5))))
    assert edited.neuron_id == roi.neuron_id and edited.roi_id != roi.roi_id
    assert edited.outline is None and edited.name == "cell"  # the old outline does not fit the new mask
    renamed = roi.edited(name="other")
    assert renamed.outline == roi.outline and renamed.roi_id != roi.roi_id
    assert pickle.loads(pickle.dumps(roi)) == roi and hash(roi) == hash(pickle.loads(pickle.dumps(roi)))
    assert {roi, roi} == {roi}
    for wrong in ({"roi_id": ""}, {"plane": 0}, {"tags": "x"}, {"outline": [(0, 0), (1, 1)]}, {"tags": [""]}):
        with pytest.raises(ValueError):
            Roi(mask=mask, **wrong)
    with pytest.raises(TypeError):
        Roi(mask=square())


def test_select_and_find():
    mask = RoiMask.from_bool(square())
    rois = [Roi(mask=mask, name="a", roi_id="aa11", neuron_id="n1", type="Neuron"),
            Roi(mask=mask, name="b", roi_id="ab22", neuron_id="n2", type="Neuropil", tags=["no analysis"]),
            Roi(mask=mask, name="c", roi_id="b333", neuron_id="n3", type="neuron", tags=["cell-attached"])]
    assert select_rois(rois, ids=["b3", "aa"]) == (rois[2], rois[0])  # prefixes, in the order given
    assert select_rois(rois, neuron_ids="n2") == (rois[1],)
    assert select_rois(rois, names=["c"]) == (rois[2],)
    assert select_rois(rois, types="NEURON") == (rois[0], rois[2])  # case-insensitive
    assert select_rois(rois, exclude_tags="No Analysis") == (rois[0], rois[2])
    assert select_rois(rois, tags=["cell-attached"]) == (rois[2],)
    assert select_rois(rois, ids=["aa", "b3"], types="Neuron", exclude_tags="cell-attached") == (rois[0],)
    with pytest.raises(AmbiguousSelectionError):
        select_rois(rois, ids="a")
    with pytest.raises(NotFoundError):
        select_rois(rois, ids="zz")
    with pytest.raises(ValueError):
        select_rois(rois, ids="aa", names="a")
    with pytest.raises(ValueError):
        select_rois(rois, ids=["aa", "aa11"])
    with pytest.raises(NotFoundError):
        select_rois(rois, names="ROI")  # names are not prefixes
    assert find_roi(rois, "ab") is rois[1] and find_roi(rois, "n3") is rois[2] and find_roi(rois, "a") is rois[0]
