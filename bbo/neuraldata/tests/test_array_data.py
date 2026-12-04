import numpy as np
import pytest

from bbo.neuraldata import (AmbiguousSelectionError, ArrayData, ChannelInfo, DataInfo, DffSettings, EventTrack,
                            NeuralData, NotAvailableError, NotFoundError, Region, Roi, RoiMask, calculate_dff,
                            open_data, raster_scan_offsets, register_format)
from bbo.neuraldata import registry

T, H, W = 12, 8, 10


def movie(offset=0.0):
    return np.arange(T * H * W, dtype=np.float64).reshape(T, H, W) + offset


def box(rows, cols, shape=(H, W)):
    mask = np.zeros(shape, bool)
    mask[rows, cols] = True
    return RoiMask.from_bool(mask)


@pytest.fixture
def data():
    good = np.ones(T, bool)
    good[[3, 7]] = False
    weights = np.zeros((H, W))
    weights[5, 5], weights[6, 7] = 1.0, 3.0
    rois = [Roi(mask=box(slice(1, 3), slice(1, 4)), name="cell", type="Neuron"),
            Roi(mask=RoiMask.from_image(weights), name="component", plane=1),
            Roi(mask=box(slice(0, 2), slice(0, 2)), name="other plane", plane=2)]
    times = 0.5 + 0.1 * np.arange(T)
    return ArrayData({"green": movie(), "red": movie(1000.0)}, frame_times=times, good_frames=good, rois=rois,
                     events={"stimulus": [0.9, 0.6]}, planes={"red": 2})


def test_channels(data):
    green, red = data.channels
    assert (green.key, green.number, green.plane, green.shape) == ("green", 1, 1, (T, H, W))
    assert data.channel() == green and data.channel(2) == red and data.channel("red") == red
    assert data.channel(plane=2) == red and data.channel(red) == red and data.planes == (1, 2)
    with pytest.raises(NotFoundError):
        data.channel(3)
    with pytest.raises(NotFoundError):
        data.channel(1, plane=2)
    with pytest.raises(TypeError):
        data.channel(1.0)
    with pytest.raises(NotFoundError):
        data.channel(ChannelInfo("blue", "blue", (1, 1, 1)))
    assert data.frame_period() == pytest.approx(0.1) and data.n_frames() == T and data.frame_shape() == (H, W)


def test_ambiguous_default_channel():
    class Two(ArrayData):
        @property
        def channels(self):
            return tuple(ChannelInfo(channel.key, channel.name, channel.shape, number=1) for channel in self._channels)

    two = Two({"a": movie(), "b": movie()})
    with pytest.raises(AmbiguousSelectionError):
        two.channel()
    with pytest.raises(AmbiguousSelectionError):
        two.channel(1)
    assert two.channel("b").key == "b"


def test_frame_selection(data):
    assert np.array_equal(data.select_frames(), [0, 1, 2, 4, 5, 6, 8, 9, 10, 11])
    assert np.array_equal(data.select_frames(rejected="keep"), np.arange(T))
    assert np.array_equal(data.select_frames(frames=[7, 2, -1], rejected="keep"), [2, 7, 11])  # recording order
    assert np.array_equal(data.select_frames(frames=[7, 2, -1]), [2, 11])
    assert np.array_equal(data.select_frames(frames=slice(0, 5)), [0, 1, 2, 4])
    assert np.array_equal(data.select_frames(time_range=(0.65, 1.05)), [2, 4, 5])  # times 0.5 + 0.1 i
    assert np.array_equal(data.select_frames(time_range=(1.0, 1.0)), [5])  # both ends included
    assert np.array_equal(data.select_frames(frames=slice(4, None), time_range=(0.65, 1.05)), [4, 5])  # both apply
    mask = np.zeros(T, bool)
    mask[[0, 3]] = True
    assert np.array_equal(data.select_frames(frames=mask, rejected="nan"), [0, 3])
    assert data.select_frames(frames=[]).size == 0
    with pytest.raises(IndexError):
        data.select_frames(frames=[T])
    with pytest.raises(ValueError):
        data.select_frames(frames=mask[:-1])
    with pytest.raises(ValueError):
        data.select_frames(time_range=(1.0, 0.5))
    with pytest.raises(ValueError):
        data.select_frames(rejected="drop")


def test_movie(data):
    region = Region(2, 5, 3, 7)
    result = data.movie(region=region, frames=slice(2, 5))
    assert np.array_equal(result.frame_indices, [2, 4]) and result.good.all()
    assert np.array_equal(result.data, movie()[[2, 4], 2:5, 3:7]) and result.region == region
    assert np.allclose(result.times, [0.7, 0.9]) and result.channel.key == "green" and len(result) == 2
    result.data[:] = 0  # the caller's own copy
    assert data.movie(frames=[2]).data.any()
    kept = data.movie("red", frames=slice(2, 5), rejected="nan", region=(slice(2, 5), slice(3, 7)))
    assert np.isnan(kept.data[1]).all() and not kept.good[1] and kept.data[0, 0, 0] == movie(1000.0)[2, 2, 3]
    assert data.movie(frames=[], dtype=np.float32).data.shape == (0, H, W)
    assert data.movie(frames=[0], dtype=np.float32).data.dtype == np.float32
    with pytest.raises(ValueError):
        data.movie(frames=[3], rejected="nan", dtype=np.int32)
    with pytest.raises(ValueError):
        data.movie(region=Region(0, H + 1, 0, 2))
    chunks = list(data.iter_movie(chunk_size=3, region=region))
    assert [len(chunk) for chunk in chunks] == [3, 3, 3, 1]
    assert np.array_equal(np.concatenate([chunk.data for chunk in chunks]), data.movie(region=region).data)
    assert np.allclose(data.average_image(region=region), movie()[data.select_frames(), 2:5, 3:7].mean(axis=0))
    assert np.isnan(data.average_image(frames=[3])).all()  # only a rejected frame


def test_lazy_arrays(tmp_path):
    path = tmp_path / "movie.npy"
    np.save(path, movie())
    lazy = ArrayData(np.load(path, mmap_mode="r"))
    assert lazy.channel().time_unit == "frames" and np.array_equal(lazy.frame_times(), np.arange(T))
    assert np.array_equal(lazy.movie(frames=[1, 5], region=Region(0, 2, 0, 2)).data, movie()[[1, 5], :2, :2])
    assert np.array_equal(lazy.movie(frames=slice(1, 4)).data, movie()[1:4])


def test_rois(data):
    assert [roi.name for roi in data.rois()] == ["cell", "component"]
    assert [roi.name for roi in data.rois("red")] == ["cell", "other plane"]  # ROIs without a plane: on all
    assert data.rois(types="neuron")[0].name == "cell" and data.roi("component").name == "component"
    assert data.roi(data.rois()[0].roi_id[:6]) == data.rois()[0]
    with pytest.raises(NotFoundError):
        data.roi("other plane")  # not on the default channel's plane


def test_roi_traces(data):
    cell, component = data.rois()
    traces = data.roi_traces()
    expected = movie()[data.select_frames()]
    assert traces.values.shape == (10, 2) and traces.kind == "mean" and traces.unit == "a.u."
    assert np.allclose(traces.trace("cell"), expected[:, 1:3, 1:4].mean(axis=(1, 2)))
    assert np.allclose(traces.trace(component), (expected[:, 5, 5] + 3 * expected[:, 6, 7]) / 4)
    assert np.array_equal(traces.time_offsets, [0, 0]) and np.array_equal(traces.roi_times()[:, 0], traces.times)
    assert traces.dff is None
    drawn = box(slice(0, 8), slice(9, 10))  # ROIs from elsewhere: a mask
    with_nan = data.roi_traces(rois=[drawn, "cell"], rejected="nan", chunk_size=4)
    assert np.isnan(with_nan.values[[3, 7]]).all() and with_nan.rois[1] == cell
    assert np.allclose(with_nan.values[0, 0], movie()[0, :, 9].mean())
    assert data.roi_traces(rois=[]).values.shape == (10, 0)
    assert data.trace_kinds() == ("mean", "dff")
    with pytest.raises(NotAvailableError):
        data.roi_traces(kind="residual")
    with pytest.raises(ValueError):
        data.roi_traces(rois=[cell, cell])
    with pytest.raises(ValueError):
        data.roi_traces(rois=[box(slice(0, 1), slice(0, 1), shape=(4, 4))])
    with pytest.raises(ValueError):
        data.roi_traces(rois=[Roi(mask=drawn, plane=2)])  # the default channel images plane 1
    assert data.roi_traces("red", rois=[Roi(mask=drawn, plane=2)]).n_rois == 1


def test_dff(data):
    means = data.roi_traces(rejected="nan").values  # all frames, rejected ones NaN
    times = data.frame_times()
    dff = data.roi_traces(kind="dff", rejected="keep")
    assert dff.unit == "percent" and dff.dff == DffSettings() and np.isnan(dff.values[[3, 7]]).all()
    assert np.array_equal(dff.values, calculate_dff(means, DffSettings(), times=times), equal_nan=True)
    assert np.array_equal(data.roi_traces(kind="dff").values, dff.values[data.select_frames()])
    # The baseline is that of the whole recording, whatever is selected.
    assert np.array_equal(data.roi_traces(kind="dff", time_range=(1.0, 2.0)).values,
                          dff.values[data.select_frames(time_range=(1.0, 2.0))])
    settings = DffSettings(window=0.5, baseline_sigma=0.1, units="seconds")
    moving = data.roi_traces(kind="dff", dff=settings, rejected="keep")
    assert moving.dff == settings
    assert np.array_equal(moving.values, calculate_dff(means, settings, times=times), equal_nan=True)
    assert data.roi_traces(kind="dff", rois=[]).values.shape == (10, 0)
    with pytest.raises(ValueError):
        data.roi_traces(dff=settings)  # settings for kind="dff" only
    with pytest.raises(ValueError):
        ArrayData(movie()).roi_traces(kind="dff", rois=[data.rois()[0]], dff=settings)  # no times in seconds

    own = DffSettings(baseline_sigma=0)
    joined = ArrayData(movie(), segment_starts=[6], dff=own)  # two recordings, its own default settings
    assert joined.segment_starts() == (6,) and joined.dff_settings() == own
    cell = data.rois()[0]
    result = joined.roi_traces(kind="dff", rois=[cell])
    raw = joined.roi_traces(rois=[cell]).values[:, 0]
    assert result.dff == own
    assert np.allclose(result.values[:, 0], np.concatenate([calculate_dff(raw[:6], own), calculate_dff(raw[6:], own)]))


class Saved(ArrayData):
    """A source with saved df/f0 of its own ROIs."""

    def _stored_traces(self, channel, rois, kind):
        if kind != "dff":
            return None
        return [np.full(channel.n_frames, 7.0) if roi.name == "cell" else None for roi in rois]


def test_saved_dff(data):
    cell, component = data.rois()
    saved = Saved(movie(), rois=[cell, component])
    used = saved.roi_traces(kind="dff", rois=[cell])
    assert used.dff is None and np.array_equal(used.values, np.full((T, 1), 7.0))  # as saved
    calculated = saved.roi_traces(kind="dff", rois=[cell], dff=DffSettings())  # explicit settings: calculated
    assert calculated.dff == DffSettings() and not np.allclose(calculated.values, 7.0)
    mixed = saved.roi_traces(kind="dff")  # not saved for all: calculated for all, alike
    assert mixed.dff == DffSettings() and np.allclose(mixed.values[:, 0], calculated.values[:, 0])


def test_scan_time_offsets():
    offsets = raster_scan_offsets((2, 3), 0.6)
    assert np.allclose(offsets, [[0.05, 0.15, 0.25], [0.35, 0.45, 0.55]])
    roi = Roi(mask=RoiMask((2, 3), [0, 1], [0, 2], [1.0, 3.0]))
    data = ArrayData(np.zeros((4, 2, 3)), frame_times=np.arange(4) * 0.6, pixel_time_offsets=offsets, rois=[roi])
    traces = data.roi_traces()
    assert traces.time_offsets[0] == pytest.approx((0.05 + 3 * 0.55) / 4)
    assert np.allclose(traces.roi_times()[:, 0], traces.times + traces.time_offsets[0])
    assert np.allclose(data.pixel_time_offsets(region=Region(1, 2, 1, 3)), [[0.45, 0.55]])
    assert ArrayData(np.zeros((4, 2, 3))).pixel_time_offsets() is None


def test_data_mask_and_region_around(data):
    assert data.data_mask().all() and data.data_mask(region=Region(0, 2, 0, 3)).shape == (2, 3)
    valid = np.ones((H, W), bool)
    valid[:, 0] = False
    masked = ArrayData(movie(), data_mask=valid)
    assert np.array_equal(masked.data_mask(region=Region(0, 2, 0, 2)), [[False, True], [False, True]])
    cell = data.rois()[0]  # rows 1:3, columns 1:4
    assert data.region_around(cell, 0.5) == Region(0, 4, 1, 4)
    assert data.region_around(cell.mask, 1.0) == Region(0, 5, 0, 6)


def test_events(data):
    assert np.array_equal(data.event_track("stimulus").times, [0.6, 0.9])  # sorted
    assert np.array_equal(data.spike_times(), [0.6, 0.9])  # the only event track
    assert ArrayData(movie()).spike_times().size == 0
    tracks = [EventTrack("a", "stimulus", [1.0]), EventTrack("b", "cell", [2.0, 3.0], kind="spikes"),
              EventTrack("c", "other", [4.0])]
    several = ArrayData(movie(), events=tracks)
    assert np.array_equal(several.spike_times(), [2.0, 3.0])  # the only spike track
    assert np.array_equal(several.spike_times("c"), [4.0]) and several.event_track("other").key == "c"
    no_spikes = ArrayData(movie(), events=[tracks[0], tracks[2]])
    with pytest.raises(AmbiguousSelectionError):
        no_spikes.spike_times()
    with pytest.raises(NotFoundError):
        no_spikes.event_track("x")


def test_add_rois(data):
    new = Roi(mask=box(slice(6, 8), slice(0, 3)), name="new")
    assert data.add_rois([new]) == (new,)
    assert data.rois()[-1] == new and data.roi_traces(rois=["new"]).n_rois == 1
    with pytest.raises(ValueError):
        data.add_rois([new])  # its ID is taken
    with pytest.raises(ValueError):
        data.add_rois([Roi(mask=new.mask, plane=2)])  # the default channel images plane 1
    with pytest.raises(ValueError):
        data.add_rois([Roi(mask=box(slice(0, 1), slice(0, 1), shape=(3, 3)))])


def test_construction_errors():
    with pytest.raises(ValueError):
        ArrayData({})
    with pytest.raises(ValueError):
        ArrayData(np.zeros((3, 4)))
    with pytest.raises(ValueError):
        ArrayData(movie(), frame_times=np.arange(T - 1))
    with pytest.raises(ValueError):
        ArrayData({"a": movie()}, planes={"b": 2})
    with pytest.raises(ValueError):
        ArrayData(movie(), rois=[Roi(mask=box(slice(0, 1), slice(0, 1), shape=(3, 3)))])
    with pytest.raises(ValueError):
        ArrayData(movie(), segment_starts=[T]).segment_starts()


class Minimal(NeuralData):
    """The least a source implements."""

    def __init__(self, frames):
        self.frames = frames

    @property
    def info(self):
        return DataInfo("minimal", ("minimal.file",))

    @property
    def channels(self):
        return (ChannelInfo("only", "Only", self.frames.shape, number=None),)

    def _frame_times(self, channel):
        return np.arange(len(self.frames)) * 0.5

    def _read_frames(self, channel, indices, region):
        return self.frames[indices][:, region.slices[0], region.slices[1]]

    @classmethod
    def from_path(cls, path, **options):
        return cls(np.full((3, 2, 2), float(options.get("value", 0))))


def test_minimal_source_and_registry(tmp_path):
    minimal = Minimal(movie())
    assert minimal.channel().key == "only" and minimal.rois() == ()
    roi = Roi(mask=box(slice(0, 2), slice(0, 2)))
    assert np.allclose(minimal.roi_traces(rois=[roi]).values[:, 0], movie()[:, :2, :2].mean(axis=(1, 2)))
    assert minimal.roi_traces(rois=[roi], kind="dff").values.shape == (T, 1)  # df/f0 for every source
    assert "minimal.file" in repr(minimal)
    with pytest.raises(NotAvailableError):
        minimal.add_rois([roi])
    before = list(registry._FORMATS)
    try:
        register_format("minimal", ".MIN", Minimal)
        with open_data(tmp_path / "x.min", value=2) as opened:
            assert opened.movie().data.mean() == 2
        register_format("broken", ".broken", "no_such_module_here:Source", install="nothing")
        with pytest.raises(NotAvailableError, match="pip install nothing"):
            open_data("file.broken")
        with pytest.raises(NotAvailableError):
            open_data("file.unknown")
    finally:
        registry._FORMATS[:] = before
    assert [item.name for item in registry.formats()] == ["bob2"]
