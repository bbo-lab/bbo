# bbo.neuraldata

One interface to neural imaging data: channels of frames with their times and rejected
frames, ROIs as weight masks, ROI traces (means and df/f0), and event times (e.g. spikes),
whatever the file format or tool. The successor of MATLAB's
`behaviortracking.brain.neuralimaging` and `bob.Bobdata`. Analyses written against
`NeuralData` (e.g. `cascadenmf.neuraldata`) work on every source.

It needs Python 3.10 or later and numpy only, and imports no tool. Sources of tools live
with the tools: `richard.neuraldata.RichardData` reads richard's workspaces (bob2), and
`open_data` finds it by the file name.

```python
from bbo.neuraldata import open_data

with open_data("recording.bob2") as data:                   # chooses the source by the file name
    data.channels                                            # ChannelInfo: key, name, number, plane, shape, ...
    rois = data.rois(types="Neuron", exclude_tags="no analysis")
    traces = data.roi_traces(rois=rois)                      # frames x ROIs; rejected frames left out
    traces.trace("ROI 0"), traces.times, traces.frame_indices
    dff = data.roi_traces(rois=rois, kind="dff", rejected="nan")   # df/f0 in percent
    region = data.region_around(rois[0], factor=1.0)         # MATLAB's boundary_factor
    movie = data.movie(region=region, time_range=(10.0, 20.0))  # Movie: data, times, frame_indices, good
    data.spike_times()
```

`ArrayData` puts the same interface on arrays: numpy arrays, memory maps, h5py or zarr
datasets (frames are read only when needed):

```python
from bbo.neuraldata import ArrayData, Roi, RoiMask
data = ArrayData(stack, frame_times=t, good_frames=good, rois=[Roi(mask=RoiMask.from_bool(mask), name="cell")])
data = ArrayData({"green": g, "red": r}, planes={"red": 2})   # several channels
```

## Concepts

- **Arguments, not option structs.** Every method takes the same arguments:
  - `channel`: a `ChannelInfo`, its key or name, or its number. None selects the default
    channel: the lowest-numbered one with a plane, or the source's own choice (richard: the
    workspace's analysis selection). `channel(plane=2)` selects a plane's channel.
  - `frames`: None, a slice, indices or a mask. `time_range=(start, stop)` includes both
    ends. Given together, both apply. Frames always come in recording order.
  - `rejected`: `"exclude"` (default, as bob) leaves rejected frames out, `"keep"` keeps them,
    and `"nan"` keeps them as NaN. Results always say which frames were good.
  - `region`: a `Region`, or (rows, columns) slices.
- **Typed results.** `Movie` and `RoiTraces` carry their values with `times`,
  `frame_indices`, `good`, the channel and (for traces) the ROIs. Traces are
  (frames × ROIs), as in NWB and richard.
- **Coordinates.** Pixel indices are (row, column), 0-based. A `Region` is
  rows `top:bottom` and columns `left:right`, stops exclusive. Outlines are (x, y)
  image coordinates in which pixel (r, c) covers [c, c+1] × [r, r+1].
- **ROI identity** (as in richard and bob):
  - `roi_id` names one mask, and an edit gives a new one (`roi.edited(...)`).
  - `neuron_id` names what the ROI shows. It stays across edits, and across files that contain the same neuron.
  - Both can be given as unique prefixes (`data.roi("3f2a")`, `rois(ids=[...])`), and names exactly.
  - `type` is one of `ROI_TYPES` or another text. `tags` are free texts, e.g. `CELL_ATTACHED` and `NO_ANALYSIS` (bob's "Neuron w/cell-attached" and "Neuron (no analysis)").
- **ROIs from anywhere.** `roi_traces(rois=...)` takes the data's ROIs, ROIs from elsewhere (drawn ones, factorisation
  components, ROIs of another session of the same field of view) or bare `RoiMask`s.
- **Trace kinds** (`trace_kinds()` lists them):
  - `"mean"`: the weighted pixel mean. A source returns its saved means when it has them, and otherwise they are read from the frames.
  - `"dff"`: df/f0 in percent, see below.
  - Other kinds come from the source or from analyses; `cascadenmf` adds `"residual"`.
- **Scan timing.** `RoiTraces.time_offsets` gives, per ROI, how long after the frame time its pixels were scanned (bob's `rel_t`), or 0 when the source doesn't know. `pixel_time_offsets()` gives this per pixel, and `raster_scan_offsets` computes it for a line-by-line scan.
- **Joined recordings.** `segment_starts()` gives the frames where another recording begins in a channel that joins several (richard's concatenation). df/f0 treats each recording on its own.

## df/f0

`roi_traces(kind="dff")` gives df/f0 = 100 (F − F0) / F0 for every source and every ROI,
including ROIs from elsewhere:

- F is the ROI mean minus `offset`. F0 is the mean of the lowest `percentile` percent of
  F after Gaussian smoothing (`baseline_sigma`), in a moving `window`. A window of at least
  about twice the recording gives one baseline for all of it, which is the default.
  `units` says whether `window` and `baseline_sigma` count in `"samples"` or `"seconds"`.
  This is MATLAB bob's `bob_process_kinetics`, and the defaults are richard's and bob's.
- It is calculated from the means of all frames and then selected, so the baseline does
  not depend on `frames`/`time_range`. Rejected frames are left out of the baseline and are
  NaN.
- Settings: `roi_traces(kind="dff", dff=DffSettings(window=..., ...))`. Without them, a
  source's saved df/f0 is used if it has them for all the ROIs. Otherwise df/f0 is
  calculated with `dff_settings()`, the source's own settings: for richard, those of the
  channel's df/f0 track, else the defaults. `RoiTraces.dff` records the settings used
  (None: saved values).
- `calculate_dff(values, settings, times=, starts=)` works on any traces (n,) or (n, k).
  The building blocks `gaussian` and `lower_tail_baseline` are in `bbo.neuraldata.dff`.
- A source whose tool calculates df/f0 itself overrides `_dff_traces`, so the values are the
  tool's. `RichardData` uses richard's own filter, and its values equal `ws.dff`'s.
  `calculate_dff` gives bit-identical results to richard's `track_filters.apply_values`
  (richard's `tests/test_neuraldata.py` checks this), so richard can import it from here.

## Weighted ROIs

A `RoiMask` is a set of pixels with positive weights: rows, columns and weights,
sparse, in a frame of known shape. A binary ROI has weight 1 everywhere. A weighted ROI
can be a factorisation component (cascadenmf, CNMF, suite2p) or an ROI that fades at its
border.

- Traces are weighted means, `sum(w x) / sum(w)`; for binary masks that is the pixel mean.
  NaN pixels are left out together with their weights (`weighted_means`).
- Conversions:
  - `from_bool`, `from_image(weights, threshold=)`, `from_indices`.
  - NWB's `from_pixel_mask` / `to_pixel_mask` (x is the column, y the row) and `dense()`, which is NWB's `image_mask` in (row, column) order.
  - `boolean()`, `binarized()`, `thresholded(fraction)`.
- Geometry:
  - `center()` (weighted), `bounding_box()`, `effective_area` (`(Σw)²/Σw²`).
  - `cropped(region)` and `uncropped(region, shape)` move a mask between the full frame and a region, e.g. a factorised crop.
- `Roi.outline` is optional. Drawn ROIs have one; weight masks usually don't.

## From MATLAB

| MATLAB (`neuralimaging`, `Bobdata`) | here |
|---|---|
| `Bobdata.fromPath` | `open_data(path)` (`register_format` for more formats) |
| `getFilePath(s)`, `getVersion` | `info`: `paths`, `version` (of the content), `reader` (software and version) |
| `getNumberOfChannels`, `opts.channel` | `channels`, `channel(spec, plane=)` |
| `getDimensions` | `channel().shape`, `n_frames()`, `frame_shape()` |
| `getImageTime`, `getDt` | `frame_times()`, `frame_period()` |
| `getGoodFrameMask`, `withrejected` | `good_frames()`, `rejected=` |
| `frame_idxs`, `imagetime`, `opts2frameIdxs` | `frames=`, `time_range=`, `select_frames()` |
| `getMovie` | `movie()`, `iter_movie()` (chunks) |
| `getExtractionRegion`, `boundary_factor`, `cropping`, `extraction_region` | `region=`, `region_around(roi, factor)`, `Region.around` |
| `getDataMask` | `data_mask()` |
| `getROIs`, `getROI`, `getROIMask`, `roin`/`roiuid`/`neuronuid`/`roitypes` | `rois(ids=, neuron_ids=, names=, types=, tags=, exclude_tags=)`, `roi(spec)`, `Roi.mask` |
| `getROIAvg` | `roi_traces()` |
| `getROIDFF0`, `bob_process_kinetics` | `roi_traces(kind="dff", dff=DffSettings(...))`, `calculate_dff` |
| `getROITime` (`rel_t`) | `RoiTraces.time_offsets`, `roi_times()` |
| `getSpikeTime` | `spike_times()`, `event_tracks()` |
| `getChannelContrast` | `ChannelInfo.display_range` |
| `getAvgImage` | `average_image()` (one channel; colour mixing is a GUI's job) |
| `getROICenterOfMass`, `getROIPerimeter` | `roi.mask.center()`, `roi.outline` |

Left out on purpose:
- The processing in the extraction options (`presmooth_s`, `downsample`, `presmooth_t`,
  `conv_t`, `fillNaN_*`, `interpolate_t`; `datatype_fun` is `dtype=`). Analyses preprocess as
  they need, e.g. cascadenmf's own preprocessing.
- Extraction versions (`opts.version`): there is one definition, and sources version their
  content (`info.version`).
- Plotting (`createROIOverview`), motion-correction maps (`maps`), `retrieve_raw_data`,
  `cropNaNs`.
- Not yet: neuropil rings (`getAnnulusMask`/`getAnnulusAvg`), several segments in one object
  (`getMovies`, `getROIAvgs`), continuous signals and trials besides events. See the roadmap.

## Sources

- **`ArrayData`**: arrays, see above. `segment_starts=` marks joined recordings, `dff=` sets
  the default df/f0 settings, and `add_rois` adds ROIs.
- **`richard.neuraldata.RichardData`** (`.bob2`, `.bob2.yml`, or an open `richard.Workspace`),
  successor of MATLAB's `bob.Richarddata`. It lives in richard (0.8.0 or later).
  - Channels: the ends of the processing chains (`channels="leaves"`, as bob had one version
    of each channel) or every stage (`channels="all"`). Keys are richard's channel IDs and
    numbers are richard's channel numbers (detector numbers, otherwise positions from 0, as in
    `ws.select(channel=...)`).
  - ROIs: a channel's stage and plane. Outlines become binary masks of the pixels whose
    centres lie inside them (richard's sampling); weighted ROIs keep their weights.
  - Traces:
    - `"mean"`: the saved ROI means, read from the frames where none are saved (new or edited ROIs, ROIs from elsewhere).
    - `"dff"`: calculated by richard's own filter, by default with the settings of the
      channel's df/f0 track (`ws.dff_track()`, the one `ws.dff` reads). For the workspace's ROIs, the values
      equal `ws.dff`'s. Smoothing or deconvolution after df/f0 in richard is not applied:
      `"dff"` is df/f0 itself.
  - Events: the workspace's event tracks.
  - `scan_timing="raster"` gives bob's ROI times.
  - The workspace is read live. A workspace given as an object stays open on `close()`.
  - `add_rois`:
    - Binary ROIs become outlines with exactly their pixels, which bob2 can edit.
    - Weighted ROIs keep their weights. richard stores them in the workspace's data files, and
      their means are weighted means. They can't be edited or moved.
    - richard keeps one ROI per neuron and stage, so an ROI is refused if its neuron already
      has an ROI on the channel's stage ("Duplicate ROI identity"). The same happens for an ROI
      ID that is already there.
    - Save the workspace to keep them; `ws.update_roi_means()` stores their means.

## Writing a source

Implement the primitives; the public methods (selection, rejection, cropping, chunked
trace extraction, df/f0, checks) come from `NeuralData`:

```python
class MyData(NeuralData):
    info -> DataInfo                                         # property
    channels -> tuple[ChannelInfo, ...]                      # property
    _frame_times(channel) -> array                           # all frames
    _read_frames(channel, indices, region) -> array          # sorted indices, a new (n, rows, columns) array
    # optional:
    _good_frames, _segment_starts, _rois, _stored_traces, _trace_kinds, _trace_unit,
    _dff_settings, _dff_traces, _event_tracks, _data_mask, _pixel_time_offsets, _add_rois,
    _default_channel, from_path, close
```

`register_format("name", (".ext",), "module:MyData")` makes `open_data` open such files.
A source that lives in its tool's package is registered here by its import path, as
bob2 is, so that `bbo.neuraldata` never imports the tool itself.

## NWB

The interface is meant to map one-to-one onto NWB 2.x. An NWB source and writer would use
this mapping:

| here | NWB |
|---|---|
| `info.identifier`, `paths` | `NWBFile.identifier`, the file |
| `ChannelInfo` | a `TwoPhotonSeries`/`OnePhotonSeries` per channel; `ImagingPlane` (plane), `OpticalChannel` |
| `frame_times` | the series' `timestamps` (or `starting_time` and `rate`) |
| `good_frames` | `invalid_times` (`TimeIntervals`) covering the rejected frames |
| `segment_starts` | one series per recording, or `epochs` |
| `data_mask` | an image in `processing/ophys` (no standard place) |
| `Roi.mask` | `PlaneSegmentation.pixel_mask` (x, y, weight), or `image_mask` (dense, axes x, y) |
| `roi_id`, `neuron_id`, `name`, `type`, `tags` | `PlaneSegmentation` columns `roi_id`, `neuron_id`, `roi_name`, `roi_type`, `tags` (ragged); its `id` is the row |
| `Roi.plane` | the `PlaneSegmentation`'s `imaging_plane` |
| `Roi.outline`, `Roi.source` | columns `outline` (ragged (x, y)) and `source` (JSON text) |
| `RoiTraces` `"mean"` | `ophys/Fluorescence/RoiResponseSeries` (frames × ROIs, `rois` a `DynamicTableRegion`) |
| `RoiTraces` `"dff"` | `ophys/DfOverF/RoiResponseSeries`; `RoiTraces.dff` (`to_dict()`) in its description |
| `RoiTraces` `"residual"` | another `RoiResponseSeries` (e.g. in `Fluorescence`), provenance in its description |
| `time_offsets` | a `PlaneSegmentation` column `scan_offset` |
| `EventTrack` `"spikes"` with `neuron_id` | `Units` (`spike_times`) with a `neuron_id` column, or ndx-events |
| other `EventTrack`s | `AnnotationSeries` / ndx-events `EventsTable` |

Weights are what makes this complete. richard has weighted ROIs since 0.8.0, but its NWB
importer still reads masks without their weights ("an ROI is the set of its nonzero
pixels"). A round trip of factorisation or suite2p ROIs needs it to keep them (see the
roadmap).

## Roadmap

Done in richard 0.8.0:
- **Weighted ROIs.** An ROI's shape is an outline or a `RoiMask`.
  - The weights are kept in data files (`rois/`, format 11).
  - Their ROI means are weighted means.
  - They can't be edited or moved. A crop copies them, shifted into its frames.
  - bob2 shows them as a coloured overlay.
- **`RichardData`** reads weighted ROIs and adds them (`add_rois`).
- **ROI traces calculated elsewhere:** `ExternalRoiTraces` (`ws.add_roi_traces`), a track of
  their own with their source. richard never takes them for ROI means or df/f0.
- **`ws.dff_track()`** gives the df/f0 track `ws.dff` reads, and `RichardData` takes its settings
  from there. OASIS output after df/f0 no longer counts as df/f0.
- **cascadenmf results go into richard:** `component_rois(result)` → `data.add_rois(...)` →
  `ws.update_roi_means()`. Component ROIs have IDs derived from the result, so adding them twice
  fails.

Next:
1. **`RichardData` offers external ROI traces as trace kinds**, e.g. cascadenmf's residual
   traces stored with `ws.add_roi_traces`. Today `trace_kinds()` is `("mean", "dff")`.
2. **richard uses `bbo.neuraldata.dff`** for its df/f0 filter instead of its own copy
   (`gaussian`, `lower_tail_baseline`, the df/f0 step of `apply_values`). richard 0.8.0
   requires bbo 0.7.0, so it can. Save fixed outputs of richard's filter as test data first.
3. **NWB:**
   - richard's NWB importer keeps `pixel_mask`/`image_mask` weights.
   - An NWB source (h5py, as richard's importer, with weights; traces from `RoiResponseSeries`)
     and a writer following the table above.
4. **When needed:**
   - Neuropil rings as derived ROIs.
   - Continuous signals and trials besides events.
   - Several recordings in one object.

## Tests

`python -m pytest bbo/neuraldata/tests` in the bbo checkout. The tests folder is a package, so
pytest imports this checkout's bbo even when an older bbo is installed. The `RichardData` tests
are richard's `tests/test_neuraldata.py`. richard 0.8.0 needs bbo 0.7.0 to import at all.
