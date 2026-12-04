"""A common interface to neural imaging data, independent of file formats and analysis tools.

NeuralData is the base class (MATLAB: behaviortracking.brain.neuralimaging and bob.Bobdata);
ArrayData holds arrays. Sources of tools live with them, e.g. richard.neuraldata.RichardData
for richard's workspaces (bob2); open_data finds them by the file name. ROIs are weight masks
(Roi, RoiMask): binary ones as drawn, weighted ones as from a matrix factorisation.

    from bbo.neuraldata import open_data
    with open_data("recording.bob2") as data:
        rois = data.rois(types="Neuron", exclude_tags="no analysis")
        traces = data.roi_traces(rois=rois)               # frames x ROIs, rejected frames left out
        dff = data.roi_traces(rois=rois, kind="dff")      # df/f0 in percent
        movie = data.movie(region=data.region_around(rois[0]))

See README.md in this folder. Needs Python 3.10 or later and numpy only.
"""

from .errors import AmbiguousSelectionError, NeuralDataError, NotAvailableError, NotFoundError
from .regions import Region
from .rois import (CELL_ATTACHED, NO_ANALYSIS, PIXEL_MASK_DTYPE, ROI_TYPES, Roi, RoiMask, find_roi, select_rois,
                   weighted_means)
from .results import ChannelInfo, DataInfo, EventTrack, Movie, RoiTraces
from .dff import DffSettings, calculate_dff
from .dataset import NeuralData, raster_scan_offsets
from .array import ArrayData
from .registry import formats, open_data, register_format

__all__ = ["NeuralData", "ArrayData", "open_data", "register_format", "formats",
           "Region", "Roi", "RoiMask", "ChannelInfo", "DataInfo", "EventTrack", "Movie", "RoiTraces",
           "DffSettings", "calculate_dff", "select_rois", "find_roi", "weighted_means", "raster_scan_offsets",
           "ROI_TYPES", "CELL_ATTACHED", "NO_ANALYSIS", "PIXEL_MASK_DTYPE",
           "NeuralDataError", "NotFoundError", "AmbiguousSelectionError", "NotAvailableError"]
