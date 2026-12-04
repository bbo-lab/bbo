"""Errors of the neural data interface."""


class NeuralDataError(Exception):
    """Base class of this package's errors."""


class NotFoundError(NeuralDataError, LookupError):
    """A channel, ROI or track that the data does not have."""


class AmbiguousSelectionError(NeuralDataError, ValueError):
    """A selection that matches several channels, ROIs or tracks."""


class NotAvailableError(NeuralDataError):
    """Something a source cannot provide, e.g. a trace kind it has not saved, or storing ROIs in a read-only source."""
