"""eegkit --- minimal, non-destructive EEG preprocessing."""

from .data import EEGEpochs, EEGRecording
from .montage import Montage, standard_montage

__version__ = "0.1.0"

__all__ = ["EEGRecording", "EEGEpochs", "Montage", "standard_montage", "__version__"]
