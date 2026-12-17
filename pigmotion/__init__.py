"""pigMotion core: video access, session state, multi-angle fusion, export, skin surface -> sound-speed
volume. GUI-free."""
from .export import export, write_csv, write_metadata_json
from .fusion import FusionResult, fuse, fuse_session, interpolate_track
from .session import (ScaleCalibration, Session, SkinSettings, Stage, VideoEntry, VolumeSettings,
                      parse_leading_number)
from .video import DEFAULT_CACHE, FrameCache, VideoSource
from . import skin, surface   # pigmotion.surface.volume(npz_path, k) after a plain `import pigmotion`

__version__ = "0.1.0"
