"""pigMotion core: video access, session state, multi-angle fusion, export. GUI-free."""
from .export import export, write_csv, write_metadata_json
from .fusion import FusionResult, fuse, fuse_session, interpolate_track
from .session import ScaleCalibration, Session, Stage, VideoEntry, parse_leading_number
from .video import DEFAULT_CACHE, FrameCache, VideoSource

__version__ = "0.1.0"
