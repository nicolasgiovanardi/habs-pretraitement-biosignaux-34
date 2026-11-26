"""Eye geometry, blocked regression and aggregate exploratory data."""
from .features import (
    blocked_geometry_association as blocked_geometry_association, geometry_features as geometry_features,
)
from .runner import run as run
from .tables import (
    event_geometry_rows as event_geometry_rows, gaze_binned_rows as gaze_binned_rows,
    metadata_events as metadata_events, method_geometry_rows as method_geometry_rows,
)
