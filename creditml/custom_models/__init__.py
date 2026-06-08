"""Import online learning algorithms."""

from .ensemble import (
    XGBClassifierOnline,
    LGBMClassifierOnline,
)

from .pipeline import (
    IncrementalPipeline,
)

__all__ = [
    "XGBClassifierOnline",
    "LGBMClassifierOnline",
    "IncrementalPipeline",
]