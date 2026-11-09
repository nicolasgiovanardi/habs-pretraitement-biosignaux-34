"""Compatibility imports for pupillometry information measures."""

if __package__:
    from .pupillometry.config import DEFAULT_MI_FEATURES, InformationConfig
    from .pupillometry.information import cyclic_label_surrogates, feature_information, prediction_information, rating_levels
else:
    from pupillometry.config import DEFAULT_MI_FEATURES, InformationConfig
    from pupillometry.information import cyclic_label_surrogates, feature_information, prediction_information, rating_levels

__all__ = [
    "DEFAULT_MI_FEATURES",
    "InformationConfig",
    "cyclic_label_surrogates",
    "feature_information",
    "prediction_information",
    "rating_levels"
]
