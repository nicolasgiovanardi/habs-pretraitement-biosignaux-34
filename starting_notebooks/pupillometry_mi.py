"""Compatibility imports for raw/processed pupil-diameter MI."""

if __package__:
    from .pupillometry.config import SignalInformationConfig
    from .pupillometry.information import raw_processed_information
else:
    from pupillometry.config import SignalInformationConfig
    from pupillometry.information import raw_processed_information

__all__ = ["SignalInformationConfig", "raw_processed_information"]
