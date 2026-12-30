# Copyright (c) 2026, Lu Lu
# Modified by nino888 2026

"""Completion object declarations."""

from .event import EventHandle, EventOverlap

__all__ = ["EventHandle", "EventOverlap", "align_up"]


def __getattr__(name):
    if name == "align_up":
        from ..backends.direct.utils import align_up

        return align_up
    raise AttributeError(name)
