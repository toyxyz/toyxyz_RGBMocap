"""Correction options limited to frame ranges: one entry per row of the timeline's Options group.

A new option with a frame range is one entry in OPTION_TRACKS plus its own correction code, which reads its track
with ``body_ranges.get(key)`` (no track: the whole clip; ``[]``: no frame). From the entry alone the timeline draws
and enables its row, the window saves it in the edit file's ``options``, and the command line takes
``contacts set --track <command>``.
"""
from typing import NamedTuple


class OptionTrack(NamedTuple):
    key: str      # the correction option the row limits, and its track's key in the edit file's 'options'
    command: str  # the track's name on the command line: contacts set --track <command>
    label: str    # the row's name in the timeline
    needs: tuple  # other settings the option only acts with, as (setting, value) pairs
    tip: str      # the row's tooltip in the timeline
    color: str = '#af92b5'


OPTION_TRACKS = (
    OptionTrack('stay_in_place', 'stay-in-place', 'Stay in Place', (('foot_lock', True),),
                'Frames Stay in Place works on. Enabled while Stay in Place and Foot are on.', '#e1c658'),
    OptionTrack('hand_floor_guard', 'hand-floor-guard', 'Hand Floor Guard', (('body_contact', True), ('mode', 'flat')),
                'Frames Hand Floor Guard works on. Enabled while Hand Floor Guard, Body and Flat Ground are on.', '#8dc76b'),
)


def row_enabled(track, options):
    """True when the option is on with every setting it needs: its row in the timeline takes edits."""
    return bool(options.get(track.key)) and all(options.get(name) == value for name, value in track.needs)
