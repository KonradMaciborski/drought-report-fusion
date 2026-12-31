"""One place for the settings of the new sample: study.json.  The list of questions, the analysis, the chances and the costs all read it here; nothing of it is written a second time in the program."""
import json
from pathlib import Path

STUDY = json.loads((Path(__file__).parent / "study.json").read_text(encoding="utf8"))


def arms(variant=None):
    return tuple(STUDY["arms"][variant or STUDY["variant"]])


def protocol(variant=None, **change):
    """content of protocol.json for the folder of the new sample"""
    return dict(stage="new", variant=variant or STUDY["variant"], active=STUDY["active"], guard=STUDY["guard"], minimum=STUDY["minimum"], secondary=STUDY["secondary"], **{}) | change
