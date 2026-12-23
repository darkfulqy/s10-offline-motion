"""Offline model for testing lateral response with the original simulated policy."""

import json
from pathlib import Path

from lateral23 import Cycle, OfflineTrial

CONTROL = json.loads(Path(__file__).with_name("lateral-frozen.json").read_text())


class Revision(OfflineTrial):
    def __init__(self, params):
        super().__init__(params, Cycle(**CONTROL["cycle"]), CONTROL["scaling"])
