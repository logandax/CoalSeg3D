import json
from pathlib import Path

MODEL = json.loads(Path(__file__).with_name("model.json").read_text())
