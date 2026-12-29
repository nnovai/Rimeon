"""Reconstruct the trained checkpoint from the Git checkout."""
import base64, hashlib, json
from pathlib import Path

root = Path(__file__).resolve().parent
data = base64.b64decode((root / "weights32.txt").read_bytes())
meta = json.loads((root / "32.json").read_text())
if len(data) != meta["bytes"] or hashlib.sha256(data).hexdigest() != meta["sha256"]:
    raise ValueError("checkpoint integrity check failed")
(root / "32.bin").write_bytes(data)
