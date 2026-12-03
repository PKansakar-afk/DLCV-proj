r"""Compatibility patches for the FastCUT code with new Python/PyTorch.  Usage:  python patch_cut.py C:\cut
 1. models/cut_model.py: --CUT_mode 'choices' was a string; new Python treats it as a list of single characters.
 2. models/base_model.py: torch.load needs weights_only=False on new PyTorch.
Safe to run more than once."""
import sys
from pathlib import Path

root = Path(sys.argv[1])
edits = [
    (root / "models" / "cut_model.py", "choices='(CUT, cut, FastCUT, fastcut)'", "choices=['CUT', 'cut', 'FastCUT', 'fastcut']"),
    (root / "models" / "base_model.py", "torch.load(load_path, map_location=str(self.device))",
     "torch.load(load_path, map_location=str(self.device), weights_only=False)"),
]
for path, old, new in edits:
    s = path.read_text(encoding="utf-8")
    if new in s:
        print("already patched:", path.name)
    elif old in s:
        path.write_text(s.replace(old, new), encoding="utf-8")
        print("patched:", path.name)
    else:
        print("COULD NOT FIND the line to patch in", path, "- send me that file's matching line")
