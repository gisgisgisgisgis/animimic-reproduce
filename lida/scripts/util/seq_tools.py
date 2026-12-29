"""Small sequence chores that the old step scripts did with inline python.

  python scripts/util/seq_tools.py reference_mask <seq>   frame0_mask.png -> reference_mask.png (512 px, binary)
  python scripts/util/seq_tools.py masks_from_rgba <seq>  rgba/*.png alpha -> masks/*.png at camera.json's size
  python scripts/util/seq_tools.py frame0_rgba <seq>      frame0.png + frame0_mask.png -> frame0_rgba.png
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def reference_mask(seq):
    m = Image.open(seq / "frame0_mask.png").convert("L").resize((512, 512), Image.BILINEAR)
    Image.fromarray(((np.asarray(m) > 127) * 255).astype(np.uint8)).save(seq / "reference_mask.png")


def masks_from_rgba(seq):
    size = json.load(open(seq / "camera.json"))["image_size"]
    (seq / "masks").mkdir(exist_ok=True)
    paths = sorted((seq / "rgba").glob("*.png"))
    for i, p in enumerate(paths):
        a = Image.open(p).getchannel("A").resize((size, size), Image.BILINEAR)
        Image.fromarray(((np.asarray(a) > 127) * 255).astype(np.uint8)).save(seq / "masks" / f"{i:05d}.png")
    print(f"Wrote {len(paths)} masks from the rgba alpha")


def frame0_rgba(seq):
    rgb = np.asarray(Image.open(seq / "frame0.png").convert("RGB"))
    m = np.asarray(Image.open(seq / "frame0_mask.png").convert("L"))
    Image.fromarray(np.dstack([rgb, m]), "RGBA").save(seq / "frame0_rgba.png")


if __name__ == "__main__":
    cmd, seq = sys.argv[1], Path(sys.argv[2])
    {"reference_mask": reference_mask, "masks_from_rgba": masks_from_rgba, "frame0_rgba": frame0_rgba}[cmd](seq)
