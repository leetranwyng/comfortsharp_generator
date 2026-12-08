"""Stitch individual calibration tiles from normalize_assets.py into calibration_sheet.png."""

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw


def stitch_sheet(out_dir: Path) -> Path:
    manifest_path = out_dir / "normalized_manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))["assets"]
    if not data:
        raise RuntimeError(f"No assets found in {manifest_path}")

    cols = 4
    rows = math.ceil(len(data) / cols)
    tw, th, hh = 384, 384, 42
    sheet = Image.new("RGB", (cols * tw, rows * (th + hh)), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)

    total_mb = 0.0
    for idx, rec in enumerate(data):
        r, c = divmod(idx, cols)
        x0, y0 = c * tw, r * (th + hh)
        tile = Image.open(rec["tile_png"]).convert("RGB")
        sheet.paste(tile, (x0, y0 + hh))

        rot = [int(round(x)) for x in rec["rot_fix_xyz_deg"]]
        tex_n = len(rec["texture_audit"]["packed_images"])
        miss_n = len(rec["texture_audit"]["missing_images"])
        mb = float(rec.get("glb_size_mb", 0.0))
        total_mb += mb

        lbl = f"{rec['asset_id']} | rot={rot} | tex={tex_n}(miss={miss_n}) | {mb:.2f}MB"
        draw.rectangle([x0, y0, x0 + tw, y0 + hh], fill=(32, 36, 44))
        draw.text((x0 + 6, y0 + 13), lbl, fill=(245, 245, 245))
        print(
            f"{rec['asset_id']:14s} | dims={rec['dimensions']} | "
            f"tris={rec['triangles_raw']:>9,}->{rec['triangles_final']:>6,} | "
            f"tex={tex_n:2d} miss={miss_n} | {mb:5.2f} MB"
        )

    out_sheet = out_dir / "calibration_sheet.png"
    sheet.save(out_sheet)
    print(f"\n[OK] Saved {out_sheet} | Total 12 GLBs = {total_mb:.2f} MB")
    return out_sheet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, default="assets/normalized")
    args = parser.parse_args()
    stitch_sheet(Path(args.dir))


if __name__ == "__main__":
    main()
