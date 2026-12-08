"""SymPL Setting-5 symbolic projective layout renderer & geometric faithfulness verifier (Design B)."""

import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

from PIL import Image, ImageDraw

from comfortsharp_gen.constants import (
    IM_SIZE,
    SYMPL_BG_BLACK,
    SYMPL_DOT_TARGET_A,
    SYMPL_DOT_TARGET_B,
    SYMPL_REGION_YELLOW,
    TASK_CLOSER,
    TASK_FACING,
    TASK_LEFT_RIGHT,
    TASK_VISIBILITY,
)


def _norm_to_px(u: float, v: float, size: int = IM_SIZE) -> Tuple[int, int]:
    """Map normalized viewer-frame coordinates (u in [-1,1] right, v in [-1,1] up) to image pixels."""
    x = int(round((u + 1.0) * 0.5 * (size - 1)))
    y = int(round((1.0 - v) * 0.5 * (size - 1)))
    return max(0, min(size - 1, x)), max(0, min(size - 1, y))


def render_sympl_layout_image(
    sympl_gt: Dict,
    out_path: Path,
    size: int = IM_SIZE,
    dot_radius: int = 9,
) -> Path:
    """Render exact SymPL Setting-5 image (bipartitioned yellow/black + red/blue target dots)."""
    img = Image.new("RGB", (size, size), SYMPL_BG_BLACK)
    draw = ImageDraw.Draw(img)

    part = sympl_gt["partition"]
    ptype = part["type"]
    half = size // 2

    if ptype == "linear_vertical":
        # Left half (u < 0) is yellow, right half is black (SymPL Fig. 3 & Fig. S16)
        draw.rectangle([0, 0, half, size - 1], fill=SYMPL_REGION_YELLOW)
    elif ptype == "linear_horizontal":
        # Top half (v > 0, in front of viewer) is yellow, bottom half is black (SymPL Fig. S17)
        draw.rectangle([0, 0, size - 1, half], fill=SYMPL_REGION_YELLOW)
    elif ptype == "circular":
        cx, cy = _norm_to_px(part["center"][0], part["center"][1], size)
        r_px = int(round(part["radius"] * 0.5 * (size - 1)))
        draw.ellipse([cx - r_px, cy - r_px, cx + r_px, cy + r_px], fill=SYMPL_REGION_YELLOW)
    else:
        raise ValueError(f"Unsupported partition type: {ptype}")

    targets_norm = sympl_gt["targets_norm"]
    if "target_1" in targets_norm:
        tx, ty = _norm_to_px(*targets_norm["target_1"], size)
        draw.ellipse(
            [tx - dot_radius, ty - dot_radius, tx + dot_radius, ty + dot_radius],
            fill=SYMPL_DOT_TARGET_A,
        )
    if "target_2" in targets_norm:
        tx, ty = _norm_to_px(*targets_norm["target_2"], size)
        draw.ellipse(
            [tx - dot_radius, ty - dot_radius, tx + dot_radius, ty + dot_radius],
            fill=SYMPL_DOT_TARGET_B,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def derive_answer_from_sympl_layout(layout: Dict) -> str:
    """Deterministic geometric reader: infer answer purely from a structured SymPL layout dict.

    Used during evaluation (per what_we_doing.md) to measure layout-to-answer faithfulness:
    if a student's predicted layout implies a different answer than its final <answer>,
    the prediction is flagged as unfaithful.
    """
    task = layout["task"]
    targets = layout["targets_norm"]

    if task == TASK_VISIBILITY:
        v = float(targets["target_1"][1])
        return "visible" if v > 0.0 else "not"

    u1, v1 = float(targets["target_1"][0]), float(targets["target_1"][1])
    u2, v2 = float(targets["target_2"][0]), float(targets["target_2"][1])

    if task == TASK_LEFT_RIGHT:
        return "target_1" if u1 < u2 else "target_2"
    if task == TASK_CLOSER:
        return "target_1" if math.hypot(u1, v1) < math.hypot(u2, v2) else "target_2"
    if task == TASK_FACING:
        cos1 = v1 / max(math.hypot(u1, v1), 1e-8)
        cos2 = v2 / max(math.hypot(u2, v2), 1e-8)
        return "target_1" if cos1 > cos2 else "target_2"
    raise ValueError(f"Unknown task: {task}")


def build_structured_layout_dict(record: Dict, flip_h: bool = False) -> Dict:
    """Build clean JSON-serializable viewer-centric layout dict for Design B IMAGINE step."""
    sympl_gt = record["sympl_gt"]
    viewer = record["objects"][0]
    targets = record["objects"][1:]

    targets_norm = {}
    targets_named = {}
    for t in targets:
        u, v = sympl_gt["targets_norm"][t["role"]]
        if flip_h:
            u = -u
        targets_norm[t["role"]] = [round(u, 2), round(v, 2)]
        targets_named[t["prompt_name"]] = [round(u, 2), round(v, 2)]

    layout = {
        "frame": "viewer_top_down_up_is_front",
        "task": record["task"],
        "viewer": viewer["prompt_name"],
        "viewer_pos": [0.0, 0.0],
        "viewer_facing": [0.0, 1.0],
        "targets_norm": targets_norm,
        "targets": targets_named,
        "partition": sympl_gt["partition"]["type"],
    }
    layout["implied_role"] = derive_answer_from_sympl_layout(layout)
    return layout


def format_layout_for_cot(layout: Dict) -> str:
    """Compact deterministic string serialization for Design B CoT training."""
    compact = {
        "viewer": layout["viewer"],
        "viewer_pos": [0.0, 0.0],
        "viewer_facing": "up (+y)",
        "targets_xy": layout["targets"],
        "partition": layout["partition"],
    }
    return json.dumps(compact, ensure_ascii=False)
