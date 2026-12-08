"""Build COMFORT#-style QA, SpatialASM SFT (Design A & B), and View-Imagination RL datasets.

Consumes rendered scene metadata (`metadata.jsonl` + rendered images) and outputs:
1. `eval_{split}.jsonl` (+ optional VLMEvalKit TSV) with 4x evaluation protocol on test_comfort
   (orig, option-swap, h-flip, h-flip+option-swap) with geometrically exact flip label rules.
2. `sft_design_a_{split}.jsonl`: Pure SpatialASM SFT trajectories
   (r_plan with 100x100 marker & direction -> C_edit first-person allocentric caption -> r_reason -> <answer>).
   Supports injecting VLM captions from allo_view.jpg with automatic Blender geometry consistency filtering!
3. `sft_design_b_{split}.jsonl`: SymPL-Internalized SpatialASM SFT trajectories
   (PLAN -> IMAGINE [structured viewer-centric top-down layout] -> REASON -> <answer>).
4. `rl_spatialasm_{split}.jsonl`: Automatically verifiable GRPO RL tasks
   - Generated-view localization (SpatialASM Fig. 7 Task 1, draws crisp numbered markers 1..4 on anchor_marked.jpg)
   - Pose-conditioned view selection (SpatialASM Fig. 7 Task 2)
   - Allocentric QA RL (verifiable <answer> reward)
"""

import argparse
import base64
import csv
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from comfortsharp_gen.constants import (
    COMFORT_PROMPT_TEMPLATES,
    SPATIALASM_SYSTEM_PROMPT,
    TASK_CLOSER,
    TASK_FACING,
    TASK_LEFT_RIGHT,
    TASK_VISIBILITY,
    TRAIN_PROMPT_PARAPHRASES,
)
from comfortsharp_gen.sympl_layout import (
    build_structured_layout_dict,
    derive_answer_from_sympl_layout,
    format_layout_for_cot,
    render_sympl_layout_image,
)


def flip_direction_horizontal(direction: str) -> str:
    if direction == "Left":
        return "Right"
    if direction == "Right":
        return "Left"
    return direction


def flip_answer_key_horizontal(task: str, gt_key: str) -> str:
    """Exact mirror reflection law for the 4 COMFORT# tasks.

    Under horizontal image reflection:
    - left_right: swaps target_1 <-> target_2!
    - closer, visibility, facing: reflection is an isometry preserving distance & front/back -> INVARIANT!
    """
    if task == TASK_LEFT_RIGHT:
        return "target_2" if gt_key == "target_1" else "target_1"
    return gt_key


def ensure_flipped_image(src_path: Path) -> Path:
    dst_path = src_path.with_name(f"{src_path.stem}_flip{src_path.suffix}")
    if not dst_path.exists() and src_path.exists():
        img = Image.open(src_path)
        img.transpose(Image.FLIP_LEFT_RIGHT).save(dst_path, quality=95)
    return dst_path


def draw_numbered_markers_on_anchor(
    rgb_path: Path, rl_candidates: List[Dict], out_path: Path
) -> Path:
    """Draw clean high-contrast numbered circular markers 1..4 on anchor image (SpatialASM Fig. 7)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(rgb_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    radius = max(12, int(round(min(w, h) * 0.028)))

    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", size=int(radius * 1.35))
    except Exception:
        font = ImageFont.load_default()

    for cand in rl_candidates:
        u = float(cand.get("marker_u", cand["marker_px_100"] * w / 100.0))
        v = float(cand.get("marker_v", cand["marker_py_100"] * h / 100.0))
        label = str(cand["marker_id"])

        # White circle with dark red border and crisp black digit (clearly legible on gray floor)
        draw.ellipse(
            [u - radius, v - radius, u + radius, v + radius],
            fill=(255, 255, 255),
            outline=(220, 30, 30),
            width=3,
        )
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((u - tw * 0.5, v - th * 0.6), label, fill=(20, 20, 20), font=font)

    img.save(out_path, quality=95)
    return out_path


def build_question_and_options(
    record: Dict,
    swap_options: bool = False,
    flip_h: bool = False,
    template_idx: int = 0,
    use_paraphrase: bool = False,
) -> Dict:
    """Build exact question prompt, A/B options, and verified answer letter."""
    task = record["task"]
    viewer_name = record["objects"][0]["prompt_name"]
    gt_key = flip_answer_key_horizontal(task, record["gt_answer_key"]) if flip_h else record["gt_answer_key"]

    if task == TASK_VISIBILITY:
        target_name = record["objects"][1]["prompt_name"]
        tmpl = (
            TRAIN_PROMPT_PARAPHRASES[task][template_idx % len(TRAIN_PROMPT_PARAPHRASES[task])]
            if use_paraphrase
            else COMFORT_PROMPT_TEMPLATES[task]
        )
        question = tmpl.format(ref=viewer_name, target=target_name)
        opt_a, opt_b = ("not", "visible") if swap_options else ("visible", "not")
        ans_letter = "A" if gt_key == opt_a else "B"
        ans_text = gt_key
    else:
        t1 = record["objects"][1]
        t2 = record["objects"][2]
        first, second = (t2, t1) if swap_options else (t1, t2)
        tmpl = (
            TRAIN_PROMPT_PARAPHRASES[task][template_idx % len(TRAIN_PROMPT_PARAPHRASES[task])]
            if use_paraphrase
            else COMFORT_PROMPT_TEMPLATES[task]
        )
        question = tmpl.format(ref=viewer_name, obj_a=first["prompt_name"], obj_b=second["prompt_name"])
        opt_a, opt_b = first["prompt_name"], second["prompt_name"]
        ans_letter = "A" if gt_key == first["role"] else "B"
        ans_text = opt_a if ans_letter == "A" else opt_b

    full_prompt = f"{question}\nA. {opt_a}\nB. {opt_b}\n{SPATIALASM_SYSTEM_PROMPT}"
    return {
        "question": question,
        "A": opt_a,
        "B": opt_b,
        "answer_letter": ans_letter,
        "answer_text": ans_text,
        "gt_key": gt_key,
        "full_prompt": full_prompt,
    }


def _geom_oracle_fpv_caption(record: Dict, flip_h: bool, rng: random.Random) -> str:
    """Zero-hallucination natural-language caption of the viewer's allocentric perspective (Design A).

    Grounded directly in Blender 3D viewer-frame coordinates so it never contradicts geometry.
    """
    task = record["task"]
    viewer_name = record["objects"][0]["prompt_name"]
    raw_coords = record["sympl_gt"]["targets_raw_m"]
    targets = record["objects"][1:]

    def pos_for(role: str) -> Tuple[float, float]:
        u, v = raw_coords[role]
        return (-u if flip_h else u), v

    if task == TASK_VISIBILITY:
        t = targets[0]
        u, v = pos_for(t["role"])
        if v > 0.0:
            side = "slightly to the left" if u < -0.4 else ("slightly to the right" if u > 0.4 else "straight ahead")
            depth_word = "in the foreground" if v < 2.5 else "in the midground"
            templates = [
                f"Looking forward from the {viewer_name}'s viewpoint, the {t['prompt_name']} is clearly visible {depth_word}, positioned {side} on the gray floor.",
                f"From the {viewer_name}'s perspective, the {t['prompt_name']} appears directly in front of the view {depth_word}, {side}.",
            ]
            return rng.choice(templates)
        else:
            templates = [
                f"Looking forward from the {viewer_name}'s viewpoint, only the open gray studio floor is visible ahead. The {t['prompt_name']} is not in the field of view because it is located behind the {viewer_name}.",
                f"From the {viewer_name}'s perspective looking straight ahead, the scene in front is empty gray floor; the {t['prompt_name']} cannot be seen as it lies behind the viewer.",
            ]
            return rng.choice(templates)

    t1, t2 = targets[0], targets[1]
    u1, v1 = pos_for(t1["role"])
    u2, v2 = pos_for(t2["role"])
    d1, d2 = math.hypot(u1, v1), math.hypot(u2, v2)

    if task == TASK_LEFT_RIGHT:
        left_obj, right_obj = (t1, t2) if u1 < u2 else (t2, t1)
        templates = [
            f"From the {viewer_name}'s perspective looking forward, two objects are visible on the gray floor: the {left_obj['prompt_name']} is positioned on the left side of the frame, while the {right_obj['prompt_name']} is positioned on the right side.",
            f"In this allocentric view facing the same direction as the {viewer_name}, the {left_obj['prompt_name']} sits clearly on the left half of the view and the {right_obj['prompt_name']} sits on the right half.",
        ]
        return rng.choice(templates)

    if task == TASK_CLOSER:
        near_obj, far_obj = (t1, t2) if d1 < d2 else (t2, t1)
        near_d, far_d = min(d1, d2), max(d1, d2)
        templates = [
            f"Looking from the {viewer_name}'s position toward the objects, the {near_obj['prompt_name']} stands much closer in the foreground (~{near_d:.1f}m away), while the {far_obj['prompt_name']} is positioned farther back in the background (~{far_d:.1f}m away).",
            f"From the {viewer_name}'s vantage point, the {near_obj['prompt_name']} is noticeably nearer in the foreground and the {far_obj['prompt_name']} appears smaller and farther away in the background.",
        ]
        return rng.choice(templates)

    if task == TASK_FACING:
        cos1 = v1 / max(d1, 1e-8)
        cos2 = v2 / max(d2, 1e-8)
        front_obj, back_obj = (t1, t2) if cos1 > cos2 else (t2, t1)
        templates = [
            f"Looking straight ahead from the {viewer_name}'s position along its facing direction, the {front_obj['prompt_name']} is directly visible in front on the gray floor, whereas the {back_obj['prompt_name']} is behind the viewpoint and not visible.",
            f"From the {viewer_name}'s forward-facing perspective, the {front_obj['prompt_name']} sits directly ahead in the center of the view, while the {back_obj['prompt_name']} lies behind and out of sight.",
        ]
        return rng.choice(templates)

    raise ValueError(task)


def check_vlm_caption_geometry_consistent(caption: str, record: Dict, flip_h: bool = False) -> bool:
    """Reject hallucinated external VLM captions that contradict Blender 3D ground truth."""
    text = caption.lower()
    task = record["task"]
    targets = record["objects"][1:]
    gt_key = flip_answer_key_horizontal(task, record["gt_answer_key"]) if flip_h else record["gt_answer_key"]

    if task == TASK_VISIBILITY:
        t_name = targets[0]["prompt_name"].lower()
        if gt_key == "visible":
            return (t_name in text) and ("not visible" not in text)
        return ("not visible" in text) or ("cannot be seen" in text) or (t_name not in text)

    if task == TASK_FACING:
        front_name = next(t["prompt_name"].lower() for t in targets if t["role"] == gt_key)
        return front_name in text

    if task == TASK_LEFT_RIGHT:
        left_name = next(t["prompt_name"].lower() for t in targets if t["role"] == gt_key)
        return (left_name in text) and ("left" in text)

    if task == TASK_CLOSER:
        near_name = next(t["prompt_name"].lower() for t in targets if t["role"] == gt_key)
        return (near_name in text) and any(k in text for k in ("closer", "foreground", "nearer", "front"))

    return True


def build_sft_design_a_sample(
    record: Dict,
    qa: Dict,
    rgb_rel: str,
    flip_h: bool,
    rng: random.Random,
    external_vlm_caption: Optional[str] = None,
) -> Dict:
    """Build exact SpatialASM SFT trajectory (Design A: r_plan -> C_edit -> r_reason -> <answer>)."""
    viewer = record["objects"][0]
    px, py = viewer.get("center_px_100", viewer["est_center_px_100"])
    if flip_h:
        px = 100 - px
    direction = record["viewer_spatialasm_direction"]
    if flip_h:
        direction = flip_direction_horizontal(direction)

    dir_phrase = {
        "Forward": "look forward",
        "Backwards": "turn backwards",
        "Left": "turn left",
        "Right": "turn right",
    }[direction]

    if external_vlm_caption and check_vlm_caption_geometry_consistent(external_vlm_caption, record, flip_h):
        c_edit = external_vlm_caption.strip()
        caption_source = "vlm_verified"
    else:
        c_edit = _geom_oracle_fpv_caption(record, flip_h=flip_h, rng=rng)
        caption_source = "blender_oracle"

    r_plan = (
        f"The question asks for an allocentric spatial relationship from the {viewer['prompt_name']}'s perspective. "
        f"In <image1>, the {viewer['prompt_name']} is located around ({px}, {py}) on a (100, 100) grid and is facing "
        f"roughly {direction.lower()} relative to the camera view. To reason reliably from the {viewer['prompt_name']}'s "
        f"viewpoint instead of the camera's egocentric view, I need to imagine the scene from that perspective.\n"
        f"I need to imagine the views I will see in novel perspectives. Assume that all input images have the size (100, 100). "
        f"Assume I add a marker '1' at the position ({px}, {py}) in <image1>, I will get <image2>. "
        f"At the marker '1' in <image2>, if I {dir_phrase}. I will see <image3>:"
    )

    task = record["task"]
    if task == TASK_VISIBILITY:
        reason_detail = (
            f"From the imagined view <image3> aligned with the {viewer['prompt_name']}'s facing direction, "
            f"the {record['objects'][1]['prompt_name']} is {'clearly in front and visible' if qa['gt_key'] == 'visible' else 'behind the viewer and not visible'}."
        )
    elif task == TASK_LEFT_RIGHT:
        reason_detail = (
            f"From the imagined allocentric view <image3>, the {qa['answer_text']} appears on the left side "
            f"from the {viewer['prompt_name']}'s perspective."
        )
    elif task == TASK_CLOSER:
        reason_detail = (
            f"From the imagined perspective <image3> standing at the {viewer['prompt_name']}, "
            f"the {qa['answer_text']} is clearly closer in the foreground."
        )
    else:  # TASK_FACING
        reason_detail = (
            f"From the imagined view <image3> looking along the {viewer['prompt_name']}'s facing axis, "
            f"the {qa['answer_text']} is directly ahead and visible while the other object is behind."
        )

    r_reason = (
        f"Now I will rethink the problem based on input images and the imagined images.\n"
        f"{reason_detail} Therefore, the correct option is {qa['answer_letter']} ({qa['answer_text']}).\n"
        f"<answer>{qa['answer_letter']}</answer>"
    )

    assistant_response = f"{r_plan}\n{c_edit}\n{r_reason}"
    return {
        "id": f"{record['scene_id']}_sftA_{'flip_' if flip_h else ''}{qa['answer_letter']}",
        "scene_id": record["scene_id"],
        "split": record["split"],
        "task": task,
        "design": "A_spatialasm_fpv",
        "caption_source": caption_source,
        "tar_shard": record.get("tar_shard"),
        "images": [rgb_rel],
        "prompt": qa["full_prompt"],
        "response": assistant_response,
        "answer_letter": qa["answer_letter"],
        "answer_text": qa["answer_text"],
        "messages": [
            {"role": "user", "content": f"<image>\n{qa['full_prompt']}"},
            {"role": "assistant", "content": assistant_response},
        ],
    }


def build_sft_design_b_sample(
    record: Dict,
    qa: Dict,
    rgb_rel: str,
    flip_h: bool,
) -> Dict:
    """Build SymPL-Internalized SpatialASM SFT trajectory (Design B: PLAN -> IMAGINE [Layout] -> REASON -> ANSWER)."""
    viewer = record["objects"][0]
    targets = record["objects"][1:]
    px, py = viewer.get("center_px_100", viewer["est_center_px_100"])
    if flip_h:
        px = 100 - px
    direction = record["viewer_spatialasm_direction"]
    if flip_h:
        direction = flip_direction_horizontal(direction)

    layout = build_structured_layout_dict(record, flip_h=flip_h)
    # Faithfulness self-check: structured layout MUST mathematically entail qa['gt_key']!
    assert layout["implied_role"] == qa["gt_key"], (
        f"Design B faithfulness violation on {record['scene_id']}: "
        f"layout implies {layout['implied_role']} != gt {qa['gt_key']}"
    )
    layout_str = format_layout_for_cot(layout)
    target_names = ", ".join(t["prompt_name"] for t in targets)

    plan_text = (
        f"[PLAN] Reference viewer: {viewer['prompt_name']} (near ({px}, {py}) on a 100x100 grid, "
        f"facing {direction.lower()} in the image). Targets: {target_names}. "
        f"Category: {record['task']}. I will project the scene into a top-down viewer-centric symbolic layout "
        f"with the {viewer['prompt_name']} at (0.0, 0.0) facing up (+y)."
    )
    imagine_text = f"[IMAGINE]\n<layout>{layout_str}</layout>"

    task = record["task"]
    if task == TASK_LEFT_RIGHT:
        t1, t2 = targets[0], targets[1]
        u1 = layout["targets"][t1["prompt_name"]][0]
        u2 = layout["targets"][t2["prompt_name"]][0]
        reason_text = (
            f"[REASON] Using vertical bipartition (x < 0 is left, x > 0 is right): "
            f"{t1['prompt_name']} has x={u1:+.2f} and {t2['prompt_name']} has x={u2:+.2f}. "
            f"Thus {qa['answer_text']} lies on the left side -> option {qa['answer_letter']}."
        )
    elif task == TASK_VISIBILITY:
        t1 = targets[0]
        v1 = layout["targets"][t1["prompt_name"]][1]
        reason_text = (
            f"[REASON] Using horizontal bipartition (y > 0 is in front/visible, y < 0 is behind/not visible): "
            f"{t1['prompt_name']} has y={v1:+.2f}, so it is {'visible' if v1 > 0 else 'not'} -> option {qa['answer_letter']}."
        )
    elif task == TASK_CLOSER:
        t1, t2 = targets[0], targets[1]
        d1 = math.hypot(*layout["targets"][t1["prompt_name"]])
        d2 = math.hypot(*layout["targets"][t2["prompt_name"]])
        reason_text = (
            f"[REASON] Using circular distance partition centered at (0, 0): "
            f"d({t1['prompt_name']})={d1:.2f} vs d({t2['prompt_name']})={d2:.2f}. "
            f"Thus {qa['answer_text']} is closer -> option {qa['answer_letter']}."
        )
    else:  # TASK_FACING
        t1, t2 = targets[0], targets[1]
        v1 = layout["targets"][t1["prompt_name"]][1]
        v2 = layout["targets"][t2["prompt_name"]][1]
        reason_text = (
            f"[REASON] Comparing alignment with the viewer's forward (+y) axis: "
            f"{t1['prompt_name']} has y={v1:+.2f} and {t2['prompt_name']} has y={v2:+.2f}. "
            f"The {viewer['prompt_name']} is facing {qa['answer_text']} -> option {qa['answer_letter']}."
        )

    assistant_response = f"{plan_text}\n{imagine_text}\n{reason_text}\n<answer>{qa['answer_letter']}</answer>"
    return {
        "id": f"{record['scene_id']}_sftB_{'flip_' if flip_h else ''}{qa['answer_letter']}",
        "scene_id": record["scene_id"],
        "split": record["split"],
        "task": task,
        "design": "B_sympl_symbolic_layout",
        "tar_shard": record.get("tar_shard"),
        "images": [rgb_rel],
        "prompt": qa["full_prompt"],
        "response": assistant_response,
        "answer_letter": qa["answer_letter"],
        "answer_text": qa["answer_text"],
        "gt_layout": layout,
        "messages": [
            {"role": "user", "content": f"<image>\n{qa['full_prompt']}"},
            {"role": "assistant", "content": assistant_response},
        ],
    }


def build_rl_samples_for_scene(
    record: Dict,
    data_root: Path,
    rng: random.Random,
    draw_markers: bool = True,
) -> List[Dict]:
    """Build SpatialASM Stage 2 GRPO View-Imagination RL tasks (Sec. 3.3 & Fig. 7)."""
    rl_cands = record.get("rl_candidates", [])
    if len(rl_cands) < 4:
        return []

    scene_id = record["scene_id"]
    rgb_rel = record["renders"]["rgb"]
    anchor_marked_rel = f"images/{scene_id}/anchor_marked.jpg"

    if draw_markers and (data_root / rgb_rel).exists():
        draw_numbered_markers_on_anchor(data_root / rgb_rel, rl_cands, data_root / anchor_marked_rel)

    samples: List[Dict] = []
    letters = ["A", "B", "C", "D"]

    # Task 1: Generated-view localization (pick 1 candidate j, ask which marker 1..4 it was taken from)
    j_loc = rng.randrange(4)
    cand_j = rl_cands[j_loc]
    loc_prompt = (
        "1 image is provided <image1>, depicting a 3D scene. I select four places in <image1>, "
        "as shown in <image2>. The four locations are marked '1', '2', '3', and '4' respectively. "
        "From which marked location can I see Figure <image3>?\n"
        "A. 1\nB. 2\nC. 3\nD. 4\n"
        f"{SPATIALASM_SYSTEM_PROMPT}"
    )
    samples.append({
        "id": f"{scene_id}_rl_loc",
        "scene_id": scene_id,
        "split": record["split"],
        "rl_task": "generated_view_localization",
        "tar_shard": record.get("tar_shard"),
        "images": [rgb_rel, anchor_marked_rel, cand_j["image_rel"]],
        "prompt": loc_prompt,
        "answer_letter": letters[j_loc],
        "answer_text": str(cand_j["marker_id"]),
    })

    # Task 2: Pose-conditioned view selection (shuffle 4 candidates, ask which matches target pose t_j)
    perm = list(range(4))
    rng.shuffle(perm)
    target_slot = rng.randrange(4)
    target_cand = rl_cands[perm[target_slot]]
    dir_phrase = {
        "Forward": "look forward",
        "Backwards": "turn backwards",
        "Left": "turn left",
        "Right": "turn right",
    }[target_cand["direction"]]
    pose_prompt = (
        "1 image is provided <image1>, depicting a 3D scene. From the viewpoint of <image1>, "
        f"if I am positioned {target_cand['location_desc']}, and I {dir_phrase}, "
        "which of the following images is the most similar to what I see?\n"
        "A. <image2>\nB. <image3>\nC. <image4>\nD. <image5>\n"
        f"{SPATIALASM_SYSTEM_PROMPT}"
    )
    ordered_imgs = [rgb_rel] + [rl_cands[p]["image_rel"] for p in perm]
    samples.append({
        "id": f"{scene_id}_rl_pose",
        "scene_id": scene_id,
        "split": record["split"],
        "rl_task": "pose_conditioned_view_selection",
        "tar_shard": record.get("tar_shard"),
        "images": ordered_imgs,
        "prompt": pose_prompt,
        "answer_letter": letters[target_slot],
        "answer_text": f"<image{target_slot + 2}>",
    })

    return samples


def export_vlmevalkit_tsv(eval_rows: List[Dict], data_root: Path, out_tsv: Path, encode_b64: bool = False):
    """Export COMFORT# eval set in the exact TSV schema of CSE405/gen_script_visibility.py."""
    fields = ["index", "qid", "question", "A", "B", "C", "D", "answer", "category", "image"]
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_tsv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for idx, row in enumerate(eval_rows):
            img_field = row["image"]
            if encode_b64 and (data_root / img_field).exists():
                with open(data_root / img_field, "rb") as imf:
                    img_field = base64.b64encode(imf.read()).decode("utf-8")
            writer.writerow({
                "index": idx,
                "qid": row["qid"],
                "question": row["question"],
                "A": row["A"],
                "B": row["B"],
                "C": "",
                "D": "",
                "answer": row["answer_letter"],
                "category": row["task"],
                "image": img_field,
            })


def build_datasets_from_metadata(
    metadata_paths: List[Path],
    data_root: Path,
    out_dir: Path,
    render_sympl_pngs: bool = False,
    export_tsv: bool = True,
    encode_tsv_b64: bool = False,
    vlm_captions_path: Optional[Path] = None,
    seed: int = 2026,
) -> Dict[str, int]:
    """Process one or more metadata.jsonl files into eval, SFT (A & B), and RL datasets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    vlm_captions: Dict[str, str] = {}
    if vlm_captions_path and vlm_captions_path.exists():
        with open(vlm_captions_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    vlm_captions[item["scene_id"]] = item["caption"]

    by_split: Dict[str, List[Dict]] = {}
    for mp in metadata_paths:
        with open(mp, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    by_split.setdefault(rec["split"], []).append(rec)

    stats: Dict[str, int] = {}

    for split, records in by_split.items():
        eval_rows: List[Dict] = []
        sft_a_rows: List[Dict] = []
        sft_b_rows: List[Dict] = []
        rl_rows: List[Dict] = []

        for r_idx, rec in enumerate(records):
            rgb_rel = rec["renders"]["rgb"]
            if render_sympl_pngs:
                sympl_rel = f"images/{rec['scene_id']}/sympl_layout.png"
                render_sympl_layout_image(rec["sympl_gt"], data_root / sympl_rel)

            if split == "train":
                # Train: orig + option-swap (with paraphrase diversity) + 1 flipped variant (3x per scene)
                variants = [
                    (False, False, 0),
                    (True, False, 1),
                    (r_idx % 2 == 1, True, 2),
                ]
                for swap, flip_h, t_idx in variants:
                    use_rgb = rgb_rel
                    if flip_h:
                        src = data_root / rgb_rel
                        flip_p = ensure_flipped_image(src)
                        use_rgb = str(flip_p.relative_to(data_root)).replace("\\", "/")
                    qa = build_question_and_options(
                        rec, swap_options=swap, flip_h=flip_h, template_idx=t_idx, use_paraphrase=True
                    )
                    ext_cap = None if flip_h else vlm_captions.get(rec["scene_id"])
                    sft_a_rows.append(build_sft_design_a_sample(rec, qa, use_rgb, flip_h, rng, ext_cap))
                    sft_b_rows.append(build_sft_design_b_sample(rec, qa, use_rgb, flip_h))

                    # Also save answer-only version for answer-only SFT baseline
                    eval_rows.append({
                        "qid": f"{rec['scene_id']}_{'f' if flip_h else 'o'}_{'s' if swap else 'n'}",
                        "scene_id": rec["scene_id"],
                        "split": split,
                        "task": rec["task"],
                        "tar_shard": rec.get("tar_shard"),
                        "image": use_rgb,
                        **qa,
                    })

                # RL tasks (Localization + Pose Selection + Allocentric QA RL)
                rl_rows.extend(build_rl_samples_for_scene(rec, data_root, rng, draw_markers=True))
                qa_rl = build_question_and_options(
                    rec, swap_options=(r_idx % 2 == 1), flip_h=False, template_idx=r_idx, use_paraphrase=True
                )
                rl_rows.append({
                    "id": f"{rec['scene_id']}_rl_qa",
                    "scene_id": rec["scene_id"],
                    "split": split,
                    "rl_task": "allocentric_qa",
                    "task": rec["task"],
                    "tar_shard": rec.get("tar_shard"),
                    "images": [rgb_rel],
                    "prompt": qa_rl["full_prompt"],
                    "answer_letter": qa_rl["answer_letter"],
                    "answer_text": qa_rl["answer_text"],
                })

            elif split == "test_comfort":
                # Exact 4x COMFORT# evaluation protocol (orig, swap, flip, flip+swap => 4,880 QA)
                for flip_h in (False, True):
                    use_rgb = rgb_rel
                    if flip_h:
                        src = data_root / rgb_rel
                        flip_p = ensure_flipped_image(src)
                        use_rgb = str(flip_p.relative_to(data_root)).replace("\\", "/")
                    for swap in (False, True):
                        qa = build_question_and_options(
                            rec, swap_options=swap, flip_h=flip_h, template_idx=0, use_paraphrase=False
                        )
                        suffix = ("-flip" if flip_h else "") + ("-1" if swap else "")
                        eval_rows.append({
                            "qid": f"{rec['scene_id']}{suffix}",
                            "scene_id": rec["scene_id"],
                            "split": split,
                            "task": rec["task"],
                            "tar_shard": rec.get("tar_shard"),
                            "image": use_rgb,
                            "flip_h": flip_h,
                            "swap_options": swap,
                            **qa,
                        })
            else:
                # val, test_counterfactual, test_multi: orig + option-swap (clean RGB, exact COMFORT# prompt)
                for swap in (False, True):
                    qa = build_question_and_options(
                        rec, swap_options=swap, flip_h=False, template_idx=0, use_paraphrase=False
                    )
                    eval_rows.append({
                        "qid": f"{rec['scene_id']}{'-1' if swap else ''}",
                        "scene_id": rec["scene_id"],
                        "split": split,
                        "task": rec["task"],
                        "counterfactual_pair_id": rec.get("counterfactual_pair_id"),
                        "counterfactual_variant": rec.get("counterfactual_variant"),
                        "multi_view": rec.get("multi_view"),
                        "tar_shard": rec.get("tar_shard"),
                        "image": rgb_rel,
                        "swap_options": swap,
                        **qa,
                    })

        def _write_jsonl(path: Path, rows: List[Dict]):
            if not rows:
                return
            with open(path, "w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats[path.name] = len(rows)

        _write_jsonl(out_dir / f"qa_{split}.jsonl", eval_rows)
        _write_jsonl(out_dir / f"sft_design_a_{split}.jsonl", sft_a_rows)
        _write_jsonl(out_dir / f"sft_design_b_{split}.jsonl", sft_b_rows)
        _write_jsonl(out_dir / f"rl_spatialasm_{split}.jsonl", rl_rows)

        if export_tsv and split in ("test_comfort", "test_counterfactual", "test_multi", "val"):
            export_vlmevalkit_tsv(eval_rows, data_root, out_dir / f"comfortsharp_{split}.tsv", encode_b64=encode_tsv_b64)

    with open(out_dir / "dataset_build_summary.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


def main():
    parser = argparse.ArgumentParser(description="Build COMFORT# QA, SpatialASM SFT (A&B), and RL JSONLs.")
    parser.add_argument("--metadata", type=str, nargs="+", required=True, help="One or more metadata.jsonl paths.")
    parser.add_argument("--data_root", type=str, required=True, help="Root folder containing images/...")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for JSONL/TSV files.")
    parser.add_argument("--render_sympl_pngs", action="store_true", help="Also render SymPL Setting-5 PNG layouts.")
    parser.add_argument("--encode_tsv_b64", action="store_true", help="Base64-encode images in VLMEvalKit TSV.")
    parser.add_argument("--vlm_captions", type=str, default=None, help="Optional JSONL of external VLM captions.")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    stats = build_datasets_from_metadata(
        metadata_paths=[Path(p) for p in args.metadata],
        data_root=Path(args.data_root),
        out_dir=Path(args.out_dir),
        render_sympl_pngs=args.render_sympl_pngs,
        export_tsv=True,
        encode_tsv_b64=args.encode_tsv_b64,
        vlm_captions_path=Path(args.vlm_captions) if args.vlm_captions else None,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
