"""3DSRBench (3 Allocentric Subtasks + Spatial Prior) -> S-Mind Eval Adapter.

Converts 3DSRBench (HuggingFace `ccvl/3DSRBench` or local JSON/JSONL/TSV) into
the exact JSONL schema expected by `smind_eval_comfort.py` and `smind.eval.generate_ours`.

Targets the 3 allocentric perspective-taking subtasks aligned with COMFORT# Grouped3:
  1. Left/Right   (`left_right`)
  2. Front/Behind (`front_behind`, equivalent to COMFORT# `visibility`)
  3. Object Facing (`facing`)

Optionally injects external `[Spatial Prior]` records (reference object name,
image coordinates on 0..100 grid, and semantic facing angle/direction) from a
JSONL file so you can directly measure `with_prior` vs `without_prior` transfer
from COMFORT# finetuning to real-world 3DSRBench images.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image

from comfortsharp_gen.smind_export import format_spatial_prior

# Canonical category/subtask mapping for 3DSRBench -> our 3 allocentric subtasks
_CATEGORY_MAP = {
    # Left / Right (allocentric / multi-object / viewpoint)
    "orientation_on_the_left": "left_right",
    "multi_object_facing": "facing",
    "location_left_right": "left_right",
    "orientation_left_right": "left_right",
    "viewpoint_left_right": "left_right",
    "left_right": "left_right",
    "multi_object_left_right": "left_right",
    # Front / Behind
    "orientation_in_front_of": "front_behind",
    "orientation_front_behind": "front_behind",
    "location_front_behind": "front_behind",
    "front_behind": "front_behind",
    "in_front_of": "front_behind",
    "visibility": "front_behind",
    # Object Facing / Orientation on object
    "orientation_on_object": "facing",
    "orientation_viewpoint": "facing",
    "object_facing": "facing",
    "facing": "facing",
}

_LEFT_RIGHT_RE = re.compile(r"\b(to the left|to the right|left or right|on the left|on the right)\b", re.I)
_FRONT_BEHIND_RE = re.compile(r"\b(in front of|behind|front or behind|front or back)\b", re.I)
_FACING_RE = re.compile(r"\b(facing|oriented toward|pointing toward|looking at|looking toward)\b", re.I)


def classify_3dsr_subtask(category: str, question: str) -> Optional[str]:
    """Map a 3DSRBench category + question text into `{left_right, front_behind, facing}` or `None`."""
    cat_norm = re.sub(r"[\s\-]+", "_", (category or "").strip().lower())
    if cat_norm in _CATEGORY_MAP:
        return _CATEGORY_MAP[cat_norm]
    if cat_norm.startswith(("height_", "location_", "orientation_", "multi_object_")):
        return None
    # Keyword match on category string first (more reliable than question heuristics)
    if "left" in cat_norm and "right" in cat_norm:
        return "left_right"
    if "front" in cat_norm or "behind" in cat_norm:
        return "front_behind"
    if "facing" in cat_norm or ("orientation" in cat_norm and "object" in cat_norm):
        return "facing"
    # Fallback heuristic on question text when category is generic (e.g. "orientation")
    if "orientation" in cat_norm or not cat_norm:
        if _FACING_RE.search(question):
            return "facing"
        if _FRONT_BEHIND_RE.search(question):
            return "front_behind"
        if _LEFT_RIGHT_RE.search(question):
            return "left_right"
    return None


def _dir8_to_phi_deg(direction_text: str) -> float:
    """Convert coarse 8-way direction label to canonical S-Mind heading `phi_deg`."""
    d = (direction_text or "").strip().lower().replace("_", " ").replace("-", " ")
    table = {
        "forward": 0.0,
        "away": 0.0,
        "away from camera": 0.0,
        "away from the camera": 0.0,
        "forward right": 45.0,
        "front right": 45.0,
        "right": 90.0,
        "to the right": 90.0,
        "back right": 135.0,
        "backward right": 135.0,
        "toward camera right": 135.0,
        "toward the camera right": 135.0,
        "backward": 180.0,
        "backwards": 180.0,
        "toward camera": 180.0,
        "toward the camera": 180.0,
        "back left": -135.0,
        "backward left": -135.0,
        "toward camera left": -135.0,
        "toward the camera left": -135.0,
        "left": -90.0,
        "to the left": -90.0,
        "forward left": -45.0,
        "front left": -45.0,
    }
    if d in table:
        return table[d]
    raise ValueError(f"Unrecognized 8-way direction string: {direction_text!r}")


def _extract_options(row: Dict) -> List[str]:
    """Normalize options across HF / VLMEvalKit / JSONL 3DSRBench row schemas."""
    if isinstance(row.get("options"), list) and row["options"]:
        opts = []
        for idx, opt in enumerate(row["options"]):
            letter = chr(ord("A") + idx)
            s = str(opt).strip()
            if not re.match(r"^[A-Z]\.\s*", s):
                s = f"{letter}. {s}"
            opts.append(s)
        return opts
    opts = []
    for letter in ("A", "B", "C", "D", "E", "F"):
        val = row.get(letter) or row.get(f"option_{letter.lower()}") or row.get(f"choice_{letter.lower()}")
        if val is not None and str(val).strip() != "" and str(val).strip().lower() != "nan":
            opts.append(f"{letter}. {str(val).strip()}")
    if not opts:
        raise ValueError(f"Could not extract multiple-choice options from row keys={list(row.keys())}")
    return opts


def _extract_answer_letter(row: Dict, options: List[str]) -> str:
    raw = str(row.get("answer", row.get("gt_answer", ""))).strip()
    m = re.match(r"^\(?([A-Z])\)?(?:[.:)]|\s|$)", raw.upper())
    if m:
        return m.group(1)
    # Match against option text
    low = raw.lower()
    for opt in options:
        letter = opt[0]
        body = re.sub(r"^[A-Z]\.\s*", "", opt).strip().lower()
        if body == low:
            return letter
    raise ValueError(f"Answer does not match an option: {raw!r}")


def _materialize_image(row: Dict, qid: str, img_dir: Path, base_dir: Optional[Path] = None) -> Path:
    """Resolve or decode an image from a 3DSRBench record into a local `.jpg` file."""
    img_dir.mkdir(parents=True, exist_ok=True)
    # 1. Explicit path fields
    for key in ("image_path", "img_path", "image_file"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            p = Path(val)
            if not p.is_absolute() and base_dir is not None:
                p = base_dir / p
            if p.exists():
                return p.resolve()
    if isinstance(row.get("images"), list) and row["images"]:
        p = Path(row["images"][0])
        if not p.is_absolute() and base_dir is not None:
            p = base_dir / p
        if p.exists():
            return p.resolve()

    out_jpg = img_dir / f"{re.sub(r'[^a-zA-Z0-9_.-]+', '_', str(qid))}.jpg"
    if out_jpg.exists():
        return out_jpg.resolve()

    val = row.get("image")
    if isinstance(val, Image.Image):
        val.convert("RGB").save(out_jpg, quality=95)
        return out_jpg.resolve()
    if isinstance(val, dict) and "bytes" in val and val["bytes"] is not None:
        Image.open(io.BytesIO(val["bytes"])).convert("RGB").save(out_jpg, quality=95)
        return out_jpg.resolve()
    if isinstance(val, dict) and "path" in val and val["path"]:
        p = Path(val["path"])
        if p.exists():
            return p.resolve()
    if isinstance(val, str) and val.strip():
        # Either local path or base64 (VLMEvalKit TSV)
        p = Path(val)
        if not p.is_absolute() and base_dir is not None and (base_dir / p).exists():
            return (base_dir / p).resolve()
        if p.exists():
            return p.resolve()
        try:
            raw_bytes = base64.b64decode(val)
            Image.open(io.BytesIO(raw_bytes)).convert("RGB").save(out_jpg, quality=95)
            return out_jpg.resolve()
        except Exception as exc:
            raise ValueError(f"Could not decode image field for qid={qid}: {exc}") from exc

    raise FileNotFoundError(f"No usable image found in 3DSRBench row qid={qid}")


def load_external_priors(priors_path: Optional[Path]) -> Dict[str, Dict]:
    """Load optional per-question Spatial Priors JSONL.

    Expected schema per line:
      {
        "question_id": "...",
        "ref_object": "chair",
        "ref_pos_100": [48, 62],          # optional (defaults to [50, 50])
        "ref_phi_deg": 90.0,              # optional if ref_dir_8 is provided
        "ref_dir_8": "to the right"       # optional if ref_phi_deg is provided
      }
    """
    if priors_path is None:
        return {}
    table: Dict[str, Dict] = {}
    with open(priors_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            qid = str(r.get("question_id", r.get("index", "")))
            if qid:
                table[qid] = r
    return table


OFFICIAL_FILE = "3dsrbench_v1_vlmevalkit_circular.tsv"
OFFICIAL_REVISION = "5c90e422b68d0484d50a3ff06b3096ea7d288026"
OFFICIAL_CATEGORIES = {"orientation_on_the_left", "orientation_in_front_of", "multi_object_facing"}


def read_circular_tsv(path: Path):
    # The official images are already flipped where appropriate; numeric cells reference another row.
    csv.field_size_limit(2**31 - 1)
    selected, refs, direct = [], {}, set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        for r in reader:
            key, val = r["index"], r["image"].strip()
            if val.isdigit():
                refs[key] = val
            else:
                direct.add(key)
            if r["category"] in OFFICIAL_CATEGORIES:
                selected.append({k:v for k,v in r.items() if k != "image"})
    needed = {}
    for row in selected:
        key = row["index"]
        seen = set()
        while key in refs:
            if key in seen:
                raise ValueError("Cyclic 3DSRBench image reference")
            seen.add(key)
            key = refs[key]
        if key not in direct:
            raise ValueError(f"Missing 3DSRBench image {key}")
        needed.setdefault(key, []).append(row)
    # Store each image once and refer to the file from each QA row.
    import hashlib
    import tempfile
    image_dir = Path(tempfile.mkdtemp(prefix="3dsr-original-"))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream, delimiter="\t"):
            if r["index"] in needed:
                data = base64.b64decode(r["image"].strip().split(",")[-1], validate=True)
                target = image_dir / (hashlib.sha256(data).hexdigest() + ".jpg")
                if not target.exists():
                    target.write_bytes(data)
                for row in needed[r["index"]]:
                    row["image_path"] = str(target)
    return selected


def load_raw_3dsrbench(src: str, split: str = "test") -> Tuple[List[Dict], Optional[Path]]:
    """Load raw 3DSRBench rows from a local file (JSONL/JSON/TSV) or HuggingFace dataset repo."""
    if src == "ccvl/3DSRBench":
        if split != "test":
            raise ValueError("3DSRBench original release has only test split")
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(src, OFFICIAL_FILE, repo_type="dataset", revision=OFFICIAL_REVISION))
        rows = read_circular_tsv(path)
        if Counter(r["category"] for r in rows) != {
            "orientation_on_the_left":698,"orientation_in_front_of":688,"multi_object_facing":692}:
            raise ValueError("Unexpected counts in the pinned 3DSRBench release")
        return rows, path.parent
    p = Path(src)
    if p.exists():
        ext = p.suffix.lower()
        if ext == ".jsonl":
            rows = [json.loads(line) for line in open(p, "r", encoding="utf-8") if line.strip()]
            return rows, p.parent
        if ext == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            rows = data if isinstance(data, list) else data.get("data", data.get("questions", []))
            return rows, p.parent
        if ext == ".tsv":
            csv.field_size_limit(min(2**31 - 1, 100 * 1024 * 1024))
            with open(p, "r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
            return rows, p.parent
        raise ValueError(f"Unsupported local 3DSRBench file format: {p}")

    # Load from HuggingFace Datasets (e.g. `ccvl/3DSRBench`)
    from datasets import load_dataset  # imported lazily so local offline unit tests don't require `datasets`

    ds = load_dataset(src, split=split)
    return list(ds), None


def adapt_3dsrbench_rows(
    raw_rows: Sequence[Dict],
    out_jsonl: Path,
    img_dir: Path,
    priors: Optional[Dict[str, Dict]] = None,
    prior_mode: str = "exact",
    subtasks: Sequence[str] = ("left_right", "front_behind", "facing"),
    include_all_categories: bool = False,
    base_dir: Optional[Path] = None,
    limit: int = 0,
) -> Dict:
    """Convert raw 3DSRBench records into S-Mind eval JSONL."""
    priors = priors or {}
    subtask_set = set(subtasks)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    kept: List[Dict] = []
    counts: Counter = Counter()
    with_prior_count = 0

    for idx, row in enumerate(raw_rows):
        qid = str(row.get("index", row.get("question_id", row.get("id", f"3dsr_{idx:05d}"))))
        question = str(row.get("question", "")).strip()
        category = str(row.get("category", row.get("subtask", row.get("task", "")))).strip()
        mapped = classify_3dsr_subtask(category, question)
        if not include_all_categories and mapped not in subtask_set:
            continue
        task_out = mapped or (category or "other")

        options = _extract_options(row)
        answer = _extract_answer_letter(row, options)
        if answer not in {o[0] for o in options}:
            raise ValueError(f"Invalid answer {answer!r} for {qid}")
        img_path = _materialize_image(row, qid, img_dir=img_dir, base_dir=base_dir)

        prior_rec = priors.get(qid, priors.get(str(row.get("qid",""))))
        prior_block = ""
        ref_phi_deg = None
        if prior_rec is not None and prior_mode != "none":
            pos_100 = prior_rec.get("ref_pos_100")
            if pos_100 is None or not prior_rec.get("ref_object"):
                raise ValueError(f"Incomplete external prior: {qid}")
            if "ref_phi_deg" in prior_rec and prior_rec["ref_phi_deg"] is not None:
                ref_phi_deg = float(prior_rec["ref_phi_deg"])
            elif "ref_dir_8" in prior_rec and prior_rec["ref_dir_8"]:
                ref_phi_deg = _dir8_to_phi_deg(prior_rec["ref_dir_8"])
            else:
                raise ValueError(f"Missing orientation in prior: {qid}")
            prior_block = format_spatial_prior(
                ref_name=str(prior_rec.get("ref_object", "reference object")),
                px_100=int(pos_100[0]),
                py_100=int(pos_100[1]),
                phi_deg=ref_phi_deg,
                prior_mode=prior_mode,
            )
            with_prior_count += 1

        kept.append(
            {
                "question_id": qid,
                "scene_id": str(row.get("scene_id", qid)),
                "source": "3dsrbench",
                "task": task_out,
                "raw_category": category,
                "circular_group": re.sub(r"-[0-3]$", "", str(row["qid"])) if "qid" in row else None,
                "images": [str(img_path)],
                "question": f"{prior_block}{question}",
                "options": options,
                "answer": answer,
                "has_prior": bool(prior_block),
                "ref_phi_deg": ref_phi_deg,
                "is_conflict": bool(ref_phi_deg is not None and abs(ref_phi_deg) > 120.0),
            }
        )
        counts[task_out] += 1
        if limit > 0 and len(kept) >= limit:
            break

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for rec in kept:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "out": str(out_jsonl),
        "n_rows": len(kept),
        "with_prior": with_prior_count,
        "tasks": dict(counts),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Convert 3DSRBench (3 allocentric subtasks + priors) to S-Mind JSONL.")
    ap.add_argument("--src", type=str, default="ccvl/3DSRBench", help="HF dataset repo or local JSONL/JSON/TSV path.")
    ap.add_argument("--split", type=str, default="test", help="HF split name (ignored for local files).")
    ap.add_argument("--out", type=str, required=True, help="Output eval JSONL path.")
    ap.add_argument("--img_dir", type=str, default=None, help="Directory for decoded images (default: <out_dir>/images_3dsr).")
    ap.add_argument("--priors", type=str, default=None, help="Optional JSONL of external object-position/facing priors.")
    ap.add_argument("--prior_mode", type=str, default="coarse8", choices=["exact", "coarse8", "none"])
    ap.add_argument("--subtasks", nargs="+", default=["left_right", "front_behind", "facing"])
    ap.add_argument("--include_all_categories", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    out_path = Path(args.out)
    img_dir = Path(args.img_dir) if args.img_dir else (out_path.parent / "images_3dsr")
    raw_rows, base_dir = load_raw_3dsrbench(args.src, split=args.split)
    priors = load_external_priors(Path(args.priors)) if args.priors else {}
    summary = adapt_3dsrbench_rows(
        raw_rows=raw_rows,
        out_jsonl=out_path,
        img_dir=img_dir,
        priors=priors,
        prior_mode=args.prior_mode,
        subtasks=args.subtasks,
        include_all_categories=args.include_all_categories,
        base_dir=base_dir,
        limit=args.limit,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
