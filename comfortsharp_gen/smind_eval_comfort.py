"""Comprehensive Evaluator & Representation Diagnostics for S-Mind on COMFORT# & 3DSRBench.

Supports BOTH `S-Mind-4B` (`Qwen3.5-4B`) and `S-Mind-9B` (`Qwen3.5-9B`), as well as
plain text-only LoRA baselines (`B2_text_only`).

Capabilities:
  1. Dual inference backend:
     - `--backend hf`: Batched HuggingFace `transformers` generation with exact batched
       `complete_run` spatial-token auto-insertion (zero vLLM wheel issues on Colab!).
     - `--backend vllm`: Fast multi-round vLLM generation matching `smind.eval.generate_ours`.
  2. Token Knockout (`--no_tokens`): disables spatial-token insertion at inference time
     to directly test whether the model genuinely relies on its spatial tokens.
  3. Full COMFORT# 4x FlipEval + Conflict Subset metrics:
     - Per-task & overall accuracy
     - 4x FlipEval exact group consistency (`orig`, `swap`, `flip`, `flip_swap`)
     - 2x horizontal-flip consistency & 2x option-swap consistency
     - Conflict subset (`|ref_phi_deg| > 120 deg`) vs Aligned subset (`|ref_phi_deg| <= 60 deg`)
  4. S-Mind Internal Representation Diagnostics (`--run_diagnostics`):
     - `z0` geometry probe (`point_far`, `depth_ok` vs oracle `points_*.npz`)
     - `z1` viewpoint-transformation probe (`L_view` vs `viewer_frame(p0, pose)`)
     - Causal State-Swap Intervention (`normal` vs `z1 <- z0` vs `z1 <- matched-norm noise`)
     - Top-down 3D visualization sheets (`z0` camera frame -> `z1` object-centered frame)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None
    F = None
    HAS_TORCH = False

from comfortsharp_gen.smind_export import SMIND_SUFFIX

_ANSWER_RE = re.compile(r"<answer>\s*\(?([A-Z])\)?\s*</answer>", re.S)
_FALLBACK_OPT_RE = re.compile(r"(?:option|answer(?:\s+is)?)\s+\(?([A-Z])\)?\b", re.I)


def extract_answer_letter(text: Optional[str], n_options: Optional[int] = None) -> Optional[str]:
    """Extract final option letter matching `smind/formats.py:extract_answer`, with clean fallback."""
    if not text:
        return None
    hits = _ANSWER_RE.findall(text + " ")
    if hits:
        letter = hits[-1]
    else:
        if "<answer>" in text:
            return None
        final_line = text.strip().splitlines()[-1] if text.strip() else ""
        bare = re.fullmatch(r"\(?([A-Z])\)?[.]?", final_line)
        fb = _FALLBACK_OPT_RE.findall(final_line)
        if bare:
            letter = bare.group(1)
        elif len(fb) == 1:
            letter = fb[0].upper()
        else:
            return None
    if n_options is not None and (ord(letter) - ord("A") < 0 or ord(letter) - ord("A") >= n_options):
        return None
    return letter


def score_predictions(pred_rows: Sequence[Dict], eval_recs: Optional[Sequence[Dict]] = None) -> Dict:
    """Compute comprehensive accuracy, 4x FlipEval consistency, and conflict-subset metrics."""
    meta_by_qid = {r["question_id"]: r for r in eval_recs} if eval_recs else {}

    enriched = []
    for p in pred_rows:
        qid = p["question_id"]
        m = meta_by_qid.get(qid, {})
        task = p.get("task", m.get("task", "unknown"))
        ans = p.get("answer", m.get("answer"))
        ext = p.get("extracted")
        correct = bool(p["correct"]) if "correct" in p else (ext == ans)
        enriched.append(
            {
                **m,
                **p,
                "task": task,
                "answer": ans,
                "extracted": ext,
                "correct": correct,
                "scene_id": p.get("scene_id", m.get("scene_id")),
                "eval_variant": p.get("eval_variant", m.get("eval_variant")),
                "ref_phi_deg": p.get("ref_phi_deg", m.get("ref_phi_deg")),
                "is_conflict": p.get("is_conflict", m.get("is_conflict")),
            }
        )

    n_all = len(enriched)
    if n_all == 0:
        return {"n": 0, "acc": 0.0}

    n_ok = sum(int(r["correct"]) for r in enriched)
    n_valid = sum(int(r["extracted"] is not None) for r in enriched)
    n_trunc = sum(int(r.get("finish_reason") == "length") for r in enriched)
    mean_triggers = float(np.mean([r.get("triggers", 0) for r in enriched]))

    # Per-task accuracy
    by_task: Dict[str, List[Dict]] = defaultdict(list)
    for r in enriched:
        by_task[r["task"]].append(r)

    per_task = {}
    for task, rows in sorted(by_task.items()):
        per_task[task] = {
            "n": len(rows),
            "acc": round(sum(int(x["correct"]) for x in rows) / len(rows), 4),
            "valid": round(sum(int(x["extracted"] is not None) for x in rows) / len(rows), 4),
        }

    # 4x FlipEval, 2x Flip, 2x Swap group consistency (grouped by scene_id)
    by_scene: Dict[str, Dict[str, Dict]] = defaultdict(dict)
    for r in enriched:
        sid = r.get("scene_id")
        var = r.get("eval_variant")
        if sid and var:
            by_scene[sid][var] = r

    flip4_all = flip4_ok = 0
    flip2_all = flip2_ok = 0
    swap2_all = swap2_ok = 0
    per_task_flip4: Dict[str, List[int]] = defaultdict(list)
    conflict_flip4: List[int] = []
    aligned_flip4: List[int] = []

    for sid, vmap in by_scene.items():
        if {"orig", "flip"} <= set(vmap):
            flip2_all += 1
            flip2_ok += int(vmap["orig"]["correct"] and vmap["flip"]["correct"])
        if {"orig", "swap"} <= set(vmap):
            swap2_all += 1
            swap2_ok += int(vmap["orig"]["correct"] and vmap["swap"]["correct"])
        if {"orig", "swap", "flip", "flip_swap"} <= set(vmap):
            ok4 = int(all(vmap[k]["correct"] for k in ("orig", "swap", "flip", "flip_swap")))
            flip4_all += 1
            flip4_ok += ok4
            per_task_flip4[vmap["orig"]["task"]].append(ok4)
            phi = vmap["orig"].get("ref_phi_deg")
            if phi is not None:
                if abs(float(phi)) > 120.0:
                    conflict_flip4.append(ok4)
                elif abs(float(phi)) <= 60.0:
                    aligned_flip4.append(ok4)

    for task, vals in per_task_flip4.items():
        if task in per_task and vals:
            per_task[task]["flip4_consistency"] = round(sum(vals) / len(vals), 4)
            per_task[task]["flip4_scenes"] = len(vals)

    # Row-level conflict (|phi| > 120 deg) vs aligned (|phi| <= 60 deg)
    conflict_rows = [r for r in enriched if r.get("ref_phi_deg") is not None and abs(float(r["ref_phi_deg"])) > 120.0]
    aligned_rows = [r for r in enriched if r.get("ref_phi_deg") is not None and abs(float(r["ref_phi_deg"])) <= 60.0]

    report = {
        "n": n_all,
        "acc": round(n_ok / n_all, 4),
        "valid_rate": round(n_valid / n_all, 4),
        "truncated_rate": round(n_trunc / n_all, 4),
        "mean_triggers": round(mean_triggers, 3),
        "per_task": per_task,
    }
    circular = defaultdict(list)
    for r in enriched:
        if r.get("circular_group"):
            circular[(r["task"], r["circular_group"])].append(r["correct"])
    if circular:
        complete = [v for v in circular.values() if len(v) == 2]
        report["circular_groups"] = len(complete)
        report["circular_accuracy"] = round(sum(all(v) for v in complete)/len(complete),4) if complete else None
        for task in per_task:
            task_groups = [v for (t,_),v in circular.items() if t==task and len(v)==2]
            if task_groups:
                per_task[task]["circular_accuracy"] = round(sum(all(v) for v in task_groups)/len(task_groups),4)
    if flip4_all > 0:
        report["flip4_consistency"] = round(flip4_ok / flip4_all, 4)
        report["flip4_scenes"] = flip4_all
    if flip2_all > 0:
        report["flip2_consistency"] = round(flip2_ok / flip2_all, 4)
    if swap2_all > 0:
        report["swap2_consistency"] = round(swap2_ok / swap2_all, 4)
    if conflict_rows:
        report["conflict_subset"] = {
            "n": len(conflict_rows),
            "acc": round(sum(int(r["correct"]) for r in conflict_rows) / len(conflict_rows), 4),
            "flip4_consistency": round(sum(conflict_flip4) / len(conflict_flip4), 4) if conflict_flip4 else None,
            "flip4_scenes": len(conflict_flip4),
        }
    if aligned_rows:
        report["aligned_subset"] = {
            "n": len(aligned_rows),
            "acc": round(sum(int(r["correct"]) for r in aligned_rows) / len(aligned_rows), 4),
            "flip4_consistency": round(sum(aligned_flip4) / len(aligned_flip4), 4) if aligned_flip4 else None,
            "flip4_scenes": len(aligned_flip4),
        }
    return report


def _ensure_smind_import(smind_repo: Optional[str]) -> None:
    if smind_repo:
        src = Path(smind_repo) / "src"
        if src.is_dir() and str(src) not in sys.path:
            sys.path.insert(0, str(src))


def patch_grouped_geometry_n1(head) -> None:
    """Safe patch for `GroupedGeometry.read` when `n_views == 1` (empty `view_index`)."""
    import types

    def _safe_read(self, z, t):
        n = t["n_views"]
        if z.shape[0] != n * self.m + self.c:
            raise ValueError(f"{z.shape[0]} scene states for {n} images in groups of {self.m} and {self.c} cameras")
        cam = z[n * self.m :]
        groups = z[: n * self.m].reshape(n, self.m, -1)
        h = [
            self.attend(
                torch.cat([groups[k], cam]),
                self.query_norm(self.patch_query(self.code(r, c, z.device))),
            )
            for k, (r, c) in enumerate(t["grid"])
        ]
        views = t["view_index"]
        if len(views):
            q = self.camera_query(groups[views].mean(1))
            h.append(self.attend(z, self.query_norm(q)))
        else:
            d = self.out_norm.normalized_shape[0]
            h.append(z.new_zeros((0, d)))
        h = self.out_norm(torch.cat(h))
        cells = sum(r * c for r, c in t["grid"])
        return self.split(self.point(h[:cells]), self.camera(h[cells:]))

    head.read = types.MethodType(_safe_read, head)


def _format_user_prompt_text(rec: Dict, run_prefix: str = "") -> str:
    options = "\n".join(rec["options"])
    return f"{run_prefix}{rec['question']}\n{options}\n{SMIND_SUFFIX}"


def run_eval_hf(
    ckpt_path: Path,
    recs: Sequence[Dict],
    pred_path: Path,
    batch_size: int = 8,
    max_new_tokens: int = 512,
    no_tokens: bool = False,
    smind_repo: Optional[str] = None,
) -> List[Dict]:
    """Zero-dependency HuggingFace batched evaluator with exact S-Mind spatial-token completion."""
    _ensure_smind_import(smind_repo)
    from transformers import AutoModelForImageTextToText, AutoProcessor, LogitsProcessorList

    is_spatial = (ckpt_path / "spatial_config.json").exists()
    layout = None
    spatial_token_ids: List[int] = []
    if is_spatial:
        from smind.model.checkpoint import SpatialCheckpoint

        s_ckpt = SpatialCheckpoint.load(ckpt_path)
        layout = s_ckpt.layout

    processor = AutoProcessor.from_pretrained(ckpt_path, local_files_only=True)
    tok = processor.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForImageTextToText.from_pretrained(
        ckpt_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).cuda().eval()

    stop_ids = [tok.eos_token_id]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end != tok.unk_token_id and im_end not in stop_ids:
        stop_ids.append(im_end)

    use_spatial = is_spatial and (not no_tokens)
    if is_spatial:
        spatial_token_ids = layout.ids(tok)
    if no_tokens or not is_spatial:
        vocab = tok.get_vocab()
        spatial_token_ids = [v for k,v in vocab.items() if re.fullmatch(r"<\|(?:scene_\d+|cam_\d+|z|zslot)\|>", k)]
    spatial_id_set = set(spatial_token_ids)

    written: Dict[str, Dict] = {}
    if pred_path.exists():
        for line in open(pred_path, "r", encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                written[r["question_id"]] = r
    todo = [r for r in recs if r["question_id"] not in written]
    print(f"[EVAL:HF] ckpt={ckpt_path.name} spatial={use_spatial} no_tokens={no_tokens} | {len(written)} done, {len(todo)} left", flush=True)

    pred_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with open(pred_path, "a", encoding="utf-8") as fh:
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            prompts: List[str] = []
            images_nested: List[List[Image.Image]] = []
            run_ids_per_sample: List[List[int]] = []

            for rec in batch:
                n_img = len(rec["images"])
                run_prefix = layout.run(n_img) if use_spatial else ""
                content = [{"type": "image"} for _ in range(n_img)] + [
                    {"type": "text", "text": _format_user_prompt_text(rec, run_prefix=run_prefix)}
                ]
                prompt = processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                prompts.append(prompt)
                imgs = []
                for p in rec["images"]:
                    with Image.open(p) as im:
                        imgs.append(im.convert("RGB"))
                images_nested.append(imgs)
                if use_spatial:
                    run_ids_per_sample.append(tok.convert_tokens_to_ids(tok.tokenize(layout.run(n_img))))
                else:
                    run_ids_per_sample.append([])

            flat_images = [im for grp in images_nested for im in grp]
            enc = processor(text=prompts, images=flat_images, padding=True, return_tensors="pt")
            enc = {k: v.cuda() for k, v in enc.items()}
            prompt_len = enc["input_ids"].shape[1]

            logits_procs = LogitsProcessorList()
            if use_spatial:
                # Batched exact equivalent of examples/spatial_tokens/decode.py:complete_run
                def _batched_complete_run(input_ids, scores):
                    for b in range(input_ids.shape[0]):
                        run = run_ids_per_sample[b]
                        if not run:
                            continue
                        in_run = set(run)
                        d = 0
                        seq_len = input_ids.shape[1]
                        while d < len(run) and d < seq_len and int(input_ids[b, -1 - d]) in in_run:
                            d += 1
                        if 0 < d < len(run):
                            scores[b, :] = float("-inf")
                            scores[b, run[d]] = 0.0
                    return scores

                logits_procs.append(_batched_complete_run)
            elif spatial_token_ids:
                # Token knockout: ban all spatial tokens during generation
                ban_ids = torch.tensor(spatial_token_ids, device="cuda", dtype=torch.long)

                def _ban_spatial(input_ids, scores):
                    scores[:, ban_ids] = float("-inf")
                    return scores

                logits_procs.append(_ban_spatial)

            with torch.no_grad():
                out_ids = model.generate(
                    **enc,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=stop_ids,
                    pad_token_id=tok.pad_token_id,
                    logits_processor=logits_procs if len(logits_procs) else None,
                )

            for b, rec in enumerate(batch):
                gen_ids = out_ids[b, prompt_len:].tolist()
                # Trim at first EOS
                trimmed = []
                finish_reason = "length"
                for tid in gen_ids:
                    if tid in stop_ids or tid == tok.pad_token_id:
                        finish_reason = "stop"
                        break
                    trimmed.append(tid)

                run_len = len(run_ids_per_sample[b])
                n_spatial_toks = sum(1 for t in trimmed if t in spatial_id_set)
                triggers = (n_spatial_toks // run_len) if (use_spatial and run_len > 0) else 0
                clean_ids = [t for t in trimmed if t not in spatial_id_set]
                text = tok.decode(clean_ids, skip_special_tokens=True)
                ext = extract_answer_letter(text, len(rec["options"]))
                row = {
                    "question_id": rec["question_id"],
                    "scene_id": rec.get("scene_id"),
                    "eval_variant": rec.get("eval_variant"),
                    "source": rec.get("source", "comfort_sharp"),
                    "task": rec["task"],
                    "answer": rec["answer"],
                    "extracted": ext,
                    "correct": ext == rec["answer"],
                    "triggers": int(triggers),
                    "finish_reason": finish_reason,
                    "response": text,
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                written[rec["question_id"]] = row
            fh.flush()

            done_now = min(start + len(batch), len(todo))
            if done_now % max(batch_size * 5, 40) == 0 or done_now == len(todo):
                dt = time.time() - t0
                acc_cur = sum(int(r["correct"]) for r in written.values()) / max(len(written), 1)
                print(
                    f"[EVAL:HF] {len(written)}/{len(recs)} done ({done_now / max(dt, 1e-6):.1f} q/s) | running_acc={acc_cur:.4f}",
                    flush=True,
                )

    return [written[r["question_id"]] for r in recs if r["question_id"] in written]


def run_eval_vllm(
    ckpt_path: Path,
    recs: Sequence[Dict],
    pred_path: Path,
    gpu_mem: float = 0.80,
    max_seqs: int = 64,
    max_new_tokens: int = 512,
    chunk: int = 200,
    no_tokens: bool = False,
    smind_repo: Optional[str] = None,
) -> List[Dict]:
    """Fast vLLM multi-round evaluator matching `smind.eval.generate_ours`."""
    _ensure_smind_import(smind_repo)
    from vllm import LLM, SamplingParams

    is_spatial = (ckpt_path / "spatial_config.json").exists() and (not no_tokens)
    layout = None
    ins = None
    if is_spatial:
        from smind.model.checkpoint import SpatialCheckpoint
        from smind.model.insertion import Insertion

        s_ckpt = SpatialCheckpoint.load(ckpt_path)
        layout = s_ckpt.layout

    llm = LLM(
        model=str(ckpt_path),
        gpu_memory_utilization=gpu_mem,
        max_model_len=8192,
        enable_prefix_caching=True,
        limit_mm_per_prompt={"image": 4, "video": 0},
        max_num_seqs=max_seqs,
        seed=0,
    )
    tok = llm.get_tokenizer()
    if is_spatial:
        ins = Insertion(layout, tok)

    written: Dict[str, Dict] = {}
    if pred_path.exists():
        for line in open(pred_path, "r", encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                written[r["question_id"]] = r
    todo = [r for r in recs if r["question_id"] not in written]
    print(f"[EVAL:vLLM] ckpt={ckpt_path.name} spatial={is_spatial} | {len(written)} done, {len(todo)} left", flush=True)
    pred_path.parent.mkdir(parents=True, exist_ok=True)

    with open(pred_path, "a", encoding="utf-8") as fh:
        for start in range(0, len(todo), chunk):
            sub = todo[start : start + chunk]
            prompts, images = [], []
            for rec in sub:
                run_prefix = layout.run(len(rec["images"])) if is_spatial else ""
                content = [{"type": "image"} for _ in rec["images"]] + [
                    {"type": "text", "text": _format_user_prompt_text(rec, run_prefix=run_prefix)}
                ]
                prompts.append(
                    tok.apply_chat_template(
                        [{"role": "user", "content": content}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
                imgs = []
                for p in rec["images"]:
                    with Image.open(p) as im:
                        imgs.append(im.convert("RGB"))
                images.append(imgs)

            answers: List[List[int]] = [[] for _ in sub]
            done = [False] * len(sub)
            triggers = [0] * len(sub)
            finish = ["length"] * len(sub)
            rounds = 0
            while not all(done) and rounds < 32:
                rounds += 1
                active = [i for i in range(len(sub)) if not done[i]]
                reqs, sps = [], []
                for i in active:
                    cont = re.sub(
                        r"(<\|image_pad\|>)+",
                        "<|image_pad|>",
                        prompts[i] + tok.decode(answers[i], skip_special_tokens=False),
                    )
                    reqs.append({"prompt": cont, "multi_modal_data": {"image": images[i]}})
                    n_txt = sum(t not in ins.inserted for t in answers[i]) if is_spatial else len(answers[i])
                    sps.append(
                        SamplingParams(
                            temperature=0.0,
                            max_tokens=max(1, max_new_tokens - n_txt),
                            stop_token_ids=sorted(ins.stop_ids) if is_spatial else None,
                            skip_special_tokens=False,
                        )
                    )
                outs = llm.generate(reqs, sps, use_tqdm=False)
                for i, o in zip(active, outs):
                    ids = list(o.outputs[0].token_ids)
                    answers[i] += ids
                    if is_spatial:
                        n_txt = sum(t not in ins.inserted for t in answers[i])
                        if ids and ids[-1] in ins.stop_ids and n_txt < max_new_tokens:
                            run = ins.due(answers[i], len(sub[i]["images"]))
                            answers[i] += run
                            triggers[i] += int(bool(run))
                            continue
                    done[i] = True
                    finish[i] = "stop" if o.outputs[0].finish_reason == "stop" else "length"

            for rec, ans_ids, trig, fin in zip(sub, answers, triggers, finish):
                clean = ins.text_ids(ans_ids) if is_spatial else ans_ids
                text = tok.decode(clean, skip_special_tokens=True)
                ext = extract_answer_letter(text, len(rec["options"]))
                row = {
                    "question_id": rec["question_id"],
                    "scene_id": rec.get("scene_id"),
                    "eval_variant": rec.get("eval_variant"),
                    "source": rec.get("source", "comfort_sharp"),
                    "task": rec["task"],
                    "answer": rec["answer"],
                    "extracted": ext,
                    "correct": ext == rec["answer"],
                    "triggers": int(trig),
                    "finish_reason": fin,
                    "response": text,
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                written[rec["question_id"]] = row
            fh.flush()
            print(f"[EVAL:vLLM] {len(written)}/{len(recs)} done", flush=True)

    return [written[r["question_id"]] for r in recs if r["question_id"] in written]


def _render_topdown_sheet(
    rgb_img: Image.Image,
    p0: np.ndarray,
    p1: Optional[np.ndarray],
    colors: np.ndarray,
    title_top: str,
    subtitle: str,
    out_path: Path,
) -> None:
    """Save clean side-by-side PNG: `[Input RGB | z0 Camera Frame | z1 Object-Centered Frame]`."""
    panel_w, panel_h, hdr = 360, 360, 52

    def _plot_pts(pts: np.ndarray, label: str, draw_origin_arrow: bool = True) -> Image.Image:
        img = Image.new("RGB", (panel_w, panel_h + hdr), (16, 17, 25))
        d = ImageDraw.Draw(img)
        xy = pts[:, :2]
        valid = np.isfinite(xy).all(axis=1)
        pts_v, xy_v, col_v = pts[valid], xy[valid], colors[valid]
        extent = max(float(np.percentile(np.hypot(xy_v[:, 0], xy_v[:, 1]), 92)) * 1.15, 0.25) if len(xy_v) else 1.0

        def px(x: float, y: float) -> Tuple[float, float]:
            return (
                panel_w * 0.5 + (x / extent) * panel_w * 0.44,
                hdr + panel_h * 0.5 - (y / extent) * panel_h * 0.44,
            )

        # Subtle grid axes
        d.line([px(-extent, 0), px(extent, 0)], fill=(42, 46, 62), width=1)
        d.line([px(0, -extent), px(0, extent)], fill=(42, 46, 62), width=1)
        if len(xy_v):
            order = np.argsort(pts_v[:, 2])
            r = 2.5
            for i in order:
                u, v = px(float(xy_v[i, 0]), float(xy_v[i, 1]))
                d.ellipse([u - r, v - r, u + r, v + r], fill=tuple(int(c) for c in col_v[i]))
        if draw_origin_arrow:
            ox, oy = px(0.0, 0.0)
            d.polygon([(ox, oy - 14), (ox - 8, oy + 6), (ox + 8, oy + 6)], fill=(242, 183, 91))
        font = ImageFont.load_default()
        d.text((12, 10), label, fill=(235, 232, 248), font=font)
        d.text((12, 28), "+X right, +Y forward (top-down)", fill=(140, 138, 165), font=font)
        return img

    rgb_panel = Image.new("RGB", (panel_w, panel_h + hdr), (16, 17, 25))
    rgb_panel.paste(rgb_img.resize((panel_w, panel_h), Image.LANCZOS), (0, hdr))
    dr = ImageDraw.Draw(rgb_panel)
    font = ImageFont.load_default()
    dr.text((12, 10), title_top[:48], fill=(235, 232, 248), font=font)
    dr.text((12, 28), subtitle[:54], fill=(160, 215, 170), font=font)

    panels = [rgb_panel, _plot_pts(p0, "z0: Camera-0 Gravity Frame")]
    if p1 is not None:
        panels.append(_plot_pts(p1, "z1: Transformed Object Frame"))

    sheet = Image.new("RGB", (panel_w * len(panels) + 8 * (len(panels) - 1), panel_h + hdr), (10, 10, 15))
    for i, pan in enumerate(panels):
        sheet.paste(pan, (i * (panel_w + 8), 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def run_representation_diagnostics(
    ckpt_path: Path,
    eval_recs: Sequence[Dict],
    token_dir: Optional[Path],
    out_dir: Path,
    limit: int = 100,
    viz_samples: int = 12,
    run_causal_swap: bool = True,
    max_new_tokens: int = 384,
    smind_repo: Optional[str] = None,
) -> Dict:
    """Probe `z0` geometry, `z1` viewpoint shift, causal state-swap intervention, and export 3D sheets."""
    _ensure_smind_import(smind_repo)
    from transformers import AutoModelForImageTextToText, AutoProcessor, LogitsProcessorList
    from smind.model.checkpoint import SpatialCheckpoint
    from smind.model.reader import states_of
    from smind.model.readout import attach_token_points
    from smind.model.views import camera_poses, resolve, viewer_frame

    s_ckpt = SpatialCheckpoint.load(ckpt_path)
    if not s_ckpt.has_readout:
        raise ValueError(f"{ckpt_path} has no readout/ directory; cannot run representation diagnostics.")

    processor = AutoProcessor.from_pretrained(ckpt_path, local_files_only=True)
    tok = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        ckpt_path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda().eval()
    _cfg, head = s_ckpt.readout()
    head = head.cuda().eval()
    patch_grouped_geometry_n1(head)
    layers = model.model.language_model.layers
    scene_ids = s_ckpt.token_ids(tok)
    scene_tensor = torch.tensor(scene_ids, dtype=torch.long)
    scene_set = set(scene_ids)
    stop_ids = [tok.eos_token_id]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end != tok.unk_token_id:
        stop_ids.append(im_end)

    # Load oracle token points if provided
    sub_recs = list(eval_recs[:limit])
    maps = []
    for r in sub_recs:
        maps.append(
            {
                "set_id": r.get("set_id", r.get("scene_id", r["question_id"])),
                "views": [{"xy": [0.0, 0.0], "facing": [0.0, 1.0]}],
                "objects": r.get("objects_cam0", []),
            }
        )
    if token_dir and Path(token_dir).is_dir():
        npz_files = sorted(Path(token_dir).glob("points_*.npz"))
        if npz_files:
            attach_token_points(maps, files=npz_files)

    viz_dir = out_dir / "viz_3d"
    z0_metrics: Dict[str, List[float]] = defaultdict(list)
    view_losses: List[float] = []
    view_losses_baseline_z0: List[float] = []
    causal_normal_ok = causal_swap_z0_ok = causal_noise_ok = causal_n = 0
    n_triggered = 0

    for idx, (rec, m_row) in enumerate(zip(sub_recs, maps)):
        imgs = [Image.open(p).convert("RGB") for p in rec["images"]]
        n_img = len(imgs)
        run_str = s_ckpt.layout.run(n_img)
        content = [{"type": "image"} for _ in imgs] + [
            {"type": "text", "text": _format_user_prompt_text(rec, run_prefix=run_str)}
        ]
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        enc = processor(text=[prompt], images=imgs, return_tensors="pt")
        ids = enc["input_ids"][0]
        media = {k: enc[k].cuda() for k in ("pixel_values", "image_grid_thw")}
        grid = [(int(h) // 2, int(w) // 2) for _, h, w in media["image_grid_thw"].tolist()]
        R = s_ckpt.layout.run_length(n_img)
        run_ids = ids[torch.isin(ids, scene_tensor)][:R]
        in_run = set(run_ids.tolist())

        def _complete_run(input_ids, scores):
            d = 0
            while d < len(run_ids) and int(input_ids[0, -1 - d]) in in_run:
                d += 1
            if 0 < d < len(run_ids):
                scores[0, :] = float("-inf")
                scores[0, int(run_ids[d])] = 0.0
            return scores

        def _model_kwargs(seq_ids):
            return {
                "input_ids": seq_ids[None].cuda(),
                "attention_mask": torch.ones_like(seq_ids)[None].cuda(),
                "mm_token_type_ids": (seq_ids == model.config.image_token_id).long()[None].cuda(),
                **media,
            }

        with torch.no_grad():
            full = model.generate(
                **_model_kwargs(ids),
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                eos_token_id=stop_ids,
                logits_processor=LogitsProcessorList([_complete_run]),
            )[0].cpu()

        # Extract hidden states for all runs
        kept = {}
        hooks = [layer.register_forward_hook(lambda m, a, o, j=j: kept.__setitem__(j, states_of(o)[0].detach()))
                 for j, layer in enumerate(layers)]
        with torch.no_grad():
            model.model(**_model_kwargs(full), use_cache=False)
        for hk in hooks:
            hk.remove()
        all_states = torch.stack([kept[j] for j in range(len(layers))])  # [L, T, H]

        pos = torch.isin(full, scene_tensor).nonzero(as_tuple=False)[:, 0].tolist()
        starts = [pos[k] for k in range(0, len(pos) - (len(pos) % R), R)]
        view = {"n_views": n_img, "grid": grid, "view_index": torch.arange(1, n_img, device="cuda")}

        # z0 readout + optional oracle geometry check
        s0 = all_states[:, starts[0] : starts[0] + R]
        with torch.no_grad():
            z0 = head.belief(s0).float()
            r0 = head.read(z0, view)
            p0 = r0["points"].float()
            cams0 = camera_poses(r0["camera"].float())

        t_oracle = None
        if "points" in m_row:
            t_oracle = head.targets(m_row, "cuda")
            for k_m, (a_m, b_m) in head.metrics(r0, t_oracle).items():
                if b_m > 0:
                    z0_metrics[k_m].append(a_m / b_m)

        p1_np = None
        if len(starts) >= 2:
            n_triggered += 1
            s1 = all_states[:, starts[1] : starts[1] + R]
            with torch.no_grad():
                z1 = head.belief(s1).float()
                r1 = head.read(z1, view)
                p1 = r1["points"].float()
            p1_np = p1.cpu().numpy()

            # Compare z1 against viewer_frame(p0, target_pose)
            if rec.get("specs") and m_row.get("objects") and t_oracle is not None and "scale" in t_oracle:
                objs = torch.tensor([o["xy"] for o in m_row["objects"]], dtype=torch.float32, device="cuda") / t_oracle["scale"]
                poses = resolve(rec["specs"], cams0, objs)
                if poses and poses[0] is not None:
                    mask = t_oracle["seen"]
                    want = viewer_frame(p0, poses[0])[mask]
                    err_z1 = F.smooth_l1_loss(p1[mask], want, beta=0.1, reduction="none").sum(-1).mean().item()
                    err_z0 = F.smooth_l1_loss(p0[mask], want, beta=0.1, reduction="none").sum(-1).mean().item()
                    view_losses.append(err_z1)
                    view_losses_baseline_z0.append(err_z0)

            # Causal State-Swap Intervention: overwrite z1 states with z0 or matched-norm noise and continue generation!
            if run_causal_swap:
                z1_end = starts[1] + R
                prefix_after_z1 = full[:z1_end]
                ans_norm = extract_answer_letter(
                    tok.decode([t for t in full[len(ids) :].tolist() if t not in scene_set], skip_special_tokens=True),
                    len(rec["options"]),
                )
                causal_n += 1

                def _continue_with_intervention(mode_iv: str) -> Optional[str]:
                    # Intervene on layers [L//3 .. L-1] at positions [starts[1] : starts[1]+R] during prefill
                    start_layer = len(layers) // 3
                    iv_hooks = []
                    applied = {"done": False}

                    def _make_hook(layer_idx: int):
                        def _hk(module, inp, output):
                            if applied["done"]:
                                return output
                            hs = output[0] if isinstance(output, tuple) else output
                            if hs.shape[1] >= z1_end:
                                hs = hs.clone()
                                if mode_iv == "swap_z0":
                                    hs[0, starts[1] : z1_end] = all_states[layer_idx, starts[0] : starts[0] + R].to(hs.dtype)
                                elif mode_iv == "noise":
                                    orig = hs[0, starts[1] : z1_end]
                                    g = torch.Generator(device=hs.device).manual_seed(1000 + idx * 97 + layer_idx)
                                    rnd = torch.randn(orig.shape, generator=g, device=hs.device, dtype=torch.float32)
                                    rnd = rnd * (orig.float().norm(dim=-1, keepdim=True) / rnd.norm(dim=-1, keepdim=True).clamp_min(1e-6))
                                    hs[0, starts[1] : z1_end] = rnd.to(hs.dtype)
                                if layer_idx == len(layers) - 1:
                                    applied["done"] = True
                                return (hs,) + output[1:] if isinstance(output, tuple) else hs
                            return output

                        return _hk

                    for lj in range(start_layer, len(layers)):
                        iv_hooks.append(layers[lj].register_forward_hook(_make_hook(lj)))
                    try:
                        with torch.no_grad():
                            out_iv = model.generate(
                                **_model_kwargs(prefix_after_z1),
                                do_sample=False,
                                num_beams=1,
                                max_new_tokens=max(64, max_new_tokens // 2),
                                eos_token_id=stop_ids,
                                logits_processor=LogitsProcessorList([_complete_run]),
                            )[0].cpu()
                    finally:
                        for hk in iv_hooks:
                            hk.remove()
                    txt_iv = tok.decode([t for t in out_iv[len(ids) :].tolist() if t not in scene_set], skip_special_tokens=True)
                    return extract_answer_letter(txt_iv, len(rec["options"]))

                causal_normal_ok += int(_continue_with_intervention("normal") == rec["answer"])
                causal_swap_z0_ok += int(_continue_with_intervention("swap_z0") == rec["answer"])
                causal_noise_ok += int(_continue_with_intervention("noise") == rec["answer"])

        if idx < viz_samples:
            colors = np.concatenate(
                [np.asarray(im.resize((c, r), Image.BOX), np.uint8).reshape(-1, 3) for im, (r, c) in zip(imgs, grid)]
            )
            resp = tok.decode([t for t in full[len(ids) :].tolist() if t not in scene_set], skip_special_tokens=True)
            ext = extract_answer_letter(resp, len(rec["options"]))
            _render_topdown_sheet(
                rgb_img=imgs[0],
                p0=p0.cpu().numpy(),
                p1=p1_np,
                colors=colors,
                title_top=f"{rec['task']} | phi={rec.get('ref_phi_deg', '?')} deg",
                subtitle=f"GT={rec['answer']} PRED={ext} ({'OK' if ext == rec['answer'] else 'WRONG'})",
                out_path=viz_dir / f"{idx:03d}_{rec['question_id']}.png",
            )

    diag = {
        "n_probed": len(sub_recs),
        "trigger_rate": round(n_triggered / max(len(sub_recs), 1), 4),
        "z0_geometry": {k: round(float(np.mean(v)), 4) for k, v in z0_metrics.items()},
        "z1_view_loss": round(float(np.mean(view_losses)), 4) if view_losses else None,
        "z0_as_view_baseline_loss": round(float(np.mean(view_losses_baseline_z0)), 4) if view_losses_baseline_z0 else None,
    }
    if causal_n > 0:
        diag["causal_intervention"] = {
            "n": causal_n,
            "acc_normal": round(causal_normal_ok / causal_n, 4),
            "acc_swap_z1_with_z0": round(causal_swap_z0_ok / causal_n, 4),
            "acc_replace_z1_with_noise": round(causal_noise_ok / causal_n, 4),
        }
    (out_dir / "diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print("[DIAGNOSTICS]", json.dumps(diag, indent=2), flush=True)
    return diag


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate S-Mind 4B/9B or text-only baseline on COMFORT# & 3DSRBench.")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to merged checkpoint directory.")
    ap.add_argument("--eval_jsonl", type=str, required=True, help="Eval JSONL (from smind_export or smind_3dsrbench_adapter).")
    ap.add_argument("--out", type=str, required=True, help="Output directory for predictions, metrics, diagnostics.")
    ap.add_argument("--smind_repo", type=str, default=None, help="Path to cloned KANABOON1/S-Mind repo.")
    ap.add_argument("--backend", type=str, default="hf", choices=["hf", "vllm"])
    ap.add_argument("--batch_size", type=int, default=8, help="Batch size for --backend hf (8 for 4B, 4 for 9B on A100).")
    ap.add_argument("--gpu_mem", type=float, default=0.80, help="vLLM gpu_memory_utilization.")
    ap.add_argument("--max_seqs", type=int, default=64, help="vLLM max_num_seqs.")
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--no_tokens", action="store_true", help="Token Knockout ablation: disable spatial tokens at inference.")
    ap.add_argument("--limit", type=int, default=0, help="Evaluate only the first N rows (0 = all).")
    ap.add_argument("--run_diagnostics", action="store_true", help="Run z0/z1 readout probe, causal swap, and 3D plots.")
    ap.add_argument("--token_dir", type=str, default=None, help="Directory with points_*.npz for oracle z0/z1 probes.")
    ap.add_argument("--diag_limit", type=int, default=100)
    ap.add_argument("--viz_samples", type=int, default=12)
    ap.add_argument("--no_causal_swap", action="store_true")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_recs = [json.loads(line) for line in open(args.eval_jsonl, "r", encoding="utf-8") if line.strip()]
    if args.limit > 0:
        eval_recs = eval_recs[: args.limit]

    import hashlib
    identity = {"eval_sha": hashlib.sha256(Path(args.eval_jsonl).read_bytes()).hexdigest(),
                "ckpt_files": [(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in sorted(Path(args.ckpt).glob("*.safetensors"))],
                "backend": args.backend, "no_tokens": args.no_tokens, "limit": args.limit,
                "max_new_tokens": args.max_new_tokens}
    tag = "knockout" if args.no_tokens else "normal"
    pred_path = out_dir / f"predictions_{tag}.jsonl"
    identity_path = out_dir / f"identity_{tag}.json"
    if pred_path.exists() and (not identity_path.exists() or json.loads(identity_path.read_text()) != json.loads(json.dumps(identity))):
        raise ValueError(f"Stale predictions at {pred_path}; use a new evaluation directory")
    identity_path.write_text(json.dumps(identity,indent=2))
    if args.backend == "vllm" and (args.no_tokens or not (Path(args.ckpt)/"spatial_config.json").is_file()):
        ap.error("Use hf for text-only and knockout evaluation")
    if args.backend == "vllm":
        preds = run_eval_vllm(
            ckpt_path=Path(args.ckpt),
            recs=eval_recs,
            pred_path=pred_path,
            gpu_mem=args.gpu_mem,
            max_seqs=args.max_seqs,
            max_new_tokens=args.max_new_tokens,
            no_tokens=args.no_tokens,
            smind_repo=args.smind_repo,
        )
    else:
        preds = run_eval_hf(
            ckpt_path=Path(args.ckpt),
            recs=eval_recs,
            pred_path=pred_path,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            no_tokens=args.no_tokens,
            smind_repo=args.smind_repo,
        )

    summary = score_predictions(preds, eval_recs)
    summary["ckpt"] = str(args.ckpt)
    summary["eval_jsonl"] = str(args.eval_jsonl)
    summary["no_tokens"] = bool(args.no_tokens)
    (out_dir / f"metrics_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[METRICS:{tag}]", json.dumps(summary, indent=2), flush=True)

    if args.run_diagnostics and not args.no_tokens:
        run_representation_diagnostics(
            ckpt_path=Path(args.ckpt),
            eval_recs=eval_recs,
            token_dir=Path(args.token_dir) if args.token_dir else None,
            out_dir=out_dir,
            limit=args.diag_limit,
            viz_samples=args.viz_samples,
            run_causal_swap=not args.no_causal_swap,
            max_new_tokens=args.max_new_tokens,
            smind_repo=args.smind_repo,
        )


if __name__ == "__main__":
    main()
