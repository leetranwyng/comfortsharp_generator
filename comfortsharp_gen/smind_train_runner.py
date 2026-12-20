"""A100 40GB-Safe Training, Probing, and Refit Runner for S-Mind (4B & 9B) on COMFORT#.

Wraps `KANABOON1/S-Mind` with critical A100 single-GPU + single-view (`N=1`) + Colab
reliability improvements while keeping exact mathematical parity with the paper:
  1. Single-image (`N=1`) empty-query guard on `GroupedGeometry.read`.
  2. Exact S-Mind loss: `L_CE + geo_weight * L_geo + view_weight * L_view`.
  3. Supports BOTH `S-Mind-4B` (`Qwen3.5-4B`) and `S-Mind-9B` (`Qwen3.5-9B`), plus
     apples-to-apples `text_only` LoRA baseline (`B2_text_only`).
  4. Automatic HuggingFace subfolder download (`KANABOON1/S-Mind::qwen3.5-{4b,9b}/{fusion,sft,rl}`).
  5. Automatic dataset backend: uses `verl` `MultiTurnSFTDataset` when available, or
     falls back cleanly to `NativeMultiTurnSFTDataset` + `NativeSceneReader` using
     pure `transformers.AutoProcessor` (zero `verl` version-conflict risk on Colab!).
  6. Mid-training LoRA + optimizer checkpointing (`--save_every_eval`), auto-resume
     (`--resume`), and Google Drive backup (`--backup_dir`) so Colab session timeouts
     never lose training progress.
  7. Explicit `--token_dir` support for COMFORT# `points_comfort_*.npz`.

Modes (`--mode`):
  - `probe`       : Phase 0 zero-shot readout check on COMFORT# val vs val_gray
  - `refit`       : Optional Phase 0.5 readout refit on COMFORT# maps
  - `perspective` : Phase 2 S-Mind perspective-shift SFT (`E1_bev`, `E2_ego`, `E3_no_lview`, `E4_continual_sft`)
  - `text_only`   : Phase 2 standard text-only LoRA SFT baseline (`B2_text_only`)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.checkpoint import checkpoint as grad_ckpt

from comfortsharp_gen.smind_eval_comfort import patch_grouped_geometry_n1

# Exact Qwen3.5 LoRA targets from KANABOON1/S-Mind (`smind/train/common.py`)
LORA_TARGETS = (
    r".*language_model\.layers\.\d+\.(linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
    r"|self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)


def _ensure_smind_on_path(smind_repo: Optional[str]) -> None:
    if smind_repo:
        src = Path(smind_repo) / "src"
        if src.is_dir() and str(src) not in sys.path:
            sys.path.insert(0, str(src))


def resolve_checkpoint_path(spec: str, cache_dir: Optional[Path] = None) -> Path:
    """Resolve local path OR HF spec like `KANABOON1/S-Mind::qwen3.5-4b/fusion` or `Qwen/Qwen3.5-4B`."""
    p = Path(spec)
    if p.exists():
        return p.resolve()

    from huggingface_hub import snapshot_download

    if "::" in spec:
        repo_id, subfolder = spec.split("::", 1)
        subfolder = subfolder.strip("/")
        local_root = (cache_dir or Path("models/hf_cache")) / repo_id.replace("/", "__")
        target = local_root / subfolder
        print(f"[HF] Downloading {repo_id} ({subfolder}/*) -> {local_root}", flush=True)
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=[f"{subfolder}/*"],
            local_dir=str(local_root),
        )
        return target.resolve()

    local_dir = (cache_dir or Path("models/hf_cache")) / spec.replace("/", "__")
    print(f"[HF] Downloading {spec} -> {local_dir}", flush=True)
    snapshot_download(repo_id=spec, local_dir=str(local_dir))
    return local_dir.resolve()


def _read_table(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path)
    fb = path.with_suffix(".parquet.jsonl")
    if fb.exists():
        return pd.DataFrame([json.loads(line) for line in open(fb, "r", encoding="utf-8") if line.strip()])
    raise FileNotFoundError(f"Dataset file not found: {path}")


class NativeMultiTurnSFTDataset:
    """Pure-Transformers fallback dataset matching `verl`'s `MultiTurnSFTDataset` interface.

    Produces `{input_ids, loss_mask, multi_modal_inputs}` directly via Qwen3.5 `AutoProcessor`
    with exact assistant-only `loss_mask` and no dependency on `verl`.
    Uses a bounded LRU cache so full 24k/36k runs keep Host RAM usage flat.
    """

    def __init__(self, path: Path | str, tokenizer, processor, max_length: int = 8192, max_cache: int = 256):
        from collections import OrderedDict

        self.df = _read_table(Path(path))
        self.tok = tokenizer
        self.processor = processor
        self.max_length = max_length
        self.max_cache = max_cache
        self._cache: OrderedDict[int, Dict] = OrderedDict()

    def __len__(self) -> int:
        return len(self.df)

    def _convert_content(self, text: str) -> List[Dict]:
        parts = text.split("<image>")
        out: List[Dict] = []
        for idx, chunk in enumerate(parts):
            if idx > 0:
                out.append({"type": "image"})
            if chunk:
                out.append({"type": "text", "text": chunk})
        return out

    def __getitem__(self, idx: int) -> Dict:
        if idx in self._cache:
            self._cache.move_to_end(idx)
            return self._cache[idx]
        row = self.df.iloc[idx]
        msgs = row["messages"]
        if hasattr(msgs, "tolist"):
            msgs = msgs.tolist()
        img_entries = row["images"]
        if hasattr(img_entries, "tolist"):
            img_entries = img_entries.tolist()
        img_paths = [e["image"] if isinstance(e, dict) else str(e) for e in img_entries]
        pil_images = []
        for p in img_paths:
            with Image.open(p) as im:
                pil_images.append(im.convert("RGB"))

        user_msg = msgs[0]
        asst_msg = msgs[1]
        user_chat = [{"role": "user", "content": self._convert_content(user_msg["content"])}]
        full_chat = user_chat + [{"role": "assistant", "content": [{"type": "text", "text": asst_msg["content"]}]}]

        prompt_txt = self.processor.apply_chat_template(
            user_chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        full_txt = self.processor.apply_chat_template(
            full_chat, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )

        enc_prompt = self.processor(text=[prompt_txt], images=pil_images, return_tensors="pt")
        enc_full = self.processor(text=[full_txt], images=pil_images, return_tensors="pt")

        input_ids = enc_full["input_ids"][0]
        prompt_len = int(enc_prompt["input_ids"].shape[1])
        if len(input_ids) > self.max_length:
            raise ValueError(f"Row {idx} length {len(input_ids)} exceeds max_length={self.max_length}")

        if not torch.equal(input_ids[:prompt_len], enc_prompt["input_ids"][0]):
            raise ValueError(f"Row {idx}: chat template assistant prefix mismatch")
        if prompt_len >= len(input_ids):
            raise ValueError(f"Row {idx}: no assistant tokens")
        loss_mask = torch.zeros_like(input_ids, dtype=torch.long)
        loss_mask[prompt_len:] = 1

        mm = {}
        for k in ("pixel_values", "image_grid_thw"):
            if k in enc_full and enc_full[k] is not None:
                mm[k] = enc_full[k]

        item = {
            "input_ids": input_ids,
            "loss_mask": loss_mask,
            "multi_modal_inputs": mm,
        }
        self._cache[idx] = item
        if len(self._cache) > self.max_cache:
            self._cache.popitem(last=False)
        return item


class NativeSceneReader:
    """Drop-in replacement for `smind.model.reader.SceneReader` compatible with `NativeMultiTurnSFTDataset`.

    Works both WITH precomputed 4D `position_ids` (verl) and WITHOUT them (pure transformers,
    passing `mm_token_type_ids` so Qwen3.5-VL computes exact native MRoPE internally).
    """

    def __init__(self, model, scene_ids: Sequence[int], pad_id: int):
        self.model = model
        self.blocks = model.model.language_model.layers
        self.device = model.get_input_embeddings().weight.device
        self.scene = torch.tensor(list(scene_ids), dtype=torch.long)
        self.pad_id = pad_id
        self.image_token_id = getattr(model.config, "image_token_id", None)
        self.outputs: Dict[int, torch.Tensor] = {}
        self.capture = False
        self.fill = None
        self._hooks = []
        for j, block in enumerate(self.blocks):
            self._hooks.append(block.register_forward_hook(self._keep(j)))
        self._hooks.append(model.get_input_embeddings().register_forward_hook(self._fill))

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _keep(self, layer: int):
        def hook(module, inputs, output):
            if self.capture:
                self.outputs[layer] = output[0] if isinstance(output, tuple) else output

        return hook

    def _fill(self, module, inputs, output):
        if self.fill is None:
            return output
        mask, values = self.fill
        out = output.clone()
        out[mask] = values.to(out.dtype)
        return out

    def length(self, item: Dict, prefix_only: bool) -> int:
        if prefix_only and len(self.scene) > 0:
            hits = torch.isin(item["input_ids"], self.scene).nonzero(as_tuple=False)
            if len(hits) > 0:
                return int(hits[-1]) + 1
        return int(len(item["input_ids"]))

    def forward(self, items: Sequence[Dict], prefix_only: bool = False, lengths=None, fill=None):
        lengths = lengths or [self.length(x, prefix_only) for x in items]
        width = max(lengths)
        input_ids = torch.full((len(items), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(items), width), dtype=torch.long)
        has_pos = all("position_ids" in it for it in items)
        position = torch.zeros((4, len(items), width), dtype=torch.long) if has_pos else None
        media: Dict[str, List[torch.Tensor]] = {}

        for b, (item, n) in enumerate(zip(items, lengths)):
            input_ids[b, :n] = item["input_ids"][:n]
            mask[b, :n] = 1
            if has_pos:
                position[:, b, :n] = item["position_ids"][:, :n]
                position[:, b, n:] = item["position_ids"][:, n - 1 : n] + torch.arange(1, width - n + 1)
            for k, v in item.get("multi_modal_inputs", {}).items():
                media.setdefault(k, []).append(v)

        dev = self.device
        input_ids, mask = input_ids.to(dev), mask.to(dev)
        media_cat = {k: torch.cat(v, dim=0).to(dev) for k, v in media.items()}
        kwargs = dict(input_ids=input_ids, attention_mask=mask, use_cache=False, **media_cat)
        if has_pos:
            kwargs["position_ids"] = position.to(dev)
        elif self.image_token_id is not None:
            kwargs["mm_token_type_ids"] = (input_ids == self.image_token_id).long()

        self.outputs = {}
        self.capture = bool(len(self.scene))
        self.fill = fill(input_ids) if fill else None
        try:
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                hidden = self.model.model(**kwargs).last_hidden_state
        finally:
            self.capture = False
            self.fill = None
        return hidden, input_ids, mask

    def read(self, positions: torch.Tensor) -> torch.Tensor:
        rows = torch.arange(len(positions), device=positions.device)[:, None]
        return torch.stack([self.outputs[j][rows, positions] for j in range(len(self.blocks))], dim=1)

    def scene_states(self, input_ids: torch.Tensor) -> List[torch.Tensor]:
        rows = [row.nonzero(as_tuple=False)[:, 0] for row in torch.isin(input_ids, self.scene.to(input_ids.device))]
        width = max(len(r) for r in rows)
        states = self.read(torch.stack([F.pad(r, (0, width - len(r))) for r in rows]))
        return [x[:, : len(r)] for x, r in zip(states, rows)]


def load_sft_dataset(path: Path | str, tokenizer, processor, prefer_native: bool = False):
    """Load dataset using `verl` if available (and not overridden), else `NativeMultiTurnSFTDataset`."""
    if not prefer_native:
        try:
            from omegaconf import OmegaConf
            from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset

            cfg = OmegaConf.create(
                dict(
                    max_length=8192,
                    pad_mode="no_padding",
                    truncation="error",
                    enable_thinking_default=False,
                    shuffle=False,
                )
            )
            return MultiTurnSFTDataset(str(path), tokenizer, cfg, processor)
        except Exception as exc:
            print(f"[DATA] verl MultiTurnSFTDataset unavailable ({exc}); using NativeMultiTurnSFTDataset.", flush=True)
    return NativeMultiTurnSFTDataset(path, tokenizer, processor)


def lr_multiplier(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return step / max(1, warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def token_ce_sum(hidden: torch.Tensor, targets: torch.Tensor, lm_head, chunk: int = 128) -> Tuple[torch.Tensor, int]:
    keep = targets != -100
    hidden, targets = hidden[keep], targets[keep]
    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, len(targets), chunk):
        total = total + grad_ckpt(
            lambda h, y: F.cross_entropy(lm_head(h).float(), y, reduction="sum"),
            hidden[start : start + chunk],
            targets[start : start + chunk],
            use_reentrant=False,
        )
    return total, int(len(targets))


def micro_batches(reader, data, indices: Sequence[int], prefix_only: bool, budget: int) -> List[List[int]]:
    lengths = {i: reader.length(data[i], prefix_only) for i in indices}
    groups: List[List[int]] = []
    current: List[int] = []
    for i in sorted(indices, key=lambda idx: -lengths[idx]):
        if current and (len(current) + 1) * lengths[current[0]] > budget:
            groups.append(current)
            current = []
        current.append(i)
    return groups + [current] if current else groups


class PerspectiveTerms:
    """Single/multi-view loss matching upstream S-Mind perspective.Terms.

    Keep this independent of smind.train.common, which imports verl at module import.
    """
    def __init__(self, head, layout):
        self.head, self.layout = head, layout

    def __call__(self, states, target, specs, objects, view):
        from smind.model.views import camera_poses, resolve, viewer_frame

        head = self.head
        R = self.layout.run_length(view["n_views"])
        if states.shape[1] != (1 + len(specs)) * R:
            raise ValueError("Spatial token runs do not match the view targets")
        if view["grid"] != target["grid"]:
            raise ValueError(f"Processor geometry grid {view['grid']} != oracle grid {target['grid']}")
        z0 = head.belief(states[:, :R]).float()
        geo = head.loss(head.read(z0, target), target)
        read0 = head.read(z0, view)
        p0 = read0["points"].float().detach()
        cams0 = camera_poses(read0["camera"].float().detach())
        mask = target["seen"]
        if not mask.any() or len(mask) != len(p0):
            raise ValueError("Missing or mismatched visible oracle points")
        objs = torch.tensor([o["xy"] for o in objects], dtype=torch.float32, device=p0.device) / target["scale"] if objects else None
        poses = resolve(specs, cams0, objs)
        vloss = geo.new_zeros(())
        supervised = hits = cam_lines = 0
        for k, (spec, pose) in enumerate(zip(specs, poses)):
            zk = head.belief(states[:, (k + 1) * R:(k + 2) * R]).float()
            got = head.read(zk, view)["points"].float()[mask]
            if pose is not None:
                want = viewer_frame(p0, pose)[mask]
                vloss += F.smooth_l1_loss(got, want, beta=0.1, reduction="none").sum(-1).mean()
                supervised += 1
            if spec["kind"] == "camera":
                own = torch.stack([viewer_frame(p0, p) for p in cams0])
                hits += int((got[None] - own[:, mask]).norm(dim=-1).mean(-1).argmin() == spec["image"])
                cam_lines += 1
        return dict(geo=geo, view=vloss, supervised=supervised, hits=hits, cam_lines=cam_lines)


def check_token_maps(maps):
    for m in maps:
        pts = m.get("points")
        if pts is None or not len(pts) or not torch.isfinite(torch.as_tensor(pts)[:, 0]).any():
            raise ValueError(f"Missing oracle geometry for {m['set_id']}")


def _resolve_token_files(token_dir: Optional[str]) -> Optional[List[Path]]:
    if not token_dir:
        return None
    p = Path(token_dir)
    if not p.is_dir():
        raise FileNotFoundError(f"--token_dir not found: {p}")
    files = sorted(p.glob("points_*.npz"))
    if not files:
        raise FileNotFoundError(f"No points_*.npz found in {p}")
    return files


def _evaluate_maps(reader, head, data, map_targets, budget: int) -> Dict[str, float]:
    totals: Dict[str, List[int]] = {}
    loss_sum = 0.0
    with torch.no_grad():
        for group in micro_batches(reader, data, range(len(data)), True, budget):
            _, input_ids, _ = reader.forward([data[i] for i in group], prefix_only=True)
            for i, s in zip(group, reader.scene_states(input_ids)):
                grid = [(int(h)//2,int(w)//2) for _,h,w in data[i]["multi_modal_inputs"]["image_grid_thw"].tolist()]
                if grid != map_targets[i]["grid"]:
                    raise ValueError(f"Probe grid {grid} != oracle grid {map_targets[i]['grid']}")
                pred = head.read(head.belief(s), map_targets[i])
                loss_sum += float(head.loss(pred, map_targets[i]))
                for k, (a, b) in head.metrics(pred, map_targets[i]).items():
                    x = totals.setdefault(k, [0, 0])
                    x[0] += a
                    x[1] += b
    out = {"map_loss": round(loss_sum / max(len(data), 1), 5)}
    for k, (a, b) in totals.items():
        if b > 0:
            out[k] = round(a / b, 4)
            out[f"{k}_n"] = b
    return out


def run_probe_mode(args) -> Dict:
    """Phase 0: Zero-shot readout check of pretrained S-Mind fusion checkpoint on COMFORT# val vs val_gray."""
    _ensure_smind_on_path(args.smind_repo)
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from smind.model.checkpoint import SpatialCheckpoint
    from smind.model.readout import attach_token_points, load_maps

    ckpt_dir = resolve_checkpoint_path(args.fusion_ckpt, Path(args.hf_cache) if args.hf_cache else None)
    s_ckpt = SpatialCheckpoint.load(ckpt_dir)
    processor = AutoProcessor.from_pretrained(ckpt_dir, local_files_only=True)
    tok = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        ckpt_dir, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda().eval()
    _cfg, head = s_ckpt.readout()
    head = head.cuda().eval()
    patch_grouped_geometry_n1(head)
    scene_ids = s_ckpt.token_ids(tok)
    reader = NativeSceneReader(model, scene_ids, tok.pad_token_id)

    token_files = _resolve_token_files(args.token_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for dev_prefix in args.dev:
        name = Path(dev_prefix).name
        ds = load_sft_dataset(f"{dev_prefix}.parquet", tok, processor, prefer_native=args.native_dataset)
        ms = load_maps(f"{dev_prefix}.jsonl")
        if args.limit and args.limit > 0:
            ms = ms[: args.limit]
            ds = [ds[i] for i in range(min(len(ds), args.limit))]
        attach_token_points(ms, files=token_files)
        check_token_maps(ms)
        tgs = [head.targets(m, "cuda") for m in ms]
        results[name] = _evaluate_maps(reader, head, ds, tgs, args.eval_micro_tokens)
        print(f"[PROBE:{name}] {json.dumps(results[name])}", flush=True)

    # Automatic decision recommendation
    real_key = next((k for k in results if not k.endswith("_gray")), None)
    gray_key = next((k for k in results if k.endswith("_gray")), None)
    if real_key and gray_key:
        r_pf = results[real_key].get("point_far", 0.0)
        g_pf = results[gray_key].get("point_far", 0.0)
        r_dep = results[real_key].get("depth_ok", 0.0)
        results["summary"] = {
            "real_point_far": r_pf,
            "gray_point_far": g_pf,
            "delta_point_far": round(r_pf - g_pf, 4),
            "real_depth_ok": r_dep,
            "recommend_refit": bool((r_pf < 0.50) or (r_pf - g_pf < 0.15)),
        }

    (out_dir / "probe_result.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[PROBE:DONE]", json.dumps(results, indent=2), flush=True)
    reader.remove_hooks()
    return results


def run_refit_mode(args) -> Dict:
    """Optional Phase 0.5: Refit frozen VLM's `GroupedGeometry` readout head on COMFORT# maps."""
    _ensure_smind_on_path(args.smind_repo)
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from smind.model import checkpoint
    from smind.model.checkpoint import SpatialCheckpoint
    from smind.model.readout import attach_token_points, load_maps

    ckpt_dir = resolve_checkpoint_path(args.fusion_ckpt, Path(args.hf_cache) if args.hf_cache else None)
    s_ckpt = SpatialCheckpoint.load(ckpt_dir)
    torch.manual_seed(args.seed)
    processor = AutoProcessor.from_pretrained(ckpt_dir, local_files_only=True)
    tok = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        ckpt_dir, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda().eval()
    reader = NativeSceneReader(model, s_ckpt.token_ids(tok), tok.pad_token_id)

    maps_dir = Path(args.maps)
    token_files = _resolve_token_files(args.token_dir)
    states_by_split: Dict[str, List[torch.Tensor]] = {}
    maps_by_split: Dict[str, List[Dict]] = {}
    for split in ("train", "val", "val_gray"):
        prefix = maps_dir / f"maps_comfort_{split}"
        if not (prefix.with_suffix(".jsonl").exists()):
            continue
        ds = load_sft_dataset(f"{prefix}.parquet", tok, processor, prefer_native=args.native_dataset)
        ms = load_maps(f"{prefix}.jsonl")
        if args.limit and args.limit > 0:
            n = min(len(ms), args.limit)
            ms = ms[:n]
            ds = [ds[i] for i in range(n)]
        st_out = [None] * len(ds)
        with torch.no_grad():
            for group in micro_batches(reader, ds, range(len(ds)), True, args.eval_micro_tokens):
                _, input_ids, _ = reader.forward([ds[i] for i in group], prefix_only=True)
                for i, s in zip(group, reader.scene_states(input_ids)):
                    st_out[i] = s.to("cpu", torch.bfloat16)
        states_by_split[split] = st_out
        maps_by_split[split] = attach_token_points(ms, files=token_files)
        check_token_maps(maps_by_split[split])
        print(f"[REFIT] Cached {len(st_out)} scene states for {split}", flush=True)

    config, head = s_ckpt.readout()
    head = head.cuda()
    patch_grouped_geometry_n1(head)
    reader.remove_hooks()
    del model, reader
    gc.collect()
    torch.cuda.empty_cache()

    targets = {k: [head.targets(m, "cuda") for m in ms] for k, ms in maps_by_split.items()}

    def _eval_cached(split: str) -> Dict:
        totals, loss = {}, 0.0
        head.eval()
        with torch.no_grad():
            for s, t in zip(states_by_split[split], targets[split]):
                pred = head.read(head.belief(s.cuda()), t)
                loss += float(head.loss(pred, t))
                for k, (a, b) in head.metrics(pred, t).items():
                    x = totals.setdefault(k, [0, 0])
                    x[0] += a
                    x[1] += b
        return {"loss": round(loss / max(len(states_by_split[split]), 1), 5), **{k: round(a / b, 4) for k, (a, b) in totals.items() if b > 0}}

    before = {s: _eval_cached(s) for s in ("val", "val_gray") if s in states_by_split}
    print("[REFIT] before:", json.dumps(before), flush=True)

    n_tr = len(states_by_split["train"])
    order_idx = list(range(n_tr))
    steps = args.refit_epochs * math.ceil(n_tr / args.batch)
    rest = [p for n, p in head.named_parameters() if n != "layer_logits"]
    opt = torch.optim.AdamW(
        [{"params": [head.layer_logits], "lr": 0.05}, {"params": rest, "lr": 1e-3}],
        weight_decay=0.0,
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda n: 0.5 * (1.0 + math.cos(math.pi * min(n, steps) / max(steps, 1))))
    rng = random.Random(args.seed)

    head.train()
    for ep in range(args.refit_epochs):
        rng.shuffle(order_idx)
        tot = 0.0
        for start in range(0, n_tr, args.batch):
            grp = order_idx[start : start + args.batch]
            loss = sum(
                head.loss(head.read(head.belief(states_by_split["train"][i].cuda()), targets["train"][i]), targets["train"][i])
                for i in grp
            ) / len(grp)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(grp)
        print(f"[REFIT] epoch {ep + 1}/{args.refit_epochs} loss={tot / n_tr:.4f}", flush=True)

    after = {s: _eval_cached(s) for s in ("val", "val_gray") if s in states_by_split}
    print("[REFIT] after:", json.dumps(after), flush=True)

    out_ckpt = Path(args.out)
    if out_ckpt.exists():
        shutil.rmtree(out_ckpt)
    out_ckpt.mkdir(parents=True, exist_ok=True)
    # Symlink or copy model weights so cross-filesystem Drive/local paths both work cleanly
    for f in sorted(ckpt_dir.iterdir()):
        if f.is_file() and f.name != "spatial_config.json":
            try:
                os.link(f, out_ckpt / f.name)
            except OSError:
                os.symlink(f.resolve(), out_ckpt / f.name)
    checkpoint.write_spatial(out_ckpt, s_ckpt.layout, s_ckpt.insertion)
    checkpoint.save_readout(out_ckpt, config, head)
    summary = {"before": before, "after": after, "out": str(out_ckpt)}
    (out_ckpt.parent / "refit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _sync_backup(src: Path, backup_dir: Optional[Path]) -> None:
    if backup_dir is None:
        return
    dst = backup_dir / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        if (src / "COMPLETE").is_file():
            (dst / "COMPLETE").unlink(missing_ok=True)
            shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("COMPLETE"))
            shutil.copy2(src / "COMPLETE", dst / "COMPLETE")
        else:
            shutil.copytree(src, dst, dirs_exist_ok=True)
    elif src.is_file():
        shutil.copy2(src, dst)


def _complete_step_checkpoints(root: Path) -> List[Path]:
    """Only consider completed numeric step directories, never partial copies."""
    return sorted(
        (d for d in (root / "checkpoints").glob("step_*")
         if d.is_dir() and not d.is_symlink() and d.name[5:].isdigit()
         and (d / "COMPLETE").is_file() and (d / "trainer_state.pt").is_file()
         and (d / "lora" / "adapter_config.json").is_file()),
        key=lambda d: int(d.name[5:]),
    )


def run_train_mode(args) -> Dict:
    """Phase 2: Perspective-shift S-Mind training (`perspective`) OR `text_only` baseline on A100 40GB."""
    _ensure_smind_on_path(args.smind_repo)
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    is_spatial = args.mode == "perspective"
    ckpt_dir = resolve_checkpoint_path(args.fusion_ckpt, Path(args.hf_cache) if args.hf_cache else None)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None

    processor = AutoProcessor.from_pretrained(ckpt_dir, local_files_only=True)
    tok = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        ckpt_dir, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).cuda()
    model.requires_grad_(False)
    lm_head = model.lm_head

    # Spatial-specific components
    s_ckpt = layout = head = config = token_ids = terms = None
    scene_ids: List[int] = []
    if is_spatial:
        from smind.model import checkpoint
        from smind.model.checkpoint import SpatialCheckpoint
        from smind.model.insertion import inserted_mask
        from smind.model.readout import attach_token_points, load_maps

        s_ckpt = SpatialCheckpoint.load(ckpt_dir)
        layout = s_ckpt.layout
        scene_ids = s_ckpt.token_ids(tok)
        config, head = s_ckpt.readout()
        head = head.cuda().requires_grad_(False).eval()
        patch_grouped_geometry_n1(head)
        token_ids = torch.tensor(scene_ids, dtype=torch.long, device="cuda")
        terms = PerspectiveTerms(head, layout)

    # Load train & heldout datasets
    data_dir = Path(args.data)
    splits = [s for s in ("train", "heldout") if (data_dir / f"{s}_z.parquet").exists() or (data_dir / f"{s}_z.parquet.jsonl").exists()]
    if "train" not in splits:
        raise FileNotFoundError(f"Missing train_z.parquet in {data_dir}")

    token_files = _resolve_token_files(args.token_dir) if is_spatial else None
    data, maps, specs, targets = {}, {}, {}, {}
    for s in splits:
        data[s] = load_sft_dataset(data_dir / f"{s}_z.parquet", tok, processor, prefer_native=args.native_dataset)
        if is_spatial:
            maps[s] = load_maps(data_dir / f"{s}_maps.jsonl")
            specs[s] = json.loads((data_dir / f"{s}_targets.json").read_text(encoding="utf-8"))
            if not (len(data[s]) == len(maps[s]) == len(specs[s])):
                raise ValueError(f"{s}: len mismatch data={len(data[s])}, maps={len(maps[s])}, specs={len(specs[s])}")
            attach_token_points(maps[s], files=token_files)
            check_token_maps(maps[s])
            n_s = min(len(data[s]), args.limit or len(data[s]))
            targets[s] = [head.targets(m, "cuda") for m in maps[s][:n_s]]

    devs = {}
    dev_targets = {}
    if is_spatial and args.dev:
        for p_dev in args.dev:
            name = Path(p_dev).name
            ds_d = load_sft_dataset(f"{p_dev}.parquet", tok, processor, prefer_native=args.native_dataset)
            ms_d = attach_token_points(load_maps(f"{p_dev}.jsonl"), files=token_files)
            check_token_maps(ms_d)
            if args.limit and args.limit > 0:
                n_d = min(len(ms_d), args.limit)
                ms_d = ms_d[:n_d]
                ds_d = [ds_d[i] for i in range(n_d)]
            devs[name] = (ds_d, ms_d)
            dev_targets[name] = [head.targets(m, "cuda") for m in ms_d]

    n_train = min(len(data["train"]), args.limit or len(data["train"]))
    per_epoch = math.ceil(n_train / args.batch)
    steps = args.epochs * per_epoch
    (out / "args.json").write_text(
        json.dumps(dict(vars(args), steps=steps, per_epoch=per_epoch, n_train=n_train, resolved_ckpt=str(ckpt_dir)), indent=2),
        encoding="utf-8",
    )

    identity = {k: getattr(args, k) for k in (
        "mode", "fusion_ckpt", "geo_weight", "view_weight", "epochs", "batch",
        "lora_rank", "lora_lr", "warmup", "micro_tokens", "seed", "limit")}
    manifest_path = data_dir.parent.parent / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        identity["dataset"] = {k: manifest.get(k) for k in ("source_fingerprint","scale","prior_mode","style","layout","perspective")}
    else:
        identity["dataset"] = str(data_dir)
    identity["base_config"] = hashlib.sha256((ckpt_dir / "config.json").read_bytes()).hexdigest()

    # Setup LoRA (with optional resume from checkpoint!)
    start_step = 0
    best_eval_loss = float("inf")
    resume_dir = None
    if args.resume:
        candidates = []
        for root in [out, backup_dir]:
            if root:
                candidates += _complete_step_checkpoints(root)
        if candidates:
            resume_dir = max(candidates, key=lambda d: int(d.name.split("_")[-1]))

    if resume_dir is not None:
        print(f"[RESUME] Loading LoRA + trainer state from {resume_dir}", flush=True)
        peft_model = PeftModel.from_pretrained(model, str(resume_dir / "lora"), is_trainable=True)
        state = torch.load(resume_dir / "trainer_state.pt", map_location="cpu")
        if state.get("identity") != identity:
            raise ValueError("Checkpoint configuration or dataset changed; choose a new run directory")
        start_step = int(state["step"])
        best_eval_loss = float(state.get("best_eval_loss", float("inf")))
    else:
        peft_model = get_peft_model(
            model,
            LoraConfig(
                r=args.lora_rank,
                lora_alpha=2 * args.lora_rank,
                lora_dropout=0.0,
                target_modules=LORA_TARGETS,
            ),
        )

    lora = [p for p in model.parameters() if p.requires_grad]
    if not lora:
        raise ValueError("No trainable LoRA parameters")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    reader = NativeSceneReader(model, scene_ids, tok.pad_token_id)

    opt = torch.optim.AdamW([{"params": lora, "lr": args.lora_lr}], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda n: lr_multiplier(n, steps, int(steps * args.warmup)))
    if resume_dir is not None:
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])

    print(
        f"[TRAIN:{args.mode}] LoRA={sum(p.numel() for p in lora) / 1e6:.1f}M params | "
        f"n_train={n_train} | steps={steps} (start={start_step}) | batch={args.batch} | "
        f"micro_tokens={args.micro_tokens} | geo_w={args.geo_weight} view_w={args.view_weight}",
        flush=True,
    )

    def _ce_tokens(item: Dict, cpu_ids: Optional[torch.Tensor]) -> int:
        ids = item["input_ids"]
        lm = item["loss_mask"][1:].bool()
        if is_spatial and cpu_ids is not None:
            lm = lm & ~inserted_mask(ids[1:], ids[:-1], cpu_ids)
        return int(lm.sum())

    def _forward_group(items: List[Dict], group_extras: Optional[List]):
        hid, input_ids, _ = reader.forward(items)
        labels = input_ids[:, 1:].clone()
        mask = torch.zeros_like(labels)
        for b, item in enumerate(items):
            mask[b, : len(item["loss_mask"]) - 1] = item["loss_mask"][1:]
        bad = ~mask.bool()
        if is_spatial:
            bad = bad | inserted_mask(labels, input_ids[:, :-1], token_ids)
        labels[bad] = -100
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ce, n_toks = token_ce_sum(hid[:, :-1].flatten(0, 1), labels.flatten(), lm_head)

        sums = dict(geo=0.0, view=0.0, supervised=0, hits=0, cam_lines=0)
        if is_spatial and group_extras is not None:
            for b, item in enumerate(items):
                pos = torch.isin(input_ids[b, : len(item["input_ids"])], token_ids).nonzero(as_tuple=False)[:, 0]
                states = torch.stack([reader.outputs[j][b, pos] for j in range(len(reader.blocks))])
                grid = [(int(h) // 2, int(w) // 2) for _, h, w in item["multi_modal_inputs"]["image_grid_thw"].tolist()]
                view = dict(n_views=len(grid), grid=grid, view_index=torch.arange(1, len(grid), device=hid.device))
                r = terms(states, *group_extras[b], view)
                for key in r:
                    sums[key] = sums[key] + r[key]
        reader.outputs = {}
        return ce, n_toks, sums

    def _extras(s: str, group: Sequence[int]):
        if not is_spatial:
            return None
        return [(targets[s][i], specs[s][i], maps[s][i].get("objects")) for i in group]

    def _save_step_checkpoint(step: int, tag: Optional[str] = None) -> None:
        ckpt_dir_step = out / ("best_lora" if tag == "best" else f"checkpoints/step_{step}")
        ckpt_dir_step.mkdir(parents=True, exist_ok=True)
        (ckpt_dir_step / "COMPLETE").unlink(missing_ok=True)
        peft_model.save_pretrained(str(ckpt_dir_step / "lora"))
        torch.save(
            {"step": step, "best_eval_loss": best_eval_loss, "opt": opt.state_dict(), "sched": sched.state_dict(), "identity": identity},
            ckpt_dir_step / "trainer_state.pt",
        )
        (ckpt_dir_step / "COMPLETE").write_text(str(step))
        if backup_dir:
            if tag == "best":
                _sync_backup(ckpt_dir_step, backup_dir)
            else:
                _sync_backup(ckpt_dir_step, backup_dir / "checkpoints")
            for fname in ("args.json", "metrics.jsonl", "dev_eval.jsonl"):
                fp = out / fname
                if fp.exists():
                    _sync_backup(fp, backup_dir)
        # Prune only completed rolling steps within the run's own checkpoints
        # directory, after the new backup has completed. Keep best/final untouched.
        if tag != "best":
            for root in (out, backup_dir):
                if root is None:
                    continue
                parent = (root / "checkpoints").resolve()
                for d in _complete_step_checkpoints(root)[:-2]:
                    if d.resolve().parent == parent:
                        shutil.rmtree(d, ignore_errors=True)

    def _dev_eval(step: int) -> float:
        nonlocal best_eval_loss
        model.eval()
        held = data.get("heldout", [])
        n_held = min(len(held), args.limit or len(held))
        rows = range(n_held)
        tot = dict(ce=0.0, tokens=0, geo=0.0, view=0.0, supervised=0, hits=0, cam_lines=0)
        for group in micro_batches(reader, held, rows, False, args.eval_micro_tokens) if n_held else []:
            with torch.no_grad():
                ce, n_t, s = _forward_group([held[i] for i in group], _extras("heldout", group))
            tot["ce"] += float(ce)
            tot["tokens"] += n_t
            for key in ("geo", "view"):
                tot[key] += float(s[key])
            for key in ("supervised", "hits", "cam_lines"):
                tot[key] += s[key]

        row: Dict = {"step": step}
        combined_loss = float("inf")
        if n_held > 0:
            ce_avg = tot["ce"] / max(tot["tokens"], 1)
            geo_avg = tot["geo"] / n_held
            view_avg = tot["view"] / max(tot["supervised"], 1)
            row["ce"] = round(ce_avg, 5)
            if is_spatial:
                row["geo"] = round(geo_avg, 5)
                row["view"] = round(view_avg, 5)
                combined_loss = ce_avg + args.geo_weight * geo_avg + args.view_weight * view_avg
            else:
                combined_loss = ce_avg
            row["combined"] = round(combined_loss, 5)

        if is_spatial and devs:
            row["dev"] = {
                name: _evaluate_maps(reader, head, ds_d, dev_targets[name], args.eval_micro_tokens)
                for name, (ds_d, _) in devs.items()
            }
        model.train()
        with (out / "dev_eval.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[EVAL step={step}] {json.dumps(row)}", flush=True)

        if step > 0 and combined_loss < best_eval_loss:
            best_eval_loss = combined_loss
            if args.save_every_eval:
                _save_step_checkpoint(step, tag="best")
        return combined_loss

    if start_step == 0:
        _dev_eval(0)

    train_ds = data["train"]
    cpu_ids = token_ids.cpu() if token_ids is not None else None
    order = [
        i
        for e in range(args.epochs)
        for i in torch.randperm(n_train, generator=torch.Generator().manual_seed(args.seed + e)).tolist()
    ]
    eval_steps = {round(steps * (k + 1) / max(args.evals, 1)) for k in range(max(args.evals, 1))}
    started = time.time()
    model.train()

    for step in range(start_step + 1, steps + 1):
        e, k = divmod(step - 1, per_epoch)
        members = order[e * n_train : (e + 1) * n_train][k * args.batch : (k + 1) * args.batch]
        batch_tokens = max(1, sum(_ce_tokens(train_ds[i], cpu_ids) for i in members))
        batch_lines = max(1, sum(len(specs["train"][i]) for i in members)) if is_spatial else 1
        tot = dict(ce=0.0, geo=0.0, view=0.0, supervised=0, hits=0, cam_lines=0)

        for group in micro_batches(reader, train_ds, members, False, args.micro_tokens):
            ce, _, s = _forward_group([train_ds[i] for i in group], _extras("train", group))
            loss = ce / batch_tokens
            if is_spatial:
                if args.geo_weight > 0:
                    loss = loss + args.geo_weight * s["geo"] / len(members)
                if args.view_weight > 0 and s["supervised"] > 0:
                    loss = loss + args.view_weight * s["view"] / batch_lines
            loss.backward()
            tot["ce"] += float(ce.detach())
            for key in ("geo", "view"):
                tot[key] += float(torch.as_tensor(s[key]).detach())
            for key in ("supervised", "hits", "cam_lines"):
                tot[key] += s[key]

        norm = float(torch.nn.utils.clip_grad_norm_(lora, 1.0, error_if_nonfinite=True))
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        row = {
            "step": step,
            "ce": round(tot["ce"] / batch_tokens, 5),
            "grad_norm": round(norm, 4),
            "lr": float(f"{sched.get_last_lr()[0]:.3e}"),
            "seconds": round(time.time() - started),
            "peak_gb": round(torch.cuda.max_memory_allocated() / (2**30), 2),
        }
        if is_spatial:
            row["geo"] = round(tot["geo"] / len(members), 5)
            row["view"] = round(tot["view"] / max(tot["supervised"], 1), 5)

        with (out / "metrics.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        if step % max(1, args.log_every) == 0 or step in eval_steps or step == steps:
            print(f"[STEP {step}/{steps}] {json.dumps(row)}", flush=True)

        if step in eval_steps:
            _dev_eval(step)
        if (args.save_every_eval and step in eval_steps) or (args.save_every_steps > 0 and step % args.save_every_steps == 0) or step == steps:
            _save_step_checkpoint(step)

    # Save final LoRA & merge into complete S-Mind / HF checkpoint
    reader.remove_hooks()
    peft_model.save_pretrained(str(out / "final_lora"))
    if backup_dir:
        _sync_backup(out / "final_lora", backup_dir)

    ckpt_out = out / "ckpt"
    if ckpt_out.exists():
        shutil.rmtree(ckpt_out)
    merged = peft_model.merge_and_unload()
    if is_spatial:
        checkpoint.save(ckpt_out, merged, processor, layout, "self", readout=(config, head))
    else:
        merged.save_pretrained(ckpt_out)
        processor.save_pretrained(ckpt_out)

    done_info = {
        "mode": args.mode,
        "steps": steps,
        "seconds": round(time.time() - started),
        "peak_gb": round(torch.cuda.max_memory_allocated() / (2**30), 2),
        "ckpt": str(ckpt_out),
    }
    (out / "DONE").write_text(json.dumps(done_info, indent=2), encoding="utf-8")
    if backup_dir:
        for fname in ("args.json", "metrics.jsonl", "dev_eval.jsonl", "DONE"):
            fp = out / fname
            if fp.exists():
                _sync_backup(fp, backup_dir)
    print("[DONE]", json.dumps(done_info, indent=2), flush=True)
    return done_info


def parse_args(argv: Optional[Sequence[str]] = None):
    ap = argparse.ArgumentParser(description="A100 40GB S-Mind (4B/9B) Runner for COMFORT#.")
    ap.add_argument("--config", type=str, default=None, help="Optional YAML config; CLI flags override YAML values.")
    ap.add_argument("--mode", type=str, default="perspective", choices=["probe", "refit", "perspective", "text_only"])
    ap.add_argument("--smind_repo", type=str, default=None, help="Path to cloned KANABOON1/S-Mind repository.")
    ap.add_argument("--fusion_ckpt", type=str, required=False, help="Local path or HF spec (e.g. KANABOON1/S-Mind::qwen3.5-4b/fusion).")
    ap.add_argument("--hf_cache", type=str, default=None, help="Local cache dir for HF checkpoints.")
    ap.add_argument("--data", type=str, default=None, help="Perspective dataset folder (train_z.parquet, heldout_z.parquet, ...).")
    ap.add_argument("--maps", type=str, default=None, help="Fusion maps folder (for --mode refit).")
    ap.add_argument("--dev", nargs="*", default=[], help="Dev geometry map prefixes (without .parquet/.jsonl).")
    ap.add_argument("--token_dir", type=str, default=None, help="Folder containing points_comfort_*.npz.")
    ap.add_argument("--out", type=str, required=False, help="Output directory for run artifacts & merged ckpt.")
    ap.add_argument("--backup_dir", type=str, default=None, help="Optional Google Drive dir for rolling LoRA backup.")
    ap.add_argument("--geo_weight", type=float, default=0.1)
    ap.add_argument("--view_weight", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--refit_epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lora_rank", type=int, default=64)
    ap.add_argument("--lora_lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--micro_tokens", type=int, default=8192)
    ap.add_argument("--eval_micro_tokens", type=int, default=8192)
    ap.add_argument("--evals", type=int, default=4)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--save_every_eval", action="store_true")
    ap.add_argument("--save_every_steps", type=int, default=25)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--native_dataset", action="store_true", help="Force NativeMultiTurnSFTDataset instead of verl.")

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None)
    cfg_path = pre.parse_known_args(argv)[0].config
    if cfg_path:
        with open(cfg_path, "r", encoding="utf-8") as cf:
            values = yaml.safe_load(cf) or {}
        options = {a.dest for a in ap._actions}
        unknown = sorted(set(values) - options)
        if unknown:
            ap.error(f"{cfg_path}: unknown option(s): {', '.join(unknown)}")
        ap.set_defaults(**values)
    args = ap.parse_args(argv)
    if not args.fusion_ckpt or not args.out:
        ap.error("--fusion_ckpt and --out are required (either via --config or CLI).")
    return args


def main(argv: Optional[Sequence[str]] = None) -> None:
    # A100 40GB memory-fragmentation safeguard (essential especially for 9B!)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    args = parse_args(argv)
    if args.mode == "probe":
        run_probe_mode(args)
    elif args.mode == "refit":
        run_refit_mode(args)
    else:
        run_train_mode(args)


if __name__ == "__main__":
    main()
