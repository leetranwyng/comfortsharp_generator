"""Constants faithful to katehoya/CSE405, SymPL (CVPR 2026), and SpatialASM."""

import json
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_SCENE = REPO_ROOT / "assets" / "base_scene_centered.blend"
DEFAULT_REGISTRY_PATH = REPO_ROOT / "assets" / "asset_registry.json"

# Image & render defaults matching CSE405/data_generation/constants.py
IM_SIZE = 512
DEFAULT_CAM_POS = (12.0, 0.0, 3.0)  # Exact camera in CSE405/comfort_visibility_config.py
DEFAULT_CAM_LOOK_AT = (0.0, 0.0, 0.85)

# Exact 12 assets in the exact order of CSE405 DEFAULT_DICT & SymPL Appendix B.2
ASSET_IDS: List[str] = [
    "Sofa",
    "Chair",
    "Dog",
    "Duck",
    "Penguin",
    "Laptop",
    "Sophia",
    "Cat",
    "Refrigerator",
    "Horse",
    "Camel",
    "Snowman",
]

# Task identifiers matching SymPL Table 1 & Appendix B.2
TASK_LEFT_RIGHT = "left_right"
TASK_CLOSER = "closer"
TASK_VISIBILITY = "visibility"
TASK_FACING = "facing"

ALL_TASKS: List[str] = [
    TASK_LEFT_RIGHT,
    TASK_CLOSER,
    TASK_VISIBILITY,
    TASK_FACING,
]

# Official COMFORT# Table 1 base scene counts (x4 with orig/swap x orig/flip = 4,880 QA)
OFFICIAL_TEST_BASE_COUNTS: Dict[str, int] = {
    TASK_LEFT_RIGHT: 300,
    TASK_CLOSER: 300,
    TASK_VISIBILITY: 320,  # Exact n=320 in CSE405/data_generation/comfort_visibility_config.py
    TASK_FACING: 300,
}

# COMFORT Multi camera grid from SymPL Appendix B.2 Figure S7 (5 azimuth x 4 polar = 20 views)
COMFORT_MULTI_AZIMUTH_DEGS: List[float] = [0.0, 72.0, 144.0, 216.0, 288.0]
COMFORT_MULTI_POLAR_DEGS: List[float] = [15.0, 30.0, 45.0, 60.0]

# Exact COMFORT# prompt templates verified from SymPL Supplemental Fig. S2, S6, S15-S18
COMFORT_PROMPT_TEMPLATES: Dict[str, str] = {
    TASK_LEFT_RIGHT: (
        "From the {ref}'s perspective, which object is located on the left side, "
        "the {obj_a} or the {obj_b}?"
    ),
    TASK_CLOSER: (
        "From the {ref}'s perspective, which object is located closer to the viewer, "
        "the {obj_a} or the {obj_b}?"
    ),
    TASK_VISIBILITY: (
        "From the {ref}'s perspective, is the {target} visible or not?"
    ),
    TASK_FACING: (
        "From the {ref}'s perspective, which object between {obj_a}, {obj_b} is visible?"
    ),
}

# Training-only paraphrases (bridge COMFORT# wording to 3DSRBench real-world wording)
TRAIN_PROMPT_PARAPHRASES: Dict[str, List[str]] = {
    TASK_LEFT_RIGHT: [
        "From the {ref}'s perspective, which object is located on the left side, the {obj_a} or the {obj_b}?",
        "If I stand at the {ref}'s position facing where it is facing, which object is on the left side, the {obj_a} or the {obj_b}?",
        "From the viewpoint of the {ref}, which object is positioned to the left, the {obj_a} or the {obj_b}?",
    ],
    TASK_CLOSER: [
        "From the {ref}'s perspective, which object is located closer to the viewer, the {obj_a} or the {obj_b}?",
        "From the {ref}'s perspective, which object is located closer, the {obj_a} or the {obj_b}?",
        "Which object is closer to the {ref}, the {obj_a} or the {obj_b}?",
    ],
    TASK_VISIBILITY: [
        "From the {ref}'s perspective, is the {target} visible or not?",
        "If I stand at the {ref}'s position facing where it is facing, is the {target} visible or not?",
        "From the viewpoint of the {ref}, is the {target} in front of it (visible) or behind it (not)?",
    ],
    TASK_FACING: [
        "From the {ref}'s perspective, which object between {obj_a}, {obj_b} is visible?",
        "Which object is the {ref} facing towards, the {obj_a} or the {obj_b}?",
        "If I stand at the {ref}'s position facing where it is facing, which object is in front of me, the {obj_a} or the {obj_b}?",
    ],
}

# SpatialASM system prompt (SpatialASM Appendix C.1)
SPATIALASM_SYSTEM_PROMPT = (
    "First think and then give the final answer. "
    "Put the option letter within <answer> and </answer>."
)

# SymPL visual styling constants (SymPL Fig. 2, 3, S15-S18)
SYMPL_BG_BLACK = (0, 0, 0)
SYMPL_REGION_YELLOW = (255, 255, 0)
SYMPL_DOT_VIEWER = (255, 255, 0)     # yellow dot (for Setting 3/4)
SYMPL_DOT_TARGET_A = (255, 0, 0)     # red dot
SYMPL_DOT_TARGET_B = (0, 0, 255)     # blue dot


def load_asset_registry(registry_path: Path = DEFAULT_REGISTRY_PATH) -> List[Dict]:
    with open(registry_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["assets"]


def get_asset_map(registry_path: Path = DEFAULT_REGISTRY_PATH) -> Dict[str, Dict]:
    return {item["asset_id"]: item for item in load_asset_registry(registry_path)}
