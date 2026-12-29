"""Default locations. All overridable from the command line of each script."""
from __future__ import annotations

import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GITHUB_ROOT = os.path.dirname(REPO_ROOT)

# Original 2019 repo (cloned with --recursive). Authoritative for the paper split.
HARL_2019_ROOT = os.path.join(GITHUB_ROOT, "human_aware_rl")
HARL_2019_DATA = os.path.join(HARL_2019_ROOT, "human_aware_rl", "data", "human", "anonymized")
HARL_2019_OVERCOOKED = os.path.join(HARL_2019_ROOT, "overcooked_ai")  # pinned submodule 6eaceb0

# Modern overcooked_ai (same 2019 games, modern state format). Used only for the
# modern-format states of the 16 paper games, matched by joint-action hash.
MODERN_OVERCOOKED = os.path.join(GITHUB_ROOT, "overcooked_ai")
MODERN_2019_ALL = os.path.join(
    MODERN_OVERCOOKED, "src", "human_aware_rl", "static", "human_data", "cleaned",
    "2019_hh_trials_all.pickle",
)

DATA_DIR = os.path.join(REPO_ROOT, "human_proxy", "data")
FROZEN_DATA = os.path.join(DATA_DIR, "cramped_room_2019_paper_split.jsonl.gz")
MANIFEST = os.path.join(DATA_DIR, "cramped_room_2019_paper_split.manifest.json")
FEATURE_REFERENCE = os.path.join(DATA_DIR, "features_2019_reference.npz")

# Trained human models are small (~40 KB each) and are the experiment's fixed
# partners, so they are kept in the repository. The default is the Carroll-recipe folder of Cramped Room.
DEFAULT_MODEL_DIR = os.path.join(REPO_ROOT, "bc_models", "carroll_recipe_cramped_room")

DEFAULT_LAYOUT = "cramped_room"


def frozen_data(layout: str = DEFAULT_LAYOUT) -> str:
    """Frozen paper split of one layout (cramped_room keeps its original file names)."""
    return FROZEN_DATA if layout == DEFAULT_LAYOUT else \
        os.path.join(DATA_DIR, f"{layout}_2019_paper_split.jsonl.gz")


def manifest(layout: str = DEFAULT_LAYOUT) -> str:
    return MANIFEST if layout == DEFAULT_LAYOUT else \
        os.path.join(DATA_DIR, f"{layout}_2019_paper_split.manifest.json")


def feature_reference(layout: str = DEFAULT_LAYOUT) -> str:
    return FEATURE_REFERENCE if layout == DEFAULT_LAYOUT else \
        os.path.join(DATA_DIR, f"features_2019_reference_{layout}.npz")


def model_dir(layout: str = DEFAULT_LAYOUT) -> str:
    """Folder of an alternative (cross-validation) training recipe whose models are not used or shipped. The path is
    still read as an optional feature cache by train_bc_carroll.py."""
    return os.path.join(REPO_ROOT, "bc_models", f"carroll_paper_split_{layout}")


def carroll_recipe_dir(layout: str = DEFAULT_LAYOUT) -> str:
    """Human models trained with Carroll's released recipe (the models used in all experiments). Never the
    same directory as model_dir()."""
    return os.path.join(REPO_ROOT, "bc_models", f"carroll_recipe_{layout}")
