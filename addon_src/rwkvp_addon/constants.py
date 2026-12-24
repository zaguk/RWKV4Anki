from __future__ import annotations

import os
from pathlib import Path

ADDON_ROOT = Path(__file__).resolve().parents[1]
DEV_VENDOR_ROOT_ENV_VAR = "RWKV4ANKI_DEV_VENDOR_ROOT"


def _configured_vendor_root() -> Path:
    override = os.environ.get(DEV_VENDOR_ROOT_ENV_VAR)
    if override:
        return Path(override).expanduser().resolve()
    return ADDON_ROOT / "vendor"


VENDOR_ROOT = _configured_vendor_root()
VENDOR_RUNTIME_ROOT = ADDON_ROOT / "vendor_runtime"
USER_FILES_ROOT = ADDON_ROOT / "user_files"
ADDON_PACKAGE = "RWKV4Anki"
ADDON_NAME = "RWKV4Anki"
DEFAULT_MODEL_ID = "RWKV_trained_on_101_4999"
# v5o's weights: v5o-a, and the original v5o retired before it. v5o was removed
# on 2026-12-10; these files are never listed, resolved or bundled.
REMOVED_V5O_MODEL_IDS = ("v5o-a", "rwkv-p-v5o")
# v2o's model set (RWKV-SRS rwkv-p-v2o-e15 / rwkv-p-v2o). The add-on IDs are the
# artifact file stems, deliberately distinct from the retired earlier model's ID.
V2O_MODEL_ID = "v2o-w1-9000e15"
V2O_MODEL_IDS = (V2O_MODEL_ID, "v2o-w1-9000")
V2O_MODEL_SHA256 = {
    "v2o-w1-9000e15": "4907f5fb8e012bdc1fd3da9792a9fe796d16531a621c56a6fa284c7b92c75fec",
    "v2o-w1-9000": "95d22635a56b54fefabccba418a08040c96ac982b6bc7bbaee1be606c2ac5711",
}
# v3o's weights (RWKV-SRS rwkv-p-v3o, model v3-acd-sym-w1-9900). The ID is the
# file's stem. A checkpoint is bound to this hash; a retrained set gets an ID of
# its own (v3o goal D15).
V3O_MODEL_ID = "v3o-acd-sym-w1-9900"
V3O_MODEL_IDS = (V3O_MODEL_ID,)
V3O_MODEL_SHA256 = {
    "v3o-acd-sym-w1-9900": "e7a1e11cfe7ad21320d9e58832fa2a7a15799ae2a8201e86b29b15d262ffe069",
}
# v3o's first weights (RWKV-SRS model v3-acd-w1), replaced by the set above (v3o
# goal D28). RWKV-SRS refuses them since its commit 6fe9dbc. No release carried
# them, only development bundles. The name still means v3o where it is stored
# (settings, saved Live sessions); it is never listed, bundled or loaded.
REPLACED_V3O_MODEL_IDS = ("v3o-acd-w1",)
# The unrelated earlier v2o, removed in e041a17. Never read as current v2o data.
RETIRED_V2O_MODEL_ID = "rwkv-p-v2o"
RWKV_SRS_TORCH_SEED = 12345
CHECKPOINT_SAVE_INTERVAL = 1000
PREDICT_BATCH_SIZE = 192
# Anki currently retains at most 30 undoable operations. Keep the Rust-side
# live-review undo queue comfortably above that fixed application limit.
LIVE_REVIEW_RUST_UNDO_LIMIT = 64
