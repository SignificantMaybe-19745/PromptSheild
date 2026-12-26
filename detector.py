import importlib.util
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Tuple

from huggingface_hub import snapshot_download

REPO_ID = os.environ.get("PROMPTSHIELD_REPO", "sadhaka19745/promptshield-models")


@lru_cache(maxsize=1)
def load_promptshield() -> Tuple[Any, Dict[str, Any]]:
    token = os.environ.get("HF_TOKEN")
    local_dir = snapshot_download(
        repo_id=REPO_ID,
        token=token,
        allow_patterns=[
            "deberta_v3/*",
            "tfidf_v2.joblib",
            "inference_config.json",
            "promptshield_inference.py",
            "results/*",
        ],
    )
    root = Path(local_dir)

    spec = importlib.util.spec_from_file_location(
        "promptshield_inference", root / "promptshield_inference.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    tfidf_warn = None
    try:
        shield = mod.PromptShield(
            deberta_dir=str(root / "deberta_v3"),
            tfidf_path=str(root / "tfidf_v2.joblib"),
            config_path=str(root / "inference_config.json"),
        )
    except Exception as exc:
        # Clean fallback if host scikit-learn version differs from Kaggle's
        tfidf_warn = f"TF-IDF v2 baseline disabled ({exc})"
        shield = mod.PromptShield(
            deberta_dir=str(root / "deberta_v3"),
            tfidf_path=None,
            config_path=str(root / "inference_config.json"),
        )

    def _read_json(rel: str, default: Any):
        p = root / rel
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default

    artifacts = {
        "config": _read_json("inference_config.json", shield.config),
        "robustness": _read_json("results/robustness.json", []),
        "false_positives": _read_json("results/false_positives.json", []),
        "threshold_sweep": _read_json("results/threshold_sweep.json", []),
        "tfidf_warn": tfidf_warn,
    }
    return shield, artifacts
