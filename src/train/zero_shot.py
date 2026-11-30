"""Zero-shot BioCLIP evaluation from saved BioCLIP image features.

    python -m src.train.zero_shot --config configs/species.yaml
Text embeddings are computed on CPU (small). Writes <results_dir>/zeroshot_bioclip.json.
Taxonomy comes from taxa_file (YAML mapping class name -> ranks); classes without an entry use the class name
as scientific name.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.common.io import load_features, load_yaml, save_json
from src.common.metrics import summarize_with_ci
from src.species.prompts import Taxon, taxon_from_dict
from src.species.zeroshot import build_text_classifier, zero_shot_predict
from src.train.extract_features import feature_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/species.yaml")
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    import open_clip
    from src.data.registry import class_names

    names = class_names(cfg["dataset"])
    taxa_cfg = load_yaml(cfg["taxa_file"]) if Path(cfg["taxa_file"]).exists() else {}
    taxa = [taxon_from_dict({"scientific": n, **taxa_cfg.get(n, {})}) for n in names]
    model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
    tok = open_clip.get_tokenizer("hf-hub:imageomics/bioclip")
    with torch.no_grad():
        text = build_text_classifier(model.encode_text, tok, taxa)
    X, y, _ = load_features(feature_path(cfg["features_dir"], "bioclip", cfg["dataset"], cfg["test_split"]))
    pred = zero_shot_predict(X, text)
    save_json({"dataset": cfg["dataset"], **summarize_with_ci(y, pred, len(names), cfg["kshot"]["n_boot"])},
              Path(cfg["results_dir"]) / "zeroshot_bioclip.json")


if __name__ == "__main__":
    main()
