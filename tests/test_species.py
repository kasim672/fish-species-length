import numpy as np
import pytest
import torch
from PIL import Image

from src.common.io import load_features, save_features
from src.common.seeding import set_seed
from src.species import backbones as B
from src.species.classifiers import KNN, LogisticRegressionClassifier, NearestClassMean, make_classifier, sample_kshot_indices
from src.species.evaluate import cross_setting, extract_perturbed_features, perturbation_drops, run_kshot
from src.species.prompts import Taxon, class_prompts, taxon_from_dict
from src.species.zeroshot import build_text_classifier, zero_shot_predict, zero_shot_scores


def blobs(n_per=30, C=4, D=16, sep=4.0, seed=0, noise=1.0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(C, D)) * sep
    X = np.concatenate([centers[c] + rng.normal(size=(n_per, D)) * noise for c in range(C)])
    y = np.repeat(np.arange(C), n_per)
    return X, y


# ---- sampling
def test_kshot_counts_and_determinism():
    y = np.repeat(np.arange(4), [30, 30, 6, 2])
    idx = sample_kshot_indices(y, 5, 0)
    assert np.bincount(y[idx]).tolist() == [5, 5, 5, 2]
    np.testing.assert_array_equal(idx, sample_kshot_indices(y, 5, 0))
    assert not np.array_equal(idx, sample_kshot_indices(y, 5, 1))


def test_kshot_nested_in_k():
    y = np.repeat(np.arange(3), 40)
    assert set(sample_kshot_indices(y, 1, 2)) <= set(sample_kshot_indices(y, 5, 2)) <= set(sample_kshot_indices(y, 25, 2))


# ---- classifiers
@pytest.mark.parametrize("name", ["ncm", "logreg", "knn"])
def test_classifiers_separable_blobs(name):
    Xtr, ytr = blobs(seed=0)
    yte = np.repeat(np.arange(4), 10)
    # test images share the training class centres
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(4, 16)) * 4.0
    Xte = np.concatenate([centers[c] + np.random.default_rng(5 + c).normal(size=(10, 16)) for c in range(4)])
    clf = make_classifier(name, 4).fit(Xtr, ytr)
    assert (clf.predict(Xte) == yte).mean() > 0.95


def test_ncm_prototypes_are_unit_norm_and_ignore_absent_class():
    X, y = blobs(C=3)
    keep = y != 1
    clf = NearestClassMean(3).fit(X[keep], y[keep])
    np.testing.assert_allclose(np.linalg.norm(clf.protos_, axis=1), 1.0)
    assert 1 not in set(clf.predict(X))


def test_knn_caps_k_and_never_predicts_absent():
    X, y = blobs(C=3, n_per=2)
    keep = y != 2
    clf = KNN(3, k=50).fit(X[keep], y[keep])
    assert set(clf.predict(X)) <= {0, 1}


def test_logreg_single_class_and_two_class():
    X, y = blobs(C=2)
    assert set(LogisticRegressionClassifier(2).fit(X, y).predict(X)) <= {0, 1}
    one = LogisticRegressionClassifier(3).fit(X[y == 0], y[y == 0])
    assert set(one.predict(X)) == {0}


def test_unknown_classifier():
    with pytest.raises(KeyError):
        make_classifier("svm", 3)


# ---- evaluation protocols
def test_run_kshot_rows_and_ordering():
    Xtr, ytr = blobs(seed=0)
    Xte, yte = Xtr[::3], ytr[::3]
    rows = run_kshot(Xtr, ytr, Xte, yte, 4, ("ncm", "knn"), ks=(1, 5, None), seeds=(0, 1), n_boot=20)
    assert len(rows) == (2 + 2 + 1) * 2
    full = [r for r in rows if r["k"] is None]
    assert all(r["n_train"] == len(ytr) and r["seed"] == 0 for r in full)
    assert all(r["top1_ci95"][0] <= r["top1"] <= r["top1_ci95"][1] for r in rows)
    one = [r for r in rows if r["k"] == 1]
    assert all(r["n_train"] == 4 for r in one)


def test_cross_setting_matrix():
    X, y = blobs(n_per=40, C=3)
    settings = np.where(np.arange(len(y)) % 2 == 0, "lab", "field")
    rows = cross_setting(X, y, settings, 3, "ncm", n_boot=20)
    assert {(r["train_setting"], r["test_setting"]) for r in rows} == {("lab", "lab"), ("lab", "field"), ("field", "lab"), ("field", "field")}
    assert all(r["same_setting"] == (r["train_setting"] == r["test_setting"]) for r in rows)
    assert all(r["top1"] > 0.9 for r in rows)


def test_perturbation_drop_with_stub():
    X, y = blobs(C=3, D=8)
    clf = NearestClassMean(3).fit(X, y)
    pert = {("noise", 1): X, ("noise", 3): np.random.default_rng(0).normal(size=X.shape)}
    rows = perturbation_drops(clf, X, y, pert, 3)
    r1, r3 = rows
    assert r1["top1_drop"] == pytest.approx(0.0) and r3["top1_drop"] > 0.3


def test_extract_perturbed_features_calls_interface_with_stub():
    calls = []

    def stub(img, name, severity, seed):
        calls.append((name, severity, seed))
        return img

    imgs = [Image.new("RGB", (8, 8), (i, i, i)) for i in range(3)]
    feat = lambda ims: np.stack([np.asarray(i, dtype=np.float32).mean((0, 1)) for i in ims])
    out = extract_perturbed_features(imgs, feat, ["a", "b"], [1, 2], seed=7, apply_perturbation=stub)
    assert set(out) == {("a", 1), ("a", 2), ("b", 1), ("b", 2)}
    assert out[("a", 1)].shape == (3, 3)
    assert calls[0] == ("a", 1, 7) and len(calls) == 12


def test_real_perturbation_interface_if_available():
    pytest.importorskip("src.robustness")
    from src.robustness import apply_perturbation

    img = Image.new("RGB", (64, 32), (120, 90, 60))
    out = apply_perturbation(img, "gaussian_blur", 2, 0)
    assert isinstance(out, Image.Image)


# ---- backbones: preprocessing, no downloads
def test_pad_to_square_keeps_aspect_and_size():
    img = Image.new("RGB", (200, 50), (255, 0, 0))
    out = B.pad_to_square(img, 64, (0, 0, 0))
    a = np.asarray(out)
    assert out.size == (64, 64)
    assert a[:, :, 0].sum() > 0 and a[0, 0].tolist() == [0, 0, 0]
    rows = np.flatnonzero(a[:, :, 0].max(1) > 128)
    assert rows.min() >= 20 and rows.max() <= 44  # 16 px tall band, centred


def test_pad_transform_shape_and_normalisation():
    tf = B.build_transform((0.5, 0.5, 0.5), (0.5, 0.5, 0.5), 32, "pad")
    t = tf(Image.new("RGB", (60, 20), (255, 255, 255)))
    assert t.shape == (3, 32, 32) and t.max() == pytest.approx(1.0) and t.min() == pytest.approx(1 / 255, abs=1e-5)  # pad colour 128/255


def test_unknown_backbone_and_resize_mode():
    with pytest.raises(KeyError):
        B.load_backbone("nope")
    with pytest.raises(ValueError):
        B.build_transform((0,) * 3, (1,) * 3, 32, "crop")


def test_extract_batch_with_tiny_random_model():
    set_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
    bb = B.Backbone("tiny", net, net, lambda im: torch.zeros(3, 8, 8), 4, (0,) * 3, (1,) * 3, 8)
    f = B.extract_batch(bb, torch.randn(5, 3, 8, 8))
    assert f.shape == (5, 4) and f.dtype == torch.float32 and not f.requires_grad


def test_backbone_registry_dims():
    assert {k: v["dim"] for k, v in B.BACKBONES.items()} == {"bioclip": 512, "dinov2_s": 384, "vit_s16": 384, "resnet50": 2048}


# ---- zero-shot with a tiny random text encoder
def test_prompts_taxonomic_and_missing_common():
    t = taxon_from_dict({"genus": "Pagrus", "species": "pagrus", "family": "Sparidae", "order": "Spariformes"})
    assert t.scientific == "Pagrus pagrus"
    assert t.taxonomic() == "Animalia Chordata Actinopterygii Spariformes Sparidae Pagrus pagrus"
    ps = class_prompts(t)
    assert "a photo of Animalia Chordata Actinopterygii Spariformes Sparidae Pagrus pagrus." in ps
    assert not any("None" in p for p in ps) and len(ps) == 3
    assert len(class_prompts(Taxon("Pagrus pagrus", common="red porgy"))) == 5


def test_taxonomic_fallback_to_scientific_name():
    assert Taxon("Sparus aurata").taxonomic() == "Animalia Chordata Actinopterygii Sparus aurata"


def test_zero_shot_with_random_text_encoder():
    set_seed(0)
    vocab = {}

    def tokenizer(texts):
        ids = [[vocab.setdefault(w, len(vocab) + 1) for w in t.split()][:12] for t in texts]
        return torch.tensor([i + [0] * (12 - len(i)) for i in ids])

    emb = torch.nn.EmbeddingBag(200, 16, mode="mean")
    enc = lambda tok: emb(tok)
    taxa = [Taxon("Alpha alpha"), Taxon("Beta beta"), Taxon("Gamma gamma", common="gamma fish")]
    with torch.no_grad():
        txt = build_text_classifier(enc, tokenizer, taxa)
    assert txt.shape == (3, 16)
    torch.testing.assert_close(txt.norm(dim=1), torch.ones(3))
    # images equal to class embeddings are classified correctly, regardless of scale
    pred = zero_shot_predict(txt * 7.0, txt)
    assert pred.tolist() == [0, 1, 2]
    assert zero_shot_scores(txt, txt).diagonal().tolist() == pytest.approx([1.0] * 3, abs=1e-5)


# ---- I/O
def test_feature_roundtrip(tmp_path):
    X = np.random.default_rng(0).normal(size=(5, 3))
    save_features(tmp_path / "a" / "f.npz", X, [0, 1, 0, 1, 2], {"setting": np.array(list("abcde")), "image_id": np.arange(5)})
    X2, y2, m = load_features(tmp_path / "a" / "f.npz")
    np.testing.assert_allclose(X, X2, atol=1e-6)
    assert y2.tolist() == [0, 1, 0, 1, 2] and m["setting"].tolist() == list("abcde")


def test_set_seed_reproducible():
    set_seed(3); a = torch.rand(3); set_seed(3); b = torch.rand(3)
    assert torch.equal(a, b)
