"""The shared English/Marathi concept space and the leakage-free MT split.

Covers the fixes that make the EN->MR numbers mean something:

* one fixed test set for every fraction / system, disjoint from training even
  across duplicate sentences;
* a decoder that can be told which language to generate, identically on the
  cached incremental path and the reference path;
* bilingual concept-space training (reconstruction + translation + InfoNCE)
  through the BLT encoder and through the BPE twin;
* the MT script end to end: both systems (LCM and no-LCM direct) scored on the
  fixed test set, hypotheses written for every noise level.
"""

import csv
import gc
import os
import sys

import pytest
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "lcm_scripts"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "patching_scratch"))

from bhashasetu_utils import ParallelSplit, split_bhashasetu_pairs  # noqa: E402
from blt_decoder import (  # noqa: E402
    BLTDecoder,
    LANGS,
    load_decoder,
    train_decoder,
)
from concept_losses import info_nce, retrieval_accuracy  # noqa: E402
from run_blt_patching import ByteEntropyModel  # noqa: E402


@pytest.fixture(autouse=True)
def _release_models():
    yield
    gc.collect()


def _rows(n=300):
    # Row i and row i+150 share their Marathi side: a duplicate whose twin may
    # land in the test set, which is exactly the leakage the split must catch.
    return [
        {"english": f"english sentence {i}", "marathi": f"मराठी वाक्य {i % 150}"}
        for i in range(n)
    ]


def _split(fraction, **kw):
    return split_bhashasetu_pairs(
        fraction,
        rows=_rows(),
        seed=7,
        test_examples=20,
        dev_examples=20,
        src_col="english",
        tgt_col="marathi",
        **kw,
    )


# --------------------------------------------------------------------------- #
# split
# --------------------------------------------------------------------------- #


def test_test_set_is_the_same_for_every_fraction():
    a, b = _split(0.25), _split(0.8)
    assert a.test == b.test and a.dev == b.dev
    assert len(a.test) == 20


def test_larger_fraction_is_a_superset():
    a, b = _split(0.25), _split(0.8)
    assert len(a.train) < len(b.train)
    assert set(a.train) <= set(b.train)


def test_no_training_pair_shares_a_sentence_with_dev_or_test():
    s = _split(1.0)
    held = {ex.target for ex in s.test + s.dev} | {ex.source for ex in s.test + s.dev}
    assert not any(ex.target in held or ex.source in held for ex in s.train)
    # Duplicates were actually present and removed, not vacuously absent.
    assert s.removed_overlap > 0


def test_official_dev_and_test_splits_are_used_whole_and_in_order():
    dev = [{"english": f"dev {i}", "marathi": f"देव {i}"} for i in range(5)]
    # The first test row duplicates a training target: that pair must go.
    test = [{"english": "held out", "marathi": "मराठी वाक्य 3"}] + [
        {"english": f"test {i}", "marathi": f"चाचणी {i}"} for i in range(6)
    ]
    s = split_bhashasetu_pairs(
        1.0, rows=_rows(), dev_rows=dev, test_rows=test, seed=7,
        src_col="english", tgt_col="marathi",
    )
    assert [e.source for e in s.test] == [r["english"] for r in test]
    assert [e.source for e in s.dev] == [r["english"] for r in dev]
    assert s.pool_size == 300  # nothing carved out of train
    assert not any(e.target == "मराठी वाक्य 3" for e in s.train)
    assert s.removed_overlap == 2  # rows 3 and 153 share that target
    capped = split_bhashasetu_pairs(
        0.5, rows=_rows(), dev_rows=dev, test_rows=test, seed=7,
        test_examples=3, dev_examples=2, src_col="english", tgt_col="marathi",
    )
    assert capped.test == s.test[:3] and capped.dev == s.dev[:2]


def test_max_train_caps_training_pairs():
    assert len(_split(1.0, max_train=10).train) <= 10


# --------------------------------------------------------------------------- #
# losses
# --------------------------------------------------------------------------- #


def test_info_nce_prefers_aligned_pairs():
    torch.manual_seed(0)
    a = torch.randn(16, 8)
    aligned = info_nce(a, a + 0.01 * torch.randn_like(a))
    shuffled = info_nce(a, a[torch.randperm(16)])
    assert aligned < shuffled
    assert retrieval_accuracy(a, a) == 1.0
    assert info_nce(a[:1], a[:1]) == 0  # no negatives


# --------------------------------------------------------------------------- #
# decoder target language
# --------------------------------------------------------------------------- #


@pytest.fixture
def bilingual_decoder():
    torch.manual_seed(0)
    return BLTDecoder(
        embed_dim=16, dec_dim=32, n_layers=2, n_heads=4, max_decode_len=24,
        memory_slots=2, n_langs=len(LANGS),
    ).eval()


def test_target_language_changes_the_prediction(bilingual_decoder):
    emb = torch.randn(2, 16)
    inp = torch.randint(4, 200, (2, 6))
    with torch.no_grad():
        mar = bilingual_decoder(emb, inp, lang="mar")
        eng = bilingual_decoder(emb, inp, lang="eng")
        default = bilingual_decoder(emb, inp)
    assert not torch.allclose(mar, eng)
    assert torch.allclose(mar, default)  # no language given = Marathi


def test_incremental_decode_matches_reference_with_a_language(bilingual_decoder):
    emb = torch.randn(3, 16)
    for lang in ("mar", "eng"):
        fast = bilingual_decoder.decode(emb, max_len=12, lang=lang)
        mem = bilingual_decoder.memory(emb)
        lvec = bilingual_decoder._lang_vec(lang, 3, emb.device)
        ref = bilingual_decoder._decode_reference(mem, 3, emb.device, 12, 1.0, lvec)
        assert fast == ref


def test_monolingual_decoder_refuses_english():
    dec = BLTDecoder(embed_dim=8, dec_dim=16, n_layers=1, n_heads=2, max_decode_len=8)
    emb, inp = torch.randn(1, 8), torch.randint(4, 200, (1, 3))
    dec(emb, inp)
    dec(emb, inp, lang="mar")
    with pytest.raises(ValueError):
        dec(emb, inp, lang="eng")


def test_load_decoder_restores_languages(tmp_path, bilingual_decoder):
    path = tmp_path / "dec.pth"
    d = bilingual_decoder
    torch.save(
        {
            "model_state_dict": d.state_dict(),
            "config": {
                "embed_dim": 16, "dec_dim": 32, "n_layers": 2, "n_heads": 4,
                "vocab_size": d.vocab_size, "max_decode_len": 24,
                "memory_slots": 2, "n_langs": 2,
            },
        },
        path,
    )
    loaded = load_decoder(str(path))
    assert loaded.n_langs == 2
    emb = torch.randn(2, 16)
    assert loaded.decode(emb, max_len=8, lang="eng") == d.decode(emb, max_len=8, lang="eng")


# --------------------------------------------------------------------------- #
# bilingual concept-space training
# --------------------------------------------------------------------------- #

PAIRS = [
    ("The farmer sold rice at the market.", "शेतकऱ्याने बाजारात तांदूळ विकला."),
    ("Rain fell all night.", "रात्रभर पाऊस पडला."),
    ("She reads a book every day.", "ती रोज एक पुस्तक वाचते."),
    ("The school opens in June.", "शाळा जूनमध्ये सुरू होते."),
    ("We walked to the river.", "आम्ही नदीकडे चालत गेलो."),
    ("He is learning to cook.", "तो स्वयंपाक करायला शिकत आहे."),
    ("The train was late today.", "आज गाडी उशिरा आली."),
    ("My mother grows tomatoes.", "माझी आई टोमॅटो पिकवते."),
] * 2


@pytest.fixture(scope="module")
def tiny_entropy_ckpt(tmp_path_factory):
    torch.manual_seed(0)
    model = ByteEntropyModel(dim=32, n_heads=2, n_layers=1, max_seqlen=256)
    path = tmp_path_factory.mktemp("ent") / "entropy.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {"vocab_size": 260, "dim": 32, "n_heads": 2, "n_layers": 1,
                       "max_seqlen": 256, "ffn_dim_multiplier": 1.3},
        },
        path,
    )
    return str(path)


def _train(loader, tmp_path, concept_dim):
    torch.manual_seed(0)
    dec = BLTDecoder(
        embed_dim=concept_dim, dec_dim=32, n_layers=1, n_heads=4,
        max_decode_len=96, memory_slots=2, n_langs=2,
    )
    save = tmp_path / "dec.pth"
    train_decoder(
        dec, loader, [], epochs=1, batch_size=8, max_byte_len=80, device="cpu",
        save_path=str(save), pooler_save_path=str(tmp_path / "enc.pth"),
        resume="never", pairs=PAIRS, val_pairs=PAIRS[:4], val_decode=2,
        input_dropout=0.2,
    )
    assert save.exists() and (tmp_path / "enc.pth").exists()
    assert load_decoder(str(save)).n_langs == 2
    return dec


def test_bilingual_training_runs_through_the_blt_encoder(tiny_entropy_ckpt, tmp_path):
    from blt_loader import BLTLoader

    loader = BLTLoader(
        tiny_entropy_ckpt, device="cpu", concept_dim=32, encoder_dim=32,
        latent_layers=1, encoder_heads=4, hash_vocab_size=500, verbose=False,
    )
    before = [p.detach().clone() for p in loader.pooler.parameters()]
    _train(loader, tmp_path, 32)
    after = list(loader.pooler.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(before, after))


def test_bilingual_training_runs_through_the_bpe_twin(tmp_path):
    from bpe_concept_loader import BPEConceptLoader, train_bpe_model

    model = train_bpe_model(
        [x for p in PAIRS for x in p] * 5, str(tmp_path / "spm"),
        vocab_size=150, hard_vocab_limit=False,
    )
    loader = BPEConceptLoader(
        model, device="cpu", concept_dim=32, encoder_dim=32, latent_layers=1,
        encoder_heads=4, verbose=False,
    )
    assert loader.tokenize("नमस्कार") and min(loader.tokenize("hello")) >= 1
    _train(loader, tmp_path, 32)
    # Round trip through the saved encoder.
    again = BPEConceptLoader(
        model, device="cpu", pooler_path=str(tmp_path / "enc.pth"),
        concept_dim=32, encoder_dim=32, latent_layers=1, encoder_heads=4,
        verbose=False,
    )
    a = loader.encode_sentences(["Rain fell all night."])
    b = again.encode_sentences(["Rain fell all night."])
    assert torch.allclose(a, b, atol=1e-5)


# --------------------------------------------------------------------------- #
# the MT script end to end
# --------------------------------------------------------------------------- #


def test_mt_script_scores_lcm_and_direct_on_the_fixed_test_set(
    tiny_entropy_ckpt, tmp_path, monkeypatch
):
    import train_lcm_blt_mt as mt
    from bhashasetu_utils import ParallelExample
    from blt_loader import BLTLoader

    # The MT script builds the loader with the default architecture, so the
    # encoder it loads must have been saved with that architecture too.
    loader = BLTLoader(tiny_entropy_ckpt, device="cpu", verbose=False)
    loader.save_pooler(str(tmp_path / "enc.pth"))
    torch.manual_seed(0)
    dec = BLTDecoder(
        embed_dim=loader.dim, dec_dim=32, n_layers=1, n_heads=4,
        max_decode_len=64, memory_slots=2, n_langs=2,
    )
    torch.save(
        {
            "model_state_dict": dec.state_dict(),
            "config": {"embed_dim": loader.dim, "dec_dim": 32, "n_layers": 1,
                       "n_heads": 4, "vocab_size": dec.vocab_size,
                       "max_decode_len": 64, "memory_slots": 2, "n_langs": 2},
        },
        tmp_path / "dec.pth",
    )
    ex = [ParallelExample(s, t) for s, t in PAIRS]
    test = ex[:4]
    monkeypatch.setattr(
        mt,
        "split_bhashasetu_pairs",
        lambda *a, **k: ParallelSplit(train=ex[4:], dev=ex[:3], test=test,
                                      pool_size=len(ex), removed_overlap=0),
    )
    out_csv = tmp_path / "mt.csv"
    monkeypatch.setattr(sys, "argv", [
        "train_lcm_blt_mt.py", "--entropy_model", tiny_entropy_ckpt,
        "--pooler", str(tmp_path / "enc.pth"), "--decoder", str(tmp_path / "dec.pth"),
        "--epochs", "1", "--batch_size", "4", "--lcm_dim", "32",
        "--lcm_layers", "1", "--lcm_heads", "4", "--noise_levels", "0.0", "0.2",
        "--model_dir", str(tmp_path / "models"), "--out_csv", str(out_csv),
        "--device", "cpu", "--max_decode_len", "16", "--min_recon_chrf", "0",
        "--resume", "never", "--no_results", "--no_plots",
    ])
    mt.main()

    with open(out_csv, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert {(r["model"], float(r["noise"])) for r in rows} == {
        ("blt_lcm_mt", 0.0), ("blt_lcm_mt", 0.2),
        ("blt_direct", 0.0), ("blt_direct", 0.2),
    }
    for name in ("", "_direct"):
        for noise in ("0", "0.2"):
            path = tmp_path / "models" / f"lcm_blt_mt_fraction0.25_s42{name}_hyps_noise{noise}.txt"
            with open(path, encoding="utf-8") as fh:
                assert len(fh.readlines()) == len(test)


def test_mt_script_refuses_a_monolingual_decoder(tiny_entropy_ckpt, tmp_path, monkeypatch):
    import train_lcm_blt_mt as mt
    from bhashasetu_utils import ParallelExample
    from blt_loader import BLTLoader

    loader = BLTLoader(tiny_entropy_ckpt, device="cpu", verbose=False)
    loader.save_pooler(str(tmp_path / "enc.pth"))
    dec = BLTDecoder(embed_dim=loader.dim, dec_dim=16, n_layers=1, n_heads=2,
                     max_decode_len=32)
    torch.save({"model_state_dict": dec.state_dict(),
                "config": {"embed_dim": loader.dim, "dec_dim": 16, "n_layers": 1,
                           "n_heads": 2, "max_decode_len": 32}},
               tmp_path / "dec.pth")
    ex = [ParallelExample(s, t) for s, t in PAIRS]
    monkeypatch.setattr(
        mt, "split_bhashasetu_pairs",
        lambda *a, **k: ParallelSplit(ex[4:], ex[:3], ex[:4], len(ex), 0),
    )
    monkeypatch.setattr(sys, "argv", [
        "x", "--entropy_model", tiny_entropy_ckpt, "--pooler", str(tmp_path / "enc.pth"),
        "--decoder", str(tmp_path / "dec.pth"), "--device", "cpu",
        "--model_dir", str(tmp_path / "m"), "--no_results", "--no_plots",
    ])
    with pytest.raises(ValueError, match="monolingual"):
        mt.main()
