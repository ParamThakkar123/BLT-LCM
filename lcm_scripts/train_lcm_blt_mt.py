"""
BLT-LCM Machine Translation: English -> Marathi at the concept level.

This is the ACTUAL translation task the paper claims. Earlier the BLT/SONAR-LCM
path only used the Marathi column and predicted the *next Marathi sentence*
(monolingual language modeling), which does not match a "Machine Translation"
paper. BhashaSetu is a parallel corpus with ``english`` and ``marathi`` columns,
so we use both:

  1. Encode the English source sentence to a concept vector (BLT encoder;
     byte-level, so Latin script is handled directly).
  2. Encode the Marathi target sentence to a concept vector (the training target).
  3. Train BaseLCM to map source concept -> target concept (MSE regression). The
     source concept is the cross-attention memory; BaseLCM already has this
     encoder-decoder structure, so a single source concept predicts a single
     target concept.
  4. At evaluation, decode the predicted target concept back to Marathi text with
     the trained generative BLTDecoder (the LCM->SONAR-decoder analog) and score
     BLEU / chrF++ / TER (+ optional METEOR / COMET) against the reference.

Prerequisites (share ONE concept space across all three):
  * a BILINGUAL encoder + BLTDecoder from ``blt_decoder.py --mode bilingual``
    (English and Marathi reconstruction, translation and InfoNCE alignment),
    passed via ``--pooler`` / ``--decoder``;
  * an entropy model trained on both languages (``run_blt_patching.py
    --text_cols english marathi``), so English is patched by a model that has
    seen English.

Two systems are scored per run, on the fixed test set of
``bhashasetu_utils.split_bhashasetu_pairs`` (identical for every fraction,
seed and baseline):

  * ``<enc>_lcm_mt``  English concept -> LCM -> predicted Marathi concept -> decoder
  * ``<enc>_direct``  English concept -> decoder (lang=mar), no LCM. The
    ablation that says what the LCM adds on top of the shared concept space.

``--encoder bpe`` runs the identical pipeline on the BPE twin encoder
(bpe_concept_loader.py), the controlled tokenization baseline.

Usage:
  python lcm_scripts/train_lcm_blt_mt.py \
    --entropy_model patching_scratch/entropy_model_marathi.pt \
    --pooler lcm_models/blt_pooler.pth \
    --decoder lcm_models/blt_decoder.pth \
    --fraction 0.25 --epochs 3 \
    --noise_levels 0.0 0.1 0.2 \
    --out_csv results/blt_lcm_mt_25.csv
"""

import os
import sys

sys.path.append(os.path.dirname(__file__))

from dotenv import load_dotenv

load_dotenv()

import argparse
import csv
import random
import time

import numpy as np
import torch
from tqdm import tqdm

from blt_decoder import load_decoder
from base_lcm import BaseLCM
from bpe_concept_loader import make_concept_loader
from concept_losses import info_nce
from eval_metrics import compute_all
from recon_eval import (
    evaluate_crosslingual,
    evaluate_reconstruction,
    format_report,
    safe_print,
)
from bhashasetu_utils import split_bhashasetu_pairs, add_character_noise
from device_utils import report_device
from plot_utils import (
    TrainingHistory,
    add_plot_args,
    plot_formats,
    plot_noise_curves,
    plot_table,
    resolve_plot_dir,
)
from results_sync import ResultsRecorder, add_results_args
from train_control import EpochBudget, add_epoch_control_args
from checkpoint_utils import (
    DEFAULT_FINGERPRINT_IGNORE,
    ResumableLoader,
    StageTracker,
    TrainingCheckpointer,
    add_resume_args,
    cached_torch,
    config_fingerprint,
)


def set_seed(seed: int) -> None:
    """Seed every RNG that affects training, so --seed gives real run-to-run variance."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode_concepts(blt, texts, batch_size=128, desc="encoding", lang="mar"):
    """Frozen concept encoding; returns a list of [dim] CPU tensors.

    ``lang`` is only consulted by SONAR, which needs every sentence's language;
    the byte and BPE encoders are language-agnostic by construction.
    """
    kw = {"lang": lang} if getattr(blt, "kind", "") == "sonar" else {}
    embs = []
    for i in tqdm(range(0, len(texts), batch_size), desc=desc):
        batch = texts[i : i + batch_size]
        embs.extend([e.detach().cpu() for e in blt.encode_sentences_batch(batch, **kw)])
    return embs


def decode_only_checks(blt, decoder, refs, dev_src, dev_tgt, max_len, n=200):
    """Round-trip and cross-lingual chrF++ for a decoder with no teacher-forced
    forward (SONAR): the same two numbers ``evaluate_reconstruction`` and
    ``evaluate_crosslingual`` report, without the loss-based diagnostics."""
    from concept_losses import retrieval_accuracy
    from eval_metrics import compute_chrf

    refs = list(refs)[:n]
    z = torch.stack(encode_concepts(blt, refs, desc="recon encode", lang="mar"))
    rec = decoder.decode(z, max_len=max_len, lang="mar")
    zs = torch.stack(encode_concepts(blt, list(dev_src)[:n], desc="xling src", lang="eng"))
    zt = torch.stack(encode_concepts(blt, list(dev_tgt)[:n], desc="xling tgt", lang="mar"))
    xl = decoder.decode(zs, max_len=max_len, lang="mar")
    return {
        "recon_chrF++": compute_chrf(rec, refs),
        "concept_gap": float("nan"),
        "dev_xling_chrF++": compute_chrf(xl, list(dev_tgt)[:n]),
        "dev_retrieval_acc": retrieval_accuracy(zs, zt),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train + evaluate BLT-LCM English->Marathi machine translation"
    )
    parser.add_argument(
        "--encoder",
        choices=["blt", "bpe", "sonar"],
        default="blt",
        help="Concept encoder: blt (the method), bpe (the controlled twin) or "
        "sonar (the SONAR-LCM baseline, real SONAR encoder + decoder; needs "
        "the apptainer image).",
    )
    parser.add_argument(
        "--entropy_model",
        default=None,
        help="Entropy model for --encoder blt (required for blt).",
    )
    parser.add_argument("--bpe_model", default="lcm_models/bpe_twin/spm.model")
    parser.add_argument("--pooler", default="lcm_models/blt_pooler.pth")
    parser.add_argument("--decoder", default="lcm_models/blt_decoder.pth")
    parser.add_argument("--fraction", type=float, default=0.25)
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument(
        "--test_examples",
        type=int,
        default=None,
        help="Official test rows to use (default: all 3,000). Must match "
        "every other system's.",
    )
    parser.add_argument("--dev_examples", type=int, default=None, help="Official validation rows to use (default: all 2,000).")
    parser.add_argument(
        "--contrastive_weight",
        type=float,
        default=0.5,
        help="Weight of the in-batch InfoNCE term added to the LCM's MSE. Pure "
        "MSE is minimised by the conditional mean concept, which decodes to "
        "generic Marathi; the contrastive term rewards a prediction that is "
        "closer to its own reference than to the batch's others. 0 = MSE only.",
    )
    parser.add_argument("--contrastive_temperature", type=float, default=0.05)
    parser.add_argument(
        "--no_direct",
        action="store_true",
        help="Skip the no-LCM ablation row (English concept decoded directly).",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--src_col", default="english", help="Source (input) column")
    parser.add_argument("--tgt_col", default="marathi", help="Target (reference) column")
    parser.add_argument(
        "--noise_levels", type=float, nargs="+", default=[0.0, 0.1, 0.2],
        help="Character-noise levels applied to the SOURCE input at eval time",
    )
    parser.add_argument("--model_dir", default="lcm_models")
    parser.add_argument("--out_csv", default=None)
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Training seed: model init, batch shuffling and eval-noise draws. "
             "Vary this (e.g. 42/43/44) to get genuine error bars.",
    )
    parser.add_argument(
        "--data_seed", type=int, default=42,
        help="Seed for the corpus fraction/split. Keep FIXED across --seed runs "
             "so every seed sees the same train/eval split.",
    )
    parser.add_argument(
        "--min_recon_chrf",
        type=float,
        default=50.0,
        help="Before translating, the eval references are round-tripped "
        "(Marathi -> concept -> Marathi) through the decoder: the upper bound "
        "on translation quality. Below this chrF++ the run warns loudly; with "
        "--require_recon it stops instead of training.",
    )
    parser.add_argument(
        "--require_recon",
        action="store_true",
        help="Abort (exit 3) when the reconstruction upper bound is below "
        "--min_recon_chrf, instead of only warning.",
    )
    parser.add_argument("--max_decode_len", type=int, default=256)
    # Same size for every encoder, so the LCM is held fixed across systems.
    parser.add_argument("--lcm_dim", type=int, default=2048)
    parser.add_argument("--lcm_layers", type=int, default=12)
    parser.add_argument("--lcm_heads", type=int, default=16)
    parser.add_argument("--comet_model", default=None)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--embed_cache",
        default=None,
        help="Optional path for the cached frozen train-concept encodings. Set "
        "this so a resumed run reuses them instead of re-encoding the corpus.",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Run the forward/backward in bfloat16 autocast on CUDA. Roughly "
        "halves step time on Ampere and newer at a small numerical cost; the "
        "loss itself is still reduced in fp32.",
    )
    add_resume_args(parser, default_interval_steps=200)
    add_plot_args(parser)
    add_epoch_control_args(parser)
    add_results_args(parser)
    args = parser.parse_args()
    if args.encoder == "blt" and not args.entropy_model:
        parser.error("--encoder blt requires --entropy_model")

    device = report_device(args.device)
    amp_device = "cuda" if device.type == "cuda" else "cpu"
    if args.amp and amp_device != "cuda":
        print("  [amp] no CUDA device; running in fp32")
        args.amp = False
    # --batch_size is a VRAM knob, not part of what the run computes: the
    # auto-setup driver halves it and retries after a CUDA OOM, and that retry
    # has to resume the interrupted run (and reuse the cached encodings) rather
    # than abort on a fingerprint mismatch. Every other flag still invalidates.
    fingerprint = config_fingerprint(
        args, ignore=DEFAULT_FINGERPRINT_IGNORE | {"batch_size"}
    )
    # One identity for every file this run writes -- checkpoints, eval state,
    # training curve, figures and the published results directory. It carries
    # BOTH the fraction and the seed because the grid runs 3 fractions x 3 seeds
    # into a single --model_dir: with the seed alone, the 0.50 run resolved to
    # the 0.25 run's checkpoint and died on the fingerprint check, while the
    # curves and eval state of the earlier fraction were silently overwritten.
    run_name = f"lcm_{args.encoder}_mt_fraction{args.fraction:g}_s{args.seed}"
    label = {"blt": "BLT-LCM", "bpe": "BPE-twin LCM", "sonar": "SONAR-LCM"}[args.encoder]
    if not args.comet_model:
        print(
            "WARNING: --comet_model not set, so the COMET column will be NaN. "
            "Pass --comet_model Unbabel/wmt22-comet-da to report COMET."
        )
    set_seed(args.seed)
    print(f"seed={args.seed} (training)  data_seed={args.data_seed} (corpus split)")

    # --- Parallel data (English -> Marathi) ---
    # data_seed is deliberately independent of --seed: the train/eval split must
    # stay identical across seeds, otherwise seed-to-seed spread would conflate
    # training variance with a changing evaluation set.
    # The test set is the same for every fraction and every seed (and every
    # baseline that uses split_bhashasetu_pairs with this data_seed): it used
    # to be the last 500 pairs OF THE FRACTION, so each data fraction was
    # scored on different sentences and the data-efficiency curve compared
    # different test sets.
    print("Loading BhashaSetu parallel pairs (English -> Marathi)...")
    split = split_bhashasetu_pairs(
        args.fraction,
        seed=args.data_seed,
        test_examples=args.test_examples,
        dev_examples=args.dev_examples,
        max_train=args.max_examples,
        src_col=args.src_col,
        tgt_col=args.tgt_col,
    )
    train_pairs, dev_pairs, eval_pairs = split.train, split.dev, split.test
    if len(train_pairs) < 10:
        raise ValueError(
            f"Only {len(train_pairs)} training pairs; check --src_col/--tgt_col."
        )
    print(
        f"Train pairs: {len(train_pairs)}  |  Dev: {len(dev_pairs)}  |  "
        f"Test: {len(eval_pairs)}  |  dropped {split.removed_overlap} train pairs "
        "overlapping dev/test"
    )

    # The test set in line order, for the analyses that join per-sentence
    # results back to sentences (fertility_audit.py --corpus_file, the
    # paired significance tests, the error analysis). Identical for every
    # encoder, fraction and seed, so one copy per model_dir is enough.
    os.makedirs(args.model_dir, exist_ok=True)
    for name, side in (("mt_test_refs.txt", "target"), ("mt_test_srcs.txt", "source")):
        with open(os.path.join(args.model_dir, name), "w", encoding="utf-8") as fh:
            fh.writelines(getattr(p, side).replace("\n", " ") + "\n" for p in eval_pairs)

    # --- Encoder (+ learned pooler) and generative decoder ---
    sonar = args.encoder == "sonar"
    if not sonar and not os.path.exists(args.pooler):
        raise FileNotFoundError(
            f"No trained concept encoder at {args.pooler}; run blt_decoder.py "
            f"--encoder {args.encoder} first."
        )
    blt = make_concept_loader(
        args.encoder,
        device=str(device),
        pooler_path=args.pooler,
        entropy_model=args.entropy_model,
        bpe_model=args.bpe_model,
    )
    if sonar:
        from sonar_loader import SonarDecoderAdapter

        decoder = SonarDecoderAdapter(blt)
    elif not os.path.exists(args.decoder):
        raise FileNotFoundError(
            f"Machine-translation eval needs a trained BLTDecoder at "
            f"'{args.decoder}'. Train one first (jointly with the pooler):\n"
            f"  python lcm_scripts/blt_decoder.py --encoder {args.encoder} "
            f"--entropy_model {args.entropy_model} "
            f"--pooler_save_path {args.pooler} --save_path {args.decoder}"
        )
    else:
        decoder = load_decoder(args.decoder, device=str(device))
    if decoder.embed_dim != blt.dim:
        raise ValueError(
            f"Decoder embed_dim ({decoder.embed_dim}) != concept dim ({blt.dim}). "
            "Retrain the decoder/pooler with the current encoder."
        )
    if decoder.n_langs < 2:
        raise ValueError(
            f"{args.decoder} is a monolingual (Marathi-only) decoder. EN->MR "
            "needs the shared concept space: retrain with blt_decoder.py "
            "--mode bilingual."
        )

    # --- Pre-flight: can the decoder reproduce the eval references at all? ---
    # The LCM's output is decoded by this same decoder, so round-tripping the
    # reference Marathi through it is the ceiling on translation quality. The
    # first decoder scored near zero here, which is why every MT number was
    # ~9 chrF++ regardless of data, noise or the LCM.
    os.makedirs(args.model_dir, exist_ok=True)
    recon_stage = StageTracker(
        os.path.join(args.model_dir, f"{run_name}_recon_state.json"),
        fingerprint=config_fingerprint(
            {"pooler": args.pooler, "decoder": args.decoder,
             "encoder": args.encoder, "data_seed": args.data_seed,
             "test_examples": args.test_examples,
             "dev_examples": args.dev_examples, "tgt_col": args.tgt_col},
            ignore=(),
            extra={"stage": "recon-upper-bound"},
        ),
        resume=args.resume != "never",
    )

    def _recon():
        if sonar:
            out = decode_only_checks(
                blt,
                decoder,
                [p.target for p in eval_pairs],
                [p.source for p in dev_pairs],
                [p.target for p in dev_pairs],
                args.max_decode_len,
            )
            print(f"  [sonar] {out}")
            return out
        res = evaluate_reconstruction(
            decoder,
            blt,
            [p.target for p in eval_pairs],
            max_byte_len=args.max_decode_len,
            device=str(device),
            lang="mar",
        )
        safe_print(format_report(res, prefix="  [recon upper bound]"))
        xl = evaluate_crosslingual(
            decoder,
            blt,
            [p.source for p in dev_pairs],
            [p.target for p in dev_pairs],
            max_byte_len=args.max_decode_len,
            n_decode=200,
            device=str(device),
        )
        print(
            f"  [shared space] dev EN->MR direct chrF++ {xl['xling_chrF++']:.2f} | "
            f"retrieval@{xl['retrieval_batch']} {xl['retrieval_acc']:.1%}"
        )
        out = {k: v for k, v in res.items() if isinstance(v, float)}
        out["dev_xling_chrF++"] = xl["xling_chrF++"]
        out["dev_retrieval_acc"] = xl["retrieval_acc"]
        return out

    recon = recon_stage.run("recon", _recon)
    print(
        f"Reconstruction upper bound on the eval references: chrF++ "
        f"{recon['recon_chrF++']:.2f}, concept gap {recon['concept_gap']:.4f}"
    )
    if recon["recon_chrF++"] < args.min_recon_chrf:
        msg = (
            f"Decoder reconstruction chrF++ {recon['recon_chrF++']:.2f} < "
            f"{args.min_recon_chrf}: translations decoded with it are capped "
            "near this score. Retrain the decoder (blt_decoder.py) first."
        )
        if args.require_recon:
            print("ABORT: " + msg)
            sys.exit(3)
        print("WARNING: " + msg)

    # --- Encode train concepts once (frozen encoder) ---
    # The encoder is frozen, so these tensors depend only on the config: cache
    # them and a resumed run skips straight back to the optimizer loop.
    #
    # The cache key covers exactly what the encoding consumes, NOT the whole
    # config. In particular it excludes --seed: encoding is a no_grad forward
    # pass through eval-mode modules, so the concepts are identical for every
    # seed of a fraction, and the seed governs only the LCM's init, its batch
    # order and the eval-noise draw. Keyed on the full config instead, the 3
    # seeds x 3 fractions grid re-encoded the same corpus nine times -- 4.2
    # GPU-hours and 99 GiB of cache to produce three identical copies per
    # fraction. Anything that does change the tensors (the encoder, the pooler,
    # the corpus slice, the columns) is still in the key.
    encode_fingerprint = config_fingerprint(
        {
            "encoder": args.encoder,
            "bpe_model": args.bpe_model if args.encoder == "bpe" else None,
            "entropy_model": args.entropy_model,
            "pooler": args.pooler,
            "fraction": args.fraction,
            "max_examples": args.max_examples,
            "test_examples": args.test_examples,
            "dev_examples": args.dev_examples,
            "src_col": args.src_col,
            "tgt_col": args.tgt_col,
            "data_seed": args.data_seed,
        },
        ignore=(),
        extra={"stage": "mt-train-concepts"},
    )
    src_tr, tgt_tr = cached_torch(
        args.embed_cache,
        lambda: (
            torch.stack(
                encode_concepts(
                    blt, [p.source for p in train_pairs], desc="encode src (train)",
                    lang="eng",
                )
            ),
            torch.stack(
                encode_concepts(
                    blt, [p.target for p in train_pairs], desc="encode tgt (train)"
                )
            ),
        ),
        fingerprint=encode_fingerprint,
        resume=args.resume != "never",
        label="train concepts",
    )

    # Validation concepts come from the split's dev set: disjoint from both
    # training and test, and the same for every fraction.
    src_val = torch.stack(
        encode_concepts(
            blt, [p.source for p in dev_pairs], desc="encode src (dev)", lang="eng"
        )
    )
    tgt_val = torch.stack(
        encode_concepts(blt, [p.target for p in dev_pairs], desc="encode tgt (dev)")
    )
    n_val = len(src_val)
    print(f"LCM train pairs: {len(src_tr)}  |  validation (dev) pairs: {n_val}")

    dataset = torch.utils.data.TensorDataset(src_tr, tgt_tr)
    loader = ResumableLoader(
        dataset, batch_size=args.batch_size, seed=args.seed, shuffle=True
    )

    # --- LCM: source concept -> target concept ---
    lcm = BaseLCM(
        embed_dim=blt.dim,
        model_dim=args.lcm_dim,
        n_layers=args.lcm_layers,
        n_heads=args.lcm_heads,
    ).to(device)
    # Fit the PreNet/PostNet robust scaler (LCM Eq. 4). It was never fitted
    # here before, so both were the identity. The scaler is shared by the
    # input (English) and output (Marathi) side, so fit it on both. Fitted
    # before the checkpoint restore: a resumed run then loads the saved
    # buffers, which are the same statistics.
    fit_gen = torch.Generator().manual_seed(args.data_seed)
    # torch.quantile refuses inputs over 2**24 elements: 2 * 6000 * 1024 fits.
    k = min(len(src_tr), max(1, (2**24 - 1) // (2 * src_tr.shape[1])), 6000)
    idx = torch.randperm(len(src_tr), generator=fit_gen)[:k]
    lcm.fit_normalizer(torch.cat([src_tr[idx], tgt_tr[idx]]).float().to(device))
    print(f"Fitted robust scaler on {2 * k} concept vectors")

    optim = torch.optim.AdamW(lcm.parameters(), lr=args.lr)
    mse = torch.nn.MSELoss()

    def _val_mse():
        if src_val is None:
            return None
        lcm.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(src_val), 512):
                s = src_val[i : i + 512].to(device).unsqueeze(1)
                t = tgt_val[i : i + 512].to(device)
                tot += float(mse(lcm(s).float(), t.float())) * len(t)
                n += len(t)
        lcm.train()
        return tot / max(n, 1)

    # Reference point: the MSE of always predicting the mean target concept.
    # A model whose validation MSE is not clearly below this has learned
    # nothing about the source -- it regresses to the average Marathi concept.
    mean_baseline = None
    if tgt_val is not None:
        mu = tgt_tr.float().mean(0, keepdim=True)
        mean_baseline = float(((tgt_val.float() - mu) ** 2).mean())
        print(f"Validation MSE of predicting the mean target concept: {mean_baseline:.5f}")

    os.makedirs(args.model_dir, exist_ok=True)
    # Fraction + seed in the prefix: runs of the grid would otherwise clobber
    # each other's checkpoints, and a resumed run would pick up another cell's
    # state (or, because the fingerprint covers both, refuse to start at all).
    ckpt = TrainingCheckpointer(
        args.model_dir,
        prefix=run_name,
        fingerprint=fingerprint,
        max_keep=args.max_checkpoints,
        save_interval_steps=args.save_interval_steps,
        save_interval_seconds=args.save_interval_seconds,
    )
    resume = ckpt.restore(ckpt.load(args.resume, map_location=device), lcm, optim)
    global_step = resume.global_step
    if resume.resumed:
        print(
            f"Resuming at epoch {resume.start_epoch + 1}/{args.epochs}, "
            f"batch {resume.start_batch}"
        )

    # Curve for this grid cell. Fraction and seed are both in the name, so a
    # sweep produces one figure per cell rather than overwriting a shared one.
    plot_dir = resolve_plot_dir(args, args.model_dir)
    history = TrainingHistory(
        plot_dir,
        run_name=run_name,
        title=f"{label} En→Mr (fraction {args.fraction}, seed {args.seed})",
        fingerprint=fingerprint,
        resume=args.resume != "never",
        formats=plot_formats(args),
        loss_label="Concept MSE",
    )

    budget = EpochBudget.from_args(args, history=history, label="concept MSE")

    for epoch in budget.epochs_from(resume.start_epoch):
        lcm.train()
        total, n = 0.0, 0
        start = time.time()
        skip = resume.batches_to_skip(epoch)
        for batch_idx, (src, tgt) in tqdm(
            loader.epoch(epoch, skip=skip),
            desc=f"epoch {budget.describe(epoch)}",
            initial=skip,
            total=len(loader),
        ):
            # [B, 1, dim] source concept (memory) and target concept
            src = src.to(device, non_blocking=True).unsqueeze(1)
            tgt = tgt.to(device, non_blocking=True).unsqueeze(1)
            optim.zero_grad()
            # bf16 needs no GradScaler; the MSE is reduced in fp32 because it is
            # not on autocast's promotion list.
            with torch.autocast(
                device_type=amp_device, dtype=torch.bfloat16, enabled=args.amp
            ):
                pred = lcm(src)                    # [B, dim]
            loss = mse(pred.float(), tgt.squeeze(1))
            if args.contrastive_weight > 0:
                loss = loss + args.contrastive_weight * info_nce(
                    pred.float(), tgt.squeeze(1).float(), args.contrastive_temperature
                )
            loss.backward()
            optim.step()
            step_loss = loss.item()
            total += step_loss
            n += 1
            global_step += 1
            # Sampled, not per-step: the sidecar stays small and the step-loss
            # panel is still dense enough to read.
            if global_step % 50 == 0:
                history.log_step(
                    global_step, step_loss, lr=optim.param_groups[0]["lr"]
                )
            ckpt.maybe_save(
                lcm,
                optim,
                epoch=epoch,
                batch_in_epoch=batch_idx,
                global_step=global_step,
            )
        elapsed = time.time() - start
        avg_loss = total / max(n, 1)
        val_mse = _val_mse()
        print(
            f"Epoch {budget.describe(epoch)} | MSE {avg_loss:.5f} "
            + (
                f"| val MSE {val_mse:.5f} (mean-concept baseline "
                f"{mean_baseline:.5f}) "
                if val_mse is not None
                else ""
            )
            + f"| {elapsed:.1f}s"
        )
        history.log_epoch(
            epoch + 1,
            avg_loss,
            val_loss=val_mse,
            seconds=elapsed,
            lr=optim.param_groups[0]["lr"],
            **({"mean_baseline_mse": mean_baseline} if mean_baseline is not None else {}),
        )
        budget.observe(epoch, avg_loss)
        ckpt.save_epoch(lcm, optim, epoch=epoch, global_step=global_step)

    print(budget.summary())
    figures = history.plot()

    best_ckpt = ckpt.best_path
    ckpt.save_best(
        lcm,
        optim,
        epoch=args.epochs - 1,
        epoch_completed=True,
        global_step=global_step,
    )
    print(f"Saved LCM to {best_ckpt}")

    # --- Evaluate: English -> concept -> Marathi, across source-noise levels ---
    # Each noise level costs a full generative decode of the eval set, so
    # completed levels are memoized: an interrupted evaluation resumes at the
    # first level it had not finished.
    lcm.eval()
    refs = [p.target for p in eval_pairs]
    clean_srcs = [p.source for p in eval_pairs]
    stages = StageTracker(
        os.path.join(args.model_dir, f"{run_name}_eval_state.json"),
        fingerprint=fingerprint,
        resume=args.resume != "never",
    )

    systems = [f"{args.encoder}_lcm_mt"] + ([] if args.no_direct else [f"{args.encoder}_direct"])

    def _hyp_path(noise, system=None, ext="tsv"):
        tag = "" if system in (None, systems[0]) else "_direct"
        return os.path.join(
            args.model_dir, f"{run_name}{tag}_hyps_noise{noise:g}.{ext}"
        )

    def _eval_noise(noise):
        # Per-sentence noise seeds derived from --seed, so (a) each sentence gets
        # an independent corruption rather than the same RNG stream, and (b) the
        # noise realisation changes across seeds, which is what makes the error
        # bars on the noisy conditions meaningful.
        noise_rng = random.Random(f"noise|{args.seed}|{noise}")
        src_texts = [
            add_character_noise(s, noise, seed=noise_rng.randrange(2**31))
            if noise > 0
            else s
            for s in clean_srcs
        ]
        src_emb = torch.stack(
            encode_concepts(
                blt, src_texts, desc=f"encode src (noise={noise})", lang="eng"
            )
        ).to(device)

        out = {}
        for system in systems:
            hyps = []
            for i in tqdm(
                range(0, len(src_emb), args.batch_size),
                desc=f"{system} (noise={noise})",
            ):
                batch = src_emb[i : i + args.batch_size]
                with torch.no_grad():
                    if system.endswith("_direct"):
                        # No LCM: the shared space lets the decoder render the
                        # English concept in Marathi directly.
                        pred = batch
                    else:
                        pred = lcm(batch.unsqueeze(1))  # [b, dim]
                        if pred.dim() == 1:
                            pred = pred.unsqueeze(0)
                    hyps.extend(
                        decoder.decode(pred, max_len=args.max_decode_len, lang="mar")
                    )

            # Keep the hypotheses: the fertility analysis, the significance
            # tests and the error analysis all need them, and a few printed
            # samples would have exposed the collapsed decoder months earlier
            # than the aggregate scores did. The .txt is one hypothesis per
            # line, aligned with the test set, for fertility_chrf_scatter.py.
            with open(_hyp_path(noise, system), "w", encoding="utf-8") as fh:
                fh.write("source\tnoisy_source\treference\thypothesis\n")
                for a, b, r, h in zip(clean_srcs, src_texts, refs, hyps):
                    fh.write(
                        "\t".join(
                            x.replace("\t", " ").replace("\n", " ") for x in (a, b, r, h)
                        )
                        + "\n"
                    )
            with open(_hyp_path(noise, system, "txt"), "w", encoding="utf-8") as fh:
                fh.writelines(h.replace("\n", " ") + "\n" for h in hyps)
            for a, r, h in list(zip(src_texts, refs, hyps))[:3]:
                safe_print(f"  [{system} noise={noise}] src: {a[:90]}")
                safe_print(f"  [{system} noise={noise}] ref: {r[:90]}")
                safe_print(f"  [{system} noise={noise}] hyp: {h[:90]}")

            # COMET is scored against the CLEAN source: the metric asks "does
            # the output convey the source meaning", and the true meaning is
            # the uncorrupted sentence.
            out[system] = compute_all(
                hyps,
                refs,
                srcs=clean_srcs,
                comet_model_name=args.comet_model,
                device=str(device),
            )
        return out

    rows = []
    all_rows = []
    for noise in args.noise_levels:
        by_system = stages.run(
            f"noise={noise}|{'+'.join(systems)}", lambda noise=noise: _eval_noise(noise)
        )
        for system in systems:
            metrics = by_system[system]
            print(
                f"{system} seed={args.seed} noise={noise}: "
                + "  ".join(f"{k}={v:.2f}" for k, v in metrics.items() if v == v)
            )
            row = {
                "model": system,
                "fraction": args.fraction,
                "noise": noise,
                "seed": args.seed,
                **metrics,
            }
            all_rows.append(row)
            if system == systems[0]:
                rows.append(row)

    # Robustness figures: every metric against the source-noise level, plus the
    # same numbers as a drop-in table image.
    if plot_dir and rows:
        formats = plot_formats(args)
        prefix = os.path.join(plot_dir, run_name)
        figures += plot_noise_curves(
            rows,
            f"{prefix}_noise_robustness",
            title=(
                f"{label} En→Mr robustness to source noise "
                f"(fraction {args.fraction}, seed {args.seed})"
            ),
            metrics=("BLEU", "chrF++", "TER", "METEOR", "COMET"),
            formats=formats,
        )
        metric_names = ["BLEU", "chrF++", "TER", "METEOR", "COMET"]
        figures += plot_table(
            [
                [f"{r['noise']:.0%}"]
                + [
                    f"{r[m]:.2f}" if isinstance(r.get(m), float) and r[m] == r[m] else "—"
                    for m in metric_names
                ]
                for r in rows
            ],
            ["Source noise"] + metric_names,
            f"{prefix}_metrics_table",
            title=f"{label} En→Mr metrics (fraction {args.fraction}, seed {args.seed})",
            formats=formats,
        )

    if args.out_csv:
        os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
        fieldnames = [
            "model", "fraction", "noise", "seed",
            "BLEU", "chrF++", "TER", "METEOR", "COMET",
        ]
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for r in all_rows:
                w.writerow(r)
        print(f"Saved metrics to {args.out_csv}")

    # Publish figures, history, metrics CSV and the full hyperparameter set.
    recorder = ResultsRecorder(
        args,
        run_name=run_name,
        script="train_lcm_blt_mt.py",
        fingerprint=fingerprint,
    )
    # A noise level memoised by an earlier (interrupted) process wrote its
    # hypotheses then, so collect whatever exists rather than what ran now.
    hyp_files = [
        path
        for n in args.noise_levels
        for system in systems
        for ext in ("tsv", "txt")
        if os.path.exists(path := _hyp_path(n, system, ext))
    ]
    recorder.add_source(*figures, history.json_path, args.out_csv or "", *hyp_files)
    clean = next((r for r in rows if r["noise"] == 0.0), rows[0] if rows else {})
    recorder.add_metrics(
        final_train_loss=budget.best,
        final_val_mse=_val_mse(),
        **{
            f"direct_clean_{k}": v
            for r in all_rows
            if r["model"].endswith("_direct") and r["noise"] == 0.0
            for k, v in r.items()
            if isinstance(v, float) and k not in ("fraction", "noise")
        },
        mean_baseline_mse=mean_baseline,
        **{f"recon_upper_{k}": v for k, v in recon.items()},
        best_epoch=budget.best_epoch,
        epochs_run=budget.observed,
        **{f"clean_{k}": v for k, v in clean.items() if isinstance(v, float)},
    )
    recorder.add_info(
        seed=args.seed,
        data_seed=args.data_seed,
        encoder=args.encoder,
        train_pairs=len(train_pairs),
        dev_pairs=len(dev_pairs),
        test_pairs=len(eval_pairs),
        removed_overlap=split.removed_overlap,
        contrastive_weight=args.contrastive_weight,
        noise_levels=args.noise_levels,
        **budget.as_dict(),
    )
    recorder.publish()


if __name__ == "__main__":
    main()
