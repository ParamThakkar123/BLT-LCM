"""Standalone reconstruction check: Marathi -> BLT concept -> Marathi.

Run this on any (pooler, decoder) pair before training or trusting the LCM.
It answers one question: can the decoder reproduce a sentence from that
sentence's own concept? The EN->MR pipeline decodes a predicted Marathi concept
with this same decoder, so the round-trip score is an upper bound on its
translation quality.

By default it uses the exact eval split of ``train_lcm_blt_mt.py`` (same
fraction / data_seed / eval_examples), so the number is directly comparable
to the MT CSVs: the gap between this and the MT chrF++ is what the LCM loses.

Usage:
  python lcm_scripts/eval_reconstruction.py \\
    --entropy_model patching_scratch/entropy_model_marathi.pt \\
    --pooler lcm_models/blt_pooler.pth --decoder lcm_models/blt_decoder.pth \\
    --out results/recon_check.json

Exit status: 0 if reconstruction chrF++ >= --min_chrf, 3 otherwise (so it can
gate a pipeline), 2 on usage errors.
"""

import argparse
import json
import os
import sys

sys.path.append(os.path.dirname(__file__))

from dotenv import load_dotenv

load_dotenv()

import torch  # noqa: E402

from blt_decoder import load_decoder  # noqa: E402
from recon_eval import evaluate_reconstruction, format_report, safe_print  # noqa: E402


def main():
    ap = argparse.ArgumentParser(
        description="Marathi -> BLT concept -> Marathi reconstruction check"
    )
    ap.add_argument("--entropy_model", required=True)
    ap.add_argument("--pooler", default="lcm_models/blt_pooler.pth")
    ap.add_argument("--decoder", default="lcm_models/blt_decoder.pth")
    ap.add_argument(
        "--split",
        choices=["mt_eval", "stream"],
        default="mt_eval",
        help="mt_eval: the Marathi references of train_lcm_blt_mt.py's eval "
        "set. stream: --num_sentences Marathi sentences from the corpus stream, "
        "after skipping --skip (use the decoder's --num_sentences + "
        "--val_sentences to stay clear of its training data).",
    )
    ap.add_argument("--fraction", type=float, default=0.25)
    ap.add_argument("--data_seed", type=int, default=42)
    ap.add_argument("--test_examples", type=int, default=None, help="Official test rows to use (default: all 3,000).")
    ap.add_argument("--dev_examples", type=int, default=None, help="Official validation rows to use (default: all 2,000).")
    ap.add_argument("--src_col", default="english")
    ap.add_argument("--tgt_col", default="marathi")
    ap.add_argument("--num_sentences", type=int, default=500)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_byte_len", type=int, default=256)
    ap.add_argument("--min_chrf", type=float, default=50.0)
    ap.add_argument("--out", default=None, help="JSON report path (+ .tsv beside it)")
    ap.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = ap.parse_args()

    for path in (args.entropy_model, args.pooler, args.decoder):
        if not os.path.exists(path):
            print(f"missing: {path}")
            sys.exit(2)

    if args.split == "mt_eval":
        from bhashasetu_utils import split_bhashasetu_pairs

        data = split_bhashasetu_pairs(
            args.fraction,
            seed=args.data_seed,
            test_examples=args.test_examples,
            dev_examples=args.dev_examples,
            max_train=1,
            src_col=args.src_col,
            tgt_col=args.tgt_col,
        )
        sentences = [p.target for p in data.test]
        split = f"mt_test(data_seed={args.data_seed}, n={len(sentences)})"
    else:
        from datasets import load_dataset

        from bhashasetu_utils import DEFAULT_DATASET

        ds = load_dataset(DEFAULT_DATASET, split="train", streaming=True)
        sentences, seen = [], 0
        for row in ds:
            text = (row.get(args.tgt_col) or "").strip()
            if len(text) <= 5:
                continue
            seen += 1
            if seen <= args.skip:
                continue
            sentences.append(text)
            if len(sentences) >= args.num_sentences:
                break
        split = f"stream(skip={args.skip}, n={len(sentences)})"

    from blt_loader import BLTLoader

    blt = BLTLoader(
        entropy_model_path=args.entropy_model,
        device=args.device,
        pooler_path=args.pooler,
    )
    decoder = load_decoder(args.decoder, device=args.device)
    if decoder.embed_dim != blt.dim:
        print(f"decoder embed_dim {decoder.embed_dim} != concept dim {blt.dim}")
        sys.exit(2)

    print(f"Reconstruction check on {split} with memory_slots={decoder.memory_slots}")
    res = evaluate_reconstruction(
        decoder,
        blt,
        sentences,
        threshold=args.threshold,
        batch_size=args.batch_size,
        max_byte_len=args.max_byte_len,
        n_samples=10,
        device=args.device,
        lang="mar" if decoder.n_langs else None,
    )
    safe_print(format_report(res))

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        report = {k: v for k, v in res.items() if k not in ("hypotheses", "references")}
        report.update(
            split=split,
            pooler=args.pooler,
            decoder=args.decoder,
            min_chrf=args.min_chrf,
        )
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        tsv = os.path.splitext(args.out)[0] + ".tsv"
        with open(tsv, "w", encoding="utf-8") as fh:
            fh.write("reference\treconstruction\n")
            for r, h in zip(res["references"], res["hypotheses"]):
                fh.write(f"{r.replace(chr(9), ' ')}\t{h.replace(chr(9), ' ')}\n")
        print(f"wrote {args.out} and {tsv}")

    if res["recon_chrF++"] < args.min_chrf:
        print(
            f"FAIL: reconstruction chrF++ {res['recon_chrF++']:.2f} < {args.min_chrf}"
        )
        sys.exit(3)
    print("PASS")


if __name__ == "__main__":
    main()
