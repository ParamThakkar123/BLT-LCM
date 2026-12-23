"""Do entropy patch boundaries find Marathi morpheme boundaries?

Replaces morpheme_boundary_alignment.py, fixed_chunk_ablation.py and
sweep_entropy_threshold.py as the evidence for that claim. Those three
scored boundaries from a corpus byte-bigram table, not from the entropy
model BLT-LCM actually patches with, and their protocol could not tell a
patcher apart from chance:

* the gold set included every word boundary, which any patcher finds after
  a space;
* a +-3-byte, many-to-one match against patches averaging ~2.7 bytes puts a
  prediction near almost every gold boundary (recall was 1.0 everywhere);
* the fixed-chunk baselines did not place the same number of boundaries.

This script, for the real entropy model at the threshold BLT-LCM uses (and
a sweep around it):

1. Gold = intra-word morpheme boundaries from the Indic NLP unsupervised
   analyzer. Word boundaries are scored separately and never mixed in.
2. Only positions strictly inside a word can be predicted or gold, so the
   intra-word score cannot be inflated by whitespace.
3. Matching is one-to-one. Tolerance 0 is the headline; +-3 bytes (one
   Devanagari code point) is reported next to it.
4. Baselines are matched in density: for every sentence they place exactly
   as many intra-word boundaries as the patcher did, by even stride or
   uniformly at random (mean of --n_random draws), at code-point starts.
   The patcher is also scored with each start mapped to the code point
   that contains it (Devanagari surprise sits on a character's third
   byte), so all of them choose among the same positions.
   The BPE twin's piece starts are scored at their own density.
5. Paired bootstrap over sentences gives a 95% CI for the F1 gap between
   the patcher and each matched baseline.

Run it on the MT test references so it describes the same sentences as the
translation results:

    python morpheme_alignment/patch_alignment_eval.py \\
        --entropy_model patching_scratch/entropy_model_bilingual.pt \\
        --corpus_file lcm_models/mt_test_refs.txt \\
        --bpe_model lcm_models/bpe_twin/spm.model
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "lcm_scripts"), os.path.join(ROOT, "patching_scratch")):
    if p not in sys.path:
        sys.path.append(p)


# --------------------------------------------------------------------------- #
# Gold boundaries
# --------------------------------------------------------------------------- #


@dataclass
class Gold:
    """Byte offsets for one sentence."""

    morph: set[int]          # intra-word morpheme boundaries
    words: list[tuple[int, int]]  # [start, end) byte span of each word
    char_starts: set[int]    # byte offsets where a code point starts
    unsegmentable: int = 0   # words whose analysis did not re-spell the word

    def inside(self) -> set[int]:
        """Code-point starts strictly inside a word: the candidate positions."""
        out = set()
        for s, e in self.words:
            out.update(c for c in self.char_starts if s < c < e)
        return out

    def word_boundaries(self) -> set[int]:
        """Word starts after the first: where a patch would begin a new word."""
        return {s for s, _ in self.words if s > 0}


def char_starts(text: str) -> set[int]:
    out, off = set(), 0
    for ch in text:
        out.add(off)
        off += len(ch.encode("utf-8"))
    return out


def gold_boundaries(
    sentence: str,
    tokenize: Callable[[str], list[str]],
    segment: Callable[[str], list[str]],
) -> Gold:
    data = sentence.encode("utf-8")
    words, morph, bad, pos = [], set(), 0, 0
    for tok in tokenize(sentence):
        tb = tok.encode("utf-8")
        start = data.find(tb, pos)
        if start < 0:
            continue
        end = start + len(tb)
        pos = end
        words.append((start, end))
        try:
            parts = segment(tok)
        except Exception:
            parts = [tok]
        if "".join(parts) != tok:
            # The analyzer normalised the spelling: its offsets would point at
            # the wrong bytes, so the word contributes no gold boundary.
            bad += len(parts) > 1
            continue
        off = start
        for m in parts[:-1]:
            off += len(m.encode("utf-8"))
            if start < off < end:
                morph.add(off)
    return Gold(morph=morph, words=words, char_starts=char_starts(sentence), unsegmentable=bad)


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def match_count(pred: Iterable[int], gold: Iterable[int], tolerance: int = 0) -> int:
    """One-to-one matches within +-tolerance (greedy over sorted positions,
    which is optimal for points on a line)."""
    p, g = sorted(pred), sorted(gold)
    i = j = n = 0
    while i < len(p) and j < len(g):
        if abs(p[i] - g[j]) <= tolerance:
            n += 1
            i += 1
            j += 1
        elif p[i] < g[j]:
            i += 1
        else:
            j += 1
    return n


@dataclass
class Tally:
    tp: float = 0.0
    n_pred: float = 0.0
    n_gold: float = 0.0
    per_sentence: list[tuple[float, float, float]] = field(default_factory=list)

    def add(self, tp, n_pred, n_gold):
        self.tp += tp
        self.n_pred += n_pred
        self.n_gold += n_gold
        self.per_sentence.append((tp, n_pred, n_gold))

    def prf(self, rows=None):
        if rows is None:
            tp, np_, ng = self.tp, self.n_pred, self.n_gold
        else:
            tp = sum(self.per_sentence[i][0] for i in rows)
            np_ = sum(self.per_sentence[i][1] for i in rows)
            ng = sum(self.per_sentence[i][2] for i in rows)
        p = tp / np_ if np_ else 0.0
        r = tp / ng if ng else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return p, r, f

    def summary(self, n_bytes):
        p, r, f = self.prf()
        return {
            "precision": p,
            "recall": r,
            "f1": f,
            "boundaries_per_byte": self.n_pred / n_bytes if n_bytes else 0.0,
        }


def snap(positions: Iterable[int], starts: set[int], length: int) -> set[int]:
    """Map a byte offset to the start of the code point that contains it.

    The entropy model's surprise at a Devanagari character sits on its third
    byte (the first two, E0 A4/A5, are predictable), so the patch boundary
    lands inside the character it marks. The boundary belongs to that
    character, not the next one.
    """
    import bisect

    srt = sorted(starts)
    out = set()
    for q in positions:
        k = bisect.bisect_right(srt, q) - 1
        if k >= 0 and q < length:
            out.add(srt[k])
    return out


def stride_pick(cands: Sequence[int], k: int) -> set[int]:
    """k positions spread evenly over the sorted candidates."""
    if k <= 0 or not cands:
        return set()
    k = min(k, len(cands))
    step = len(cands) / k
    return {cands[int((i + 0.5) * step)] for i in range(k)}


def fixed_chunks(length: int, size: int) -> set[int]:
    return set(range(size, length, size))


def bootstrap_gap(a: Tally, b: Tally, n: int, seed: int) -> dict:
    """95% CI of F1(a) - F1(b), resampling sentences (paired)."""
    rng = random.Random(seed)
    m = len(a.per_sentence)
    if m == 0:
        return {"delta": 0.0, "ci95": [0.0, 0.0], "p_le_0": 1.0}
    deltas = []
    for _ in range(n):
        rows = [rng.randrange(m) for _ in range(m)]
        deltas.append(a.prf(rows)[2] - b.prf(rows)[2])
    deltas.sort()
    return {
        "delta": a.prf()[2] - b.prf()[2],
        "ci95": [deltas[int(0.025 * n)], deltas[int(0.975 * n) - 1]],
        "p_le_0": sum(d <= 0 for d in deltas) / n,
    }


# --------------------------------------------------------------------------- #
# The study
# --------------------------------------------------------------------------- #


def evaluate(
    sentences: Sequence[str],
    golds: Sequence[Gold],
    patch_starts: dict[float, list[list[int]]],
    *,
    bpe_starts: list[list[int]] | None = None,
    tolerances: Sequence[int] = (0, 3),
    n_random: int = 5,
    n_bootstrap: int = 1000,
    seed: int = 0,
    headline_threshold: float | None = None,
) -> dict:
    """Score every system at every threshold. Pure: all model output is passed in."""
    rng = random.Random(seed)
    n_bytes = sum(len(s.encode("utf-8")) for s in sentences)
    cand = [sorted(g.inside()) for g in golds]
    out = {
        "n_sentences": len(sentences),
        "n_bytes": n_bytes,
        "n_gold_morph": sum(len(g.morph) for g in golds),
        "n_words": sum(len(g.words) for g in golds),
        "unsegmentable_words": sum(g.unsegmentable for g in golds),
        "headline_threshold": headline_threshold,
        "thresholds": {},
    }

    def score(pred_sets, tol, inside_only=True):
        t = Tally()
        for i, pred in enumerate(pred_sets):
            g = golds[i]
            allowed = set(cand[i])
            pr = {q for q in pred if q in allowed} if inside_only else set(pred)
            t.add(match_count(pr, g.morph, tol), len(pr), len(g.morph))
        return t

    def score_words(pred_sets, tol):
        t = Tally()
        for i, pred in enumerate(pred_sets):
            wb = golds[i].word_boundaries()
            t.add(match_count(pred, wb, tol), len(pred), len(wb))
        return t

    for tau, starts in sorted(patch_starts.items()):
        lengths = [len(s.encode("utf-8")) for s in sentences]
        raw = [{q for q in st if q > 0} for st in starts]
        snapped = [snap(r, golds[i].char_starts, lengths[i]) for i, r in enumerate(raw)]
        # Density the baselines must match: the patcher's intra-word count.
        k = [len(snapped[i] & set(cand[i])) for i in range(len(sentences))]
        stride = [stride_pick(cand[i], k[i]) for i in range(len(sentences))]
        randoms = [
            [set(rng.sample(cand[i], min(k[i], len(cand[i])))) for i in range(len(sentences))]
            for _ in range(n_random)
        ]
        row = {"mean_patch_bytes": n_bytes / max(1, sum(len(st) for st in starts)), "by_tolerance": {}}
        for tol in tolerances:
            ent_raw = score(raw, tol)
            ent = score(snapped, tol)
            st = score(stride, tol)
            rnd = [score(r, tol) for r in randoms]
            # Average the random draws sentence by sentence, so the bootstrap
            # pairs each sentence with its mean random score.
            rnd_mean = Tally()
            for i in range(len(sentences)):
                rnd_mean.add(*(sum(r.per_sentence[i][j] for r in rnd) / len(rnd) for j in range(3)))
            res = {
                "entropy_raw": ent_raw.summary(n_bytes),
                "entropy": ent.summary(n_bytes),
                "stride_matched": st.summary(n_bytes),
                "random_matched": rnd_mean.summary(n_bytes),
                "entropy_vs_random": bootstrap_gap(ent, rnd_mean, n_bootstrap, seed),
                "entropy_vs_stride": bootstrap_gap(ent, st, n_bootstrap, seed + 1),
                "word_boundaries_entropy": score_words(snapped, tol).summary(n_bytes),
                "mid_character_starts": sum(len(r - golds[i].char_starts) for i, r in enumerate(raw))
                / max(1, sum(len(r) for r in raw)),
            }
            for size in (4, 8):
                chunks = [
                    snap(fixed_chunks(lengths[i], size), golds[i].char_starts, lengths[i])
                    for i in range(len(sentences))
                ]
                res[f"fixed_{size}_bytes"] = score(chunks, tol).summary(n_bytes)
            if bpe_starts is not None:
                res["bpe_twin"] = score([set(b) for b in bpe_starts], tol).summary(n_bytes)
            row["by_tolerance"][str(tol)] = res
        out["thresholds"][f"{tau:g}"] = row
    return out


def bpe_piece_starts(sp, sentence: str) -> list[int]:
    """Byte offsets where SentencePiece pieces begin (word-initial '▁' dropped)."""
    starts, off = [], 0
    data = sentence.encode("utf-8")
    for piece in sp.encode(sentence, out_type=str):
        text = piece.replace("\u2581", " ")
        if text.startswith(" "):
            # The marker stands for the preceding space (or sentence start).
            text = text[1:]
            while off < len(data) and data[off : off + 1] == b" ":
                off += 1
        starts.append(off)
        off += len(text.encode("utf-8"))
    return starts


def read_corpus(path: str, limit: int) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        if path.endswith(".json"):
            rows = json.load(fh)
        else:
            rows = [ln.rstrip("\n") for ln in fh]
    rows = [r.strip() for r in rows if r and r.strip()]
    return rows[:limit] if limit > 0 else rows


def main(argv=None):
    from run_blt_patching import DEFAULT_THRESHOLD

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entropy_model", required=True)
    ap.add_argument("--corpus_file", default="lcm_models/mt_test_refs.txt")
    ap.add_argument("--max_sentences", type=int, default=0, help="0 = all")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                    help="The threshold BLT-LCM patches with (the headline row).")
    ap.add_argument("--sweep", type=float, nargs="*", default=[0.5, 1.0, 1.5, 2.0, 2.5])
    ap.add_argument("--bpe_model", default=None, help="BPE twin SentencePiece model.")
    ap.add_argument("--tolerances", type=int, nargs="+", default=[0, 3])
    ap.add_argument("--n_random", type=int, default=5)
    ap.add_argument("--n_bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out_json", default="results/patch_alignment/patch_alignment.json")
    args = ap.parse_args(argv)

    from blt_loader import BLTLoader
    from lcm_scripts.indic_resources import configure_indic_resources
    from indicnlp import loader as indic_loader

    configure_indic_resources()
    indic_loader.load()
    from indicnlp.morph.unsupervised_morph import UnsupervisedMorphAnalyzer
    from indicnlp.tokenize.indic_tokenize import trivial_tokenize

    sentences = read_corpus(args.corpus_file, args.max_sentences)
    print(f"{len(sentences)} sentences from {args.corpus_file}")
    analyzer = UnsupervisedMorphAnalyzer("mr")
    golds = [
        gold_boundaries(s, lambda t: trivial_tokenize(t, "mr"), analyzer.morph_analyze)
        for s in sentences
    ]

    blt = BLTLoader(args.entropy_model, device=args.device, verbose=False)
    tokens = [blt.tokenize(s) for s in sentences]
    taus = sorted({args.threshold, *args.sweep})
    patch_starts = {}
    for tau in taus:
        patch_starts[tau] = [spec[0] for spec in blt.compute_patch_specs(tokens, tau)]
        print(f"  patched at tau={tau:g}")

    bpe = None
    if args.bpe_model:
        import sentencepiece as spm

        sp = spm.SentencePieceProcessor(model_file=args.bpe_model)
        bpe = [bpe_piece_starts(sp, s) for s in sentences]

    res = evaluate(
        sentences, golds, patch_starts, bpe_starts=bpe, tolerances=args.tolerances,
        n_random=args.n_random, n_bootstrap=args.n_bootstrap, seed=args.seed,
        headline_threshold=args.threshold,
    )
    res["config"] = vars(args)
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)

    head = res["thresholds"][f"{args.threshold:g}"]["by_tolerance"][str(args.tolerances[0])]
    print(f"\ntau={args.threshold:g}, tolerance={args.tolerances[0]} (intra-word morpheme F1)")
    for name in ("entropy", "entropy_raw", "stride_matched", "random_matched",
                 "fixed_4_bytes", "fixed_8_bytes", "bpe_twin"):
        if name in head:
            m = head[name]
            print(f"  {name:16s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}"
                  f"  ({m['boundaries_per_byte']:.3f}/byte)")
    gap = head["entropy_vs_random"]
    print(f"  entropy - random: {gap['delta']:+.3f}  95% CI [{gap['ci95'][0]:+.3f}, {gap['ci95'][1]:+.3f}]")
    print(f"wrote {args.out_json}")


if __name__ == "__main__":
    main()
