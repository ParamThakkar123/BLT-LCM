"""Held-out reconstruction check for the BLT concept space.

Encodes sentences to concepts with the (frozen, eval-mode) BLT encoder stack,
decodes them back with the BLTDecoder, and reports how much of the original
sentence survives the round trip. This is the upper bound on anything the LCM
can achieve: the EN->MR pipeline decodes a *predicted* Marathi concept with the
same decoder, so if Marathi -> concept -> Marathi cannot reproduce the
sentence, no translation model can.

Reported:

  * ``recon_chrF++`` / ``recon_BLEU`` -- greedy round-trip decode vs. original;
  * ``recon_exact`` -- fraction of sentences reproduced byte-for-byte;
  * ``val_ce``      -- held-out teacher-forced byte cross-entropy (nats/byte);
  * ``shuffled_ce`` -- the same loss with concepts permuted across the batch;
  * ``concept_gap`` -- ``shuffled_ce - val_ce``. This is the collapse detector:
    a decoder that ignores its concept scores the same either way (gap ~ 0).
    The first published decoder reached a low training loss with essentially
    no gap, which is why its translations were unrelated generic Marathi.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Optional, Sequence

import torch
import torch.nn.functional as F

sys.path.append(os.path.dirname(__file__))

from blt_decoder import BOS, EOT, PAD  # noqa: E402
from run_blt_patching import text_to_byte_tokens  # noqa: E402


def _teacher_forced_batch(sentences: Sequence[str], max_byte_len: int):
    """Right-padded ([BOS]+bytes) inputs and (bytes+[EOT]) targets, -100 masked."""
    seqs = [text_to_byte_tokens(s)[:max_byte_len] for s in sentences]
    T = max(len(t) for t in seqs) + 1
    inp = torch.full((len(seqs), T), PAD, dtype=torch.long)
    tgt = torch.full((len(seqs), T), -100, dtype=torch.long)
    for i, toks in enumerate(seqs):
        inp[i, : len(toks) + 1] = torch.tensor([BOS] + toks)
        tgt[i, : len(toks) + 1] = torch.tensor(toks + [EOT])
    return inp, tgt


def _derangement(n: int, generator: torch.Generator) -> torch.Tensor:
    """A permutation with no fixed points (so every row gets a foreign concept)."""
    if n < 2:
        return torch.arange(n)
    # Arrange the rows in a random cycle and map each to its successor: a
    # single n-cycle has no fixed points.
    perm = torch.randperm(n, generator=generator)
    out = torch.empty(n, dtype=torch.long)
    out[perm] = torch.roll(perm, -1)
    return out


@torch.no_grad()
def evaluate_reconstruction(
    decoder,
    blt_loader,
    sentences: Sequence[str],
    *,
    threshold: Optional[float] = None,
    batch_size: int = 64,
    max_byte_len: int = 256,
    n_decode: Optional[int] = None,
    n_samples: int = 5,
    seed: int = 0,
    device: Optional[str] = None,
    lang=None,
) -> dict:
    """Round-trip ``sentences`` through encoder + decoder and score them.

    ``lang`` is the decoder's target language (``"mar"``/``"eng"``) for a
    bilingual decoder; it must be the language of ``sentences``.

    ``n_decode`` limits how many sentences are greedily decoded (decoding is the
    slow part); the teacher-forced losses always use every sentence. Training
    mode of both modules is restored on exit.
    """
    from eval_metrics import compute_bleu, compute_chrf

    sentences = [s for s in sentences if s and s.strip()]
    if not sentences:
        raise ValueError("no non-empty sentences to evaluate")
    device = device or next(decoder.parameters()).device
    max_byte_len = min(max_byte_len, decoder.max_decode_len - 1)
    enc_kwargs = {} if threshold is None else {"threshold": threshold}

    dec_was_training = decoder.training
    enc = blt_loader.pooler
    enc_was_training = enc.training
    decoder.eval()
    enc.eval()
    gen = torch.Generator().manual_seed(seed)

    tot_ce = tot_shuf = 0.0
    n_tok = 0
    hyps, refs = [], []
    n_decode = len(sentences) if n_decode is None else min(n_decode, len(sentences))
    try:
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i : i + batch_size]
            emb = torch.stack(blt_loader.encode_sentences_batch(batch, **enc_kwargs))
            emb = emb.to(device).float()
            inp, tgt = _teacher_forced_batch(batch, max_byte_len)
            inp, tgt = inp.to(device), tgt.to(device)

            logits = decoder(emb, inp, lang=lang)
            ce = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                tgt.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            perm = _derangement(len(batch), gen).to(device)
            logits_s = decoder(emb[perm], inp, lang=lang)
            ce_s = F.cross_entropy(
                logits_s.reshape(-1, logits_s.shape[-1]),
                tgt.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            k = int((tgt != -100).sum())
            tot_ce += float(ce)
            tot_shuf += float(ce_s)
            n_tok += k

            remaining = n_decode - len(hyps)
            if remaining > 0:
                take = batch[:remaining]
                hyps.extend(
                    decoder.decode(
                        emb[: len(take)], max_len=max_byte_len + 1, lang=lang
                    )
                )
                refs.extend(take)
    finally:
        decoder.train(dec_was_training)
        enc.train(enc_was_training)

    val_ce = tot_ce / max(n_tok, 1)
    shuf_ce = tot_shuf / max(n_tok, 1)
    return {
        "recon_chrF++": compute_chrf(hyps, refs) if hyps else float("nan"),
        "recon_BLEU": compute_bleu(hyps, refs) if hyps else float("nan"),
        "recon_exact": (
            sum(h.strip() == r.strip() for h, r in zip(hyps, refs)) / len(hyps)
            if hyps
            else float("nan")
        ),
        "val_ce": val_ce,
        "val_byte_ppl": math.exp(min(val_ce, 20.0)),
        "shuffled_ce": shuf_ce,
        "concept_gap": shuf_ce - val_ce,
        "n_sentences": len(sentences),
        "n_decoded": len(hyps),
        "samples": [
            {"reference": r, "reconstruction": h}
            for r, h in zip(refs[:n_samples], hyps[:n_samples])
        ],
        "hypotheses": hyps,
        "references": refs,
    }


@torch.no_grad()
def evaluate_crosslingual(
    decoder,
    loader,
    sources: Sequence[str],
    targets: Sequence[str],
    *,
    tgt_lang="mar",
    threshold: Optional[float] = None,
    batch_size: int = 64,
    max_byte_len: int = 256,
    n_decode: Optional[int] = None,
    device: Optional[str] = None,
) -> dict:
    """Is the concept space shared across languages?

    * ``xling_chrF++``: decode ``targets``' language directly from the concepts
      of ``sources`` (English concept -> Marathi text, no LCM). In a shared
      space this is already a translation; in two disjoint per-language spaces
      it is near zero.
    * ``retrieval_acc``: for each source concept, is the nearest target concept
      (cosine, within each batch of ``batch_size``) its own translation?
    """
    from concept_losses import retrieval_accuracy
    from eval_metrics import compute_chrf

    pairs = [(s, t) for s, t in zip(sources, targets) if s.strip() and t.strip()]
    if not pairs:
        raise ValueError("no non-empty pairs")
    device = device or next(decoder.parameters()).device
    max_byte_len = min(max_byte_len, decoder.max_decode_len - 1)
    enc_kwargs = {} if threshold is None else {"threshold": threshold}
    n_decode = len(pairs) if n_decode is None else min(n_decode, len(pairs))
    was = decoder.training, loader.pooler.training
    decoder.eval()
    loader.pooler.eval()
    hyps, refs, accs, weights = [], [], [], []
    try:
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i : i + batch_size]
            src = torch.stack(
                loader.encode_sentences_batch([s for s, _ in chunk], **enc_kwargs)
            ).to(device).float()
            tgt = torch.stack(
                loader.encode_sentences_batch([t for _, t in chunk], **enc_kwargs)
            ).to(device).float()
            if len(chunk) > 1:
                accs.append(retrieval_accuracy(src, tgt))
                weights.append(len(chunk))
            remaining = n_decode - len(hyps)
            if remaining > 0:
                take = chunk[:remaining]
                hyps.extend(
                    decoder.decode(
                        src[: len(take)], max_len=max_byte_len + 1, lang=tgt_lang
                    )
                )
                refs.extend(t for _, t in take)
    finally:
        decoder.train(was[0])
        loader.pooler.train(was[1])
    acc = (
        sum(a * w for a, w in zip(accs, weights)) / sum(weights)
        if weights
        else float("nan")
    )
    return {
        "xling_chrF++": compute_chrf(hyps, refs) if hyps else float("nan"),
        "retrieval_acc": acc,
        "retrieval_batch": batch_size,
        "n_pairs": len(pairs),
        "n_decoded": len(hyps),
        "samples": [{"reference": r, "hypothesis": h} for r, h in zip(refs[:5], hyps[:5])],
    }


def format_report(res: dict, prefix: str = "  [recon]") -> str:
    """One summary line plus the sample reconstructions, for logs."""
    lines = [
        f"{prefix} chrF++ {res['recon_chrF++']:.2f} | BLEU {res['recon_BLEU']:.2f} | "
        f"exact {res['recon_exact']:.1%} | val CE {res['val_ce']:.4f} | "
        f"shuffled CE {res['shuffled_ce']:.4f} | concept gap {res['concept_gap']:.4f} "
        f"({res['n_decoded']}/{res['n_sentences']} decoded)"
    ]
    if res["concept_gap"] < 0.05:
        lines.append(
            f"{prefix} WARNING: concept gap < 0.05 nats/byte -- the decoder is "
            "barely using the concept (posterior collapse)."
        )
    for s in res["samples"]:
        lines.append(f"{prefix}   ref: {s['reference'][:100]}")
        lines.append(f"{prefix}   hyp: {s['reconstruction'][:100]}")
    return "\n".join(lines)


def safe_print(text: str) -> None:
    """Print Devanagari on consoles whose encoding cannot represent it."""
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        sys.stdout.buffer.write((text + "\n").encode("utf-8"))
        sys.stdout.flush()
