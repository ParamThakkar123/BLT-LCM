"""BPE twin of the BLT concept encoder: the controlled tokenization baseline.

The paper's claim is that *tokenization* biases a concept space. SONAR-LCM
differs from BLT-LCM in tokenization but also in scale, pretraining data and
training recipe, so on its own it cannot isolate that claim. This module is the
controlled comparison: everything is identical to ``BLTLoader`` + ``BLTDecoder``
-- the same latent transformer, the same concept pooling, the same byte-level
decoder, the same training objectives and data -- except that the encoder reads
SentencePiece BPE tokens instead of entropy-patched bytes.

Mapping onto the BLT stack (``blt_local_encoder.BLTSentenceEncoder``):

  BLT:  bytes -> local encoder (byte emb + hash n-grams + local attention)
              -> per-patch cross-attention pooling -> latent transformer -> pool
  BPE:  BPE ids -> token embedding + one causal transformer layer
              -> (each token is one "patch")           -> latent transformer -> pool

The object duck-types the parts of ``BLTLoader`` that concept-space training
and the MT pipeline use (``tokenize``, ``compute_patch_specs``,
``encode_tokens_differentiable``, ``encode_sentences_batch``, ``pooler``,
``save_pooler`` / ``load_pooler``, ``dim``), so ``blt_decoder.train_decoder``
and ``train_lcm_blt_mt.py`` run it unchanged with ``--encoder bpe``.
"""

from __future__ import annotations

import os
from typing import Optional, Sequence

import torch
import torch.nn as nn

from blt_local_encoder import BLTLatentTransformer, _TransformerLayer

PAD_ID = 0  # SentencePiece ids are shifted by +1 so 0 can be padding.
MAX_TOKENS = 512


def train_bpe_model(
    texts: Sequence[str], model_prefix: str, vocab_size: int = 16000, **trainer_kwargs
) -> str:
    """Train a SentencePiece BPE model on ``texts``; returns the .model path."""
    import sentencepiece as spm

    os.makedirs(os.path.dirname(model_prefix) or ".", exist_ok=True)
    corpus = model_prefix + ".train.txt"
    with open(corpus, "w", encoding="utf-8") as fh:
        for t in texts:
            t = t.replace("\n", " ").strip()
            if t:
                fh.write(t + "\n")
    spm.SentencePieceTrainer.train(
        input=corpus,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=1.0,  # Devanagari + Latin: keep every character
        input_sentence_size=2_000_000,
        shuffle_input_sentence=True,
        bos_id=-1,
        eos_id=-1,
        pad_id=-1,
        unk_id=0,
        **trainer_kwargs,
    )
    return model_prefix + ".model"


class BPESentenceEncoder(nn.Module):
    """BPE ids -> concept vector, mirroring ``BLTSentenceEncoder``."""

    def __init__(
        self,
        vocab_size: int,
        dim: int = 256,
        concept_dim: int = 1024,
        encoder_layers: int = 1,
        latent_layers: int = 4,
        n_heads: int = 8,
    ):
        super().__init__()
        self.concept_dim = concept_dim
        self.dim = dim
        self.tok_emb = nn.Embedding(vocab_size + 1, dim, padding_idx=PAD_ID)
        self.layers = nn.ModuleList(
            [_TransformerLayer(dim, n_heads) for _ in range(encoder_layers)]
        )
        self.norm = nn.LayerNorm(dim)
        self.to_concept = nn.Linear(dim, concept_dim)
        self.latent = BLTLatentTransformer(
            concept_dim=concept_dim,
            model_dim=concept_dim,
            n_layers=latent_layers,
            n_heads=n_heads,
            max_patches=MAX_TOKENS,
        )

    def forward_batch(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``ids`` [B, T] right-padded, ``mask`` [B, T] True on real tokens."""
        B = ids.shape[0]
        if ids.shape[1] == 0:
            return torch.zeros(B, self.concept_dim, device=ids.device)
        x = self.tok_emb(ids)
        for layer in self.layers:
            x = layer(x, is_causal=True)
        patch = self.to_concept(self.norm(x))
        out = self.latent.forward_batch(patch)
        # Same pooling as BLTSentenceEncoder.forward_batch.
        m = mask.unsqueeze(-1).to(out.dtype)
        counts = mask.sum(dim=1)
        mean = (out * m).sum(dim=1) / counts.clamp_min(1).unsqueeze(-1).to(out.dtype)
        last = out[torch.arange(B, device=ids.device), (counts - 1).clamp_min(0)]
        concept = 0.5 * (last + mean)
        return concept * (counts > 0).unsqueeze(-1).to(out.dtype)


class BPEConceptLoader:
    kind = "bpe"

    def __init__(
        self,
        bpe_model: str,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        pooler_path: Optional[str] = None,
        concept_dim: int = 1024,
        encoder_dim: int = 256,
        encoder_layers: int = 1,
        latent_layers: int = 4,
        encoder_heads: int = 8,
        verbose: bool = True,
    ):
        import sentencepiece as spm

        self.device = device
        self.bpe_model = bpe_model
        self.sp = spm.SentencePieceProcessor(model_file=bpe_model)
        self.dim = concept_dim
        self.encoder = BPESentenceEncoder(
            vocab_size=self.sp.get_piece_size(),
            dim=encoder_dim,
            concept_dim=concept_dim,
            encoder_layers=encoder_layers,
            latent_layers=latent_layers,
            n_heads=encoder_heads,
        ).to(device)
        self.encoder.eval()
        self.pooler = self.encoder
        if verbose:
            total = sum(p.numel() for p in self.encoder.parameters())
            print(f"[BPEConceptLoader] trainable encoder parameters: {total:,}")
        if pooler_path and os.path.exists(pooler_path):
            self.load_pooler(pooler_path)
            print(f"[BPEConceptLoader] Loaded encoder from {pooler_path}")

    # -- the BLTLoader-compatible surface --------------------------------- #

    def tokenize(self, text: str) -> list:
        return [i + 1 for i in self.sp.encode(text)][:MAX_TOKENS]

    def compute_patch_specs(self, token_lists, threshold=None, **_):
        # No patching: every BPE token is its own unit.
        return [None] * len(token_lists)

    def _pad(self, token_lists):
        T = max((len(t) for t in token_lists), default=0)
        ids = torch.full((len(token_lists), T), PAD_ID, dtype=torch.long)
        for i, t in enumerate(token_lists):
            if t:
                ids[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        ids = ids.to(self.device)
        return ids, ids != PAD_ID

    def encode_tokens_differentiable(self, token_lists, threshold=None, patch_specs=None):
        if not token_lists:
            return torch.zeros(0, self.dim, device=self.device)
        ids, mask = self._pad(token_lists)
        return self.encoder.forward_batch(ids, mask)

    @torch.no_grad()
    def encode_sentences_batch(self, sentences, threshold=None, batch_size: int = 256):
        out = []
        for i in range(0, len(sentences), batch_size):
            toks = [self.tokenize(s) for s in sentences[i : i + batch_size]]
            out.extend(self.encode_tokens_differentiable(toks).unbind(0))
        return out

    def encode_sentences(self, sentences, threshold=None):
        embs = self.encode_sentences_batch(sentences)
        if not embs:
            return torch.empty(0, self.dim, device=self.device)
        return torch.stack(embs)

    def save_pooler(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "pooler_state_dict": self.encoder.state_dict(),
                "concept_dim": self.dim,
                "bpe_model": self.bpe_model,
                "format": "bpe_sentence_encoder_v1",
            },
            path,
        )

    def load_pooler(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if ckpt.get("format") != "bpe_sentence_encoder_v1":
            raise ValueError(f"{path} is not a BPE concept-encoder checkpoint")
        if ckpt.get("concept_dim") != self.dim:
            raise ValueError(
                f"{path} has concept_dim={ckpt.get('concept_dim')}, loader has {self.dim}"
            )
        self.encoder.load_state_dict(ckpt["pooler_state_dict"])
        self.encoder.to(self.device)
        self.encoder.eval()
        self.pooler = self.encoder


def make_concept_loader(
    encoder: str,
    *,
    device: str,
    pooler_path: Optional[str] = None,
    entropy_model: Optional[str] = None,
    bpe_model: Optional[str] = None,
    **kwargs,
):
    """``"blt"`` -> BLTLoader, ``"bpe"`` -> BPEConceptLoader."""
    if encoder == "blt":
        from blt_loader import BLTLoader

        if not entropy_model:
            raise ValueError("--encoder blt needs --entropy_model")
        return BLTLoader(
            entropy_model_path=entropy_model,
            device=device,
            pooler_path=pooler_path,
            **kwargs,
        )
    if encoder == "bpe":
        if not bpe_model or not os.path.exists(bpe_model):
            raise FileNotFoundError(
                f"--encoder bpe needs a trained SentencePiece model (--bpe_model); "
                f"got {bpe_model!r}"
            )
        bpe_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k in ("concept_dim", "encoder_dim", "encoder_layers", "latent_layers", "encoder_heads", "verbose")
        }
        return BPEConceptLoader(bpe_model, device=device, pooler_path=pooler_path, **bpe_kwargs)
    if encoder == "sonar":
        # Needs the apptainer image: sonar-space/fairseq2 are not project deps.
        from sonar_loader import SonarConceptAdapter

        return SonarConceptAdapter(device=device)
    raise ValueError(f"unknown encoder {encoder!r}; expected blt|bpe|sonar")
