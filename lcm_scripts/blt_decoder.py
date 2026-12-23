"""
BLT Decoder: reconstructs UTF-8 byte sequences from BLT sentence embeddings.

The BLT encoder (ByteEntropyModel + entropy-based patching) compresses a
sentence into a single concept vector. This decoder reverses that process using
a Transformer with cross-attention to the projected concept, autoregressively
generating byte tokens.

Training uses teacher-forced cross-entropy against the original byte sequence.

Posterior collapse. A strong autoregressive byte decoder can drive the
teacher-forced loss down while ignoring the concept entirely -- it becomes an
unconditional Marathi byte LM. The first published decoder did exactly that:
it "reconstructed" every sentence as unrelated generic Marathi, which capped
EN->MR translation at chrF++ ~9 regardless of the LCM. Two defences, both on
by default:

  * ``memory_slots``: the concept is expanded into K cross-attention memory
    slots instead of one, so the decoder has more to attend to than a single
    vector (the concept itself is unchanged -- still one vector for the LCM);
  * ``input_dropout``: a fraction of teacher-forced input bytes is replaced by
    a MASK token, so the byte prefix alone cannot predict the next byte and the
    decoder has to read the concept.

Collapse is measured, not assumed: every epoch reports held-out reconstruction
chrF++ and the "concept gap" -- the held-out loss with the true concept versus
with concepts shuffled across the batch. A gap near zero means the decoder is
not using the concept. See ``recon_eval.py``.
"""

import math
import os
import sys
from typing import Any, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "patching_scratch"))

from device_utils import report_device
from checkpoint_utils import ResumableLoader, TrainingCheckpointer
from plot_utils import TrainingHistory
from train_control import EpochBudget

from run_blt_patching import (
    VOCAB_SIZE,
    OFFSET,
    text_to_byte_tokens,
    byte_tokens_to_text,
)

PAD = 0
BOS = 1
EOT = 2
MASK = 3  # reserved special id (ids 0-3 are specials; bytes start at OFFSET=4)

# Target languages a bilingual decoder can be asked to generate. The language
# is a learned embedding added at every target position -- the analogue of
# SONAR's target-language token -- so one decoder renders a (language-agnostic)
# concept into whichever language is requested.
LANGS = {"eng": 0, "mar": 1}
DEFAULT_TARGET_LANG = "mar"


def lang_ids(lang, batch: int, device) -> Optional[torch.Tensor]:
    """``lang`` (name, id, or per-row tensor/list) -> LongTensor [batch]."""
    if lang is None:
        return None
    if isinstance(lang, torch.Tensor):
        return lang.to(device=device, dtype=torch.long).reshape(batch)
    if isinstance(lang, (list, tuple)):
        return torch.tensor(
            [LANGS[x] if isinstance(x, str) else int(x) for x in lang],
            dtype=torch.long,
            device=device,
        )
    idx = LANGS[lang] if isinstance(lang, str) else int(lang)
    return torch.full((batch,), idx, dtype=torch.long, device=device)


def apply_input_dropout(
    inp: torch.Tensor, p: float, generator: Optional[torch.Generator] = None
) -> torch.Tensor:
    """Replace a fraction ``p`` of teacher-forced input bytes with MASK.

    Position 0 (BOS) and padding are never masked. Returns a new tensor; the
    targets are untouched, so the decoder must still predict every real byte.
    """
    if p <= 0:
        return inp
    probs = torch.rand(inp.shape, device=inp.device, generator=generator)
    maskable = inp != PAD
    maskable[:, 0] = False
    return torch.where(maskable & (probs < p), torch.full_like(inp, MASK), inp)


class BLTDecoder(nn.Module):
    """Autoregressive byte-level decoder from BLT sentence embeddings.

    Architecture:
        embedding [embed_dim]
            -> Linear(embed_dim, dec_dim)   # project to decoder width
            -> unsqueeze as memory [B, 1, dec_dim]
            -> Transformer Decoder (cross-attention to memory)
            -> Linear(dec_dim, vocab_size)  # byte logits

    During inference, greedy decoding generates one byte token at a time
    until EOT or max_decode_len is reached.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        dec_dim: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        vocab_size: int = VOCAB_SIZE,
        max_decode_len: int = 512,
        dropout: float = 0.1,
        memory_slots: int = 1,
        n_langs: int = 0,
    ):
        super().__init__()
        if memory_slots < 1:
            raise ValueError("memory_slots must be >= 1")
        self.embed_dim = embed_dim
        self.dec_dim = dec_dim
        self.vocab_size = vocab_size
        self.max_decode_len = max_decode_len
        self.memory_slots = memory_slots
        # 0 = monolingual decoder (old checkpoints); >0 adds a target-language
        # embedding, see LANGS.
        self.n_langs = n_langs
        self.lang_emb = nn.Embedding(n_langs, dec_dim) if n_langs > 0 else None

        # With memory_slots=1 this is exactly the original projection, so old
        # checkpoints (which predate the option) load unchanged.
        self.embedding_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, dec_dim),
            nn.GELU(),
            nn.Linear(dec_dim, dec_dim * memory_slots),
        )
        if memory_slots > 1:
            # Distinguishes the slots, so they are not K copies of one key.
            self.slot_emb = nn.Parameter(torch.randn(memory_slots, dec_dim) * 0.02)

        self.tok_emb = nn.Embedding(vocab_size, dec_dim, padding_idx=PAD)
        self.pos_emb = nn.Embedding(max_decode_len, dec_dim)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=dec_dim,
            nhead=n_heads,
            dim_feedforward=dec_dim * 4,
            dropout=dropout,
            activation=F.gelu,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)
        self.output_norm = nn.LayerNorm(dec_dim)
        self.output_head = nn.Linear(dec_dim, vocab_size)

    def forward(
        self,
        embeddings: torch.Tensor,
        tgt_tokens: torch.Tensor,
        tgt_padding_mask: Optional[torch.Tensor] = None,
        lang=None,
    ) -> torch.Tensor:
        """Teacher-forced forward pass.

        Args:
            embeddings: [B, embed_dim] sentence embeddings from BLT encoder.
            tgt_tokens: [B, T] target byte token ids (BOS-prefixed).
            tgt_padding_mask: [B, T] True for padded positions. Only needed for
                LEFT-padded targets. With right padding it is redundant — the
                causal mask already stops a real position from attending to the
                padding that follows it — and passing it anyway is expensive:
                ``nn.MultiheadAttention`` then merges the two masks into a dense
                ``[B * n_heads, T, T]`` float tensor per layer and loses the
                fused attention kernel. Leave it None for right-padded batches.

        Returns:
            logits: [B, T, vocab_size]
        """
        B, T = tgt_tokens.shape
        device = tgt_tokens.device

        memory = self.memory(embeddings)  # [B, K, dec_dim]

        positions = torch.arange(T, device=device).unsqueeze(0)
        tgt = self.tok_emb(tgt_tokens) + self.pos_emb(positions)
        lvec = self._lang_vec(lang, B, device)
        if lvec is not None:
            tgt = tgt + lvec

        tgt_mask = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1
        )

        out = self.decoder(
            tgt,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_padding_mask,
        )

        logits = self.output_head(self.output_norm(out))
        return logits

    def _lang_vec(self, lang, batch: int, device) -> Optional[torch.Tensor]:
        """Target-language embedding [B, 1, dec_dim], or None if monolingual.

        A bilingual decoder asked for no language defaults to Marathi, the
        output language of every translation path in this repository.
        """
        if self.lang_emb is None:
            if lang is not None and lang != DEFAULT_TARGET_LANG:
                raise ValueError(
                    f"this decoder is monolingual (n_langs=0); cannot target {lang!r}"
                )
            return None
        ids = lang_ids(DEFAULT_TARGET_LANG if lang is None else lang, batch, device)
        return self.lang_emb(ids).unsqueeze(1)

    def memory(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Concept [B, embed_dim] -> cross-attention memory [B, K, dec_dim]."""
        mem = self.embedding_proj(embeddings).view(
            embeddings.shape[0], self.memory_slots, self.dec_dim
        )
        if self.memory_slots > 1:
            mem = mem + self.slot_emb
        return mem

    # -- incremental decoding ---------------------------------------------- #

    def _supports_incremental(self) -> bool:
        """Whether every layer has the shape the KV-cached path assumes.

        The fast path reaches into ``nn.TransformerDecoderLayer``'s own
        projections rather than reimplementing them, so it is valid only for
        the pre-norm, packed-qkv configuration this class builds. Anything else
        falls back to the reference implementation.
        """
        for layer in self.decoder.layers:
            if not getattr(layer, "norm_first", False):
                return False
            for attn in (layer.self_attn, layer.multihead_attn):
                if not getattr(attn, "_qkv_same_embed_dim", False):
                    return False
                if attn.in_proj_weight is None:
                    return False
        return True

    def _project_memory(self, memory: torch.Tensor):
        """Per-layer cross-attention K/V for the (fixed) memory, computed once.

        The memory is derived from the concept and never changes across
        decoding steps, so re-projecting it every step in every layer is
        pure waste.
        """
        cache = []
        B, S, _ = memory.shape
        for layer in self.decoder.layers:
            attn = layer.multihead_attn
            D = attn.embed_dim
            heads = attn.num_heads
            hd = D // heads
            wq, wk, wv = attn.in_proj_weight.split(D, dim=0)
            if attn.in_proj_bias is not None:
                _, bk, bv = attn.in_proj_bias.split(D, dim=0)
            else:
                bk = bv = None
            k = F.linear(memory, wk, bk).view(B, S, heads, hd).transpose(1, 2)
            v = F.linear(memory, wv, bv).view(B, S, heads, hd).transpose(1, 2)
            cache.append((wq, attn.in_proj_bias, k, v))
        return cache

    def _decode_step(self, x, step, self_kv, mem_kv):
        """One incremental decoder step over a single position.

        ``x``: [B, 1, dec_dim] embedded current token. ``self_kv`` holds the
        preallocated per-layer key/value caches; only row ``step`` is written
        each call. Returns [B, 1, dec_dim].

        This computes exactly what ``nn.TransformerDecoderLayer`` computes in
        eval mode (pre-norm; dropout is identity), reusing that layer's own
        parameters -- so existing checkpoints load and score identically.
        """
        for i, layer in enumerate(self.decoder.layers):
            attn = layer.self_attn
            D = attn.embed_dim
            heads = attn.num_heads
            hd = D // heads
            B = x.shape[0]

            # -- masked self-attention over the cached prefix --
            h = layer.norm1(x)
            qkv = F.linear(h, attn.in_proj_weight, attn.in_proj_bias)
            q, k, v = qkv.view(B, 1, 3, heads, hd).permute(2, 0, 3, 1, 4)
            k_cache, v_cache = self_kv[i]
            k_cache[:, :, step : step + 1] = k
            v_cache[:, :, step : step + 1] = v
            # Attending to exactly positions 0..step *is* the causal mask, so
            # no T x T mask has to be built or applied.
            a = F.scaled_dot_product_attention(
                q, k_cache[:, :, : step + 1], v_cache[:, :, : step + 1]
            )
            x = x + attn.out_proj(a.transpose(1, 2).reshape(B, 1, D))

            # -- cross-attention to the (precomputed) memory --
            h = layer.norm2(x)
            wq, bias, mk, mv = mem_kv[i]
            bq = bias.split(D, dim=0)[0] if bias is not None else None
            qc = F.linear(h, wq, bq).view(B, 1, heads, hd).transpose(1, 2)
            c = F.scaled_dot_product_attention(qc, mk, mv)
            x = x + layer.multihead_attn.out_proj(
                c.transpose(1, 2).reshape(B, 1, D)
            )

            # -- feed forward --
            h = layer.norm3(x)
            x = x + layer.linear2(layer.activation(layer.linear1(h)))

        if self.decoder.norm is not None:
            x = self.decoder.norm(x)
        return x

    @torch.inference_mode()
    def decode(
        self,
        embeddings: torch.Tensor,
        max_len: Optional[int] = None,
        temperature: float = 1.0,
        lang=None,
    ) -> List[str]:
        """Greedy autoregressive decoding from embeddings to text.

        Decoding is incremental: each step attends to a cached prefix and runs
        the stack over a single position. The previous implementation re-ran
        every layer over the whole prefix at each step, so emitting L bytes
        cost O(L^2) work -- ~33,000 token-forwards at the default 256-byte
        limit instead of 256 -- and it read the sampled token back to the host
        once per sequence per step, which is B device syncs per step.

        Args:
            embeddings: [B, embed_dim] sentence embeddings.
            max_len: maximum number of byte tokens to generate.
            temperature: softmax temperature (<= 1.0 selects greedy argmax).

        Returns:
            list of decoded strings.
        """
        max_len = max_len or self.max_decode_len
        # Never request positions beyond the position-embedding table.
        max_len = min(max_len, self.max_decode_len)
        B = embeddings.shape[0]
        device = embeddings.device
        if B == 0:
            return []

        memory = self.memory(embeddings)
        lvec = self._lang_vec(lang, B, device)
        if not self._supports_incremental():
            return self._decode_reference(
                memory, B, device, max_len, temperature, lvec
            )

        mem_kv = self._project_memory(memory)
        # The cache spans BOS plus every token that may be generated.
        cache_len = max_len + 1
        self_kv = []
        for layer in self.decoder.layers:
            attn = layer.self_attn
            heads = attn.num_heads
            hd = attn.embed_dim // heads
            shape = (B, heads, cache_len, hd)
            self_kv.append(
                (
                    torch.zeros(shape, device=device, dtype=memory.dtype),
                    torch.zeros(shape, device=device, dtype=memory.dtype),
                )
            )

        cur = torch.full((B, 1), BOS, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        emitted = torch.full((B, max_len), PAD, dtype=torch.long, device=device)

        for step in range(max_len):
            pos = torch.full((1, 1), step, dtype=torch.long, device=device)
            x = self.tok_emb(cur) + self.pos_emb(pos)
            if lvec is not None:
                x = x + lvec
            out = self._decode_step(x, step, self_kv, mem_kv)
            logits = self.output_head(self.output_norm(out[:, -1, :]))

            if temperature <= 0 or temperature == 1.0:
                nxt = logits.argmax(dim=-1)
            else:
                nxt = torch.multinomial(
                    F.softmax(logits / temperature, dim=-1), 1
                ).squeeze(-1)

            # Sequences that already hit EOT emit padding from here on. All of
            # this stays on the device; nothing is read back inside the loop.
            emitted[:, step] = torch.where(
                finished, torch.full_like(nxt, PAD), nxt
            )
            finished = finished | (nxt == EOT)
            cur = nxt.unsqueeze(1)

            # Checking the stop condition costs one sync, so it is amortised
            # over a few steps rather than paid every step.
            if step % 8 == 7 and bool(finished.all()):
                break

        return self._rows_to_text(emitted)

    @staticmethod
    def _rows_to_text(emitted: torch.Tensor) -> List[str]:
        """Trim each row at its first EOT/PAD and decode it, in one transfer."""
        rows = emitted.cpu().tolist()
        out = []
        for row in rows:
            seq = []
            for tok in row:
                if tok == EOT or tok == PAD:
                    break
                seq.append(tok)
            out.append(byte_tokens_to_text(seq))
        return out

    @torch.inference_mode()
    def _decode_reference(self, memory, B, device, max_len, temperature, lvec=None):
        """Full-prefix decoding: correct for any layer configuration, but O(L^2).

        Kept as the fallback for decoders whose layers do not match what the
        incremental path reaches into (see :meth:`_supports_incremental`).
        """
        cur_tokens = torch.full((B, 1), BOS, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        emitted = torch.full((B, max_len), PAD, dtype=torch.long, device=device)

        for step in range(max_len):
            T = cur_tokens.shape[1]
            positions = torch.arange(T, device=device).unsqueeze(0)
            tgt = self.tok_emb(cur_tokens) + self.pos_emb(positions)
            if lvec is not None:
                tgt = tgt + lvec
            tgt_mask = torch.triu(
                torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1
            )
            out = self.decoder(tgt, memory, tgt_mask=tgt_mask)
            logits = self.output_head(self.output_norm(out[:, -1, :]))

            if temperature <= 0 or temperature == 1.0:
                nxt = logits.argmax(dim=-1)
            else:
                nxt = torch.multinomial(
                    F.softmax(logits / temperature, dim=-1), 1
                ).squeeze(-1)

            emitted[:, step] = torch.where(finished, torch.full_like(nxt, PAD), nxt)
            finished = finished | (nxt == EOT)
            cur_tokens = torch.cat([cur_tokens, nxt.unsqueeze(1)], dim=1)

            if step % 8 == 7 and bool(finished.all()):
                break

        return self._rows_to_text(emitted)


def prepare_decoder_data(sentences: list[str], max_byte_len: int = 512):
    """Convert sentences to (byte_input, byte_target) pairs for decoder training.

    For each sentence:
      input  = [BOS] + byte_tokens            (teacher-forced input)
      target = byte_tokens + [EOT]             (what to predict)
    Both are padded to the same length within a batch.
    """
    inputs, targets = [], []
    for sent in sentences:
        tokens = text_to_byte_tokens(sent)[:max_byte_len]
        if len(tokens) == 0:
            continue
        inputs.append([BOS] + tokens)
        targets.append(tokens + [EOT])
    return inputs, targets


def collate_decoder_batch(batch):
    """Collate (embedding, input_tokens, target_tokens) tuples."""
    embs, inputs, targets = zip(*batch)
    B = len(embs)
    max_len = max(len(t) for t in inputs)
    emb_tensor = torch.stack(embs)
    inp_tensor = torch.full((B, max_len), PAD, dtype=torch.long)
    tgt_tensor = torch.full((B, max_len), -100, dtype=torch.long)  # -100 = ignore
    pad_mask = torch.ones((B, max_len), dtype=torch.bool)
    for i in range(B):
        L = len(inputs[i])
        inp_tensor[i, :L] = torch.tensor(inputs[i], dtype=torch.long)
        tgt_tensor[i, :L] = torch.tensor(targets[i], dtype=torch.long)
        pad_mask[i, :L] = False
    return emb_tensor, inp_tensor, tgt_tensor, pad_mask


class DecoderDataset(torch.utils.data.Dataset):
    def __init__(self, embeddings: list[torch.Tensor], input_seqs, target_seqs):
        assert len(embeddings) == len(input_seqs) == len(target_seqs)
        self.embeddings = embeddings
        self.input_seqs = input_seqs
        self.target_seqs = target_seqs

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, idx):
        return self.embeddings[idx], self.input_seqs[idx], self.target_seqs[idx]


class SentenceReconDataset(torch.utils.data.Dataset):
    """Holds byte tokens + teacher-forced byte (input, target) pairs.

    Concepts are (re)encoded on the fly during training so the pooler stays in
    the autograd graph; we therefore keep the sentence's byte tokens, not a
    frozen embedding, alongside the byte-token supervision.

    Patch boundaries depend only on the (fixed) text and the frozen entropy
    model, so they are computed once by :meth:`attach_patch_specs` and carried
    through the loader instead of being recomputed every epoch.
    """

    def __init__(self, sentences: list[str], max_byte_len: int = 512, tokenize=None):
        # ``tokenize`` is the ENCODER's tokenizer (bytes for BLT, BPE ids for
        # the BPE twin); the decoder always predicts bytes.
        tokenize = tokenize or text_to_byte_tokens
        self.items = []
        for sent in sentences:
            dec = text_to_byte_tokens(sent)[:max_byte_len]
            if len(dec) == 0:
                continue
            enc = tokenize(sent)[:max_byte_len]
            self.items.append((enc, [BOS] + dec, dec + [EOT]))
        self.patch_specs: Optional[list] = None

    @property
    def token_lists(self) -> list[list[int]]:
        return [tokens for tokens, _, _ in self.items]

    def attach_patch_specs(self, specs: list):
        """Cache one ``(boundaries, patch_lengths)`` pair per retained sentence."""
        if len(specs) != len(self.items):
            raise ValueError(
                f"expected {len(self.items)} patch specs, got {len(specs)}"
            )
        self.patch_specs = specs

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        tokens, inp, tgt = self.items[idx]
        spec = self.patch_specs[idx] if self.patch_specs is not None else None
        return tokens, inp, tgt, spec


def collate_sentences(batch):
    """Collate (byte_tokens, input_tokens, target_tokens, patch_spec) tuples.

    Returns the byte-token lists and their cached patch specs (for batched
    on-the-fly encoding) plus padded input / target tensors and a padding mask.
    """
    token_lists, inputs, targets, specs = zip(*batch)
    B = len(token_lists)
    max_len = max(len(t) for t in inputs)
    inp_tensor = torch.full((B, max_len), PAD, dtype=torch.long)
    tgt_tensor = torch.full((B, max_len), -100, dtype=torch.long)  # -100 = ignore
    pad_mask = torch.ones((B, max_len), dtype=torch.bool)
    for i in range(B):
        L = len(inputs[i])
        inp_tensor[i, :L] = torch.tensor(inputs[i], dtype=torch.long)
        tgt_tensor[i, :L] = torch.tensor(targets[i], dtype=torch.long)
        pad_mask[i, :L] = False
    return list(token_lists), inp_tensor, tgt_tensor, pad_mask, list(specs)


class ParallelConceptDataset(torch.utils.data.Dataset):
    """English/Marathi pairs for bilingual concept-space training.

    Each item carries, for both sides, the encoder's tokens and the decoder's
    teacher-forced byte (input, target) pair. Patch specs (BLT only) are
    attached once for the source and target encoder tokens.
    """

    def __init__(self, pairs, tokenize, max_byte_len: int = 512):
        self.items = []
        for src, tgt in pairs:
            ds = text_to_byte_tokens(src)[:max_byte_len]
            dt = text_to_byte_tokens(tgt)[:max_byte_len]
            if not ds or not dt:
                continue
            # Encoder tokens are capped like the decoder's bytes; a BPE
            # sequence is never longer than its byte sequence, so for the BPE
            # twin this only ever trims what the bytes would have trimmed.
            es, et = tokenize(src)[:max_byte_len], tokenize(tgt)[:max_byte_len]
            self.items.append(
                (es, et, [BOS] + ds, ds + [EOT], [BOS] + dt, dt + [EOT])
            )
        self.src_specs: Optional[list] = None
        self.tgt_specs: Optional[list] = None

    @property
    def src_tokens(self):
        return [it[0] for it in self.items]

    @property
    def tgt_tokens(self):
        return [it[1] for it in self.items]

    def attach_patch_specs(self, src_specs, tgt_specs):
        if len(src_specs) != len(self.items) or len(tgt_specs) != len(self.items):
            raise ValueError("patch spec count does not match dataset size")
        self.src_specs, self.tgt_specs = src_specs, tgt_specs

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        es, et, si, st, ti, tt = self.items[idx]
        return (
            es, et, si, st, ti, tt,
            self.src_specs[idx] if self.src_specs is not None else None,
            self.tgt_specs[idx] if self.tgt_specs is not None else None,
        )


def _pad_pairs(inputs, targets):
    B = len(inputs)
    T = max(len(t) for t in inputs)
    inp = torch.full((B, T), PAD, dtype=torch.long)
    tgt = torch.full((B, T), -100, dtype=torch.long)
    for i in range(B):
        L = len(inputs[i])
        inp[i, :L] = torch.tensor(inputs[i], dtype=torch.long)
        tgt[i, :L] = torch.tensor(targets[i], dtype=torch.long)
    return inp, tgt


def collate_parallel(batch):
    es, et, si, st, ti, tt, sspec, tspec = zip(*batch)
    src_inp, src_tgt = _pad_pairs(si, st)
    tgt_inp, tgt_tgt = _pad_pairs(ti, tt)
    return list(es), list(et), src_inp, src_tgt, tgt_inp, tgt_tgt, list(sspec), list(tspec)


def _ce(decoder, logits, tgt):
    return F.cross_entropy(
        logits.reshape(-1, decoder.vocab_size), tgt.reshape(-1), ignore_index=-100
    )


def train_decoder(
    decoder: BLTDecoder,
    blt_loader,
    sentences: list[str],
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 3e-4,
    max_byte_len: int = 512,
    device: str = "cuda",
    log_every: int = 50,
    save_path: str = "lcm_models/blt_decoder.pth",
    train_pooler: bool = True,
    pooler_save_path: str = "lcm_models/blt_pooler.pth",
    threshold: float = 1.335,
    resume: str = "auto",
    fingerprint: Optional[str] = None,
    save_interval_steps: int = 200,
    save_interval_seconds: float = 0.0,
    max_checkpoints: int = 5,
    seed: int = 42,
    amp: bool = False,
    plot_dir: Optional[str] = None,
    plot_formats: Sequence[str] = ("png",),
    budget: Optional[EpochBudget] = None,
    recorder: Any = None,
    input_dropout: float = 0.0,
    val_sentences: Optional[Sequence[str]] = None,
    val_decode: int = 200,
    pairs: Optional[Sequence[tuple]] = None,
    val_pairs: Optional[Sequence[tuple]] = None,
    src_lang: str = "eng",
    tgt_lang: str = "mar",
    w_src_recon: float = 1.0,
    w_translate: float = 1.0,
    w_align: float = 1.0,
    align_temperature: float = 0.05,
):
    """Jointly train the cross-attention pooler and the byte decoder.

    **Bilingual mode** (``pairs`` given, the default from the CLI). Each batch
    of (English, Marathi) pairs is encoded on both sides and trained with

      * target reconstruction  CE(dec(z_mr, lang=mar), mr)
      * source reconstruction  w_src_recon * CE(dec(z_en, lang=eng), en)
      * translation            w_translate * CE(dec(z_en, lang=mar), mr)
      * alignment              w_align * InfoNCE(z_en, z_mr)

    -- the SONAR recipe (auto-encoding + translation + embedding alignment),
    on raw bytes. The first concept space was trained on Marathi alone, so an
    English sentence landed in a region of concept space the decoder had never
    seen and the LCM had no shared space to translate in. Checkpoints are then
    selected by the mean of held-out Marathi reconstruction chrF++ and
    held-out English->Marathi cross-lingual chrF++ (``val_pairs``).

    **Monolingual mode** (``sentences`` only) is the original Marathi-only
    autoencoder, kept for the next-sentence LCM variant and old configs.

    ``input_dropout`` masks that fraction of teacher-forced input bytes (see
    :func:`apply_input_dropout`). With ``val_sentences``, every epoch runs the
    held-out reconstruction check from ``recon_eval`` and the best checkpoint
    is chosen by held-out reconstruction chrF++ rather than by training loss
    -- training loss is exactly the number that hid the collapse.

    This is a BLT-style local autoencoder objective: the concept vector must be
    sufficient to reconstruct the original bytes. The byte backbone (and the
    entropy boundaries) stay FROZEN; gradients flow only into the pooler and the
    decoder, so patch boundaries never drift during training.

    Concepts are re-encoded every step via ``encode_sentences_differentiable``
    so the pooler remains in the autograd graph. When ``train_pooler`` is False
    the pooler is frozen and only the decoder learns (original behavior).
    """
    import time

    # Imported here: recon_eval imports this module's token constants.
    from recon_eval import evaluate_reconstruction, format_report, safe_print

    amp_device = "cuda" if str(device).startswith("cuda") else "cpu"
    if amp and amp_device != "cuda":
        print("  [amp] no CUDA device; running in fp32")
        amp = False

    # A teacher-forced sequence is [BOS] + up to max_byte_len bytes, so it must
    # fit within the decoder's position-embedding table.
    max_byte_len = min(max_byte_len, decoder.max_decode_len - 1)
    from concept_losses import info_nce

    bilingual = pairs is not None
    tokenize = getattr(blt_loader, "tokenize", text_to_byte_tokens)
    if bilingual and decoder.n_langs < 2:
        raise ValueError("bilingual training needs a decoder built with n_langs >= 2")
    # Patch boundaries come from the FROZEN entropy model and fixed text, so
    # they are identical on every epoch and every step. Computing them once here
    # takes the entropy model out of the training loop entirely.
    t0 = time.time()
    if bilingual:
        dataset = ParallelConceptDataset(pairs, tokenize, max_byte_len=max_byte_len)
        print(f"Precomputing patch boundaries for {len(dataset)} pairs (both sides)...")
        dataset.attach_patch_specs(
            blt_loader.compute_patch_specs(dataset.src_tokens, threshold=threshold),
            blt_loader.compute_patch_specs(dataset.tgt_tokens, threshold=threshold),
        )
        collate = collate_parallel
    else:
        dataset = SentenceReconDataset(
            sentences, max_byte_len=max_byte_len, tokenize=tokenize
        )
        print(f"Precomputing patch boundaries for {len(dataset)} sentences...")
        dataset.attach_patch_specs(
            blt_loader.compute_patch_specs(dataset.token_lists, threshold=threshold)
        )
        collate = collate_sentences
    print(f"  done in {time.time() - t0:.1f}s")

    loader = ResumableLoader(
        dataset,
        batch_size=batch_size,
        seed=seed,
        shuffle=True,
        collate_fn=collate,
    )
    print(
        f"Training on {len(dataset)} {'pairs' if bilingual else 'sentences'} "
        f"(pooler {'ON' if train_pooler else 'frozen'})"
    )
    if bilingual and val_pairs:
        val_sentences = [t for _, t in val_pairs]

    decoder = decoder.to(device)

    # Parameter groups: decoder always; pooler only if train_pooler.
    params = list(decoder.parameters())
    if train_pooler:
        blt_loader.pooler.to(device)
        blt_loader.pooler.train()
        for p in blt_loader.pooler.parameters():
            p.requires_grad_(True)
        params += list(blt_loader.pooler.parameters())
    else:
        blt_loader.pooler.eval()
        for p in blt_loader.pooler.parameters():
            p.requires_grad_(False)

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total_steps = epochs * max(len(loader), 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(total_steps, 1)
    )

    # The pooler is trained jointly with the decoder, so both — plus the
    # scheduler, whose cosine position depends on total steps taken — have to be
    # checkpointed together for a resumed run to continue the same trajectory.
    trainable = nn.ModuleDict({"decoder": decoder, "pooler": blt_loader.pooler})
    ckpt_dir = os.path.dirname(save_path) or "lcm_models"
    ckpt = TrainingCheckpointer(
        ckpt_dir,
        prefix=os.path.splitext(os.path.basename(save_path))[0],
        fingerprint=fingerprint,
        max_keep=max_checkpoints,
        save_interval_steps=save_interval_steps,
        save_interval_seconds=save_interval_seconds,
    )
    rp = ckpt.restore(
        ckpt.load(resume, map_location=device), trainable, optimizer, scheduler
    )
    history = TrainingHistory(
        plot_dir,
        run_name=os.path.splitext(os.path.basename(save_path))[0] or "blt_decoder",
        title="BLT byte decoder"
        + (" + pooler" if train_pooler else " (pooler frozen)"),
        fingerprint=fingerprint,
        resume=resume != "never",
        formats=plot_formats,
        loss_label="Byte cross-entropy",
    )

    # "best_loss" is the selection score (lower is better): the training loss,
    # or the negated held-out chrF++ when validation sentences are given.
    best_loss = rp.best_score if rp.best_score is not None else float("inf")
    last_val = best_val = None
    global_step = rp.global_step
    if rp.resumed:
        print(
            f"  [resume] continuing at epoch {rp.start_epoch + 1}/{epochs}, "
            f"batch {rp.start_batch} (best loss so far {best_loss:.4f})"
        )

    if budget is None:
        budget = EpochBudget(epochs, label="byte cross-entropy")
    # Seeded here rather than at construction: the history only exists inside
    # this function, and a resumed run must not restart its patience window.
    budget.seed_from_history(history)

    for epoch in budget.epochs_from(rp.start_epoch):
        decoder.train()
        if train_pooler:
            blt_loader.pooler.train()
        total_loss = 0.0
        n_batches = 0
        start = time.time()

        skip = rp.batches_to_skip(epoch)
        for step, batch in loader.epoch(epoch, skip=skip):
            # Re-encode concepts in-graph so the pooler receives gradients, as a
            # single batched forward. Boundaries were precomputed above, so the
            # frozen entropy model never runs here.
            # bf16 needs no GradScaler, and cross_entropy is autocast-promoted
            # back to fp32, so the loss stays numerically well behaved.
            # No tgt_padding_mask anywhere: inputs are right-padded and the
            # decoder's mask is causal, so real positions never see padding and
            # padded positions are excluded from the loss by ignore_index.
            if bilingual:
                (es, et, s_inp, s_tgt, t_inp, t_tgt, sspec, tspec) = batch
                s_inp, s_tgt = s_inp.to(device), s_tgt.to(device)
                t_inp, t_tgt = t_inp.to(device), t_tgt.to(device)
                B = len(es)
                with torch.autocast(
                    device_type=amp_device, dtype=torch.bfloat16, enabled=amp
                ):
                    # One encoder forward over both languages.
                    z = blt_loader.encode_tokens_differentiable(
                        es + et, threshold=threshold, patch_specs=sspec + tspec
                    )
                    z_src, z_tgt = z[:B], z[B:]
                    t_in = apply_input_dropout(t_inp, input_dropout)
                    loss = _ce(decoder, decoder(z_tgt, t_in, lang=tgt_lang), t_tgt)
                    if w_src_recon > 0:
                        s_in = apply_input_dropout(s_inp, input_dropout)
                        loss = loss + w_src_recon * _ce(
                            decoder, decoder(z_src, s_in, lang=src_lang), s_tgt
                        )
                    if w_translate > 0:
                        loss = loss + w_translate * _ce(
                            decoder, decoder(z_src, t_in, lang=tgt_lang), t_tgt
                        )
                if w_align > 0:
                    loss = loss + w_align * info_nce(
                        z_src.float(), z_tgt.float(), align_temperature
                    )
            else:
                batch_tokens, inp, tgt, _pad_mask, specs = batch
                inp = inp.to(device, non_blocking=True)
                tgt = tgt.to(device, non_blocking=True)
                with torch.autocast(
                    device_type=amp_device, dtype=torch.bfloat16, enabled=amp
                ):
                    emb = blt_loader.encode_tokens_differentiable(
                        batch_tokens, threshold=threshold, patch_specs=specs
                    )  # [B, dim]
                    logits = decoder(
                        emb,
                        apply_input_dropout(inp, input_dropout),
                        lang=tgt_lang if decoder.n_langs else None,
                    )
                    loss = _ce(decoder, logits, tgt)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()

            step_loss = loss.item()
            total_loss += step_loss
            n_batches += 1
            global_step += 1

            # Sampled on the same cadence as the console log, so the step-loss
            # and LR-schedule panels line up with what the run printed.
            if global_step % max(log_every, 1) == 0:
                history.log_step(
                    global_step, step_loss, lr=scheduler.get_last_lr()[0]
                )

            ckpt.maybe_save(
                trainable,
                optimizer,
                scheduler,
                epoch=epoch,
                batch_in_epoch=step,
                global_step=global_step,
                best_score=best_loss,
            )

            if (step + 1) % log_every == 0:
                avg = total_loss / n_batches
                print(
                    f"  Epoch {epoch + 1}/{epochs} | Step {step + 1}/{len(loader)} | "
                    f"Loss: {avg:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}"
                )

        elapsed = time.time() - start
        avg_loss = total_loss / max(n_batches, 1)
        print(
            f"  Epoch {budget.describe(epoch)} DONE | "
            f"Avg Loss: {avg_loss:.4f} | Time: {elapsed:.1f}s"
        )
        budget.observe(epoch, avg_loss)

        val = None
        if val_sentences:
            val = evaluate_reconstruction(
                decoder,
                blt_loader,
                val_sentences,
                threshold=threshold,
                batch_size=max(batch_size, 32),
                max_byte_len=max_byte_len,
                n_decode=val_decode,
                device=device,
                lang=tgt_lang if decoder.n_langs else None,
            )
            safe_print(format_report(val, prefix=f"  [recon e{epoch + 1}]"))
            if bilingual and val_pairs:
                from recon_eval import evaluate_crosslingual

                xl = evaluate_crosslingual(
                    decoder,
                    blt_loader,
                    [s for s, _ in val_pairs],
                    [t for _, t in val_pairs],
                    tgt_lang=tgt_lang,
                    threshold=threshold,
                    batch_size=max(batch_size, 32),
                    max_byte_len=max_byte_len,
                    n_decode=val_decode,
                    device=device,
                )
                val["xling_chrF++"] = xl["xling_chrF++"]
                val["retrieval_acc"] = xl["retrieval_acc"]
                safe_print(
                    f"  [xling e{epoch + 1}] EN->MR direct chrF++ "
                    f"{xl['xling_chrF++']:.2f} | retrieval@{xl['retrieval_batch']} "
                    f"{xl['retrieval_acc']:.1%}"
                )
                for smp in xl["samples"][:3]:
                    safe_print(f"  [xling e{epoch + 1}]   ref: {smp['reference'][:100]}")
                    safe_print(f"  [xling e{epoch + 1}]   hyp: {smp['hypothesis'][:100]}")
            last_val = val

        # Teacher-forced cross-entropy over bytes. With input dropout this is
        # the loss on MASKED inputs, so it is not comparable across dropout
        # settings; the held-out numbers below are (they use clean inputs).
        history.log_epoch(
            epoch + 1,
            avg_loss,
            val_loss=val["val_ce"] if val else None,
            seconds=elapsed,
            lr=scheduler.get_last_lr()[0],
            byte_perplexity=math.exp(min(avg_loss, 20.0)),
            **(
                {
                    "recon_chrf": val["recon_chrF++"],
                    "recon_bleu": val["recon_BLEU"],
                    "shuffled_ce": val["shuffled_ce"],
                    "concept_gap": val["concept_gap"],
                    **(
                        {
                            "xling_chrf": val["xling_chrF++"],
                            "retrieval_acc": val["retrieval_acc"],
                        }
                        if "xling_chrF++" in val
                        else {}
                    ),
                }
                if val
                else {}
            ),
        )
        # Lower is better for the stored score. Selecting on held-out chrF++
        # (negated) when there is a validation set; training loss otherwise.
        # Bilingual: the mean of Marathi reconstruction and EN->MR direct
        # chrF++, since the LCM's predicted concepts must both be decodable
        # (reconstruction) and live in the shared space (cross-lingual).
        if val and "xling_chrF++" in val:
            epoch_score = -0.5 * (val["recon_chrF++"] + val["xling_chrF++"])
        else:
            epoch_score = -val["recon_chrF++"] if val else avg_loss
        # End-of-epoch snapshot goes into the rolling `_last` checkpoint only.
        # No per-epoch `_epoch{N}` files: the run keeps exactly two checkpoints,
        # `_last` (the resume target) and `_best`.
        ckpt.save(
            trainable,
            optimizer,
            scheduler,
            epoch=epoch,
            batch_in_epoch=0,
            epoch_completed=True,
            global_step=global_step,
            best_score=best_loss,
        )
        print(f"  [checkpoint] epoch {epoch + 1} -> {ckpt.last_path}", flush=True)

        if epoch_score < best_loss:
            best_loss = epoch_score
            best_val = last_val
            if save_path:
                # `save_path` keeps the standalone decoder format that
                # `load_decoder` and every eval script expect; the resumable
                # state lives alongside it under the same prefix.
                os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
                torch.save(
                    {
                        "model_state_dict": decoder.state_dict(),
                        "pooler_state_dict": blt_loader.pooler.state_dict(),
                        "config": {
                            "embed_dim": decoder.embed_dim,
                            "dec_dim": decoder.dec_dim,
                            "n_layers": len(decoder.decoder.layers),
                            "n_heads": decoder.decoder.layers[0].self_attn.num_heads,
                            "vocab_size": decoder.vocab_size,
                            "max_decode_len": decoder.max_decode_len,
                            "memory_slots": decoder.memory_slots,
                            "n_langs": decoder.n_langs,
                        },
                    },
                    save_path,
                )
                print(f"  Saved best decoder to {save_path}")
            # Persist the learned pooler as a sidecar so BLTLoader (used by
            # train_lcm_blt / eval) can pick up the improved concept space.
            if train_pooler and pooler_save_path:
                blt_loader.save_pooler(pooler_save_path)
                print(f"  Saved learned pooler to {pooler_save_path}")

    print(budget.summary())
    figures = history.plot()
    if recorder is not None:
        recorder.add_source(*figures, history.json_path)
        recorder.add_metrics(
            best_byte_cross_entropy=budget.best,
            best_epoch=budget.best_epoch,
            epochs_run=budget.observed,
            byte_perplexity=(
                math.exp(min(budget.best, 20.0)) if budget.best is not None else None
            ),
            **(
                {
                    "val_recon_chrF++": best_val["recon_chrF++"],
                    "val_recon_BLEU": best_val["recon_BLEU"],
                    "val_recon_exact": best_val["recon_exact"],
                    "val_ce": best_val["val_ce"],
                    "val_shuffled_ce": best_val["shuffled_ce"],
                    "val_concept_gap": best_val["concept_gap"],
                    **(
                        {
                            "val_xling_chrF++": best_val["xling_chrF++"],
                            "val_retrieval_acc": best_val["retrieval_acc"],
                        }
                        if "xling_chrF++" in best_val
                        else {}
                    ),
                }
                if best_val
                else {}
            ),
        )
        recorder.add_info(
            sentences=len(dataset),
            bilingual=bilingual,
            encoder=getattr(blt_loader, "kind", "blt"),
            w_src_recon=w_src_recon if bilingual else None,
            w_translate=w_translate if bilingual else None,
            w_align=w_align if bilingual else None,
            train_pooler=train_pooler,
            threshold=threshold,
            input_dropout=input_dropout,
            memory_slots=decoder.memory_slots,
            val_sentences=len(val_sentences) if val_sentences else 0,
            selection=(
                "mean(val_recon_chrF++, val_xling_chrF++)"
                if bilingual and val_pairs
                else ("val_recon_chrF++" if val_sentences else "train_loss")
            ),
            decoder_parameters=sum(p.numel() for p in decoder.parameters()),
            **budget.as_dict(),
        )
        recorder.publish()

    blt_loader.pooler.eval()
    return decoder


def load_decoder(checkpoint_path: str, device: str = "cpu") -> BLTDecoder:
    """Load a trained BLTDecoder from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    decoder = BLTDecoder(
        embed_dim=cfg.get("embed_dim", 256),
        dec_dim=cfg.get("dec_dim", 512),
        n_layers=cfg.get("n_layers", 6),
        n_heads=cfg.get("n_heads", 8),
        vocab_size=cfg.get("vocab_size", VOCAB_SIZE),
        max_decode_len=cfg.get("max_decode_len", 512),
        # Checkpoints from before the option have one slot.
        memory_slots=cfg.get("memory_slots", 1),
        n_langs=cfg.get("n_langs", 0),
    ).to(device)
    decoder.load_state_dict(ckpt["model_state_dict"])
    decoder.eval()
    return decoder


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train BLT byte-level decoder")
    parser.add_argument(
        "--entropy_model",
        type=str,
        default="patching_scratch/entropy_model_marathi.pt",
    )
    parser.add_argument(
        "--num_sentences",
        type=int,
        default=10000,
        help="Training pairs (bilingual) or sentences (--mode marathi), taken "
        "from the start of the leakage-free training pool of "
        "bhashasetu_utils.split_bhashasetu_pairs -- never from its dev/test sets.",
    )
    parser.add_argument(
        "--mode",
        choices=["bilingual", "marathi"],
        default="bilingual",
        help="bilingual (default): shared English/Marathi concept space trained "
        "with reconstruction + translation + InfoNCE alignment. marathi: the "
        "original Marathi-only autoencoder (next-sentence LCM variant).",
    )
    parser.add_argument(
        "--encoder",
        choices=["blt", "bpe"],
        default="blt",
        help="blt: entropy-patched bytes (the method). bpe: the controlled BPE "
        "twin -- same stack and training, SentencePiece tokens in.",
    )
    parser.add_argument("--bpe_model", default="lcm_models/bpe_twin/spm.model")
    parser.add_argument("--bpe_vocab_size", type=int, default=16000)
    parser.add_argument("--src_col", default="english")
    parser.add_argument("--tgt_col", default="marathi")
    parser.add_argument("--w_src_recon", type=float, default=1.0)
    parser.add_argument("--w_translate", type=float, default=1.0)
    parser.add_argument("--w_align", type=float, default=1.0)
    parser.add_argument("--align_temperature", type=float, default=0.05)
    parser.add_argument(
        "--data_seed",
        type=int,
        default=42,
        help="Corpus split seed. Must equal train_lcm_blt_mt.py's --data_seed so "
        "the concept space never trains on the MT test set.",
    )
    parser.add_argument("--test_examples", type=int, default=None, help="Official test rows to use (default: all 3,000).")
    parser.add_argument("--dev_examples", type=int, default=None, help="Official validation rows to use (default: all 2,000).")
    parser.add_argument(
        "--val_sentences",
        type=int,
        default=1000,
        help="Held-out dev pairs/sentences (from the split's dev set, disjoint "
        "from training and from the test set) for the per-epoch reconstruction "
        "and cross-lingual checks. 0 disables them and falls back to selecting "
        "the checkpoint by training loss -- not recommended, that is what hid "
        "the collapse of the first decoder.",
    )
    parser.add_argument(
        "--val_decode",
        type=int,
        default=200,
        help="How many held-out sentences to greedily decode each epoch for "
        "reconstruction chrF++ (the teacher-forced losses use all of them).",
    )
    parser.add_argument(
        "--memory_slots",
        type=int,
        default=8,
        help="Cross-attention memory slots the concept is expanded into. 1 "
        "reproduces the original (collapsed) decoder.",
    )
    parser.add_argument(
        "--input_dropout",
        type=float,
        default=0.3,
        help="Fraction of teacher-forced input bytes replaced by MASK during "
        "training, so the decoder must read the concept. 0 reproduces the "
        "original (collapsed) decoder.",
    )
    parser.add_argument(
        "--min_recon_chrf",
        type=float,
        default=50.0,
        help="Exit non-zero if final held-out reconstruction chrF++ is below "
        "this, so a pipeline does not go on to train the LCM on a decoder "
        "that cannot reproduce its own inputs. 0 disables the gate.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dec_dim", type=int, default=512)
    parser.add_argument(
        "--n_layers",
        type=int,
        default=4,
        help="Decoder depth. Smaller is deliberate: a deep decoder can model "
        "Marathi bytes on its own and learn to ignore the concept.",
    )
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--max_byte_len", type=int, default=512)
    parser.add_argument("--save_path", type=str, default="lcm_models/blt_decoder.pth")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--fraction", type=float, default=0.25, help="Fraction of BhashaSetu to use"
    )
    parser.add_argument(
        "--no_train_pooler",
        action="store_true",
        help="Freeze the cross-attention pooler and train only the decoder",
    )
    parser.add_argument(
        "--pooler_save_path",
        type=str,
        default="lcm_models/blt_pooler.pth",
        help="Where to save the learned pooler sidecar (loaded by BLTLoader)",
    )
    parser.add_argument("--threshold", type=float, default=1.335)
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Run the forward/backward in bfloat16 autocast on CUDA. Roughly "
        "halves step time on Ampere and newer at a small numerical cost; the "
        "loss itself is still accumulated in fp32.",
    )
    parser.add_argument(
        "--encoder_dim", type=int, default=256, help="Local encoder byte width"
    )
    parser.add_argument("--encoder_layers", type=int, default=1)
    parser.add_argument("--latent_layers", type=int, default=4)
    parser.add_argument("--encoder_heads", type=int, default=8)
    parser.add_argument(
        "--encoder_window",
        type=int,
        default=512,
        help="Local block-causal attention window in bytes (BLT §3.2)",
    )
    parser.add_argument(
        "--hash_vocab_size",
        type=int,
        default=None,
        help="Hash n-gram table size per n. Memory is "
        "len(ngram_sizes) * hash_vocab_size * encoder_dim * 4 bytes, and AdamW "
        "quadruples it. The paper uses 500000 over n=3..8, which is ~11.4 GiB "
        "of optimizer-committed memory at encoder_dim 256 and will OOM a 16 GiB "
        "GPU. Default is 100000.",
    )
    parser.add_argument(
        "--ngram_sizes",
        type=int,
        nargs="+",
        default=None,
        help="Byte n-gram sizes for hash embeddings (default 3 4 5; the paper "
        "uses 3 4 5 6 7 8).",
    )
    parser.add_argument(
        "--no_hash_ngrams",
        action="store_true",
        help="Disable hash n-gram embeddings entirely (BLT Table 8 ablation). "
        "Removes their memory cost at a real quality cost.",
    )
    parser.add_argument(
        "--concept_dim",
        type=int,
        default=1024,
        help="Concept dimension (default 1024, matching SONAR / the LCM). The "
        "pooler learns to project pooled byte features to this dimension.",
    )
    from checkpoint_utils import (
        DEFAULT_FINGERPRINT_IGNORE,
        add_resume_args,
        config_fingerprint,
        seed_everything,
    )
    from plot_utils import add_plot_args, plot_formats, resolve_plot_dir
    from results_sync import ResultsRecorder, add_results_args
    from train_control import add_epoch_control_args

    add_resume_args(parser, default_interval_steps=200)
    add_plot_args(parser)
    add_epoch_control_args(parser)
    add_results_args(parser)
    args = parser.parse_args()

    report_device(args.device)
    seed_everything(args.ckpt_seed)
    # --batch_size is a VRAM knob, not part of what the run computes: the
    # auto-setup driver halves it and retries after a CUDA OOM, and that retry
    # has to resume the interrupted run instead of aborting on a fingerprint
    # mismatch against the checkpoint the first attempt already wrote.
    fingerprint = config_fingerprint(
        args, ignore=DEFAULT_FINGERPRINT_IGNORE | {"batch_size"}
    )

    from bhashasetu_utils import split_bhashasetu_pairs

    print("Loading BhashaSetu (leakage-free split)...")
    split = split_bhashasetu_pairs(
        1.0,
        seed=args.data_seed,
        test_examples=args.test_examples,
        dev_examples=args.dev_examples,
        max_train=args.num_sentences,
        src_col=args.src_col,
        tgt_col=args.tgt_col,
    )

    def _usable(ex):
        return len(ex.source.strip()) > 5 and len(ex.target.strip()) > 5

    train_pairs = [(ex.source, ex.target) for ex in split.train if _usable(ex)]
    val_pairs = [(ex.source, ex.target) for ex in split.dev if _usable(ex)][
        : max(args.val_sentences, 0)
    ]
    print(
        f"Loaded {len(train_pairs)} training pairs + {len(val_pairs)} dev pairs "
        f"(dropped {split.removed_overlap} training pairs overlapping dev/test)"
    )
    bilingual = args.mode == "bilingual"
    sentences = [t for _, t in train_pairs]
    val_sentences = [t for _, t in val_pairs]

    from bpe_concept_loader import make_concept_loader, train_bpe_model
    from blt_local_encoder import DEFAULT_HASH_VOCAB, DEFAULT_NGRAM_SIZES

    if args.encoder == "bpe" and not os.path.exists(args.bpe_model):
        print(f"Training SentencePiece BPE ({args.bpe_vocab_size}) -> {args.bpe_model}")
        train_bpe_model(
            [x for p in train_pairs for x in p] if bilingual else sentences,
            os.path.splitext(args.bpe_model)[0],
            vocab_size=args.bpe_vocab_size,
        )

    blt = make_concept_loader(
        args.encoder,
        device=args.device,
        entropy_model=args.entropy_model,
        bpe_model=args.bpe_model,
        concept_dim=args.concept_dim,
        encoder_dim=args.encoder_dim,
        encoder_layers=args.encoder_layers,
        latent_layers=args.latent_layers,
        encoder_heads=args.encoder_heads,
        **(
            dict(
                encoder_window=args.encoder_window,
                use_hash_ngrams=not args.no_hash_ngrams,
                ngram_sizes=(
                    tuple(args.ngram_sizes) if args.ngram_sizes else DEFAULT_NGRAM_SIZES
                ),
                hash_vocab_size=(
                    args.hash_vocab_size
                    if args.hash_vocab_size is not None
                    else DEFAULT_HASH_VOCAB
                ),
            )
            if args.encoder == "blt"
            else {}
        ),
    )

    decoder = BLTDecoder(
        embed_dim=blt.dim,  # concept dimension (default 1024)
        dec_dim=args.dec_dim,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        max_decode_len=args.max_byte_len,
        memory_slots=args.memory_slots,
        n_langs=len(LANGS) if bilingual else 0,
    )
    total_params = sum(p.numel() for p in decoder.parameters())
    print(f"Decoder parameters: {total_params:,}")

    trained = train_decoder(
        decoder,
        blt,
        sentences,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_byte_len=args.max_byte_len,
        device=args.device,
        save_path=args.save_path,
        train_pooler=not args.no_train_pooler,
        pooler_save_path=args.pooler_save_path,
        threshold=args.threshold,
        resume=args.resume,
        fingerprint=fingerprint,
        save_interval_steps=args.save_interval_steps,
        save_interval_seconds=args.save_interval_seconds,
        max_checkpoints=args.max_checkpoints,
        seed=args.ckpt_seed,
        amp=args.amp,
        plot_dir=resolve_plot_dir(
            args, os.path.dirname(args.save_path) or "lcm_models"
        ),
        plot_formats=plot_formats(args),
        budget=EpochBudget.from_args(args, label="byte cross-entropy"),
        input_dropout=args.input_dropout,
        val_sentences=val_sentences,
        val_decode=args.val_decode,
        pairs=train_pairs if bilingual else None,
        val_pairs=val_pairs if bilingual else None,
        w_src_recon=args.w_src_recon,
        w_translate=args.w_translate,
        w_align=args.w_align,
        align_temperature=args.align_temperature,
        recorder=ResultsRecorder(
            args,
            run_name=os.path.splitext(os.path.basename(args.save_path))[0]
            or "blt_decoder",
            script="blt_decoder.py",
            fingerprint=fingerprint,
        ),
    )

    # Final held-out check on the SELECTED checkpoint. `trained` (and the
    # in-memory pooler) are the last epoch's weights, which need not be the
    # best ones, so reload what was saved.
    import json

    from recon_eval import evaluate_reconstruction, format_report, safe_print

    probe = val_sentences if val_sentences else sentences[:200]
    label = "held-out" if val_sentences else "TRAINING (no held-out set given)"
    if os.path.exists(args.save_path):
        trained = load_decoder(args.save_path, device=args.device)
        if not args.no_train_pooler and os.path.exists(args.pooler_save_path):
            blt.load_pooler(args.pooler_save_path)
    print(f"\nFinal reconstruction check on {len(probe)} {label} sentences...")
    final = evaluate_reconstruction(
        trained,
        blt,
        probe,
        threshold=args.threshold,
        max_byte_len=args.max_byte_len,
        n_decode=len(probe),
        n_samples=10,
        device=args.device,
        lang="mar" if bilingual else None,
    )
    safe_print(format_report(final, prefix="  [recon final]"))
    xl = None
    if bilingual and val_pairs:
        from recon_eval import evaluate_crosslingual

        xl = evaluate_crosslingual(
            trained,
            blt,
            [s for s, _ in val_pairs],
            [t for _, t in val_pairs],
            threshold=args.threshold,
            max_byte_len=args.max_byte_len,
            device=args.device,
        )
        print(
            f"  [xling final] EN->MR direct chrF++ {xl['xling_chrF++']:.2f} | "
            f"retrieval@{xl['retrieval_batch']} {xl['retrieval_acc']:.1%}"
        )

    stem = os.path.splitext(args.save_path)[0]
    report = {k: v for k, v in final.items() if k not in ("hypotheses", "references")}
    report.update(split=label, min_recon_chrf=args.min_recon_chrf)
    if xl is not None:
        report.update(
            xling_chrF=xl["xling_chrF++"],
            retrieval_acc=xl["retrieval_acc"],
            xling_samples=xl["samples"],
        )
    with open(f"{stem}_recon.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    with open(f"{stem}_recon.tsv", "w", encoding="utf-8") as fh:
        fh.write("reference\treconstruction\n")
        for r, h in zip(final["references"], final["hypotheses"]):
            fh.write(f"{r.replace(chr(9), ' ')}\t{h.replace(chr(9), ' ')}\n")
    print(f"  wrote {stem}_recon.json and {stem}_recon.tsv")

    if args.min_recon_chrf > 0 and not (
        final["recon_chrF++"] >= args.min_recon_chrf
    ):
        print(
            f"\nRECONSTRUCTION GATE FAILED: chrF++ {final['recon_chrF++']:.2f} < "
            f"{args.min_recon_chrf}. Do not train the LCM on this decoder -- it "
            "cannot reproduce its own inputs, so every translation it renders "
            "will be capped near this score."
        )
        sys.exit(3)
