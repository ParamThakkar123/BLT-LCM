"""
SONAR embedding loader for LCM.

Uses the multilingual SONAR text encoder via the sonar-space card system,
which handles downloading and loading the correct checkpoint automatically.

``sonar-space`` and ``fairseq2`` are deliberately NOT project dependencies (see
the note in pyproject.toml -- fairseq2 pins torch==2.2.2 and cannot be resolved
against this project's torch==2.5.1). They install only inside apptainer.def's
isolated environment, so this module is import-safe but will raise on
construction outside the container.
"""

import torch


SONAR_ENCODER_CARD = "text_sonar_basic_encoder"
SONAR_DECODER_CARD = "text_sonar_basic_decoder"
SONAR_EMBEDDING_DIM = 1024


class SonarLoader:
    def __init__(
        self,
        device="cuda" if torch.cuda.is_available() else "cpu",
        encoder_card: str = SONAR_ENCODER_CARD,
        batch_size: int = 8,
        decoder_card: str = SONAR_DECODER_CARD,
    ):
        from device_utils import report_device

        self.device = report_device(device, label="SonarLoader", warn_cpu=False)
        self.encoder_card = encoder_card
        self.decoder_card = decoder_card
        self.batch_size = batch_size
        self._decoder = None
        self.model = self._load_pipeline()

    def _load_pipeline(self):
        from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline

        return TextToEmbeddingModelPipeline(
            encoder=self.encoder_card,
            tokenizer=self.encoder_card,
            device=self.device,
        )

    # SONAR text encoder max positional length is 514 tokens.
    # Observed ratio ~2.75 chars/token for Marathi Devanagari SentencePiece,
    # so 1000 chars ≈ 364 tokens — well within the limit.
    _MAX_CHARS = 1000

    def encode_sentences(self, sentences, lang="mar_Deva"):
        """Encode a list of sentences to 1024-dimensional SONAR embeddings."""
        if not sentences:
            return torch.empty(0, SONAR_EMBEDDING_DIM, device=self.device)
        sentences = [s[: self._MAX_CHARS] for s in sentences]
        return self.model.predict(
            sentences,
            source_lang=lang,
            batch_size=self.batch_size,
        )

    def _load_decoder(self):
        """Lazily build the SONAR embedding-to-text decoder pipeline."""
        if self._decoder is None:
            from sonar.inference_pipelines.text import EmbeddingToTextModelPipeline

            self._decoder = EmbeddingToTextModelPipeline(
                decoder=self.decoder_card,
                tokenizer=self.decoder_card,
                device=self.device,
            )
        return self._decoder

    def decode_embeddings(self, embeddings, target_lang="mar_Deva", max_seq_len=256):
        """Decode SONAR embeddings back to text.

        This previously returned the literal string ``"<decoded>"`` for every
        input, which silently turned any evaluation routed through it into
        nonsense. It now runs the real SONAR text decoder; if the decoder assets
        are unavailable the underlying error is raised rather than masked.
        """
        if embeddings is None or len(embeddings) == 0:
            return []
        if isinstance(embeddings, list):
            embeddings = torch.stack(list(embeddings))
        embeddings = embeddings.to(self.device)
        return self._load_decoder().predict(
            embeddings,
            target_lang=target_lang,
            max_seq_len=max_seq_len,
            batch_size=self.batch_size,
        )


SONAR_LANG_CODES = {"eng": "eng_Latn", "mar": "mar_Deva"}


class SonarConceptAdapter:
    """``SonarLoader`` behind the concept-encoder interface of the MT pipeline.

    Lets ``train_lcm_blt_mt.py --encoder sonar`` run the SONAR-LCM baseline
    through the very same split, LCM, loss, noise draws, metrics and no-LCM
    ablation as BLT-LCM -- the only thing that changes is the concept encoder
    and decoder. Unlike the byte encoder, SONAR needs the source language of
    every sentence (``lang``).
    """

    kind = "sonar"

    def __init__(self, device="cuda", batch_size: int = 128):
        self.sonar = SonarLoader(device=device, batch_size=batch_size)
        self.device = self.sonar.device
        self.dim = SONAR_EMBEDDING_DIM

    @torch.no_grad()
    def encode_sentences_batch(self, sentences, threshold=None, lang="mar"):
        if not sentences:
            return []
        emb = self.sonar.encode_sentences(
            list(sentences), lang=SONAR_LANG_CODES.get(lang, lang)
        )
        return list(emb.float().unbind(0))


class SonarDecoderAdapter:
    """SONAR's own text decoder behind ``BLTDecoder.decode``'s signature."""

    n_langs = len(SONAR_LANG_CODES)
    embed_dim = SONAR_EMBEDDING_DIM

    def __init__(self, adapter: SonarConceptAdapter):
        self.sonar = adapter.sonar

    def decode(self, embeddings, max_len=None, lang="mar", **_):
        # max_len is in bytes for the byte decoder; SONAR counts subword
        # tokens, so a byte budget is a generous token budget.
        return self.sonar.decode_embeddings(
            embeddings,
            target_lang=SONAR_LANG_CODES.get(lang, lang),
            max_seq_len=max_len or 256,
        )
