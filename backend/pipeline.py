"""
Embedding pipeline: CLIP (openai/clip-vit-large-patch14) + DINOv2 (facebook/dinov2-vitl14-reg).

All embeddings are L2-normalised before storage and before scoring.
Cosine similarity reduces to a dot product on unit vectors.
"""

import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import (
    CLIPModel,
    CLIPProcessor,
    AutoModel,
    AutoImageProcessor,
)

import config

logger = logging.getLogger(__name__)


class EmbeddingPipeline:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip_model = None
        self.clip_processor = None
        self.dino_model = None
        self.dino_processor = None
        logger.info(f"EmbeddingPipeline device: {self.device}")

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    @staticmethod
    def _model_source(local_path, hf_id: str) -> str:
        """Return local path string if it exists and is non-empty, else HF repo ID."""
        lp = Path(local_path)
        if lp.exists() and any(lp.iterdir()):
            logger.info(f"Using local model: {lp}")
            return str(lp)
        logger.info(f"Local model not found at {lp} — downloading from HuggingFace: {hf_id}")
        return hf_id

    def load_models(self) -> None:
        """Load both models. Prefers local models/ folder; falls back to HuggingFace Hub."""
        clip_src = self._model_source(config.CLIP_MODEL_LOCAL, config.CLIP_MODEL)
        dino_src = self._model_source(config.DINO_MODEL_LOCAL, config.DINO_MODEL)

        logger.info(f"Loading CLIP from: {clip_src}")
        self.clip_processor = CLIPProcessor.from_pretrained(clip_src)
        self.clip_model = CLIPModel.from_pretrained(clip_src)
        self.clip_model.eval().to(self.device)

        logger.info(f"Loading DINOv2 from: {dino_src}")
        self.dino_processor = AutoImageProcessor.from_pretrained(dino_src)
        self.dino_model = AutoModel.from_pretrained(dino_src)
        self.dino_model.eval().to(self.device)

        logger.info("Both models loaded successfully.")

    # ------------------------------------------------------------------
    # Image loading helper
    # ------------------------------------------------------------------

    @staticmethod
    def _load_pil(path: Path) -> Image.Image | None:
        try:
            return Image.open(path).convert("RGB")
        except Exception as exc:
            logger.warning(f"Cannot open image {path}: {exc}")
            return None

    # ------------------------------------------------------------------
    # CLIP encoding
    # ------------------------------------------------------------------

    def encode_images_clip(self, image_paths: list[Path]) -> np.ndarray:
        """
        Encode a list of images with CLIP.
        Returns (N, 512) float32 array, L2-normalised.
        Handles OOM by halving batch size up to 2 times.
        """
        if self.clip_model is None:
            raise RuntimeError("Models not loaded. Call load_models() first.")

        images = []
        valid_indices = []
        for i, p in enumerate(image_paths):
            img = self._load_pil(p)
            if img is not None:
                images.append(img)
                valid_indices.append(i)

        if not images:
            return np.zeros((len(image_paths), 512), dtype=np.float32)

        batch_size = config.CLIP_BATCH
        all_embs = []

        for attempt in range(3):
            all_embs = []
            try:
                for start in range(0, len(images), batch_size):
                    batch = images[start : start + batch_size]
                    inputs = self.clip_processor(images=batch, return_tensors="pt", padding=True)
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    with torch.no_grad():
                        feats = self.clip_model.get_image_features(**inputs)
                    emb = feats.cpu().float().numpy()
                    emb = self._l2_norm(emb)
                    all_embs.append(emb)
                    if self.device == "cuda":
                        torch.cuda.empty_cache()
                break  # success
            except torch.cuda.OutOfMemoryError:
                if attempt < 2:
                    batch_size = max(1, batch_size // 2)
                    logger.warning(f"CLIP OOM — retrying with batch_size={batch_size}")
                    if self.device == "cuda":
                        torch.cuda.empty_cache()
                else:
                    raise

        all_embs_arr = np.concatenate(all_embs, axis=0)  # (n_valid, 512)

        # place results back in full-size array (zero-vectors for failed images)
        out = np.zeros((len(image_paths), 512), dtype=np.float32)
        for out_i, src_i in enumerate(valid_indices):
            out[src_i] = all_embs_arr[out_i]
        return out

    # ------------------------------------------------------------------
    # DINOv2 encoding
    # ------------------------------------------------------------------

    def encode_images_dino(self, image_paths: list[Path]) -> np.ndarray:
        """
        Encode images with DINOv2.
        Returns (N, 1024) float32 array, L2-normalised.
        Uses CLS token from last hidden state.
        """
        if self.dino_model is None:
            raise RuntimeError("Models not loaded. Call load_models() first.")

        images = []
        valid_indices = []
        for i, p in enumerate(image_paths):
            img = self._load_pil(p)
            if img is not None:
                images.append(img)
                valid_indices.append(i)

        if not images:
            return np.zeros((len(image_paths), 1024), dtype=np.float32)

        batch_size = config.DINO_BATCH
        all_embs = []

        for attempt in range(3):
            all_embs = []
            try:
                for start in range(0, len(images), batch_size):
                    batch = images[start : start + batch_size]
                    inputs = self.dino_processor(images=batch, return_tensors="pt")
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    with torch.no_grad():
                        outputs = self.dino_model(**inputs)
                    # CLS token
                    cls_tokens = outputs.last_hidden_state[:, 0, :]
                    emb = cls_tokens.cpu().float().numpy()
                    emb = self._l2_norm(emb)
                    all_embs.append(emb)
                    if self.device == "cuda":
                        torch.cuda.empty_cache()
                break
            except torch.cuda.OutOfMemoryError:
                if attempt < 2:
                    batch_size = max(1, batch_size // 2)
                    logger.warning(f"DINOv2 OOM — retrying with batch_size={batch_size}")
                    if self.device == "cuda":
                        torch.cuda.empty_cache()
                else:
                    raise

        all_embs_arr = np.concatenate(all_embs, axis=0)

        out = np.zeros((len(image_paths), 1024), dtype=np.float32)
        for out_i, src_i in enumerate(valid_indices):
            out[src_i] = all_embs_arr[out_i]
        return out

    # ------------------------------------------------------------------
    # Text encoding (CLIP)
    # ------------------------------------------------------------------

    def encode_text_clip(self, text: str) -> np.ndarray:
        """Encode text via CLIP. Returns (512,) float32, L2-normalised."""
        if self.clip_model is None:
            raise RuntimeError("Models not loaded. Call load_models() first.")
        inputs = self.clip_processor(text=[text], return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            feats = self.clip_model.get_text_features(**inputs)
        emb = feats.cpu().float().numpy()[0]
        return self._l2_norm_1d(emb)

    # ------------------------------------------------------------------
    # Centroid & scoring
    # ------------------------------------------------------------------

    def compute_centroid(self, embeddings: np.ndarray) -> np.ndarray:
        """Average embeddings and L2-normalise the result."""
        centroid = np.mean(embeddings, axis=0)
        return self._l2_norm_1d(centroid)

    def cosine_scores(self, embeddings: np.ndarray, centroid: np.ndarray) -> np.ndarray:
        """Dot product on L2-normalised vectors = cosine similarity."""
        return embeddings @ centroid

    def rank_images(
        self,
        images: list[dict],
        clip_centroid: np.ndarray,
        dino_centroid: np.ndarray,
        text_query: str = None,
        top_n: int = 50,
        threshold: float = 0.55,
    ) -> list[dict]:
        """
        Score and rank images against the LS centroid.

        Parameters
        ----------
        images        : list of dicts from database.get_all_images()
        clip_centroid : (512,) L2-normalised centroid
        dino_centroid : (1024,) L2-normalised centroid
        text_query    : optional — blended 0.7 * centroid + 0.3 * text_emb
        top_n         : how many results to return
        threshold     : minimum final_score to include in results
        """
        if not images:
            return []

        # Blend centroid with text query if provided
        effective_clip_centroid = clip_centroid
        if text_query and text_query.strip():
            text_emb = self.encode_text_clip(text_query.strip())
            blended = 0.7 * clip_centroid + 0.3 * text_emb
            effective_clip_centroid = self._l2_norm_1d(blended)

        # Stack embeddings
        valid_images = [img for img in images if img["clip_emb"] is not None and img["dino_emb"] is not None]
        if not valid_images:
            return []

        clip_embs = np.stack([img["clip_emb"] for img in valid_images])  # (N, 512)
        dino_embs = np.stack([img["dino_emb"] for img in valid_images])  # (N, 1024)

        clip_scores = self.cosine_scores(clip_embs, effective_clip_centroid)
        dino_scores = self.cosine_scores(dino_embs, dino_centroid)

        final_scores = config.CLIP_WEIGHT * clip_scores + config.DINO_WEIGHT * dino_scores

        results = []
        for i, img in enumerate(valid_images):
            fscore = float(final_scores[i])
            if fscore >= threshold:
                results.append(
                    {
                        "id": img["id"],
                        "path": img["path"],
                        "thumb_path": img["thumb_path"],
                        "score": round(fscore, 4),
                        "clip_score": round(float(clip_scores[i]), 4),
                        "dino_score": round(float(dino_scores[i]), 4),
                    }
                )

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_n]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _l2_norm(arr: np.ndarray) -> np.ndarray:
        """Row-wise L2 normalisation. Safe division."""
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms

    @staticmethod
    def _l2_norm_1d(vec: np.ndarray) -> np.ndarray:
        """L2 normalise a single vector."""
        n = np.linalg.norm(vec)
        return vec if n == 0 else vec / n
