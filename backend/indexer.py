"""
Indexer: scans a collection directory, generates embeddings, and produces thumbnails.
Also handles indexing of reference images and centroid computation.
"""

import logging
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

import config
import database as db

logger = logging.getLogger(__name__)

# We import pipeline lazily inside functions to avoid circular import issues
# and to allow the module to be imported before the pipeline is ready.


def _get_pipeline():
    """Return the shared EmbeddingPipeline from main (set at startup)."""
    from main import pipeline as _pipeline
    return _pipeline


def _generate_thumbnail(src_path: Path, image_id: int) -> Optional[str]:
    """Save a thumbnail for the given source image. Returns thumb path or None."""
    try:
        config.THUMBS_DIR.mkdir(parents=True, exist_ok=True)
        thumb_path = config.THUMBS_DIR / f"{image_id}.jpg"
        with Image.open(src_path) as img:
            img = img.convert("RGB")
            img.thumbnail(config.THUMB_SIZE)
            img.save(thumb_path, "JPEG", quality=85)
        return str(thumb_path)
    except Exception as exc:
        logger.warning(f"Thumbnail generation failed for {src_path}: {exc}")
        return None


def index_collection(
    collection_dir: str,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    reindex: bool = False,
) -> dict:
    """
    Scan *collection_dir* recursively, encode new images, store in DB.

    Parameters
    ----------
    collection_dir    : path to the user's photo collection
    progress_callback : called as (current, total, current_file_name)
    reindex           : if True, re-process already-indexed files

    Returns
    -------
    {"indexed": N, "skipped": M, "errors": K}
    """
    pipeline = _get_pipeline()
    coll_path = Path(collection_dir)
    if not coll_path.exists():
        raise FileNotFoundError(f"Collection directory not found: {collection_dir}")

    all_files = [
        p for p in coll_path.rglob("*")
        if p.suffix.lower() in config.SUPPORTED_EXTS and p.is_file()
    ]
    total = len(all_files)
    logger.info(f"Found {total} images in {collection_dir}")

    already_indexed = db.get_indexed_paths() if not reindex else set()

    to_process = [p for p in all_files if str(p) not in already_indexed]
    logger.info(f"To process: {len(to_process)} (skipping {len(already_indexed) & len(all_files) - len(to_process)})")

    indexed = 0
    errors = 0
    processed = 0

    batch_size = config.CLIP_BATCH  # use CLIP batch as the outer chunk size

    for batch_start in range(0, len(to_process), batch_size):
        batch_paths = to_process[batch_start : batch_start + batch_size]

        # ---- CLIP ----
        try:
            clip_embs = pipeline.encode_images_clip(batch_paths)
        except Exception as exc:
            logger.error(f"CLIP batch encoding failed: {exc}")
            errors += len(batch_paths)
            processed += len(batch_paths)
            if progress_callback:
                progress_callback(processed, len(to_process), "error in batch")
            continue

        # ---- DINOv2 ----
        try:
            dino_embs = pipeline.encode_images_dino(batch_paths)
        except Exception as exc:
            logger.error(f"DINO batch encoding failed: {exc}")
            errors += len(batch_paths)
            processed += len(batch_paths)
            if progress_callback:
                progress_callback(processed, len(to_process), "error in batch")
            continue

        # ---- Persist ----
        for i, path in enumerate(batch_paths):
            processed += 1
            clip_emb_bytes = clip_embs[i].astype(np.float32).tobytes()
            dino_emb_bytes = dino_embs[i].astype(np.float32).tobytes()

            try:
                image_id = db.upsert_image(str(path), None, clip_emb_bytes, dino_emb_bytes)
                thumb_path = _generate_thumbnail(path, image_id)
                # Update thumb_path
                if thumb_path:
                    db.upsert_image(str(path), thumb_path, clip_emb_bytes, dino_emb_bytes)
                indexed += 1
            except Exception as exc:
                logger.error(f"DB upsert failed for {path}: {exc}")
                errors += 1

            if progress_callback:
                progress_callback(processed, len(to_process), path.name)

    logger.info(f"Indexing complete: {indexed} indexed, {errors} errors")
    return {"indexed": indexed, "skipped": len(all_files) - len(to_process), "errors": errors}


def index_references() -> dict:
    """
    Encode all images in REFERENCES_DIR, store in ref_images, compute centroid.

    Returns
    -------
    {"ref_count": N, "clip_centroid_ready": True, "dino_centroid_ready": True}
    """
    pipeline = _get_pipeline()
    ref_dir = config.REFERENCES_DIR
    ref_files = [
        p for p in ref_dir.rglob("*")
        if p.suffix.lower() in config.SUPPORTED_EXTS and p.is_file()
    ]

    if not ref_files:
        logger.warning("No reference images found in references/")
        return {"ref_count": 0, "clip_centroid_ready": False, "dino_centroid_ready": False}

    logger.info(f"Indexing {len(ref_files)} reference images…")

    # Encode in batches
    all_clip, all_dino = [], []

    for batch_start in range(0, len(ref_files), config.CLIP_BATCH):
        batch = ref_files[batch_start : batch_start + config.CLIP_BATCH]
        clip_embs = pipeline.encode_images_clip(batch)
        all_clip.append(clip_embs)

    for batch_start in range(0, len(ref_files), config.DINO_BATCH):
        batch = ref_files[batch_start : batch_start + config.DINO_BATCH]
        dino_embs = pipeline.encode_images_dino(batch)
        all_dino.append(dino_embs)

    clip_all = np.concatenate(all_clip, axis=0)   # (N, 512)
    dino_all = np.concatenate(all_dino, axis=0)   # (N, 1024)

    # Persist each reference
    for i, rp in enumerate(ref_files):
        try:
            db.upsert_ref(str(rp), clip_all[i].tobytes(), dino_all[i].tobytes())
        except Exception as exc:
            logger.error(f"Failed to upsert ref {rp}: {exc}")

    # Compute & cache centroids
    clip_centroid = pipeline.compute_centroid(clip_all)
    dino_centroid = pipeline.compute_centroid(dino_all)
    db.save_centroid(clip_centroid.tobytes(), dino_centroid.tobytes(), len(ref_files))

    logger.info(f"Reference centroid computed from {len(ref_files)} images.")
    return {
        "ref_count": len(ref_files),
        "clip_centroid_ready": True,
        "dino_centroid_ready": True,
    }
