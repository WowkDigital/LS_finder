from pathlib import Path

BASE_DIR       = Path(__file__).parent.parent
MODELS_DIR     = BASE_DIR / "models"
REFERENCES_DIR = BASE_DIR / "references"
THUMBS_DIR     = BASE_DIR / "thumbs"
DB_PATH        = BASE_DIR / "ls_finder.db"

# HuggingFace model IDs (used for download and as fallback)
CLIP_MODEL = "openai/clip-vit-large-patch14"
DINO_MODEL = "facebook/dinov2-with-registers-large"  # ViT-L/14 with registers (public)

# Local paths — populated after running download_models.py
CLIP_MODEL_LOCAL = MODELS_DIR / "clip-vit-large-patch14"
DINO_MODEL_LOCAL = MODELS_DIR / "dinov2-vitl14-reg"


CLIP_BATCH = 32   # reduce to 16 if OOM
DINO_BATCH = 16   # reduce to 8 if OOM

CLIP_WEIGHT = 0.3
DINO_WEIGHT = 0.7

THUMB_SIZE = (400, 400)
TOP_N_DEFAULT = 50
THRESHOLD_DEFAULT = 0.55

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tiff", ".bmp"}
