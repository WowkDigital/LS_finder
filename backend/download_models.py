"""
download_models.py
==================
Jednorazowy skrypt pobierający CLIP i DINOv2 do folderu models/.

Uruchom z glownego folderu projektu:
    .\\venv\\Scripts\\python.exe backend/download_models.py

Po pobraniu (~3.5 GB lacznie) serwer bedzie dzialal w pelni offline.
"""

import sys
from pathlib import Path

# Dodaj backend/ do path zeby importy dzialaly
sys.path.insert(0, str(Path(__file__).parent))

import config

from huggingface_hub import snapshot_download


MODELS = [
    {
        "repo_id": config.CLIP_MODEL,
        "local_dir": config.CLIP_MODEL_LOCAL,
        "desc": "CLIP ViT-L/14  (~1.7 GB)",
    },
    {
        "repo_id": config.DINO_MODEL,
        "local_dir": config.DINO_MODEL_LOCAL,
        "desc": "DINOv2 ViT-L/14-reg  (~1.2 GB)",
    },
]

def main():
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for m in MODELS:
        local = Path(m["local_dir"])

        if local.exists() and any(local.iterdir()):
            print("[OK] {} -- juz pobrany w {}".format(m["desc"], local))
            continue

        print("\n[>>] Pobieranie: {}".format(m["desc"]))
        print("     repo: {}".format(m["repo_id"]))
        print("     cel:  {}\n".format(local))

        try:
            snapshot_download(
                repo_id=m["repo_id"],
                local_dir=str(local),
                local_dir_use_symlinks=False,
                ignore_patterns=["*.msgpack", "flax_model*", "tf_model*", "rust_model*"],
            )
            print("[OK] {} -- pobrano pomyslnie.".format(m["desc"]))
        except Exception as e:
            print("[!!] Blad przy pobieraniu {}: {}".format(m["repo_id"], e))
            sys.exit(1)

    print("\n" + "="*60)
    print("[DONE] Wszystkie modele pobrane!")
    print("       Lokalizacja: {}".format(config.MODELS_DIR))
    print("       Uruchom serwer:")
    print("       .\\venv\\Scripts\\python.exe -m uvicorn backend.main:app --port 8000")
    print("="*60)


if __name__ == "__main__":
    main()
