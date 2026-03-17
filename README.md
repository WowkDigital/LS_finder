# LS Finder

Lokalna aplikacja webowa do wyszukiwania zdjec pasujacych do estetyki **liminal space** (LS) przy uzyciu modelow CLIP oraz DINOv2.

## Architektura
System uzywa dwuetapowego rankingu:
1. **CLIP** (`openai/clip-vit-large-patch14`) -- rozumienie semantyczne.
2. **DINOv2** (`facebook/dinov2-with-registers-large`) -- rozumienie struktury wizualnej.

Ranking opiera sie na centroidzie wyliczonym z Twoich zdjec referencyjnych.

## Instalacja

1. **Klonowanie repozytorium:**
   ```powershell
   git clone <url-repozytorium>
   cd LS_finder
   ```

2. **Przygotowanie srodowiska (Windows):**
   ```powershell
   python -m venv venv
   .\venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   .\venv\Scripts\python.exe -m pip install -r backend/requirements.txt
   ```

3. **Pobieranie modelow (Offline mode):**
   Aby aplikacja dzialala bez internetu i szybciej sie uruchamiala, pobierz modele lokalnie:
   ```powershell
   .\venv\Scripts\python.exe backend/download_models.py
   ```

## Uruchomienie

1. **Uruchom serwer:**
   ```powershell
   .\venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000
   ```
2. **Otworz w przegladarce:** `http://localhost:8000`

## Instrukcja uzytkowania

1. **Zdjecia referencyjne:** Wrzuc zdjecia, ktore definiuja dla Ciebie "liminal space" do folderu `references/`.
2. **Reindex references:** W aplikacji kliknij przycisk "Reindex references", aby wyliczyc wzorzec estetyki.
3. **Kolekcja:** Podaj sciezke do folderu ze swoimi zdjeciami i kliknij "Index collection".
4. **Wyszukiwanie:** Uzyj suwakow Threshold i Top N, aby znalezc idealne dopasowania.
