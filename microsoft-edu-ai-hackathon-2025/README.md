# Media Feature Lab

Webová aplikace pro automatickou klasifikaci a regresi multimediálního obsahu (videa, obrázky) pomocí kombinace LLM-řízeného objevování featur a hybridních ML modelů. Uživatel nahraje malý vzorek médií s popisky, systém navrhne měřitelné featury, extrahuje je, natrénuje model a dokáže predikovat na novém datasetu — včetně interpretace, které pravidlo každou predikci zdůvodnilo.

V klasifikačním režimu se predikce tvoří **3-way soft vote**: RuleKit (1/3) + Random Forest (1/3) + Gradient Boosting (1/3). RuleKit zůstává zdrojem interpretovatelných pravidel zobrazených v UI, zatímco RF a GBT kompenzují jeho horší generalizaci na malých datasetech.

Projekt vznikl na Microsoft × VŠE Edu AI Hackathonu 2025 a dále se rozvíjí jako součást bakalářské práce.

## Jak to spustit (Docker — doporučeno)

Jediná prerekvizita je Docker. Vše ostatní (Python, Java, ffmpeg, Ollama) běží v kontejnerech:

```bash
docker compose up -d --build
```

První start stáhne vision model `qwen2.5vl:7b` (~6 GB) do volume; průběh: `docker compose logs -f ollama-pull`. UI pak běží na **http://localhost:8080** (backend API přímo na http://localhost:5001).

Bez čekání na model a bez pomalé CPU inference lze přepnout na externí LLM — jedna proměnná volí službu, druhá dává klíč (nemusí být vyplněné všechny, stačí pro zvolenou službu):

```bash
LLM_PROVIDER=gemini GEMINI_API_KEY=... docker compose up -d --build backend frontend
```

```bash
LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=... docker compose up -d --build backend frontend
```

K dispozici je i školní server: `LLM_PROVIDER=vse VSE_LLM_API_KEY=...` (LiteLLM proxy `litellm.vse.cz`). Výchozí modely: `qwen2.5vl:7b` (ollama) / `claude-haiku-4-5` (anthropic) / `gemini-2.5-flash` (gemini) / `qwen3.6-35b` (vse); jiný vybereš přes `LLM_MODEL=...`. Klíče patří do souboru `.env` v rootu repa (je v gitignore), viz `.env.example`. Všechny varianty, ověření a zastavení: **[docs/docker-local.md](docs/docker-local.md)**.

Pozn.: s externí službou opouštějí média tvůj počítač — pro citlivá data použij lokální Ollamu.

## Tech stack

| Vrstva | Technologie |
|---|---|
| Frontend | React 18 + TypeScript, Vite, TailwindCSS, Radix UI |
| Backend | Python 3.11+, Flask, Gunicorn (1 worker, 8 threads) |
| LLM | Qwen3-VL přes LiteLLM (`litellm.vse.cz`) nebo lokální Ollama + Whisper pro STT |
| ML | RuleKit (JPype/Java), scikit-learn |
| Proxy | Apache reverse proxy (`llmfeatures.vse.cz` → backend `llm.vse.cz:5000`) |

## Prerekvizity

- **Python** 3.11 nebo novější
- **Node.js** 18+ (doporučeno 20+)
- **Java** JRE/JDK (RuleKit běží přes JPype na JVM)
- **FFmpeg** v `$PATH` (extrakce audia pro Whisper)
- **Ollama** s nataženým vision modelem (např. `ollama pull qwen3-vl:8b`; výchozí model nastavuje `OLLAMA_MODEL`)
- ~8 GB VRAM pro GPU inferenci nebo ochota tolerovat CPU fallback

## Lokální vývoj — quick start

```bash
# 1) Naklonuj repo
cd microsoft-edu-ai-hackathon-2025

# 2) Backend (venv je ve složce projektu, ne v backend/)
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r backend/requirements.txt
cp backend/.env.example backend/.env   # edituj dle potřeby
cd backend
flask --app app run --port 5000   # nebo: gunicorn app:app -w 1 --threads 8 -k gthread

# 3) Frontend (v novém terminálu)
cd frontend
npm install
cp .env.example .env              # VITE_API_BASE=http://localhost:5000
npm run dev                       # http://localhost:5173

# 4) Ollama (samostatný proces)
ollama pull qwen3-vl:8b       # nebo jiný vision model, viz OLLAMA_MODEL
ollama serve                      # http://localhost:11434
```

Otevři `http://localhost:5173` a projdi pipeline: Discovery → Training Extraction → Training → Testing Extraction → Prediction.

### Běh v Dockeru

Viz sekce **„Jak to spustit (Docker)"** na začátku tohoto README a [docs/docker-local.md](docs/docker-local.md).

## Nové funkce (verze pro obhajobu BP)

### 3-way soft vote (klasifikace)

Klasifikační model byl upgradován z čistého RuleKitu na **hybridní 3-way soft vote**:

| Model | Podíl | Role |
|---|---|---|
| RuleKit | 1/3 | Interpretovatelná pravidla, zobrazená v UI |
| Random Forest (200 stromů) | 1/3 | Robustní ensemble, odolný vůči přetrénování |
| Gradient Boosting (100 stromů) | 1/3 | Silný na tabulárních datech, kompenzuje slabiny RuleKitu |

Finální predikce = průměr pravděpodobnostních distribucí všech tří modelů (soft voting). Cross-validace trénuje všechny tři modely v každém foldu, takže CV metriky přesně odpovídají chování na testovacích datech.

Regresní větev používá jen RuleKit. Pro regresi se počítá opakovaná K-fold CV (`CV_MAX_FOLDS` × `CV_REPEATS`): CV MSE ± std, CV MAE, CV R² a baseline MSE (predikce průměru tréninkového foldu).

### Validace a ablace

Všechny metriky z Fáze 3 pocházejí z opakované (stratifikované) K-fold cross-validace a ukazují průměr ± směrodatnou odchylku přes foldy. Imputace chybějících hodnot se fituje jen na tréninkovém foldu a extrakční prompt neobsahuje žádné informace o cílové proměnné, takže tréninkové i testovací featury vznikají stejným promptem. U klasifikace se v každém foldu vyhodnotí i RuleKit, RF a GBT samostatně (tabulka *Srovnání modelů*), takže je vidět, kolik ensemble přidá oproti interpretovatelnému RuleKitu. Train metriky jsou in-sample a jsou optimistické.



### Majority class baseline

Výsledky klasifikace nyní automaticky zobrazují hodnotu **majority-class baseline** (= přesnost modelu, který vždy predikuje nejčetnější třídu). Zobrazuje se:
- v metrikovém panelu vedle accuracy: `baseline: X.X% (+Xpp)`
- v rozbalitelné sekci *Advanced metrics* ve výsledcích trénování

Nemusíš nic konfigurovat — funguje automaticky po spuštění Fáze 3 a Fáze 5.

### Export matice záměn jako PNG

V rozbalitelné sekci *Confusion Matrix* (Fáze 5) přibyl tlačítko **Download as PNG**. Kliknutím stáhneš `confusion_matrix.png` — matplotlib heatmap vhodný pro přímé vložení do přílohy BP.

Vyžaduje: `matplotlib` musí být nainstalován (`pip install -r requirements.txt` to zajistí).

### Test reprodukovatelnosti LLM (Repeatability Test)

Po úspěšné extrakci tréninkových dat (Fáze 2) se zobrazí tlačítko **LLM Repeatability Test**.

1. Nahraj jedno video/obrázek
2. Nastav počet opakování (2–10, doporučeno 3–5)
3. Klikni *Start Test* — systém zavolá LLM N-krát na stejný soubor
4. Výsledek zobrazí tabulku: pro každou featuru **mean ± std** a **CV%** (coefficient of variation)
   - CV% < 10 % → zelená (nízká variabilita)
   - CV% 10–20 % → žlutá
   - CV% > 20 % → červená

Tato čísla lze přímo citovat v bakalářské práci jako doklad míry stochasticity LLM extrakce.

### Computed video features

Pro video datasety se ke každému vzorku automaticky přidá sada **deterministických featur** počítaných přímo z pixelů přes OpenCV — bez LLM, vždy se stejným výsledkem:

| Feature | Popis |
|---|---|
| `vid_motion_magnitude` | Průměrná Bhattacharyya distance mezi po sobě jdoucími keyframy (0–1) |
| `vid_optical_flow_mean` | Průměrná pixel-level intenzita pohybu (Farneback dense optical flow, 0–∞) |
| `vid_color_saturation_mean` | Průměrná sytost barev (HSV kanál S, 0–255) |
| `vid_brightness_mean` | Průměrný jas (HSV kanál V, 0–255) |
| `vid_scene_cut_count` | Počet detekovaných střihů (histogram dist. > 0.35) |
| `vid_face_detected` | Podíl keyframů s detekovanou tváří (Haar cascade, 0–1) |

Tyto featury **doplňují** LLM-extrahované featury — fáze Discovery a Extraction jsou beze změny. Pro obrázkové datasety se nepočítají. ML modely (RF, GBT, RuleKit) je vidí jako běžné numerické vstupy; pokud pro daný úkol nejsou prediktivní, model jim přiřadí nulovou důležitost.

### Vestavěné demo (ukázkový dataset)

Ve Fázi 1 je karta **Vyzkoušejte ukázková data**. Tlačítko **Načíst demo** stáhne statické soubory z `frontend/public/demo/street-view/` a předvyplní všechny fáze: cílovou proměnnou, režim klasifikace, 10 vzorků pro discovery, 80 trénovacích obrázků s labely, 20 testovacích obrázků a labely pro vyhodnocení ve Fázi 5. Uživatel pak jen spouští jednotlivé fáze.

Dataset: subsample (Itálie vs. Japonsko) z [charlottev/google-streetview-images-by-country](https://huggingface.co/datasets/charlottev/google-streetview-images-by-country), licence MIT, připravila K. Lednická. Další demo se přidá záznamem v `frontend/src/lib/demoDatasets.ts`.

### Demo mód (pro screenshoty do BP)

Umožňuje zobrazit kompletní UI se vzorkovými výsledky bez spuštěného Ollamy.

**Spuštění:**

```bash
# Backend
DEMO_MODE=true flask --app app run --port 5000

# Frontend
VITE_DEMO_MODE=true npm run dev
```

Po spuštění se v záhlaví aplikace zobrazí oranžové tlačítko **Demo**. Kliknutím se načte předpřipravená demo relace (MediaEval dataset, 4 třídy, 24 tréninkových + 10 testovacích videí). Všechny fáze pipeline se zobrazí jako dokončené s realistickými hodnotami odpovídajícími výsledkům popsaným v BP.

Demo mód je **pouze pro screenshoty** — model není reálně natrénován a predikce nelze znovu spustit.

## Struktura repa

| Adresář | Obsah |
|---|---|
| [backend/](backend/) | Flask API, ML pipeline, Ollama/Whisper integrace |
| [frontend/](frontend/) | React SPA, 5-fázová UI pipeline, lokalizace CZ/EN |
| [docs/](docs/) | Detailní technická dokumentace, deployment guides |
| [scripts/](scripts/) | Bootstrap a deploy skripty |

Backend layout:
- `app.py` — Flask factory, CORS, blueprint registrace
- `pipeline/` — ML logika (discovery, extraction, training, prediction, classification, regression, preprocessing, rules)
- `routes/` — HTTP endpointy (`/discover`, `/extract`, `/train`, `/predict`, `/status`, `/state`, `/reset`, `/health`, session transfer)
- `services/` — Ollama klient + GPU lock, Whisper STT, zpracování médií
- `utils/` — CSV/labels, target-column resolver, Ollama chybové predikáty, retry helper
- `tests/` — pytest unit testy pro čisté util funkce

## Testy

```bash
cd backend
pip install -r requirements-dev.txt
pytest
```

Testy pokrývají `utils/csv_utils.py`, `pipeline/feature_schema.py`, `utils/target_context.py` a `utils/retry.py`. Integrace s Ollamou / RuleKitem není testována (vyžadovala by reálný runtime).

## Dokumentace

- [docs/project-documentation.md](docs/project-documentation.md) — kompletní technická dokumentace (5 fází, API, konfigurace, ML detaily)
- [docs/migration.md](docs/migration.md) — split backend/frontend na oddělené stroje
- [docs/frontend-llmfeatures-deploy.md](docs/frontend-llmfeatures-deploy.md) — nasazení frontendu za Apache + Certbot
- [docs/apache-llmfeatures.vse.cz.conf](docs/apache-llmfeatures.vse.cz.conf) — šablona Apache VirtualHostu

## Produkční nasazení

Viz [docs/migration.md](docs/migration.md). Ve zkratce:

- Backend běží na `llm.vse.cz` (GPU server s Ollamou) pod Gunicornem (1 worker, 8 threads, gthread, timeout 1200 s)
- Frontend je statický build servírovaný přes Apache na `llmfeatures.vse.cz`
- Apache proxyuje `/api/*` na `http://llm.vse.cz:5000/` — backend nemusí být veřejně dostupný
- Sessions se izolují přes `X-Session-ID` header
