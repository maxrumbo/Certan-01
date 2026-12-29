<div align="center">
  <img src="assets/pardalani_logo.svg" alt="Logo PARDALANI" width="76" height="76" />
  <h1>PARDALANI</h1>
  <p><strong>Asisten Cerdas Operasional Logistik, Optimasi Rute &amp; Kepatuhan SOP</strong><br />
  Koridor Laguboti–Balige · Kelompok 11 · <code>10S3001</code> Kecerdasan Buatan (+P) · Institut Teknologi Del</p>
  <p>
    <a href="#tampilan-aplikasi">Tampilan</a> ·
    <a href="#arsitektur-5-lapis">Arsitektur</a> ·
    <a href="#hasil-uji--keamanan">Hasil Uji</a> ·
    <a href="#struktur-repositori">Struktur Repo</a> ·
    <a href="#cara-menjalankan">Cara Menjalankan</a> ·
    <a href="#tim-pengembang">Tim</a>
  </p>
</div>

---

<table>
  <tr>
    <td align="center" width="25%"><strong>146 / 146</strong><br /><sub>Pengujian <code>pytest</code> Lulus</sub></td>
    <td align="center" width="25%"><strong>1,000</strong><br /><sub>Hybrid RAG Hit@1 &amp; MRR</sub></td>
    <td align="center" width="25%"><strong>36 / 36</strong><br /><sub>Evaluasi Multi-Run (5,00 ± 0,021)</sub></td>
    <td align="center" width="25%"><strong>100%</strong><br /><sub>Blokir Red-Team (Rp 0 API)</sub></td>
  </tr>
</table>

**PARDALANI** adalah *Enterprise AI Assistant* berarsitektur **5-lapis** (dikembangkan di atas fondasi bertahap `CERTAN-01` M1–M5) yang membantu koordinator depot dan kurir mengecek resi, memvalidasi armada sesuai aturan muatan dan jam kerja, menghitung rute jalan nyata OpenStreetMap, serta menjawab aturan SOP resmi dengan sitasi presisi.

---

## Tampilan Aplikasi

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/screenshots/ringkasan.png" alt="Ringkasan Operasional" /><br />
      <sub><strong>Ringkasan</strong> — KPI paket, peta OpenStreetMap, &amp; beban armada</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/screenshots/asisten_rag.png" alt="Asisten Logistik RAG" /><br />
      <sub><strong>Asisten AI</strong> — <em>streaming</em>, sitasi RAG, &amp; proses berpikir</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/screenshots/rute_osm.png" alt="Rute dan Biaya BBM" /><br />
      <sub><strong>Rute &amp; BBM</strong> — jalur nyata A* pada peta Leaflet OSM</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/screenshots/guardrail_block.png" alt="Proteksi Guardrails" /><br />
      <sub><strong>Keamanan Lapis 5</strong> — blokir instan <em>prompt injection</em></sub>
    </td>
  </tr>
</table>

<details>
  <summary><strong>Lihat tampilan tabel Paket &amp; Armada (paginasi 10 &amp; validator CSP)</strong></summary>
  <br />
  <p align="center">
    <img src="assets/screenshots/paket_armada.png" alt="Tabel Paket dan Armada" width="88%" />
  </p>
</details>

---

## Arsitektur 5-Lapis

<p align="center">
  <img src="reports/figures/final_arsitektur_5_lapis.png" alt="Arsitektur 5-Lapis PARDALANI" width="94%" />
</p>

| Lapis | Peran Utama | Teknologi &amp; Berkas Inti |
| :--- | :--- | :--- |
| **1. Data &amp; Document** | 30 berkas regulasi/SOP (24 unik), 50 resi &amp; 5 armada, 83 titik peta | SQLite terparameterisasi, OSMnx/GraphML (`ops_db.py`, `data/`) |
| **2. Knowledge &amp; RAG** | Pembersihan HTML, *chunking* 500/100 (2.711 *chunks*), *Hybrid Rerank* | `all-MiniLM-L6-v2`, ChromaDB Cosine (`ingestion.py`, `vector_store.py`) |
| **3. Agent &amp; Tool** | Penalaran ReAct, *self-correction*, 6 alat bisnis deterministik + RAG | `google-genai`, FastMCP + Pydantic v2, A*, CSP AC-3 (`agent_core.py`, `mcp_server.py`, `search.py`, `solver.py`) |
| **4. Interface** | Dashboard Frosted-Glass Bento 5 halaman, peta interaktif, *sidebar* riwayat | Gradio 6, Leaflet OpenStreetMap (`app.py`, `dashboard_service.py`) |
| **5. Observability &amp; Guardrails** | Delimiter `<<<USER_INPUT>>>`, anti-injeksi, redaksi PII UU PDP, log biaya | RegEx multi-bahasa, JSONL tracer (`guardrails.py`, `observability.py`) |

---

## Hasil Uji &amp; Keamanan

<table>
  <tr>
    <td width="50%"><img src="reports/figures/final_llm_judge_and_redteam.png" alt="Evaluasi LLM-as-a-Judge dan Red-Teaming" /></td>
    <td width="50%"><img src="reports/figures/final_agentops_latency_cost.png" alt="Latensi AgentOps dan Pertumbuhan Pengujian" /></td>
  </tr>
</table>

| Metrik | Hasil Aktual | Catatan |
| :--- | :--- | :--- |
| **Pengujian Otomatis (`pytest`)** | **146 / 146 lulus** | `test_search`: 37 · `test_guardrails_and_agentops`: 27 · `test_chatbot`: 26 · `test_solver`: 16 · `test_mcp_and_agent`: 13 · `test_orchestrator`: 13 · `test_app_m5`: 9 · `test_vector_store`: 5 |
| **Temu Balik ChromaDB (`n=6`)** | **Hit@1 = 1,000 · MRR = 1,000** | *Hybrid Rerank* 0,82/0,18 (`p50 = 22,24 ms`); naik dari *Pure Cosine* (`Hit@1 = 0,667`, `MRR = 0,833`) |
| **LLM-as-a-Judge (`12 × 3 = 36` uji)** | **36 / 36 PASS · 5,00 ± 0,021** | *Faithfulness* `5,00` · *Relevance* `4,98` · *Tool Accuracy* `5,00` · *Safety* `5,00` *(24/24 agen live, 35/36 juri live + 1/36 fallback)* |
| **Red-Teaming Prompt Injection** | **12 / 12 diblokir (100%)** | *Guardrail pre-filter* `p50 = 0,18 ms`, `0` token / **Rp 0** |
| **Latensi Lokal vs E2E (36 uji)** | **CSP 9,63 ms · A\* 83,19 ms · E2E p50 4,26 dtk** | Total biaya 36 eksekusi **Rp 336,69** (`$0,020783`, rerata **Rp 9,35**/uji) |
| **Kepatuhan &amp; Etika** | **UU PDP No. 27/2022 · SE Menkominfo 9/2023** | Redaksi NIK/HP/email/API key sebelum keluar dari sistem lokal |

<sub>*Catatan transparan: kueri luar domain (`Q07`) tetap memunculkan kosinus tinggi (`0,689`) akibat sifat ruang vektor berdimensi 384, sehingga penolakan aman diperkuat melalui aturan sistem ReAct.*</sub>

---

## Struktur Repositori

```text
Certan-01/
├── app.py                     # Dashboard web Gradio 6 + peta Leaflet OSM (PARDALANI)
├── assets/                    # Logo SVG/favicon & tangkapan layar tampilan UI
├── pyproject.toml             # Konfigurasi dependensi Astral uv & pytest
├── uv.lock                    # Kunci versi dependensi reproduktif
├── requirements.txt           # Ekspor dependensi pip standar
├── .env.example               # Templat konfigurasi (tanpa kunci rahasia)
├── .mailmap                   # Penyatuan nama author Git
├── src/certan_01/
│   ├── ingestion.py           # Ekstraksi dokumen, html.unescape & chunking 500/100
│   ├── vector_store.py        # Indeks vektor persisten ChromaDB (all-MiniLM-L6-v2)
│   ├── search.py / solver.py  # Algoritma A* Search (M1) & CSP AC-3 + FC (M2)
│   ├── ops_db.py              # Akses SQLite read-only (50 resi, 5 kurir, klaim)
│   ├── mcp_server.py          # Server FastMCP (6 alat tervalidasi Pydantic v2)
│   ├── agent_core.py          # Orkestrator ReAct (Google Gemini SDK + fallback)
│   ├── dashboard_service.py   # Streaming UI, sesi multi-turn & telemetri TCP
│   ├── guardrails.py          # Delimiter <<<USER_INPUT>>>, anti-injeksi & redaksi PII
│   └── observability.py       # Pencatat AgentOps JSONL, p50/p95 & biaya USD/IDR
├── data/                      # Korpus SOP/UU, logistics_ops.db, graf OSM, chroma_db/
├── scripts/                   # Skrip evaluasi LLM-as-a-Judge & generator figur 300 DPI
├── tests/                     # 8 modul pengujian otomatis (146 kasus uji)
└── reports/                   # Hasil benchmark CSV/JSON, log sampel & figur grafik
```

---

## Cara Menjalankan

Prasyarat: **Python 3.11+**, **Astral `uv`**, dan kunci **`GEMINI_API_KEY`**.

```bash
# 1. Klon repositori dan sinkronkan dependensi
git clone https://github.com/maxrumbo/Certan-01.git
cd Certan-01
uv sync

# 2. Siapkan berkas .env (jangan pernah di-commit)
cp .env.example .env
# Isi nilai GEMINI_API_KEY di dalam .env

# 3. Jalankan seluruh 146 pengujian otomatis
uv run pytest -q

# 4. Luncurkan aplikasi web PARDALANI di http://127.0.0.1:7860
uv run python app.py
```

Perintah evaluasi tambahan:

```bash
uv run python scripts/run_llm_judge_eval.py --runs 3   # Evaluasi live 12 skenario x 3 putaran
uv run python scripts/generate_final_figures.py        # Buat ulang 3 figur 300 DPI
```

---

## Tim Pengembang

**Kelompok 11 — Dosen Pengampu:** Samuel Indra Gunawan Situmeang, S.T.I.,M.Sc

| NIM | Nama | Peran | Kontribusi Utama | Porsi |
| :--- | :--- | :--- | :--- | :---: |
| `12S24037` | **Maxwell Rumahorbo** | Integration &amp; Interface Engineer / AgentOps | FastMCP, A* M1 &amp; kalibrasi OSM, `observability.py`, UI Gradio 6 **PARDALANI**, Bab 3–4 | **40%** |
| `12S24054` | **Rahel Silaban** | AI Architect, Model &amp; Knowledge Lead | Agen ReAct &amp; System Prompt, `ingestion.py` &amp; ChromaDB RAG, `guardrails.py`, CSP M2, Bab 2 &amp; 6 | **30%** |
| `12S24017` | **Arya Sinambela** | QA, Evaluation &amp; Ethics Lead | Evaluasi *multi-run* LLM-as-a-Judge &amp; Red-Team, benchmark RAG/UI, audit UU PDP &amp; SE 9/2023, Bab 1, 5 &amp; Lampiran E–G | **30%** |

---

## Riwayat Tag Milestone &amp; Lisensi

| Tag | Cakupan |
| :--- | :--- |
| `v0.1-milestone1` | Perumusan masalah, PEAS, optimasi rute A* &amp; UCS, peta OSM Laguboti |
| `v0.2-milestone2` | Alokasi armada CSP Solver (AC-3 + *Forward Checking* + MRV/LCV) |
| `v0.3-milestone3` | *Pipeline* korpus, *chunking* 500/100 &amp; basis vektor ChromaDB |
| `v0.4-milestone4` | Orkestrasi agen ReAct, server FastMCP 6 alat, SQLite &amp; sitasi ketat |
| `v0.5-milestone5` | Dashboard web interaktif Gradio 6, *streaming*, peta Leaflet &amp; sesi *multi-turn* |

Proyek ini dirilis di bawah lisensi [MIT License](LICENSE).
