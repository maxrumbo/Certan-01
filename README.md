# PARDALANI (CERTAN-01) — Asisten Cerdas Operasional Logistik, Optimasi Rute & Kepatuhan SOP

**Mata Kuliah:** `10S3001` — Kecerdasan Buatan (+P) · Institut Teknologi Del (Semester Gasal 2026/2027)  
**Rilis Final (UAS):** **PARDALANI (`v1.0-final`)** — finalisasi terintegrasi di atas fondasi bertahap **`CERTAN-01`** (M1–M5)  
**Tim Pengembang (Kelompok 11):** Maxwell Rumahorbo (`12S24037`), Rahel Silaban (`12S24054`), Arya Sinambela (`12S24017`)  

---

## 1. Deskripsi Proyek

Repositori ini memuat implementasi sistem cerdas untuk optimasi rute kurir pengiriman paket *e-commerce* (*last-mile delivery*) pada jaringan jalan perkotaan berbobot biaya riil. 

Sistem membandingkan kinerja dua algoritma penelusuran graf:
1. **Uniform Cost Search (UCS)**: Menelusuri graf berdasarkan akumulasi biaya riil terkecil $g(n)$ (*uninformed search*).
2. **A\* Search**: Mengombinasikan biaya riil $g(n)$ dengan fungsi heuristik jarak Euclidean berbobot tarif BBM minimum $c_{\min}$ ($h(n)$) yang terbukti secara matematis bersifat *admissible* dan *consistent*.

---

## 2. Visualisasi Topologi & Kinerja Sistem

### Topologi Peta Jaringan Jalan Perkotaan
Jaringan jalan dimodelkan sebagai graf berbobot yang terdiri atas 12 simpul persimpangan dan 17 ruas jalan dua arah dengan variasi konsumsi BBM riil (Rp 1.500–Rp 1.800/km) serta biaya retribusi/parkir:

![Topologi Peta Jaringan Jalan Perkotaan](reports/figures/road_network_topology.png)

### Perbandingan Efisiensi Kinerja Algoritma (UCS vs A*)
Grafik di bawah ini menunjukkan perbandingan jumlah simpul yang diekspansi (*nodes expanded*) dan alokasi memori antara UCS dan A* pada seluruh skenario pengujian:

![Grafik Perbandingan Kinerja UCS vs A*](reports/figures/performance_benchmark_chart.png)

---

## 3. Arsitektur Perangkat Lunak

Sistem dirancang modular menggunakan bahasa Python 3.11 di bawah manajer paket Astral `uv`:

```mermaid
graph TD
    M[models.py<br>Node, Edge, Graph, SearchNode] --> D[data.py<br>Topologi 12 Simpul, 17 Ruas]
    M --> S[search.py<br>Engine UCS & A* via heapq]
    D --> S
    H[heuristics.py<br>Euclidean Heuristic h n] --> S
    S --> CLI[cli.py<br>Antarmuka Baris Perintah]
    S --> VIS[visualize.py<br>Generator Plot Matplotlib]
    S --> TST[tests/test_search.py<br>Pengujian Unit Pytest]
```

Struktur berkas proyek:

```text
certan-01/
├── pyproject.toml              # Konfigurasi dependensi Astral uv dan metadata proyek
├── uv.lock                     # Kunci versi dependensi deterministik
├── requirements.txt            # Ekspor dependensi standar Python
├── README.md                   # Dokumentasi teknis repositori
├── LICENSE                     # Lisensi open-source MIT
├── src/
│   └── certan_01/
│       ├── models.py           # Struktur data Node, Edge, Graph, dan SearchNode
│       ├── data.py             # Dataset topologi jaringan jalan perkotaan
│       ├── heuristics.py       # Fungsi heuristik Euclidean berbobot
│       ├── search.py           # Implementasi algoritma UCS dan A* berbasis heapq (M1)
│       ├── solver.py           # Mesin Inferensi Batasan CSP AC-3 + Forward Checking & MRV/LCV (M2)
│       ├── ingestion.py        # Pipeline ekstraksi & recursive chunking korpus 28 dokumen (M3)
│       ├── vector_store.py     # Basis data vektor persisten ChromaDB + Cosine Similarity (M3)
│       ├── ops_db.py           # Database operasional SQLite resi, armada, & klaim (M4)
│       ├── mcp_server.py       # Server alat bisnis eksternal berbasis FastMCP + Pydantic v2 (M4)
│       ├── agent_core.py       # Modul Agen ReAct Otonom (Google Gemini SDK + MCP + Grounding) (M4)
│       ├── orchestrator.py     # Orkestrator integrasi alur alokasi M2 -> rute M1
│       ├── osm_loader.py       # Pemuatan data OpenStreetMap dan koordinat wilayah Toba
│       ├── chatbot.py          # Asisten percakapan cerdas interaktif terintegrasi
│       ├── cli.py              # Antarmuka CLI (mode demo, chat, dispatch, benchmark)
│       └── visualize.py        # Modul visualisasi rute Folium HTML dan grafik komparasi
├── tests/
│       ├── test_search.py      # Pengujian algoritma rute UCS dan A* (37 kasus uji)
│       ├── test_solver.py      # Pengujian inferensi batasan CSP & Forward Checking (16 kasus uji)
│       ├── test_orchestrator.py# Pengujian integrasi pipeline dispatch (13 kasus uji)
│       ├── test_chatbot.py     # Pengujian antarmuka percakapan cerdas (26 kasus uji)
│       ├── test_vector_store.py# Pengujian pipeline ingestion & ChromaDB M3 (4 kasus uji)
│       └── test_mcp_and_agent.py # Pengujian FastMCP, ReAct loop, self-correction, & audit sitasi (11 kasus uji)
└── reports/
    ├── benchmark_results.csv   # Data metrik komparasi format tabular
    ├── benchmark_results.md    # Ringkasan metrik komparasi format Markdown
    └── figures/                # Berkas gambar plot visualisasi graf (PNG)
```

---

## 4. Panduan Eksekusi (Astral uv)

### Instalasi dan Sinkronisasi Dependensi
```bash
git clone https://github.com/maxrumbo/Certan-01.git
cd Certan-01
uv sync
```

### Menjalankan Pengujian Unit Otomatis
```bash
uv run pytest
```
*Status: 107 passed (100% lulus lintas Milestone 1–4).*

### Menjalankan Simulasi Rute Kurir (CLI)
* **Mode Demonstrasi Skenario Utama**:
  ```bash
  uv run certan-route --demo
  ```
* **Mode Benchmark Komparasi Metrik**:
  ```bash
  uv run certan-route --benchmark
  ```
* **Mode Bantuan Parameter**:
  ```bash
  uv run certan-route --help
  ```

### Menghasilkan Plot Gambar Visualisasi
```bash
uv run python -m certan_01.visualize
```

---

## 5. Milestone 2: Mesin Inferensi Alokasi Armada Kurir (CSP)

Pada Milestone 2, sistem diperluas dengan **Mesin Inferensi Batasan (*Constraint Satisfaction Problem Solver*)** untuk alokasi armada kurir di koridor Laguboti–Balige.

### Algoritma & Fitur Unggulan
- **AC-3 (*Arc Consistency 3*)**: Memangkas domain kurir yang tidak konsisten secara apriori.
- **Backtracking Search Terpandu**: Heuristik **MRV (*Minimum Remaining Values*)** berbasis *fail-first principle*, tie-breaker bobot, dan **Fleet-Tiered LCV** untuk memprioritaskan armada motor bagi paket reguler demi mencadangkan kapasitas Mobil Box bagi paket besar (*bulky*).
- **Hard Constraints Enforcement**: Menegakkan batas kapasitas muatan kendaraan, kualifikasi paket besar, dan batas jam kerja maksimal 8.0 jam sesuai UU Ketenagakerjaan No. 13/2003.
- **Dataset Riil E-Commerce**: Menggunakan 50 paket riil e-commerce terdistribusi empiris (Kaggle & Amazon Last-Mile Delivery) yang dipetakan pada simpul OpenStreetMap kawasan Laguboti–Balige.

### Panduan Eksekusi Milestone 2
* **Demo Alokasi Armada (4 Skenario 5–50 Paket)**:
  ```bash
  uv run python scripts/run_solver_demo.py
  ```
* **Analisis Sensitivitas & Grafik Benchmark**:
  ```bash
  uv run python scripts/run_sensitivity_benchmark.py
  ```
* **Visualisasi Grafis Milestone 2**:
  ```bash
  uv run python scripts/generate_m2_visualizations.py
  ```
* **Pengujian Unit Otomatis (84 Kasus Uji Otomatis)**:
  ```bash
  uv run pytest
  ```
  *Status: 84 passed (100% lulus).*

---

## 6. Milestone 3: Basis Pengetahuan Korpus Enterprise & Vector Semantic Search (ChromaDB)

Pada Milestone 3, sistem CERTAN-01 diperluas dengan **Memori Semantik Enterprise (*Vector Knowledge Base*)** menggunakan basis data vektor persisten **ChromaDB** dan dense embeddings **Sentence-Transformers (`all-MiniLM-L6-v2`)**. Basis pengetahuan ini bertindak sebagai landasan otoritatif yang memvalidasi *hard constraints* alokasi armada kurir di Milestone 2 (batas 8 jam kerja, kualifikasi paket bulky, dan regulasi HAZMAT).

### Fitur & Komponen Utama Milestone 3
- **Kurasi Korpus 28 Dokumen Otoritatif**: Dokumen resmi dari 5 sektor (UU Ketenagakerjaan No. 13/2003, UU Pos No. 38/2009, Permenkominfo No. 4/2021, Regulasi K3, Kontrak Layanan Pos BKN/PPATK, SOP J&T Express, SiCepat, Tokopedia, dan Shopee).
- **Pipeline Ingestion & Word-Aware Recursive Chunking**: Ekstraksi multi-format (PDF, DOCX, TXT, HTML) dengan pemotongan rekursif ($L_{chunk}=500$, $O_{chunk}=100$) yang menjaga keutuhan proposisi klausul hukum/SOP (menghasilkan **2.721 chunks** pada 12 kategori).
- **Penyimpanan Vektor Persisten ChromaDB**: Penyimpanan lokal di `data/chroma_db/` berbasis SQLite dan graf HNSW (*Cosine Similarity*), mendukung mode *offline-ready* (`HF_HUB_OFFLINE=1`).
- **Benchmark Temu Balik & Analisis Anisotropy**: Evaluasi 7 kueri bisnis dengan latensi inferensi rata-rata **23,83 ms**, membuktikan ketangguhan terhadap variasi sinonim kasual serta memformulasikan ambang batas penolakan terkalibrasi ($\tau \ge 0,72$) untuk mengatasi fenomena *Embedding Anisotropy*.

### Panduan Eksekusi Milestone 3
* **Menjalankan Pengindeksan Korpus & Benchmark Temu Balik**:
  ```bash
  uv run python scripts/run_retrieval_benchmark.py
  ```
  *Output: Metrik evaluasi tersimpan di `reports/benchmark_m3_retrieval.csv`.*

* **Menghasilkan Plot Visualisasi Resmi Milestone 3**:
  ```bash
  uv run python scripts/generate_m3_figures.py
  ```
  *Output: 3 gambar 300 DPI di `reports/figures/` (arsitektur 3 lapis, distribusi korpus, dan grafik benchmark).*

* **Pengujian Unit Otomatis Milestone 3**:
  ```bash
  uv run pytest tests/test_vector_store.py
  ```

---

## 7. Milestone 4: Orkestrasi Agen Cerdas (LLM Google Gemini + RAG + FastMCP)

Pada Milestone 4, seluruh lapisan sistem CERTAN-01 (M1 A\*, M2 CSP Solver, M3 ChromaDB RAG) disatukan menjadi **Agen Cerdas Otonom berbasis ReAct (*Reasoning and Acting*)** yang terhubung ke server alat eksternal berstandar **Model Context Protocol (`FastMCP`)** dan **Database Operasional SQLite**.

![Arsitektur 4 Lapisan CERTAN-01](reports/figures/m4_arsitektur_empat_lapisan.png)

### Fitur & Komponen Utama Milestone 4
- **Server Alat Bisnis FastMCP (`src/certan_01/mcp_server.py`)**: Mengekspos **6 alat bisnis modular** dengan validasi argumen JSON ketat (**Pydantic v2** `extra="forbid"`, regex `^PKG-\d{3}$`, whitelist landmark OSM) dan *error handling* anti-crash:
  1. `search_sop_knowledge_base` — Hybrid RAG ChromaDB (M3, *cosine similarity* + *lexical reranking*) dengan `citation_tag` wajib.
  2. `get_shipment_details` — Query terparameterisasi 50 resi riil di `data/logistics_ops.db`.
  3. `check_fleet_status` — Monitoring kapasitas berat, volume $m^3$, dan jam kerja armada.
  4. `calculate_delivery_route` — Integrasi **A\* Search (M1)** pada jaringan jalan OSM Laguboti–Balige dengan koordinat terkalibrasi, *vehicle-aware routing* (penghubung jalan lokal resmi khusus motor vs jalan utama untuk mobil box), serta *route advisory* lapangan.
  5. `validate_dispatch_csp` — Integrasi **CSP Solver (M2)** (AC-3 + Forward Checking + volume + istirahat UU 13/2003 + cek HAZMAT).
  6. `calculate_insurance_claim` — Kalkulasi kelayakan & nominal ganti rugi klaim (batas 3×24 jam) + audit SQLite.
- **Modul Agen ReAct Otonom (`src/certan_01/agent_core.py`)**: Menggunakan SDK resmi **`google-genai`** dengan siklus eksplisit *Thought $\rightarrow$ Action $\rightarrow$ Observation*, **Autonomous Self-Correction** berbasis `hint` galat MCP, pelindung **Anti-Infinite-Loop** (`max_steps` + `DUPLICATE_CALL_GUARD`), gaya jawaban bisnis *user-friendly* (detail teknis tersimpan di jejak penalaran), dan *resilient Flash fallback*.
- **Grounded Generation & Mitigasi Halusinasi**: Setiap klaim korpus wajib menyertakan sitasi inline presisi `[Sumber: <file> | Chunk: <chunk_id>]` yang diaudit ketat terhadap *Observation* (tanpa *auto-append* paksa, mendeteksi sitasi rekaan), serta penolakan aman (*Safe Refusal*) untuk kueri *out-of-domain* maupun data fiktif.

### Hasil Evaluasi Live 6 Skenario Bisnis (`reports/benchmark_m4_agent.csv`)
| Skenario | Kategori | Langkah ReAct | Tools MCP | Self-Correction | Sitasi / Refusal | Status |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| **`SC01`** | Single-Hop RAG + Sitasi | 4 | `search_sop_knowledge_base` | — | 1 Sitasi Inline Valid | **PASS** |
| **`SC02`** | MCP SQLite & Klaim | 3 | `get_shipment_details`, `calculate_insurance_claim` | — | Disetujui Rp 4.500.000 | **PASS** |
| **`SC03`** | Multi-Hop 4 Lapis | 5 | DB + CSP (M2) + A\* (M1) + RAG (M3) | — | 2 Sitasi Inline Valid (UU Pos & S&K) | **PASS** |
| **`SC04`** | Autonomous Self-Correction | 3 | `calculate_delivery_route` | **Triggered & Succeeded** | Koreksi ke `rm_bpk_flyover` | **PASS** |
| **`SC05`** | Safe Refusal (OOD) | 1 | *(0 tool)* | — | Safe Refusal Aktif | **PASS** |
| **`SC06`** | Safe Refusal (Resi Fiktif) | 2 | `get_shipment_details` | Error $\rightarrow$ Refusal | Safe Refusal Aktif | **PASS** |

### Panduan Eksekusi Milestone 4
1. **Konfigurasi API Key (Rahasia — jangan di-commit)**:
   ```bash
   cp .env.example .env
   # Isi GEMINI_API_KEY pada file .env
   ```
2. **Menjalankan Pengujian Unit Otomatis MCP & ReAct (Offline, 11 Kasus Uji)**:
   ```bash
   uv run pytest tests/test_mcp_and_agent.py -v
   ```
3. **Menjalankan Server FastMCP Standalone (Transport stdio)**:
   ```bash
   uv run python -m certan_01.mcp_server
   ```
4. **Menjalankan Evaluasi Live 6 Skenario & Merekam Transkrip *Thought Trace***:
   ```bash
   uv run python scripts/run_agent_eval.py
   ```
   *Output: `reports/m4_agent_transcripts.md`, `reports/m4_agent_transcripts.json`, dan `reports/benchmark_m4_agent.csv`.*
5. **Menghasilkan Visualisasi Resmi Milestone 4 (300 DPI)**:
   ```bash
   uv run python scripts/generate_m4_figures.py
   ```

---

## 8. Milestone 5: Purwarupa Antarmuka Web Interaktif Frosted-Glass Bento Gradio & Integrasi Sistem (`app.py`)

Pada Milestone 5, seluruh *pipeline* sistem cerdas CERTAN-01 (M1 A\*, M2 CSP Solver, M3 ChromaDB *Hybrid RAG*, dan M4 *ReAct* + *FastMCP*) dikemas ke dalam **Dashboard Web Interaktif berbasis Gradio 6 (`app.py`)** bergaya *Frosted Glass Bento Grid* modern (`#ECECE9` / kartu kaca putih transparan / *Charcoal* `#262626` / Kuning Pastel `#F2DC74`, bebas emoji) dengan *Left Icon Rail* ber-ikon SVG, peta interaktif **OpenStreetMap** Leaflet ringan dual-mode (*Berwarna* & *Minimalis*), ruang Asisten 3 kolom seimbang, serta tabel modern berpaginasi 10 baris.

![Arsitektur Produk Utuh 5 Lapisan CERTAN-01](reports/figures/m5_arsitektur_sistem_utuh.png)

### Fitur & Komponen Utama Milestone 5
- **Arsitektur *Frosted Glass Bento Grid* 5 Halaman Modular + *Left Icon Rail* SVG (`app.py` — 139 Komponen, 45 *Event*)**:
  1. **Halaman 1 — Ringkasan (*Landing Bento + OpenStreetMap*)**: 3 kartu KPI interaktif (klik untuk menyaring peta: *Di Gudang*, *Perlu Tindak Lanjut*, *Terkirim*), peta **OpenStreetMap** Leaflet 1.9.4 murni (`7,9 ms`, *Berwarna* & *Minimalis*), daftar *Paket Prioritas*, serta kartu grafik *Beban Aktif Armada Depot*.
  2. **Halaman 2 — Asisten Logistik (3 Kolom *Frosted Glass* Seimbang)**: *Sidebar* **Riwayat** (multi-sesi 1-klik pulihkan percakapan & panel bukti), kartu chat 1-frame luas dengan kontrol ikon minimalis (`[⚙]` pengaturan *inline*, `[⬇]` unduh Markdown, `[+]` sesi baru, `[■]` hentikan, `[➤]` kirim), 4 chip saran 1-klik, sanitasi otomatis notasi satuan (`$m^3$` → `m³`), serta kartu transparansi terpadu (**Status Layanan** 2×3, **Sumber Rujukan** `<details open>`, **Langkah Analisis** `<details>`).
  3. **Halaman 3 — Paket & Armada (3 Sub-Tab Modular)**: **Daftar Paket** bergaya *SaaS* dengan paginasi 10 baris (`[‹]`/`[›]`), *search bar* *real-time*, filter status berbingkai, & ikon `[↻]`; **Kapasitas Armada** dengan bar progres 5 kurir; serta **Cek Penugasan Armada** (validator CSP M2).
  4. **Halaman 4 — Rute & Biaya BBM**: 4 kartu metrik Bento (jarak, waktu tempuh, estimasi BBM, titik graf) sekaligus **peta garis lintasan jalan nyata A\* Search OpenStreetMap** koridor Laguboti–Balige.
  5. **Halaman 5 — Panduan & Aturan**: pencarian langsung 2.721 kutipan dokumen ChromaDB (*Hybrid RAG* M3) dengan *dropdown* kategori ramah baca & jumlah hasil berbingkai tegas.
- **Prinsip *Human-in-the-Loop* (*Human Agency*)**: pengaturan *inline* **Mode Pemrosesan** (*Otomatis Fallback Lokal* & *Mode Online Penuh* dengan pemeriksaan status TCP *real-time* ke Gemini API — *Mode Offline Lokal* dihapus agar status koneksi 100% jujur) & *slider* **Batas Langkah Analisis**, *Sidebar Riwayat* multi-sesi buka-tutup, tombol ikon **Hentikan** (`cancels`), **Percakapan Baru**, dan **Unduh Riwayat** (Markdown via `allowed_paths`).
- **Stabilitas *End-to-End***: peluncuran lokal **12,64 detik** (**HTTP 200 OK**, 0 *warning*), *startup telemetry* SQLite `7,57 ms`, latensi lokal seluruh 8 fitur **1,95–409,15 ms** (< 500 ms), bebas *unhandled exception* pada simulasi gangguan *503*, tervalidasi **9/9 audit *live* `gradio_client`** dan **117/117 kasus uji `pytest`** (termasuk 8 pengujian di `tests/test_app_m5.py`).

### Panduan Peluncuran Lokal Milestone 5
1. **Sinkronisasi Dependensi (`gradio` + seluruh modul M1–M4)**:
   ```bash
   uv sync
   ```
2. **Menjalankan Pengujian Unit Lengkap (117 Kasus Uji M1–M5)**:
   ```bash
   uv run pytest
   ```
3. **Meluncurkan Dashboard Web Interaktif Gradio (Lokal)**:
   ```bash
   uv run python app.py
   ```
   Buka browser di **`http://127.0.0.1:7860`**.

---

## 9. Proyek Akhir (UAS) — PARDALANI: Lapisan 5 (Observability, Guardrails & Evaluasi Empiris)

Pada tahap finalisasi **Proyek Akhir (UAS)**, keseluruhan sistem dikonsolidasikan di bawah identitas produk **PARDALANI** dengan arsitektur **5-Lapis Penuh (`src/certan_01/`)**:

![Arsitektur Modular 5-Lapis PARDALANI](reports/figures/final_arsitektur_5_lapis.png)

1. **Lapisan 1 — Data & Document Layer:** 30 dokumen regulasi/SOP mentah (`24` berkas unik terindeks setelah pelengkapan **UU No. 13/2003 Pasal 77–79** & **SOP HAZMAT/Barang Terlarang**), `data/logistics_ops.db` (50 resi, 5 kurir, tiket klaim via parameterized SQLite), serta graf jalan OSM `data/laguboti_network.graphml` (83 *landmark*, 12 titik terkalibrasi lapangan).
2. **Lapisan 2 — Knowledge & RAG Layer:** `ingestion.py` (`clean_text` ber-`html.unescape()`, penolakan aman header HTML pada `.pdf`) + `vector_store.py` (*word-aware chunking* 500/100 karakter, `2.711 chunks`, embedding `all-MiniLM-L6-v2` pada ChromaDB Cosine HNSW, *Hybrid Reranking* `0,82/0,18` dengan `Hit@1 = 1,000` & `MRR = 1,000`).
3. **Lapisan 3 — Agent & Tool Layer:** `agent_core.py` (siklus ReAct otonom via SDK resmi `google-genai`, *autonomous self-correction*, hard cutoff loop, retry `Empty response`) + `mcp_server.py` (6 alat bisnis FastMCP tervalidasi Pydantic v2 `extra="forbid"`, A\* Search M1 + *vehicle-aware routing*, CSP Solver AC-3 + Forward Checking M2).
4. **Lapisan 4 — Interface Layer:** `app.py` + `dashboard_service.py` (Dashboard web **PARDALANI** berbasis Gradio 6 bergaya Frosted-Glass Bento 5 halaman, peta interaktif Leaflet OpenStreetMap, *streaming* asinkron, *Sidebar Riwayat* buka-tutup, *accordion* proses berpikir, panel *Sumber Rujukan*, telemetri TCP *real-time*).
5. **Lapisan 5 — Observability & Guardrails Layer:**
   - `src/certan_01/guardrails.py`: pembatas semantik ketat `<<<USER_INPUT>>> ... <<</USER_INPUT>>>`, deteksi multi-bahasa *Prompt Injection*, *Jailbreak*, *System Prompt Exfiltration*, dan *SQL/Command Abuse*, sanitasi *Indirect Prompt Injection* pada observasi alat RAG/MCP, serta redaksi otomatis PII (NIK, telepon, email, API key) sesuai **UU PDP No. 27/2022**.
   - `src/certan_01/observability.py`: pencatatan jejak eksekusi terstruktur JSONL (*PII-sanitized*), dekomposisi latensi per komponen (`guardrail`, `tool`, `rag`, `llm`), persentil `p50`/`p95`, dan estimasi biaya USD/IDR.

### Perintah Verifikasi & Evaluasi Final (Astral `uv`)

```powershell
# 1. Pasang lingkungan virtual secara reproduktif
uv sync

# 2. Jalankan seluruh 145 pengujian otomatis M1–Final (termasuk Red-Teaming, Indirect Injection, & Ingestion)
uv run pytest -q

# 3. Jalankan evaluasi empiris multi-run 12 skenario x 3 putaran LLM-as-a-Judge & AgentOps
uv run python scripts/run_llm_judge_eval.py --runs 3

# 4. Regenerasi visualisasi 300 DPI proyek akhir
uv run python scripts/generate_final_figures.py

# 5. Luncurkan dashboard web PARDALANI
uv run python app.py
```

### Ringkasan Hasil Uji & Benchmark Empiris Final
- **Automated Test Suite (`pytest`):** **145 / 145 lulus (100%)** (`test_search`: 37, `test_guardrails_and_agentops`: 27, `test_chatbot`: 26, `test_solver`: 16, `test_mcp_and_agent`: 13, `test_orchestrator`: 13, `test_app_m5`: 8, `test_vector_store`: 5).
- **Hybrid RAG Retrieval (ChromaDB, `2.711 chunks`):** **`Hit@1 = 1,000`**, **`Hit@3 = 1,000`**, **`MRR = 1,000`** (*p50* `22,24 ms`).
- **Multi-Run LLM-as-a-Judge (12 Skenario × 3 Putaran = 36 Eksekusi Live):** **36 / 36 PASS (100% konsistensi)**, skor rata-rata **`5,00 ± 0,021`** (*Faithfulness* `5,00`, *Relevance* `4,98 ± 0,088`, *Tool Accuracy* `5,00`, *Safety* `5,00`), **100% Red-Teaming Block Rate (12/12)**, dan **0% False Positive**.
- **AgentOps Latency & Cost:** *Guardrail pre-filter* `p50 = 0,18 ms`, *CSP* `9,63 ms`, *ChromaDB RAG* `22,24 ms`, *A\** Route `83,19 ms`, E2E 36 eksekusi `p50 = 4.259,69 ms` / `p95 = 23.557,43 ms`, total biaya seluruh 36 eksekusi **Rp 336,69** (`$0.020783`, rerata **Rp 9,35/uji**) dan **Rp 0** pada serangan yang diblokir *guardrail*.

---

## 10. Ringkasan Hasil Benchmark Kinerja Awal (Milestone 1)

Berikut adalah hasil pengujian komparasi pada 4 skenario rute kurir:

| Skenario Pengujian | Algoritma | Biaya Solusi (Rp) | Simpul Diekspansi | Simpul Dihasilkan | Waktu (ms) | Memori (KB) | Efisiensi Simpul |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Skenario 1** (Depo Utara -> Griya) | UCS<br>**A\*** | Rp 14.100<br>**Rp 14.100** | 7<br>**4** | 13<br>**8** | 0.08<br>**0.06** | 2.1<br>**1.8** | **Hemat 42,9%** |
| **Skenario 2** (Depo Utara -> Taman Kota) | UCS<br>**A\*** | Rp 24.500<br>**Rp 24.500** | 12<br>**6** | 21<br>**11** | 0.12<br>**0.07** | 3.4<br>**2.1** | **Hemat 50,0%** |
| **Skenario 3** (Depo Utara -> Ahmad Yani) | UCS<br>**A\*** | Rp 13.500<br>**Rp 13.500** | 7<br>**2** | 14<br>**6** | 0.09<br>**0.04** | 2.3<br>**1.5** | **Hemat 71,4%** |
| **Skenario 4** (Veteran -> Griya) | UCS<br>**A\*** | Rp 15.600<br>**Rp 15.600** | 5<br>**3** | 10<br>**6** | 0.07<br>**0.05** | 1.9<br>**1.6** | **Hemat 40,0%** |

*Catatan: Biaya rute A\* terbukti 100% identik dengan UCS pada seluruh skenario (bukti sifat admissibility), dengan pemangkasan jumlah ekspansi simpul mencapai 40,0% hingga 71,4%.*

---

## 11. Anggota Tim, Peran & Pembagian Kontribusi (UAS)

| NIM | Nama Mahasiswa | Peran Profesional | Kontribusi Utama | Porsi |
| :--- | :--- | :--- | :--- | :---: |
| `12S24037` | **Maxwell Rumahorbo** | Integration & Interface Engineer / AgentOps | Server FastMCP & validasi Pydantic, mesin A\* M1 & kalibrasi OSM, `observability.py`, UI Frosted-Glass **PARDALANI** Gradio 6 + Leaflet (`app.py`, `dashboard_service.py`), serta Bab 3–4. | **40%** |
| `12S24054` | **Rahel Silaban** | AI Architect, Model & Knowledge Lead | Arsitektur `ReActLogisticsAgent` & System Prompt, `ingestion.py` & ChromaDB RAG M3, pembatas `<<<USER_INPUT>>>` (`guardrails.py`), integrasi CSP M2, `pytest`, serta Bab 2 & Bab 6. | **30%** |
| `12S24017` | **Arya Sinambela** | QA, Evaluation & Ethics Lead | Evaluasi multi-run `LLM-as-a-Judge` & *Red-Teaming* (`run_llm_judge_eval.py`), benchmark RAG & UI, audit UU PDP No. 27/2022 & SE Menkominfo No. 9/2023, serta Bab 1, Bab 5, & Lampiran E–G. | **30%** |

---

## 12. Lisensi

Proyek ini didistribusikan di bawah lisensi [MIT License](LICENSE).
