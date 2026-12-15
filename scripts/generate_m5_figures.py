"""
generate_m5_figures.py
----------------------
Menghasilkan 4 gambar publikasi resmi 300 DPI untuk Laporan Milestone 5:
  1. reports/figures/m5_arsitektur_sistem_utuh.png         : Arsitektur Produk 5 Lapisan CERTAN-01.
  2. reports/figures/m5_human_ai_interaction_flow.png      : Alur Interaksi Human-in-the-Loop & Streaming.
  3. reports/figures/m5_dashboard_layout_blueprint.png     : Blueprint Anatomi Tata Letak Workspace Gradio 6.
  4. reports/figures/m5_ui_performance_and_tests_chart.png : Grafik Benchmark Latensi Riil (benchmark_m5_ui.csv)
                                                             & Pertumbuhan Cakupan Automated Test Suite M1-M5 (115 Tes).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
BENCHMARK_M5_CSV = ROOT / "reports" / "benchmark_m5_ui.csv"


def generate_full_five_layer_architecture() -> None:
    """Gambar 1: Arsitektur Produk Perangkat Lunak Utuh CERTAN-01 (Milestone 1-5)."""
    fig, ax = plt.subplots(figsize=(13.2, 8.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 8.8)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, bg, border, title_col="#0F172A"):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.10,rounding_size=0.16",
            facecolor=bg, edgecolor=border, linewidth=1.8, zorder=3,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center",
                fontsize=9.8, fontweight="bold", color=title_col, zorder=4)
        ax.text(x + w / 2, y + (h - 0.44) / 2, body, ha="center", va="center",
                fontsize=8.3, color="#1E293B", linespacing=1.35, zorder=4)

    def draw_arrow(x1, y1, x2, y2, label="", col="#334155"):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=7,head_width=4.5",
            linewidth=1.7, color=col, zorder=5,
        )
        ax.add_patch(arr)
        if label:
            ax.text((x1 + x2) / 2 + 0.12, (y1 + y2) / 2, label,
                    fontsize=7.9, fontweight="bold", color=col, ha="left", va="center", zorder=6)

    ax.text(6.6, 8.48, "ARSITEKTUR PRODUK TERINTEGRASI 5 LAPISAN — CERTAN-01 (MILESTONE 5)",
            ha="center", va="center", fontsize=12.4, fontweight="bold", color="#0F172A")
    ax.text(6.6, 8.14, "Gradio 6 Interactive Web Dashboard (app.py) dengan End-to-End Integration ke Pipeline M1-M4",
            ha="center", va="center", fontsize=9.0, color="#475569")

    draw_box(
        0.8, 6.35, 11.6, 1.50,
        "LAPISAN 5 — FROSTED-GLASS BENTO DASHBOARD GRADIO 6 (app.py · 139 Komponen · 45 Event · 5 Halaman)",
        "Hal. 1: Ringkasan Bento + 3 KPI Klik-Saring + Peta OSM Leaflet  |  Hal. 2: Asisten 3 Kolom (Riwayat + Chat + Transparansi)\n"
        "Hal. 3: Tabel Paginasi 10 + Search & CSP (M2)  |  Hal. 4: Rute A* + Kartu Bento + Peta OSM (M1)  |  Hal. 5: Panduan RAG (M3)\n"
        "Human-in-the-Loop: Pengaturan Inline [Gear], Stop [■], Multi-Sesi Riwayat, & Ekspor Transkrip Markdown [⬇]",
        "#F0F9FF", "#0369A1", "#0C4A6E",
    )

    draw_box(
        1.5, 4.70, 10.2, 1.12,
        "DASHBOARD SERVICE & STREAMING BRIDGE (src/certan_01/dashboard_service.py)",
        "Multi-Turn Context & Intent-Entity Splitter | Worker Thread + Queue (on_step) -> Live UI Yield | Normalisasi LaTeX m³\n"
        "Leaflet OSM Murni (Berwarna/Minimalis · 7,9 ms) | HTML Semantic Renderers (<details>) | Graceful Fallback MCP Lokal",
        "#EEF2FF", "#4338CA", "#312E81",
    )

    draw_box(
        1.5, 2.95, 10.2, 1.25,
        "LAPISAN 4 (M4) — REACT AGENT CORE (agent_core.py) & FASTMCP SERVER (mcp_server.py)",
        "Google GenAI SDK (Resilient Flash Fallback) · Thought -> Action -> Observation · Self-Correction · Anti-Infinite-Loop\n"
        "FastMCP 4.2.7 + fastmcp.Client · Strict Pydantic v2 Validation · Strict Inline Citation Provenance Audit",
        "#F0FDF4", "#15803D", "#14532D",
    )

    draw_arrow(5.2, 6.35, 5.2, 5.82, "User Event & Session State", "#0369A1")
    draw_arrow(8.0, 5.82, 8.0, 6.35, "Streaming Frames (HTML + Tokens)", "#4338CA")
    draw_arrow(5.2, 4.70, 5.2, 4.20, "Contextual Query + on_step", "#4338CA")
    draw_arrow(8.0, 4.20, 8.0, 4.70, "ThoughtStep & AgentRunResult", "#15803D")

    draw_box(
        0.4, 0.45, 2.9, 1.95,
        "LAPISAN 3 (M3)\nChromaDB Hybrid RAG",
        "2.721 Chunks (22 Berkas)\nall-MiniLM-L6-v2 Offline\nCosine + Lexical Rerank",
        "#FEF3C7", "#B45309", "#78350F",
    )
    draw_box(
        3.55, 0.45, 2.9, 1.95,
        "DATABASE OPS\nSQLite Transaksional",
        "data/logistics_ops.db\n50 Resi · 5 Kurir · Klaim\nParameterized SQL Aman",
        "#F3E8FF", "#7E22CE", "#581C87",
    )
    draw_box(
        6.7, 0.45, 2.9, 1.95,
        "LAPISAN 2 (M2)\nCSP Solver Armada",
        "AC-3 + Forward Checking\nBerat + Volume + Bulky\nIstirahat Wajib UU13",
        "#ECFEFF", "#0E7490", "#155E75",
    )
    draw_box(
        9.85, 0.45, 2.95, 1.95,
        "LAPISAN 1 (M1)\nA* Pathfinder OSM",
        "83 Landmark Laguboti\nHeuristik Euclidean Valid\nBiaya BBM per Kendaraan",
        "#FFF1F2", "#BE123C", "#881337",
    )

    for cx, col in [(1.85, "#B45309"), (5.0, "#7E22CE"), (8.15, "#0E7490"), (11.32, "#BE123C")]:
        draw_arrow(cx, 2.95, cx, 2.40, "", col)
        draw_arrow(cx + 0.16, 2.40, cx + 0.16, 2.95, "", col)

    out_path = FIGURES_DIR / "m5_arsitektur_sistem_utuh.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[+] Berhasil membuat: {out_path}")


def generate_human_ai_interaction_flow() -> None:
    """Gambar 2: Alur Interaksi Human-in-the-Loop, Streaming, dan Panel Transparansi."""
    fig, ax = plt.subplots(figsize=(12.8, 6.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(6.4, 5.85, "ALUR INTERAKSI HUMAN-IN-THE-LOOP & STREAMING TRANSPARANSI (MILESTONE 5)",
            ha="center", va="center", fontsize=12.0, fontweight="bold", color="#0F172A")
    ax.text(6.4, 5.50, "Multi-Turn Session Management, Non-Blocking Event Queue, dan Pembaruan Live 3 Panel Transparansi",
            ha="center", va="center", fontsize=9.0, color="#475569")

    boxes = [
        (0.4, 3.15, 3.6, 1.85, "1. INPUT & HUMAN AGENCY",
         "Pengguna mengetik / klik 4 Chip Saran,\natau pilih sesi di Sidebar Riwayat.\nMode & Batas Langkah diatur inline via\nikon Gear di dalam kartu Asisten.",
         "#EFF6FF", "#1D4ED8"),
        (4.6, 3.15, 3.6, 1.85, "2. WORKER THREAD + QUEUE",
         "ReActLogisticsAgent berjalan di thread\nterpisah (UI tetap non-blocking).\nTiap ThoughtStep dikirim via queue\nke generator streaming Gradio.",
         "#EEF2FF", "#4338CA"),
        (8.8, 3.15, 3.6, 1.85, "3. FASTMCP & GRACEFUL FALLBACK",
         "Server FastMCP mengeksekusi SQLite,\nChromaDB, CSP M2, atau A* M1.\nJika API Gemini 429/503, sistem beralih\naman ke fallback MCP lokal (0 crash).",
         "#F0FDF4", "#15803D"),
        (0.9, 0.55, 5.1, 1.85, "4. LIVE UPDATE KARTU TRANSPARANSI TERPADU",
         "- Status Layanan (Grid 2x3 MCP): Siap / Memproses / Selesai / Diperbaiki\n"
         "- Sumber Rujukan: Auto-open <details open> + Badge Sumber Terverifikasi\n"
         "- Langkah Analisis: Accordion <details> (Thought, Action, Observation)",
         "#FFFBEB", "#B45309"),
        (6.8, 0.55, 5.1, 1.85, "5. TOKEN STREAMING & MULTI-SESI AUDIT",
         "- Jawaban mengalir bertahap ke gr.Chatbot (normalisasi LaTeX m³)\n"
         "- Kontrol ikon minimalis: Hentikan, Unduh Markdown, Percakapan Baru,\n"
         "  serta pemulihan 1-klik sesi terdahulu dari Sidebar Riwayat.",
         "#F0F9FF", "#0369A1"),
    ]

    for x, y, w, h, title, body, bg, border in boxes:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.10,rounding_size=0.16",
            facecolor=bg, edgecolor=border, linewidth=1.8, zorder=3,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center",
                fontsize=8.7, fontweight="bold", color=border, zorder=4)
        ax.text(x + w / 2, y + (h - 0.44) / 2, body, ha="center", va="center",
                fontsize=8.1, color="#0F172A", linespacing=1.38, zorder=4)

    arrows = [
        (4.0, 4.07, 4.6, 4.07, "#1D4ED8"),
        (8.2, 4.07, 8.8, 4.07, "#4338CA"),
        (10.6, 3.05, 3.45, 2.50, "#15803D"),
        (6.0, 1.47, 6.8, 1.47, "#B45309"),
    ]
    for x1, y1, x2, y2, col in arrows:
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=7,head_width=4.5",
                              linewidth=1.8, color=col, zorder=5)
        ax.add_patch(arr)

    out_path = FIGURES_DIR / "m5_human_ai_interaction_flow.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[+] Berhasil membuat: {out_path}")


def generate_dashboard_layout_blueprint() -> None:
    """Gambar 3: Blueprint Anatomi Bento Grid + Left Icon Rail SVG + OpenStreetMap (app.py)."""
    fig, ax = plt.subplots(figsize=(13.6, 8.1), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 8.1)
    ax.axis("off")

    ax.text(6.8, 7.78, "BLUEPRINT ARSITEKTUR BENTO GRID & LEFT ICON RAIL — GRADIO 6 (app.py)",
            ha="center", va="center", fontsize=12.0, fontweight="bold", color="#1F1F1F")
    ax.text(6.8, 7.46, "Frosted Glass Bento · Charcoal #262626 / Kuning #F2DC74 · Peta OSM Berwarna/Minimalis · 5 Halaman · 139 Komponen · 45 Event",
            ha="center", va="center", fontsize=8.4, color="#5C5C58")

    # Outer matte canvas (#ECECE9)
    frame = FancyBboxPatch((0.30, 0.30), 13.0, 6.88, boxstyle="round,pad=0.06,rounding_size=0.22",
                           facecolor="#ECECE9", edgecolor="#CFCFC8", linewidth=1.6, zorder=1)
    ax.add_patch(frame)

    # Left Vertical Icon Rail (White rounded pill bar)
    rail = FancyBboxPatch((0.52, 0.55), 1.15, 6.38, boxstyle="round,pad=0.04,rounding_size=0.20",
                          facecolor="#FFFFFF", edgecolor="#E0E0DA", linewidth=1.3, zorder=2)
    ax.add_patch(rail)
    ax.text(1.095, 6.62, "CERTAN", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1F1F1F", zorder=3)

    rail_items = [
        ("Ringkasan", 5.82, "#F2DC74", "#1F1F1F"),
        ("Asisten", 5.05, "#F6F6F3", "#262626"),
        ("Paket", 4.28, "#F6F6F3", "#4A4A46"),
        ("Rute", 3.51, "#F6F6F3", "#4A4A46"),
        ("Panduan", 2.74, "#F6F6F3", "#4A4A46"),
    ]
    for lbl, ry, rbg, rfg in rail_items:
        rb = FancyBboxPatch((0.63, ry), 0.93, 0.56, boxstyle="round,pad=0.03,rounding_size=0.12",
                            facecolor=rbg, edgecolor="#E0CE62" if rbg == "#F2DC74" else "#E4E4E0", linewidth=1.0, zorder=3)
        ax.add_patch(rb)
        ax.text(1.095, ry + 0.28, lbl, ha="center", va="center", fontsize=7.3, fontweight="bold", color=rfg, zorder=4)
    ax.text(1.095, 1.45, "Sidebar\nSVG Rail\n(5 Menu)", ha="center", va="center", fontsize=7.0, color="#6E6E6A", linespacing=1.3, zorder=3)

    # Top Breadcrumb Bar + CTA
    top = FancyBboxPatch((1.90, 6.22), 9.05, 0.71, boxstyle="round,pad=0.04,rounding_size=0.16",
                         facecolor="#FFFFFF", edgecolor="#E0E0DA", linewidth=1.2, zorder=2)
    ax.add_patch(top)
    ax.text(6.42, 6.58, "CERTAN-01 / Breadcrumb Halaman Aktif   |   [50 Paket] [5 Armada] [2.721 SOP] [83 Lokasi OSM] [Layanan Aktif]",
            ha="center", va="center", fontsize=7.7, fontweight="bold", color="#1F1F1F", zorder=3)

    cta = FancyBboxPatch((11.12, 6.22), 1.95, 0.71, boxstyle="round,pad=0.04,rounding_size=0.16",
                         facecolor="#262626", edgecolor="#1A1A1A", linewidth=1.2, zorder=2)
    ax.add_patch(cta)
    ax.text(12.095, 6.58, "Tanya Asisten\n(Pill 1-Klik)", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#FFFFFF", zorder=3)

    # Upper Half Showcase: Landing Bento Overview (KPI + OSM Map + Tasks + Fleet Chart)
    bento_grp = FancyBboxPatch((1.90, 3.38), 11.17, 2.66, boxstyle="round,pad=0.04,rounding_size=0.16",
                               facecolor="#F7F7F4", edgecolor="#D6D6CE", linewidth=1.2, zorder=2)
    ax.add_patch(bento_grp)
    ax.text(7.48, 5.86, "HALAMAN 1 (LANDING): RINGKASAN BENTO OPERASIONAL & PETA INTERAKTIF OPENSTREETMAP",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color="#1F1F1F", zorder=3)

    kpis = [
        (2.08, 4.92, 2.25, 0.75, "KPI 1: Di Gudang\n(Charcoal #262626)", "#262626", "#FFFFFF", "#262626"),
        (4.48, 4.92, 2.25, 0.75, "KPI 2: Tindak Lanjut\n(Putih #FFFFFF)", "#FFFFFF", "#1F1F1F", "#DCDCD6"),
        (6.88, 4.92, 2.25, 0.75, "KPI 3: Terkirim\n(Kuning #F2DC74)", "#F2DC74", "#1F1F1F", "#DFC755"),
    ]
    for kx, ky, kw, kh, ktxt, kbg, kfg, kec in kpis:
        kb = FancyBboxPatch((kx, ky), kw, kh, boxstyle="round,pad=0.03,rounding_size=0.14",
                            facecolor=kbg, edgecolor=kec, linewidth=1.1, zorder=3)
        ax.add_patch(kb)
        ax.text(kx + kw / 2, ky + kh / 2, ktxt, ha="center", va="center", fontsize=7.3, fontweight="bold", color=kfg, zorder=4)

    osm_box = FancyBboxPatch((2.08, 3.54), 7.05, 1.24, boxstyle="round,pad=0.03,rounding_size=0.14",
                             facecolor="#FFFFFF", edgecolor="#DCDCD6", linewidth=1.1, zorder=3)
    ax.add_patch(osm_box)
    ax.text(5.60, 4.16, "Peta Interaktif OpenStreetMap (Leaflet 1.9.4 Murni · Berwarna & Minimalis · 7,9 ms)\nKlik 3 KPI / Filter Status + Marker Lingkaran (#262626 & #F2DC74) + Pop-up Resi\n(Hal. 3: Tabel Paginasi 10 + Search Bar | Hal. 4: 4 Kartu Metrik Bento + Jalur Jalan A* OSM)",
            ha="center", va="center", fontsize=7.2, color="#1F1F1F", linespacing=1.32, zorder=4)

    task_box = FancyBboxPatch((9.32, 4.70), 3.57, 0.97, boxstyle="round,pad=0.03,rounding_size=0.14",
                              facecolor="#FFFFFF", edgecolor="#DCDCD6", linewidth=1.1, zorder=3)
    ax.add_patch(task_box)
    ax.text(11.10, 5.18, "Kartu Paket Prioritas (SQLite)\n6 Resi Retur / Cek Khusus / Bulky\ndengan Ikon SVG Monokrom",
            ha="center", va="center", fontsize=7.2, color="#1F1F1F", linespacing=1.3, zorder=4)

    fleet_box = FancyBboxPatch((9.32, 3.54), 3.57, 1.02, boxstyle="round,pad=0.03,rounding_size=0.14",
                               facecolor="#F2DC74", edgecolor="#DFC755", linewidth=1.1, zorder=3)
    ax.add_patch(fleet_box)
    ax.text(11.10, 4.05, "Kartu Beban Armada (#F2DC74)\nTotal Muatan Aktif (kg) +\nMini Grafik Batang 5 Kurir (K1-K5)",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color="#1F1F1F", linespacing=1.3, zorder=4)

    # Lower Half Showcase: Page 2 Wide 8:4 Chatbot + 3 Bento Transparency Cards
    chat_grp = FancyBboxPatch((1.90, 0.55), 11.17, 2.65, boxstyle="round,pad=0.04,rounding_size=0.16",
                               facecolor="#F7F7F4", edgecolor="#D6D6CE", linewidth=1.2, zorder=2)
    ax.add_patch(chat_grp)
    ax.text(7.48, 3.02, "HALAMAN 2: RUANG ASISTEN GLASSY 3 KOLOM SEIMBANG (RIWAYAT + CHAT 1-FRAME + TRANSPARANSI)",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color="#1F1F1F", zorder=3)

    hist_box = FancyBboxPatch((2.08, 0.72), 1.85, 2.10, boxstyle="round,pad=0.03,rounding_size=0.14",
                              facecolor="#FFFFFF", edgecolor="#CFCFC8", linewidth=1.1, zorder=3)
    ax.add_patch(hist_box)
    ax.text(3.005, 1.77, "SIDEBAR RIWAYAT\n• Tombol Ikon [+]\n• Daftar Sesi Aktif\n  & Sesi Tersimpan\n• 1-Klik Pulihkan\n  Chat + Transparansi",
            ha="center", va="center", fontsize=6.9, color="#1F1F1F", linespacing=1.32, zorder=4)

    wide_chat = FancyBboxPatch((4.08, 0.72), 5.05, 2.10, boxstyle="round,pad=0.03,rounding_size=0.14",
                               facecolor="#FFFFFF", edgecolor="#262626", linewidth=1.2, zorder=3)
    ax.add_patch(wide_chat)
    ax.text(6.605, 1.77, "KARTU CHAT 1-FRAME LUAS (MINIMALIS IKON)\n• Header + Ikon [Gear Pengaturan Inline] [Unduh] [+ Baru]\n• gr.Chatbot Terpusat (Multi-Turn · Streaming · Satuan m³ Rapi)\n• 4 Chip Saran 1-Klik + Composer Dock [Input] [Stop] [Kirim]",
            ha="center", va="center", fontsize=7.0, color="#1F1F1F", linespacing=1.35, zorder=4)

    right_cards = [
        (9.32, 2.18, 3.57, 0.64, "1. Status Layanan (Grid 2x3 MCP)\n6 Modul Aktif + Indikator Titik CSS", "#FFFFFF", "#3E7B52"),
        (9.32, 1.45, 3.57, 0.64, "2. Sumber Rujukan (<details open>)\nSumber Terverifikasi + Relevansi %", "#FFFFFF", "#262626"),
        (9.32, 0.72, 3.57, 0.64, "3. Langkah Analisis (<details>)\nRingkasan Langkah + Detail Terlipat", "#FFFFFF", "#B8941E"),
    ]
    for rx, ry, rw, rh, rtxt, rbg, rec in right_cards:
        rc = FancyBboxPatch((rx, ry), rw, rh, boxstyle="round,pad=0.03,rounding_size=0.12",
                            facecolor=rbg, edgecolor=rec, linewidth=1.1, zorder=3)
        ax.add_patch(rc)
        ax.text(rx + rw / 2, ry + rh / 2, rtxt, ha="center", va="center", fontsize=7.0, color="#1F1F1F", linespacing=1.25, zorder=4)

    out_path = FIGURES_DIR / "m5_dashboard_layout_blueprint.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[+] Berhasil membuat: {out_path}")


def generate_ui_performance_and_tests_chart() -> None:
    """Gambar 4: Grafik Benchmark Latensi Riil M5 & Pertumbuhan Automated Test Suite M1-M5."""
    rows: List[Dict[str, str]] = []
    with open(BENCHMARK_M5_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    short_labels = {
        "F01_BENTO_KPI_AND_OSM": "Hal. 1: Bento KPI &\nPeta OSM (Berwarna)",
        "F02_SHIPMENTS_PAGINATED": "Hal. 3: Tabel Paginasi 10\n+ Search & Armada",
        "F03_CSP_VALIDATOR": "Hal. 3: CSP Solver\n(AC-3 + Forward Check)",
        "F04_ASTAR_ROUTE_MAP": "Hal. 4: Rute A* Search\n+ Kartu Bento + Peta OSM",
        "F05_HYBRID_RAG": "Hal. 5: Panduan Hybrid\nRAG (2.721 Chunks)",
        "F06_STREAM_MULTIHOP": "Hal. 2: Streaming 4 Lapis\n(Local MCP End-to-End)",
        "F07_STREAM_SELFCORR": "Hal. 2: Streaming\n(Self-Correction A*)",
        "F08_STREAM_REFUSAL": "Hal. 2: Safe Refusal\n(Out-of-Domain Guard)",
    }
    labels = [short_labels.get(r["feature_id"], r["label"]) for r in rows]
    avgs = [float(r["avg_latency_ms"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel kiri: Latensi riil per fitur/tab (ms)
    ax1.set_facecolor("#F8FAFC")
    y = np.arange(len(labels))
    bar_colors = ["#0284C7", "#0EA5E9", "#0D9488", "#2563EB", "#7C3AED", "#1D4ED8", "#D97706", "#16A34A"]
    bars = ax1.barh(y, avgs, height=0.58, color=bar_colors, edgecolor="#0F172A", linewidth=1.0, zorder=3)

    for bar, val in zip(bars, avgs):
        ax1.text(val + 6.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f} ms",
                 va="center", ha="left", fontsize=8.5, fontweight="bold", color="#0F172A", zorder=4)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.3, color="#0F172A")
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(560, max(avgs) * 1.25))
    ax1.axvline(x=500, color="#16A34A", linestyle="--", linewidth=1.3, label="Target Responsivitas UX (< 500 ms)", zorder=2)
    ax1.set_xlabel("Rerata Latensi Eksekusi Lokal (ms — 3x Pengulangan)", fontsize=9.2, fontweight="bold", color="#0F172A")
    ax1.set_title(f"Benchmark Responsivitas Fitur Dashboard (M5)\nSeluruh Subsistem Sub-Detik (Maks. {max(avgs):.1f} ms)", fontsize=10.3, fontweight="bold", color="#0F172A")
    ax1.grid(axis="x", linestyle=":", alpha=0.6, zorder=1)
    ax1.legend(loc="lower right", fontsize=8.2, facecolor="#FFFFFF")

    # Panel kanan: Pertumbuhan Kumulatif Automated Unit & Integration Tests (M1 -> M5)
    ax2.set_facecolor("#F8FAFC")
    milestones = ["M1\n(A*/UCS\n+Chat)", "M2\n(+CSP\n& Orch)", "M3\n(+Chroma\nRAG)", "M4\n(+FastMCP\n& ReAct)", "M5\n(+Gradio\nWeb UI)"]
    added = [63, 29, 4, 13, 8]
    cumulative = np.cumsum(added)
    x = np.arange(len(milestones))

    b_cum = ax2.bar(x, cumulative, width=0.52, color=["#94A3B8", "#60A5FA", "#34D399", "#818CF8", "#262626"],
                    edgecolor="#0F172A", linewidth=1.1, zorder=3, label="Total Kasus Uji Lulus (Kumulatif)")
    ax2.plot(x, cumulative, color="#0F172A", marker="o", linewidth=2.0, markersize=6, zorder=4)

    for idx, (bar, tot, add) in enumerate(zip(b_cum, cumulative, added)):
        tag = f"{tot} (+{add})" if idx > 0 else f"{tot}"
        ax2.text(bar.get_x() + bar.get_width() / 2, tot + 3.2, tag,
                 ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0F172A", zorder=5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(milestones, fontsize=8.5, color="#0F172A")
    ax2.set_ylim(0, 132)
    ax2.set_ylabel("Jumlah Kasus Uji Otomatis (pytest)", fontsize=9.2, fontweight="bold", color="#0F172A")
    ax2.set_title("Pertumbuhan Automated Test Suite M1-M5\n117/117 Passed (100% Lulus, 0 Regresi)", fontsize=10.3, fontweight="bold", color="#0F172A")
    ax2.grid(axis="y", linestyle=":", alpha=0.6, zorder=1)
    ax2.legend(loc="upper left", fontsize=8.2, facecolor="#FFFFFF")

    fig.suptitle("Evaluasi Kinerja Responsivitas UI & Stabilitas Integrasi End-to-End CERTAN-01 (Milestone 5)",
                 fontsize=12.0, fontweight="bold", color="#0F172A", y=1.02)

    out_path = FIGURES_DIR / "m5_ui_performance_and_tests_chart.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[+] Berhasil membuat: {out_path}")


def main() -> None:
    generate_full_five_layer_architecture()
    generate_human_ai_interaction_flow()
    generate_dashboard_layout_blueprint()
    generate_ui_performance_and_tests_chart()


if __name__ == "__main__":
    main()
