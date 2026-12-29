"""
app.py
------
Purwarupa Antarmuka Web Interaktif Berbasis Gradio untuk Sistem Logistik Cerdas PARDALANI
(dikembangkan di atas fondasi CERTAN-01 Milestone 1 s.d. Milestone 5 & Lapisan 5 UAS).

Arsitektur Desain Bento Grid Modern:
  - Palet referensi: Latar abu terang lembut (#ECECE9), kartu putih membulat 20px (#FFFFFF),
    aksen kartu gelap Charcoal (#262626), dan aksen hangat Kuning Pastel (#F2DC74) tanpa emoji.
  - Navigasi Left Icon Rail (sidebar kiri ramping ber-ikon SVG monokrom + highlight kuning aktif):
      1. Ringkasan    : 3 kartu KPI operasional nyata + Peta Interaktif OpenStreetMap (CartoDB Positron)
                        koridor Laguboti-Balige + daftar Paket Prioritas + kartu grafik Beban Armada.
      2. Asisten      : Ruang Chatbot ekstra luas (rasio 8:4, tinggi 490px, multi-turn + token streaming)
                        beserta 3 kartu Bento transparansi (Status 6 Layanan MCP, Sumber Rujukan
                        Terverifikasi, dan Accordion `<details>` Langkah Analisis) + kontrol Human-Agency.
      3. Paket        : 3 sub-tab modular (Daftar Paket, Kapasitas Armada, Cek Penugasan Armada).
      4. Rute & BBM   : Kalkulator rute A* Search + peta garis rute jalan nyata OpenStreetMap.
      5. Aturan & SOP : Pencarian langsung 2.711 kutipan dokumen SOP & regulasi resmi.

Cara Menjalankan Secara Lokal:
    uv run python app.py
atau:
    python app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

# Nonaktifkan telemetri jaringan Gradio & mode online HF agar startup cepat & stabil
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# Pastikan paket proyek (`src/`) dan dependensi `.venv` tetap ditemukan meski dijalankan
# langsung lewat `python app.py` tanpa mengaktifkan venv / `uv run`.
_ROOT = Path(__file__).resolve().parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

_VENV_SITE = _ROOT / ".venv" / "Lib" / "site-packages"
if not _VENV_SITE.exists() and (_ROOT / ".venv" / "lib").exists():
    _candidates = sorted((_ROOT / ".venv" / "lib").glob("python*/site-packages"))
    if _candidates:
        _VENV_SITE = _candidates[0]
if _VENV_SITE.exists() and str(_VENV_SITE) not in sys.path:
    import importlib.util as _ilu

    if _ilu.find_spec("fastmcp") is None or _ilu.find_spec("gradio") is None:
        sys.path.insert(0, str(_VENV_SITE))

import gradio as gr
from dotenv import load_dotenv

from certan_01.dashboard_service import (
    CATEGORY_FRIENDLY_LABELS,
    FAST_LANDMARK_LABELS,
    QUICK_PROMPTS,
    VALID_COURIER_IDS,
    VALID_SOP_CATEGORIES,
    VALID_VEHICLE_PROFILES,
    VEHICLE_FRIENDLY_LABELS,
    export_session_transcript,
    get_bento_overview_data,
    get_fleet_table,
    get_shipments_table,
    get_system_overview,
    render_bento_kpi_cards_html,
    render_fleet_table_html,
    render_fleet_utilization_card_html,
    render_grounded_sources_html,
    render_mcp_status_html,
    render_osm_overview_map_html,
    render_priority_tasks_html,
    render_reasoning_trace_html,
    render_route_cards_and_map,
    render_shipments_table_html,
    run_interactive_csp_sim,
    run_interactive_rag_sim,
    stream_agent_turn,
)


# ---------------------------------------------------------------------------
# Palet Bento Grid (#ECECE9 / #FFFFFF / #262626 / #F2DC74) & Sidebar Ikon SVG
# ---------------------------------------------------------------------------

PAGE_KEYS = ["overview", "assistant", "fleet", "route", "sop"]
PAGE_TITLES = {
    "overview": ("Ringkasan", "Pantau status paket, peta pengantaran, dan kapasitas armada"),
    "assistant": ("Asisten Logistik", "Tanya cek resi, klaim kerusakan, armada, rute, atau panduan pengiriman"),
    "fleet": ("Paket & Armada", "Daftar paket koridor Laguboti–Balige, kapasitas kurir, dan cek kelayakan muatan"),
    "route": ("Rute & Biaya BBM", "Estimasi jarak, waktu tempuh, biaya bahan bakar, dan jalur pengantaran"),
    "sop": ("Panduan & Aturan", "Pencarian ketentuan pengiriman, batas komplain, dan aturan resmi"),
}

CUSTOM_CSS = """
:root, .dark, body.dark {
    color-scheme: light !important;
    --b-canvas: #ECECE9;
    --b-card: #FFFFFF;
    --b-soft: #F6F6F3;
    --b-line: #E4E4E0;
    --b-charcoal: #262626;
    --b-yellow: #F2DC74;
    --b-ink: #1F1F1F;
    --b-sub: #6E6E6A;
    --body-background-fill: #ECECE9 !important;
    --background-fill-primary: #FFFFFF !important;
    --background-fill-secondary: #F6F6F3 !important;
    --block-background-fill: #FFFFFF !important;
    --panel-background-fill: #FFFFFF !important;
    --border-color-primary: #E4E4E0 !important;
    --body-text-color: #1F1F1F !important;
    --body-text-color-subdued: #6E6E6A !important;
    --table-even-background-fill: #FFFFFF !important;
    --table-odd-background-fill: #F7F7F4 !important;
    --table-border-color: #E4E4E0 !important;
    --table-row-focus: #FBF4D0 !important;
    --table-text-color: #1F1F1F !important;
}
html, body, gradio-app, .gradio-container {
    background: linear-gradient(135deg, #D9DEE2 0%, #E6E6E1 48%, #D6D5D0 100%) !important;
    background-attachment: fixed !important;
    color: var(--b-ink) !important;
    font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif !important;
}
html, body, gradio-app,
.gradio-container,
.gradio-container.fillable,
.fillable,
.gradio-container > .main,
.gradio-container .main,
.gradio-container .wrap,
.gradio-container .app,
.gradio-container .contain {
    max-width: none !important;
    width: 100% !important;
    margin: 0 !important;
}
.gradio-container, .gradio-container .main, .gradio-container .app {
    padding: 0 !important;
}
.gradio-container {
    padding: 10px 12px 14px 12px !important;
    box-sizing: border-box !important;
}

/* ---------- Outer Frosted Glass Shell (Full-Width Glassmorphism) ---------- */
.glass-shell {
    width: 100% !important;
    max-width: none !important;
    min-height: calc(100vh - 24px) !important;
    background: rgba(255, 255, 255, 0.56) !important;
    backdrop-filter: blur(22px) saturate(125%) !important;
    -webkit-backdrop-filter: blur(22px) saturate(125%) !important;
    border: 1.5px solid rgba(255, 255, 255, 0.85) !important;
    border-radius: 28px !important;
    padding: 16px !important;
    box-shadow: 0 24px 60px rgba(15, 23, 42, 0.09), inset 0 1px 0 rgba(255, 255, 255, 0.92) !important;
    gap: 16px !important;
}

/* ---------- Left Vertical Icon Navigation Rail ---------- */
.nav-rail {
    background: rgba(255, 255, 255, 0.86) !important;
    backdrop-filter: blur(14px) !important;
    -webkit-backdrop-filter: blur(14px) !important;
    border: 1px solid rgba(255, 255, 255, 0.95) !important;
    border-radius: 22px !important;
    padding: 14px 8px !important;
    gap: 6px !important;
    min-width: 82px !important;
    max-width: 82px !important;
    align-items: center !important;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05) !important;
}
.nav-logo {
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 4px 0 10px 0;
    border-bottom: 1px solid #F0F0EC;
    margin-bottom: 4px;
    width: 100%;
}
.rail-btn {
    width: 68px !important;
    min-width: 68px !important;
    height: 56px !important;
    padding: 6px 4px !important;
    border-radius: 14px !important;
    background: transparent !important;
    border: 1px solid transparent !important;
    color: #5C5C58 !important;
    font-size: 10.5px !important;
    font-weight: 600 !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 4px !important;
    box-shadow: none !important;
    transition: all 0.14s ease !important;
}
.rail-btn:hover {
    background: #F4F4F0 !important;
    color: #1F1F1F !important;
}
.rail-btn.rail-active {
    background: var(--b-yellow) !important;
    color: #1F1F1F !important;
    font-weight: 700 !important;
    border-color: #E5CD5E !important;
}
.rail-btn::before {
    content: "";
    display: block;
    width: 19px;
    height: 19px;
    background-repeat: no-repeat;
    background-position: center;
    background-size: 19px 19px;
    opacity: 0.85;
}
.rail-btn.rail-active::before {
    opacity: 1;
}
.ico-overview::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%231F1F1F' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='7' height='7' rx='1.5'/%3E%3Crect x='14' y='3' width='7' height='7' rx='1.5'/%3E%3Crect x='14' y='14' width='7' height='7' rx='1.5'/%3E%3Crect x='3' y='14' width='7' height='7' rx='1.5'/%3E%3C/svg%3E");
}
.ico-assistant::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%231F1F1F' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z'/%3E%3C/svg%3E");
}
.ico-fleet::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%231F1F1F' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z'/%3E%3Cpolyline points='3.27 6.96 12 12.01 20.73 6.96'/%3E%3Cline x1='12' y1='22.08' x2='12' y2='12'/%3E%3C/svg%3E");
}
.ico-route::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%231F1F1F' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='6' cy='19' r='3'/%3E%3Cpath d='M9 19h8.5a3.5 3.5 0 0 0 0-7h-11a3.5 3.5 0 0 1 0-7H15'/%3E%3Ccircle cx='18' cy='5' r='3'/%3E%3C/svg%3E");
}
.ico-sop::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%231F1F1F' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/%3E%3Cpolyline points='14 2 14 8 20 8'/%3E%3Cline x1='16' y1='13' x2='8' y2='13'/%3E%3Cline x1='16' y1='17' x2='8' y2='17'/%3E%3C/svg%3E");
}

/* ---------- Slim Glassy Top Header ---------- */
.top-header-row {
    align-items: center !important;
    justify-content: space-between !important;
    padding: 2px 4px 6px 4px !important;
    gap: 10px !important;
}
.bento-topbar {
    background: transparent;
    padding: 4px 4px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
}
.crumb-path { font-size: 13px; color: #5E5E5A; font-weight: 500; letter-spacing: -0.01em; }
.crumb-path b { color: #1F1F1F; font-weight: 700; }
.top-pills { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; }
.top-pill {
    background: rgba(255, 255, 255, 0.80);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.92);
    border-radius: 999px;
    padding: 5px 12px;
    font-size: 12px;
    color: #4A4A46;
    font-weight: 500;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.top-pill strong { color: #1F1F1F; font-weight: 700; }
.dot-live {
    display: inline-block; width: 7px; height: 7px; border-radius: 999px;
    background: #2F9E5B; margin-right: 6px; vertical-align: middle;
    box-shadow: 0 0 0 3px rgba(47, 158, 91, 0.22), 0 0 8px rgba(47, 158, 91, 0.55);
    animation: glowPulseGreen 2.4s ease-in-out infinite;
}
.glow-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    flex-shrink: 0;
    vertical-align: middle;
}
.glow-green {
    background: #2F9E5B;
    box-shadow: 0 0 0 3px rgba(47, 158, 91, 0.22), 0 0 9px rgba(47, 158, 91, 0.62);
    animation: glowPulseGreen 2.4s ease-in-out infinite;
}
.glow-amber {
    background: #D99B16;
    box-shadow: 0 0 0 3px rgba(217, 155, 22, 0.22), 0 0 9px rgba(217, 155, 22, 0.58);
    animation: glowPulseAmber 2.4s ease-in-out infinite;
}
.glow-red {
    background: #D94F45;
    box-shadow: 0 0 0 3px rgba(217, 79, 69, 0.20), 0 0 9px rgba(217, 79, 69, 0.52);
    animation: glowPulseRed 2.4s ease-in-out infinite;
}
.glow-ink {
    background: #262626;
    box-shadow: 0 0 0 3px rgba(38, 38, 38, 0.14), 0 0 7px rgba(38, 38, 38, 0.34);
}
.glow-muted {
    background: #9A9A92;
    box-shadow: 0 0 0 2.5px rgba(154, 154, 146, 0.16);
}
@keyframes glowPulseGreen {
    0%, 100% { box-shadow: 0 0 0 2.5px rgba(47, 158, 91, 0.22), 0 0 7px rgba(47, 158, 91, 0.50); }
    50% { box-shadow: 0 0 0 4.5px rgba(47, 158, 91, 0.10), 0 0 12px rgba(47, 158, 91, 0.80); }
}
@keyframes glowPulseAmber {
    0%, 100% { box-shadow: 0 0 0 2.5px rgba(217, 155, 22, 0.22), 0 0 7px rgba(217, 155, 22, 0.48); }
    50% { box-shadow: 0 0 0 4.5px rgba(217, 155, 22, 0.10), 0 0 12px rgba(217, 155, 22, 0.78); }
}
@keyframes glowPulseRed {
    0%, 100% { box-shadow: 0 0 0 2.5px rgba(217, 79, 69, 0.20), 0 0 7px rgba(217, 79, 69, 0.45); }
    50% { box-shadow: 0 0 0 4.5px rgba(217, 79, 69, 0.08), 0 0 12px rgba(217, 79, 69, 0.72); }
}
.cta-chat-btn {
    height: 38px !important;
    min-height: 38px !important;
    max-height: 38px !important;
    padding: 0 16px !important;
    background: #262626 !important;
    color: #FFFFFF !important;
    border: 1px solid #262626 !important;
    border-radius: 999px !important;
    font-weight: 600 !important;
    font-size: 12.5px !important;
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.12) !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 7px !important;
    white-space: nowrap !important;
}
.cta-chat-btn::before {
    content: "";
    width: 14px;
    height: 14px;
    display: inline-block;
    background-repeat: no-repeat;
    background-size: 14px 14px;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23F2DC74' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z'/%3E%3C/svg%3E");
}
.cta-chat-btn:hover {
    background: #141414 !important;
    transform: translateY(-1px) !important;
}

/* ---------- Responsive Interactive 3 KPI Cards ---------- */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 14px;
    font-family: Inter, system-ui, -apple-system, sans-serif;
}
.kpi-card {
    border-radius: 22px;
    padding: 20px 22px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 146px;
    cursor: pointer;
    transition: transform 0.16s ease, box-shadow 0.16s ease;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
}
.kpi-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 14px 30px rgba(15, 23, 42, 0.10);
}
.kpi-top { display: flex; justify-content: space-between; align-items: flex-start; }
.kpi-num { font-size: 38px; font-weight: 600; line-height: 1; letter-spacing: -0.03em; }
.kpi-sub { font-size: 11.5px; margin-bottom: 3px; }
.kpi-lbl { font-size: 16.5px; font-weight: 500; letter-spacing: -0.01em; }
.kpi-dark { background: #262626 !important; border: 1px solid #353535; }
.kpi-dark, .kpi-dark .kpi-num, .kpi-dark .kpi-lbl { color: #FFFFFF !important; }
.kpi-dark .kpi-num span, .kpi-dark .kpi-sub { color: #D4D4CE !important; }
.kpi-white { background: rgba(255, 255, 255, 0.92) !important; backdrop-filter: blur(12px); border: 1px solid rgba(255, 255, 255, 0.95); }
.kpi-white, .kpi-white .kpi-num, .kpi-white .kpi-lbl { color: #1F1F1F !important; }
.kpi-white .kpi-sub { color: #6E6E6A !important; }
.kpi-yellow { background: #F2DC74 !important; border: 1px solid #E7CE5F; }
.kpi-yellow, .kpi-yellow .kpi-num, .kpi-yellow .kpi-lbl { color: #1F1F1F !important; }
.kpi-yellow .kpi-sub { color: #4D451B !important; }

/* ---------- Route Bento Summary & Editorial Advisory Card ---------- */
.route-tile {
    transition: transform 0.16s ease, box-shadow 0.16s ease !important;
}
.route-tile:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 24px rgba(15, 23, 42, 0.09) !important;
}
.route-tile-dark {
    background: linear-gradient(145deg, #2A2A28 0%, #1A1A19 100%) !important;
    border: 1px solid #353532 !important;
}
.route-tile-dark,
.route-tile-dark .rt-val { color: #FFFFFF !important; }
.route-tile-dark .rt-lbl,
.route-tile-dark .rt-unit { color: #D4D4CE !important; }
.route-tile-dark .rt-foot { color: #A6A69E !important; }
.route-tile-yellow {
    background: linear-gradient(145deg, #F6E386 0%, #ECD362 100%) !important;
    border: 1px solid #E2C852 !important;
}
.route-tile-yellow,
.route-tile-yellow .rt-val { color: #1F1F1F !important; }
.route-tile-yellow .rt-lbl { color: #52491D !important; }
.route-tile-yellow .rt-foot { color: #615722 !important; }
.route-advisory-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, #FFFFFF 0%, #FDFBF2 58%, #FAF2CF 100%) !important;
    border: 1px solid #E8DDA4 !important;
    border-radius: 18px !important;
    padding: 14px 16px 13px 18px !important;
    box-shadow: 0 8px 22px rgba(132, 110, 24, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.95) !important;
}
.route-advisory-card::before {
    content: "";
    position: absolute;
    left: 0;
    top: 0;
    bottom: 0;
    width: 4px;
    background: linear-gradient(180deg, #1F1F1F 0%, #D9BC47 100%);
}
.route-advisory-ico {
    background: #1F1F1F !important;
    color: #F2DC74 !important;
}
.fleet-bar-col {
    transition: transform 0.16s ease !important;
    cursor: default;
}
.fleet-bar-col:hover {
    transform: translateY(-3px) !important;
}
.fleet-bar-col:hover .fleet-bar-track {
    box-shadow: 0 6px 14px rgba(31, 31, 31, 0.14) !important;
}
.fleet-bar-fill {
    transition: height 0.35s cubic-bezier(0.22, 1, 0.36, 1), filter 0.16s ease !important;
}
.fleet-bar-col:hover .fleet-bar-fill {
    filter: brightness(1.12);
}

/* ---------- Compact Circular Icon Button (Refresh) ---------- */
.icon-circle-btn {
    width: 38px !important;
    min-width: 38px !important;
    max-width: 38px !important;
    height: 38px !important;
    min-height: 38px !important;
    padding: 0 !important;
    border-radius: 999px !important;
    background: #F4F4F0 !important;
    border: 1px solid #DCDCD6 !important;
    box-shadow: none !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
}
.icon-circle-btn:hover {
    background: var(--b-yellow) !important;
    border-color: #E2C956 !important;
}
.ico-refresh::before {
    content: "";
    width: 16px;
    height: 16px;
    display: block;
    background-repeat: no-repeat;
    background-position: center;
    background-size: 16px 16px;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%231F1F1F' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='23 4 23 10 17 10'/%3E%3Cpath d='M20.49 15a9 9 0 1 1-2.12-9.36L23 10'/%3E%3C/svg%3E");
}
.ico-new-chat::before {
    content: ""; width: 15px; height: 15px; display: block;
    background: no-repeat center / 15px 15px url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%231F1F1F' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='12' y1='5' x2='12' y2='19'/%3E%3Cline x1='5' y1='12' x2='19' y2='12'/%3E%3C/svg%3E");
}
.ico-gear::before {
    content: ""; width: 15px; height: 15px; display: block;
    background: no-repeat center / 15px 15px url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%231F1F1F' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='3'/%3E%3Cpath d='M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.01a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.01a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z'/%3E%3C/svg%3E");
}
.ico-download::before {
    content: ""; width: 15px; height: 15px; display: block;
    background: no-repeat center / 15px 15px url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%231F1F1F' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4'/%3E%3Cpolyline points='7 10 12 15 17 10'/%3E%3Cline x1='12' y1='15' x2='12' y2='3'/%3E%3C/svg%3E");
}
.ico-trash::before {
    content: ""; width: 14px; height: 14px; display: block;
    background: no-repeat center / 14px 14px url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%239B2C2C' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='3 6 5 6 21 6'/%3E%3Cpath d='M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6'/%3E%3Cpath d='M10 11v6'/%3E%3Cpath d='M14 11v6'/%3E%3Cpath d='M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2'/%3E%3C/svg%3E");
}
.sidebar-section-row {
    display: flex !important; align-items: center !important; justify-content: space-between !important;
    gap: 6px !important; margin-top: 2px !important;
}
.ico-sidebar::before {
    content: ""; width: 15px; height: 15px; display: block;
    background: no-repeat center / 15px 15px url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%231F1F1F' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='18' height='18' rx='3'/%3E%3Cline x1='9' y1='3' x2='9' y2='21'/%3E%3C/svg%3E");
}
.ico-sidebar-active {
    background: var(--b-yellow) !important;
    border-color: #E2C956 !important;
}
.ico-stop-btn:not(.hidden):not(.hide) {
    width: 38px !important; min-width: 38px !important; max-width: 38px !important;
    height: 38px !important; min-height: 38px !important; padding: 0 !important;
    border-radius: 999px !important; background: #262626 !important; border: 1px solid #262626 !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.14) !important;
    display: inline-flex !important; align-items: center !important; justify-content: center !important;
}
.ico-stop-btn.hidden, .ico-send-btn.hidden,
.ico-stop-btn.hide, .ico-send-btn.hide,
.ico-stop-btn[hidden], .ico-send-btn[hidden] {
    display: none !important;
}
.ico-stop-btn:hover { background: #9B2C2C !important; border-color: #9B2C2C !important; transform: translateY(-1px) !important; }
.ico-stop-btn::before {
    content: ""; width: 12px; height: 12px; border-radius: 2.5px; background: #F2DC74; display: block;
}
.ico-send-btn:not(.hidden):not(.hide) {
    width: 38px !important; min-width: 38px !important; max-width: 38px !important;
    height: 38px !important; min-height: 38px !important; padding: 0 !important;
    border-radius: 999px !important; background: #262626 !important; border: 1px solid #262626 !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.14) !important;
    display: inline-flex !important; align-items: center !important; justify-content: center !important;
}
.ico-send-btn:hover { background: #141414 !important; transform: translateY(-1px) !important; }
.ico-send-btn::before {
    content: ""; width: 16px; height: 16px; display: block;
    background: no-repeat center / 16px 16px url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23F2DC74' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='12' y1='19' x2='12' y2='5'/%3E%3Cpolyline points='5 12 12 5 19 12'/%3E%3C/svg%3E");
}
.icon-sm {
    width: 34px !important; min-width: 34px !important; max-width: 34px !important;
    height: 34px !important; min-height: 34px !important;
}
.ico-prev::before {
    content: ""; width: 15px; height: 15px; display: block;
    background: no-repeat center / 15px 15px url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%231F1F1F' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='15 18 9 12 15 6'/%3E%3C/svg%3E");
}
.ico-next::before {
    content: ""; width: 15px; height: 15px; display: block;
    background: no-repeat center / 15px 15px url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%231F1F1F' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='9 18 15 12 9 6'/%3E%3C/svg%3E");
}
.ico-action-dark {
    width: 40px !important; min-width: 40px !important; max-width: 40px !important;
    height: 40px !important; min-height: 40px !important; padding: 0 !important;
    border-radius: 999px !important; background: #262626 !important; border: 1px solid #262626 !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.14) !important;
    display: inline-flex !important; align-items: center !important; justify-content: center !important;
}
.ico-action-dark:hover { background: #141414 !important; transform: translateY(-1px) !important; }
.ico-search-go::before {
    content: ""; width: 16px; height: 16px; display: block;
    background: no-repeat center / 16px 16px url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23F2DC74' stroke-width='2.3' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='8'/%3E%3Cline x1='21' y1='21' x2='16.65' y2='16.65'/%3E%3C/svg%3E");
}
.ico-check-go::before {
    content: ""; width: 16px; height: 16px; display: block;
    background: no-repeat center / 16px 16px url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23F2DC74' stroke-width='2.5' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='20 6 9 17 4 12'/%3E%3C/svg%3E");
}
.ico-route-go::before {
    content: ""; width: 16px; height: 16px; display: block;
    background: no-repeat center / 16px 16px url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23F2DC74' stroke-width='2.3' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolygon points='3 11 22 2 13 21 11 13 3 11'/%3E%3C/svg%3E");
}
.pager-bar {
    align-items: center !important;
    justify-content: space-between !important;
    padding-top: 10px !important;
    gap: 8px !important;
}
.toolbar-inline {
    align-items: flex-end !important;
    gap: 10px !important;
    margin-bottom: 10px !important;
}

/* ---------- 3-Column Balanced Glassy Assistant Workspace ---------- */
.assistant-grid {
    gap: 14px !important;
    align-items: stretch !important;
}
.history-sidebar:not(.hidden):not(.hide) {
    flex: 0 0 246px !important;
    width: 246px !important;
    min-width: 246px !important;
    max-width: 246px !important;
    background: rgba(255, 255, 255, 0.90) !important;
    backdrop-filter: blur(14px) !important;
    -webkit-backdrop-filter: blur(14px) !important;
    border: 1px solid rgba(255, 255, 255, 0.96) !important;
    border-radius: 22px !important;
    padding: 14px 12px !important;
    height: calc(100vh - 118px) !important;
    min-height: 660px !important;
    max-height: 820px !important;
    overflow-y: auto !important;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.05) !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 6px !important;
}
.history-sidebar.hidden, .history-sidebar.hide, .history-sidebar[hidden] {
    display: none !important;
}
.history-sidebar > .block, .history-sidebar .block, .history-sidebar .form, .history-sidebar .gap {
    background: transparent !important; border: none !important; box-shadow: none !important;
}
.history-sidebar .block:has(.prose:empty),
.history-sidebar .block:has(.html-container:empty) {
    display: none !important;
    margin: 0 !important;
    padding: 0 !important;
}
.sidebar-top-head {
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    padding: 0 2px 8px 4px !important;
    border-bottom: 1px solid #F0F0EC !important;
    margin-bottom: 2px !important;
    gap: 6px !important;
}
.sidebar-action-btn {
    width: 100% !important;
    justify-content: flex-start !important;
    background: transparent !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 8px 10px !important;
    min-height: 36px !important;
    font-size: 13px !important;
    font-weight: 550 !important;
    color: #1F1F1F !important;
    box-shadow: none !important;
    gap: 10px !important;
    transition: background 0.14s ease !important;
}
.sidebar-action-btn:hover {
    background: #F1F1EB !important;
}
.sidebar-action-btn::before {
    content: "";
    width: 15px;
    height: 15px;
    min-width: 15px;
    display: inline-block;
    background: no-repeat center / 15px 15px url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23262626' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='12' y1='5' x2='12' y2='19'/%3E%3Cline x1='5' y1='12' x2='19' y2='12'/%3E%3C/svg%3E");
}
#history-search-box,
.sidebar-search-box {
    margin-top: 2px !important;
    margin-bottom: 4px !important;
    padding: 0 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
#history-search-box > *,
#history-search-box label,
#history-search-box .container,
#history-search-box .input-container,
#history-search-box .input-container:focus-within,
#history-search-box .wrap {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
    padding: 0 !important;
    margin: 0 !important;
}
#history-search-box textarea,
#history-search-box textarea.scroll-hide,
#history-search-box input[type="text"],
#history-search-box input {
    appearance: none !important;
    -webkit-appearance: none !important;
    width: 100% !important;
    box-sizing: border-box !important;
    min-height: 36px !important;
    height: 36px !important;
    background-color: #F7F7F4 !important;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%236E6E6A' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='8'/%3E%3Cline x1='21' y1='21' x2='16.65' y2='16.65'/%3E%3C/svg%3E") !important;
    background-repeat: no-repeat !important;
    background-position: 11px center !important;
    background-size: 14px 14px !important;
    border: 1.5px solid #D4D4CC !important;
    border-radius: 11px !important;
    padding: 7px 11px 7px 34px !important;
    font-size: 12.5px !important;
    line-height: 1.35 !important;
    color: #1F1F1F !important;
    box-shadow: none !important;
    outline: none !important;
    transition: background-color 0.14s ease, border-color 0.14s ease, box-shadow 0.14s ease !important;
}
#history-search-box textarea:hover,
#history-search-box input:hover {
    background-color: #FFFFFF !important;
    border-color: #B4B4AC !important;
}
#history-search-box textarea:focus,
#history-search-box input:focus {
    background-color: #FFFFFF !important;
    border-color: #262626 !important;
    box-shadow: 0 0 0 2px rgba(38, 38, 38, 0.10) !important;
    outline: none !important;
}
.sidebar-section-lbl {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 10px 4px 10px;
    font-size: 11.5px;
    font-weight: 600;
    color: #6E6E6A;
    letter-spacing: 0.01em;
    border-top: 1px solid #EFEFEA;
    margin-top: 2px;
}
.session-list .wrap {
    display: flex !important;
    flex-direction: column !important;
    gap: 2px !important;
    padding: 0 !important;
}
.session-list label {
    width: 100% !important;
    display: flex !important;
    align-items: center !important;
    gap: 9px !important;
    background: transparent !important;
    border: none !important;
    border-radius: 9px !important;
    padding: 7px 10px !important;
    font-size: 12.5px !important;
    line-height: 1.35 !important;
    color: #2B2B28 !important;
    font-weight: 450 !important;
    cursor: pointer !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    box-shadow: none !important;
    transition: background 0.12s ease !important;
}
.session-list label::before {
    content: "";
    width: 6.5px;
    height: 6.5px;
    min-width: 6.5px;
    border-radius: 50%;
    border: 1.4px solid #A4A49E;
    background: transparent;
    display: inline-block;
    flex-shrink: 0;
}
.session-list label span {
    display: block !important;
    overflow: hidden !important;
    white-space: nowrap !important;
    width: 100% !important;
    -webkit-mask-image: linear-gradient(90deg, #000 82%, transparent 100%) !important;
    mask-image: linear-gradient(90deg, #000 82%, transparent 100%) !important;
}
.session-list label:hover {
    background: #F1F1EB !important;
}
.session-list label.selected {
    background: #F7F1D0 !important;
    color: #1A1A18 !important;
    font-weight: 600 !important;
}
.session-list label.selected::before {
    background: #262626;
    border-color: #262626;
}
.session-list input[type="radio"] { display: none !important; }

.chat-frame-card {
    position: relative !important;
    background: rgba(255, 255, 255, 0.94) !important;
    border: 1px solid rgba(255, 255, 255, 0.96) !important;
    border-radius: 22px !important;
    padding: 14px 16px !important;
    height: calc(100vh - 118px) !important;
    min-height: 660px !important;
    max-height: 820px !important;
    overflow: hidden !important;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.05) !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 8px !important;
}
.chat-frame-card > .block, .chat-frame-card .block, .chat-frame-card .form, .chat-frame-card .gap {
    background: transparent !important; border: none !important; box-shadow: none !important;
}
.chat-card-header {
    flex: 0 0 auto !important;
    align-items: center !important;
    justify-content: space-between !important;
    padding-bottom: 8px !important;
    border-bottom: 1px solid #F0F0EC !important;
    gap: 6px !important;
}
.chat-header-left {
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    gap: 10px !important;
    flex-wrap: nowrap !important;
    min-width: 0 !important;
}
.chat-header-actions {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 0 !important;
    margin-left: auto !important;
    justify-content: flex-end !important;
    align-items: center !important;
    gap: 6px !important;
}
.settings-modal-backdrop:not(.hidden):not(.hide) {
    position: fixed !important;
    inset: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    z-index: 9999 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    background: rgba(15, 23, 42, 0.24) !important;
    backdrop-filter: blur(10px) !important;
    -webkit-backdrop-filter: blur(10px) !important;
    padding: 20px !important;
    margin: 0 !important;
}
.settings-modal-backdrop.hidden, .settings-modal-backdrop.hide, .settings-modal-backdrop[hidden] {
    display: none !important;
}
.settings-popover {
    position: relative !important;
    width: 420px !important;
    max-width: 92vw !important;
    flex: 0 0 auto !important;
    background: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.96) !important;
    border-radius: 22px !important;
    padding: 20px 22px !important;
    gap: 12px !important;
    box-shadow: 0 28px 70px rgba(15, 23, 42, 0.22), 0 4px 14px rgba(15, 23, 42, 0.08) !important;
}
.settings-popover input[type="number"] {
    padding: 0 6px !important;
    height: 28px !important;
    line-height: 28px !important;
    font-size: 13px !important;
    text-align: center !important;
    border: 1px solid #DCDCD5 !important;
    border-radius: 8px !important;
}
.settings-popover > .block, .settings-popover .block, .settings-popover .form, .settings-popover .gap {
    background: transparent !important; border: none !important; box-shadow: none !important;
}
.settings-popover-head {
    align-items: center !important;
    justify-content: space-between !important;
    padding-bottom: 10px !important;
    border-bottom: 1px solid #F0F0EC !important;
}
.settings-done-btn {
    background: #262626 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 999px !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    height: 36px !important;
    margin-top: 4px !important;
}
.settings-done-btn:hover { background: #141414 !important; }
.ico-close::before {
    content: ""; width: 14px; height: 14px; display: block;
    background: no-repeat center / 14px 14px url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%231F1F1F' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='18' y1='6' x2='6' y2='18'/%3E%3Cline x1='6' y1='6' x2='18' y2='18'/%3E%3C/svg%3E");
}
.chat-stage {
    position: relative !important;
    flex: 1 1 0 !important;
    min-height: 260px !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 0 !important;
}
.chat-stage > .block, .chat-stage .form, .chat-stage .gap {
    background: transparent !important; border: none !important; box-shadow: none !important;
}
.unified-chat {
    flex: 1 1 0 !important;
    min-height: 260px !important;
    height: auto !important;
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    display: flex !important;
    flex-direction: column !important;
}
.unified-chat > .wrapper, .unified-chat .bubble-wrap {
    flex: 1 1 0 !important;
    height: 100% !important;
    max-height: none !important;
}
.unified-chat .placeholder {
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
    padding: 24px 36px 150px 36px !important;
    color: #5C5C58 !important;
}
.unified-chat .placeholder p { max-width: 440px !important; margin: 4px auto !important; line-height: 1.55 !important; }
.unified-chat .placeholder strong { font-size: 18px !important; color: #1F1F1F !important; font-weight: 650 !important; }
.unified-chat details.think-acc {
    background: #F6F6F2 !important;
    border: 1px solid #E6E6E0 !important;
    border-radius: 12px !important;
    padding: 7px 12px !important;
    margin: 12px 0 2px 0 !important;
    font-size: 12px !important;
    color: #5C5C58 !important;
}
.unified-chat details.think-acc > summary {
    cursor: pointer !important;
    font-weight: 600 !important;
    color: #3A3A36 !important;
    user-select: none !important;
}
.unified-chat details.think-acc .think-body {
    margin-top: 8px !important;
    padding-top: 6px !important;
    border-top: 1px solid #EAEAE4 !important;
    line-height: 1.5 !important;
}

.composer-dock {
    flex: 0 0 auto !important;
    background: #F5F5F1 !important;
    border: 1.5px solid #DCDCD5 !important;
    border-radius: 18px !important;
    padding: 5px 8px 5px 12px !important;
    align-items: center !important;
    gap: 6px !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
}
.composer-dock:focus-within {
    background: #FFFFFF !important;
    border-color: #262626 !important;
    box-shadow: 0 0 0 3px rgba(38, 38, 38, 0.08) !important;
}
.composer-dock label,
.composer-dock .container,
.composer-dock .scroll-hide,
.composer-dock textarea,
.composer-dock textarea:focus,
.composer-dock input {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
}
.composer-dock textarea {
    padding: 7px 4px !important;
    font-size: 13.5px !important;
    color: #1F1F1F !important;
}

.quick-glass-tray:not(.hidden):not(.hide) {
    position: absolute !important;
    inset: 0 !important;
    width: 100% !important;
    height: 100% !important;
    margin: 0 !important;
    z-index: 15 !important;
    background:
        radial-gradient(ellipse 64% 46% at 50% 42%, rgba(242, 220, 116, 0.18) 0%, rgba(250, 250, 247, 0.72) 56%, rgba(249, 249, 246, 0.94) 100%),
        radial-gradient(rgba(182, 182, 172, 0.34) 1px, transparent 1px) !important;
    background-size: 100% 100%, 20px 20px !important;
    border: 1px solid #EFEFE9 !important;
    border-radius: 16px !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.92) !important;
    padding: 20px 18px 14px 18px !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: space-between !important;
    gap: 10px !important;
    pointer-events: auto !important;
}
.quick-glass-tray.hidden, .quick-glass-tray.hide, .quick-glass-tray[hidden] {
    display: none !important;
}
.quick-glass-tray > .block, .quick-glass-tray .block, .quick-glass-tray .form, .quick-glass-tray .gap {
    background: transparent !important; border: none !important; box-shadow: none !important; padding: 0 !important;
}
.welcome-hero-block {
    flex: 1 1 auto !important;
    width: 100% !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
}
.quick-inline-row {
    flex: 0 0 auto !important;
    display: flex !important;
    flex-wrap: wrap !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 7px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding-top: 6px !important;
    background: transparent !important;
}
.quick-inline-row > * {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 0 !important;
}
.chip-mini {
    font-size: 11.5px !important;
    font-weight: 500 !important;
    letter-spacing: -0.005em !important;
    padding: 5px 11px !important;
    min-height: 30px !important;
    height: 30px !important;
    width: auto !important;
    min-width: 0 !important;
    white-space: nowrap !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 6px !important;
    background: rgba(255, 255, 255, 0.24) !important;
    backdrop-filter: blur(8px) !important;
    -webkit-backdrop-filter: blur(8px) !important;
    border: 1px solid rgba(31, 31, 31, 0.13) !important;
    border-radius: 9px !important;
    color: #3A3A36 !important;
    box-shadow: none !important;
    transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease, transform 0.15s ease !important;
}
.chip-mini::before {
    content: "";
    width: 13px;
    height: 13px;
    min-width: 13px;
    background-color: transparent;
    border: none;
    background-repeat: no-repeat;
    background-position: center;
    background-size: 13px 13px;
    opacity: 0.72;
    display: inline-block;
    flex-shrink: 0;
    transition: opacity 0.15s ease;
}
.chip-mini:hover {
    background: rgba(242, 220, 116, 0.42) !important;
    border-color: rgba(31, 31, 31, 0.28) !important;
    color: #1F1F1F !important;
    transform: translateY(-1px) !important;
}
.chip-mini:hover::before {
    opacity: 1;
}
.qa-pkg::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23262626' stroke-width='1.9' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z'/%3E%3Cpolyline points='3.27 6.96 12 12.01 20.73 6.96'/%3E%3Cline x1='12' y1='22.08' x2='12' y2='12'/%3E%3C/svg%3E");
}
.qa-claim::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23262626' stroke-width='1.9' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/%3E%3Cpolyline points='9 12 11 14 15 10'/%3E%3C/svg%3E");
}
.qa-route::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23262626' stroke-width='1.9' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='6' cy='19' r='3'/%3E%3Cpath d='M9 19h8.5a3.5 3.5 0 0 0 0-7h-11a3.5 3.5 0 0 1 0-7H15'/%3E%3Ccircle cx='18' cy='5' r='3'/%3E%3C/svg%3E");
}
.qa-sop::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23262626' stroke-width='1.9' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/%3E%3Cpolyline points='14 2 14 8 20 8'/%3E%3Cline x1='16' y1='13' x2='8' y2='13'/%3E%3Cline x1='16' y1='17' x2='8' y2='17'/%3E%3C/svg%3E");
}

.transparency-card {
    background: rgba(255, 255, 255, 0.90) !important;
    border: 1px solid rgba(255, 255, 255, 0.95) !important;
    border-radius: 22px !important;
    padding: 14px 16px !important;
    height: calc(100vh - 118px) !important;
    min-height: 660px !important;
    max-height: 820px !important;
    overflow-y: auto !important;
    display: flex !important;
    flex-direction: column !important;
    box-shadow: 0 8px 26px rgba(15, 23, 42, 0.045) !important;
    gap: 6px !important;
}
.transparency-card > .block, .transparency-card .block, .transparency-card .form, .transparency-card .gap,
.transparency-card .html-container, .transparency-card .prose {
    background: transparent !important; border: none !important; box-shadow: none !important;
}
.transparency-card .bento-head {
    margin-bottom: 4px !important;
    padding-bottom: 2px !important;
    border-bottom: none !important;
}
.trans-mcp-wrap {
    flex: 0 0 auto !important;
}
.trans-scroll {
    flex: 1 1 0 !important;
    min-height: 180px !important;
    max-height: none !important;
    overflow-y: auto !important;
    padding-right: 4px !important;
}
.trans-divider {
    flex: 0 0 auto !important;
    border-top: 1px solid #ECECE6;
    padding-top: 6px;
    margin-top: 2px;
}
.sr-only-row {
    position: absolute !important;
    width: 1px !important;
    height: 1px !important;
    overflow: hidden !important;
    opacity: 0 !important;
    pointer-events: none !important;
}

/* ---------- Bento Cards (Frosted Translucent Clean Look) ---------- */
.bento-card {
    background: rgba(255, 255, 255, 0.90) !important;
    backdrop-filter: blur(14px) !important;
    -webkit-backdrop-filter: blur(14px) !important;
    border: 1px solid rgba(255, 255, 255, 0.96) !important;
    border-radius: 22px !important;
    padding: 16px 18px !important;
    box-shadow: 0 8px 26px rgba(15, 23, 42, 0.045) !important;
    margin-bottom: 12px;
}
.bento-card > .block, .bento-card .block, .bento-card .form, .bento-card .gap,
.bento-card .html-container, .bento-card .prose,
.dark .bento-card .html-container, .dark .bento-card .prose {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: var(--b-ink) !important;
}
/* Desain dropdown tunggal modern (hanya direct-child .wrap > .wrap-inner agar tidak pernah mengenai .wrap halaman!) */
.gradio-container .wrap:has(> .wrap-inner),
.gradio-container .wrap:has(> .secondary-wrap) {
    background: #FFFFFF !important;
    border: 1.5px solid #CCCCC4 !important;
    border-radius: 12px !important;
    padding: 2px 12px !important;
    min-height: 40px !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.02) !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
}
.gradio-container .wrap:has(> .wrap-inner):hover,
.gradio-container .wrap:has(> .secondary-wrap):hover {
    border-color: #8E8E86 !important;
}
.gradio-container .wrap:has(> .wrap-inner):focus-within,
.gradio-container .wrap:has(> .secondary-wrap):focus-within {
    border-color: #262626 !important;
    box-shadow: 0 0 0 3px rgba(38, 38, 38, 0.08) !important;
}
.gradio-container .wrap-inner,
.gradio-container .secondary-wrap,
.gradio-container .wrap:has(> .wrap-inner) > .wrap-inner,
.gradio-container .wrap:has(> .wrap-inner) .secondary-wrap,
.gradio-container .wrap:has(> .wrap-inner) div[role="combobox"],
.gradio-container .wrap:has(> .wrap-inner) input,
.gradio-container .wrap:has(> .secondary-wrap) input {
    background: transparent !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
    min-height: 34px !important;
    border-radius: 0 !important;
}
.map-toolbar {
    align-items: center !important;
    gap: 8px !important;
    margin-bottom: 8px !important;
}
.bento-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid #F1F1ED;
}
.bento-head .bt { font-size: 15px; font-weight: 650; color: var(--b-ink); letter-spacing: -0.01em; }
.bento-head .bh { font-size: 12px; color: var(--b-sub); }

/* ---------- Wide Chatbot & Composer ---------- */
.wide-chat {
    border: 1px solid #EAEAE5 !important;
    border-radius: 14px !important;
    background: #FAFAF8 !important;
}
.wide-chat .wrapper, .wide-chat .placeholder {
    padding: 18px 22px !important;
}
.bento-card textarea, .bento-card input[type="text"]:not(.border-none) {
    background: #FFFFFF !important;
    border: 1.5px solid #C6C6BF !important;
    border-radius: 12px !important;
    padding: 10px 14px !important;
    color: var(--b-ink) !important;
    font-size: 13.5px !important;
}
.bento-card textarea:focus, .bento-card input[type="text"]:not(.border-none):focus {
    border-color: var(--b-charcoal) !important;
    box-shadow: 0 0 0 3px rgba(38, 38, 38, 0.09) !important;
    outline: none !important;
}
/* Pastikan input di dalam dropdown tidak pernah terkena border input teks */
.bento-card .wrap:has(> .wrap-inner) input,
.bento-card .wrap:has(> .secondary-wrap) input,
.bento-card .wrap-inner input,
.bento-card .secondary-wrap input,
.settings-popover .wrap-inner input,
.settings-popover .secondary-wrap input {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
    padding: 0 !important;
}
.status-line p {
    font-size: 12.5px !important;
    color: var(--b-sub) !important;
    margin: 4px 2px !important;
}
.chip-btn {
    font-size: 12px !important;
    font-weight: 500 !important;
    background: #F6F6F3 !important;
    border: 1px solid #E2E2DC !important;
    border-radius: 999px !important;
    color: #262626 !important;
    box-shadow: none !important;
}
.chip-btn:hover {
    background: var(--b-yellow) !important;
    border-color: #E5CD5E !important;
}

/* ---------- High-Contrast Light Tables & Dropdowns ---------- */
.table-wrap, .dark .table-wrap, table, .dark table {
    background-color: #FFFFFF !important;
    color: #1F1F1F !important;
    border-color: #E4E4E0 !important;
}
table thead th, .dark table thead th, th, .dark th {
    background-color: #F4F4F0 !important;
    color: #1F1F1F !important;
    font-weight: 650 !important;
    border-color: #E0E0DA !important;
    white-space: nowrap !important;
}
table tbody tr:nth-child(even), .dark table tbody tr:nth-child(even) {
    background-color: #FFFFFF !important;
}
table tbody tr:nth-child(odd), .dark table tbody tr:nth-child(odd) {
    background-color: #F9F9F6 !important;
}
table tbody tr:hover, .dark table tbody tr:hover {
    background-color: #FBF6DC !important;
}
table td, .dark table td, table td span, .dark table td span, table td input, .dark table td input {
    color: #1F1F1F !important;
    border-color: #ECECE7 !important;
    background-color: transparent !important;
}
ul.options, .dark ul.options {
    background-color: #FFFFFF !important;
    color: #1F1F1F !important;
    border: 1px solid #D8D8D2 !important;
    border-radius: 12px !important;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.10) !important;
}
ul.options li.item, .dark ul.options li.item {
    color: #1F1F1F !important;
    background-color: #FFFFFF !important;
}
ul.options li.item:hover, ul.options li.item.active,
.dark ul.options li.item:hover, .dark ul.options li.item.active {
    background-color: #FBF4D0 !important;
    color: #1F1F1F !important;
}
.token, .dark .token {
    background-color: #F4F4F0 !important;
    color: #1F1F1F !important;
    border: 1px solid #D8D8D2 !important;
}
button[role="tab"] { color: var(--b-sub) !important; font-weight: 600 !important; }
button[role="tab"][aria-selected="true"] {
    color: var(--b-ink) !important;
    border-bottom: 2px solid var(--b-charcoal) !important;
}
"""

FORCE_LIGHT_HEAD = """
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64' fill='none'%3E%3Crect x='2' y='2' width='60' height='60' rx='18' fill='%231F1F1F'/%3E%3Cpath d='M22 47V18h12.5c6.9 0 12 4.3 12 10.7 0 6.4-5.1 10.7-12 10.7H28.5' stroke='%23F2DC74' stroke-width='5.6' stroke-linecap='round' stroke-linejoin='round'/%3E%3Ccircle cx='22' cy='47' r='3.4' fill='%23FFFFFF'/%3E%3Ccircle cx='35.5' cy='28.7' r='3.1' fill='%23FFFFFF'/%3E%3C/svg%3E" />
<style>
html, body, gradio-app {
    margin: 0 !important;
    padding: 0 !important;
    width: 100% !important;
    max-width: none !important;
    background: linear-gradient(135deg, #D9DEE2 0%, #E6E6E1 48%, #D6D5D0 100%) !important;
    background-attachment: fixed !important;
}
gradio-app .gradio-container,
gradio-app .fillable,
gradio-app .fillable:not(.fill_width),
gradio-app .main,
gradio-app .app,
gradio-app .contain {
    max-width: none !important;
    width: 100% !important;
    margin-left: 0 !important;
    margin-right: 0 !important;
}
</style>
<script>
(function () {
    function stripDark(el) {
        if (el && el.classList && el.classList.contains("dark")) {
            el.classList.remove("dark");
        }
    }
    function lockLight() {
        stripDark(document.documentElement);
        stripDark(document.body);
    }
    lockLight();
    var obs = new MutationObserver(lockLight);
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
    document.addEventListener("DOMContentLoaded", function () {
        lockLight();
        if (document.body) {
            obs.observe(document.body, { attributes: true, attributeFilter: ["class"] });
        }
    });
})();
</script>
"""

APP_THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.neutral,
    secondary_hue=gr.themes.colors.neutral,
    neutral_hue=gr.themes.colors.neutral,
    font=["Inter", "system-ui", "-apple-system", "Segoe UI", "sans-serif"],
).set(
    body_background_fill="#ECECE9",
    body_background_fill_dark="#ECECE9",
    background_fill_primary="#FFFFFF",
    background_fill_primary_dark="#FFFFFF",
    background_fill_secondary="#F6F6F3",
    background_fill_secondary_dark="#F6F6F3",
    block_background_fill="#FFFFFF",
    block_background_fill_dark="#FFFFFF",
    block_border_color="#E4E4E0",
    block_border_color_dark="#E4E4E0",
    block_border_width="1px",
    block_radius="16px",
    block_shadow="none",
    block_shadow_dark="none",
    body_text_color="#1F1F1F",
    body_text_color_dark="#1F1F1F",
    body_text_color_subdued="#6E6E6A",
    body_text_color_subdued_dark="#6E6E6A",
    block_label_background_fill="#F6F6F3",
    block_label_background_fill_dark="#F6F6F3",
    block_label_border_color="#E4E4E0",
    block_label_border_color_dark="#E4E4E0",
    block_label_text_color="#3A3A36",
    block_label_text_color_dark="#3A3A36",
    block_title_text_color="#1F1F1F",
    block_title_text_color_dark="#1F1F1F",
    block_info_text_color="#6E6E6A",
    block_info_text_color_dark="#6E6E6A",
    border_color_primary="#E4E4E0",
    border_color_primary_dark="#E4E4E0",
    border_color_accent="#262626",
    border_color_accent_dark="#262626",
    border_color_accent_subdued="#D8D8D2",
    border_color_accent_subdued_dark="#D8D8D2",
    panel_background_fill="#FFFFFF",
    panel_background_fill_dark="#FFFFFF",
    panel_border_color="#E4E4E0",
    panel_border_color_dark="#E4E4E0",
    accordion_text_color="#1F1F1F",
    accordion_text_color_dark="#1F1F1F",
    code_background_fill="#F6F6F3",
    code_background_fill_dark="#F6F6F3",
    stat_background_fill="#F6F6F3",
    stat_background_fill_dark="#F6F6F3",
    slider_color="#262626",
    slider_color_dark="#262626",
    link_text_color="#262626",
    link_text_color_dark="#262626",
    link_text_color_hover="#000000",
    link_text_color_hover_dark="#000000",
    table_even_background_fill="#FFFFFF",
    table_even_background_fill_dark="#FFFFFF",
    table_odd_background_fill="#F9F9F6",
    table_odd_background_fill_dark="#F9F9F6",
    table_border_color="#E4E4E0",
    table_border_color_dark="#E4E4E0",
    table_row_focus="#FBF4D0",
    table_row_focus_dark="#FBF4D0",
    table_text_color="#1F1F1F",
    table_text_color_dark="#1F1F1F",
    checkbox_background_color="#FFFFFF",
    checkbox_background_color_dark="#FFFFFF",
    checkbox_label_background_fill="#F6F6F3",
    checkbox_label_background_fill_dark="#F6F6F3",
    checkbox_label_background_fill_selected="#262626",
    checkbox_label_background_fill_selected_dark="#262626",
    checkbox_label_text_color="#1F1F1F",
    checkbox_label_text_color_dark="#1F1F1F",
    checkbox_label_text_color_selected="#FFFFFF",
    checkbox_label_text_color_selected_dark="#FFFFFF",
    input_background_fill="#FFFFFF",
    input_background_fill_dark="#FFFFFF",
    input_background_fill_focus="#FFFFFF",
    input_background_fill_focus_dark="#FFFFFF",
    input_background_fill_hover="#FFFFFF",
    input_background_fill_hover_dark="#FFFFFF",
    input_placeholder_color="#8A8A84",
    input_placeholder_color_dark="#8A8A84",
    input_border_color="#CFCFC9",
    input_border_color_dark="#CFCFC9",
    input_border_color_focus="#262626",
    input_border_color_focus_dark="#262626",
    button_primary_background_fill="#262626",
    button_primary_background_fill_dark="#262626",
    button_primary_background_fill_hover="#141414",
    button_primary_background_fill_hover_dark="#141414",
    button_primary_text_color="#FFFFFF",
    button_primary_text_color_dark="#FFFFFF",
    button_secondary_background_fill="#F6F6F3",
    button_secondary_background_fill_dark="#F6F6F3",
    button_secondary_background_fill_hover="#EAEAE4",
    button_secondary_background_fill_hover_dark="#EAEAE4",
    button_secondary_border_color="#DFDFD9",
    button_secondary_border_color_dark="#DFDFD9",
    button_secondary_text_color="#1F1F1F",
    button_secondary_text_color_dark="#1F1F1F",
    button_cancel_background_fill="#F8ECEA",
    button_cancel_background_fill_dark="#F8ECEA",
    button_cancel_background_fill_hover="#F2DDD9",
    button_cancel_background_fill_hover_dark="#F2DDD9",
    button_cancel_border_color="#E4C5BF",
    button_cancel_border_color_dark="#E4C5BF",
    button_cancel_text_color="#8A3A31",
    button_cancel_text_color_dark="#8A3A31",
)


def _bento_head(title: str, hint: str = "") -> str:
    hint_html = f"<span class='bh'>{hint}</span>" if hint else ""
    return f"<div class='bento-head'><span class='bt'>{title}</span>{hint_html}</div>"


def _resolve_live_connection_badge(
    overview: Dict[str, Any],
    active_mode: str = "Mode Online Penuh",
) -> Tuple[str, str, str]:
    """
    Menghitung indikator status koneksi yang 100% jujur berdasarkan:
      1. Keberadaan GEMINI_API_KEY di lingkungan lokal, dan
      2. Hasil pemeriksaan keterjangkauan TCP nyata ke endpoint Gemini API.
    """
    has_key = bool(overview.get("has_api_key"))
    net_ok = bool(overview.get("network_reachable", has_key))
    checked_at = str(overview.get("checked_at") or "-")
    model_name = str(overview.get("configured_model") or "gemini-3.5-flash-lite")

    if not has_key:
        return (
            "glow-amber",
            "API Belum Diatur",
            f"GEMINI_API_KEY belum terpasang di .env · menu Paket, Rute, & Panduan tetap jalan lokal (diperiksa {checked_at})",
        )
    if net_ok:
        return (
            "glow-green",
            "Online · Gemini",
            f"Terhubung ke Gemini API ({model_name}) · SQLite & ChromaDB siap (diperiksa {checked_at})",
        )
    return (
        "glow-red",
        "Offline",
        f"Server Gemini API tidak terjangkau · menu Paket, Rute, & Panduan tetap dapat digunakan offline (diperiksa {checked_at})",
    )


def _build_header_html(
    overview: Dict[str, Any],
    active_page: str = "overview",
    active_mode: str = "Mode Online Penuh",
) -> str:
    """Merender breadcrumb topbar minimalis dengan metrik SQLite dan status koneksi riil."""
    title_txt, _ = PAGE_TITLES.get(active_page, PAGE_TITLES["overview"])
    glow_cls, conn_text, conn_tip = _resolve_live_connection_badge(overview, active_mode)
    checked_at = str(overview.get("checked_at") or "-")
    db_tip = f"Dibaca langsung dari database operasional lokal · sinkron {checked_at}"
    return f"""
    <div class="bento-topbar">
      <div class="crumb-path"><b>PARDALANI</b> &nbsp;&middot;&nbsp; {title_txt}</div>
      <div class="top-pills">
        <span class="top-pill" title="{db_tip}"><strong>{overview['shipments_count']}</strong> Paket</span>
        <span class="top-pill" title="{db_tip}"><strong>{overview['couriers_count']}</strong> Kurir</span>
        <span class="top-pill" title="Jumlah titik lokasi terdaftar pada peta jalan Laguboti-Balige"><strong>{overview['landmarks_count']}</strong> Titik Antar</span>
        <span class="top-pill" title="{conn_tip}" style="display:inline-flex;align-items:center;gap:7px;">
          <span class="glow-dot {glow_cls}"></span>{conn_text}
        </span>
      </div>
    </div>
    """


def _build_chat_header_html(
    overview: Dict[str, Any],
    active_mode: str = "Mode Online Penuh",
    busy_text: Optional[str] = None,
) -> str:
    """Merender judul kartu Asisten Logistik beserta status operasional aktual."""
    if busy_text == "Dihentikan":
        glow_cls, status_lbl, tip = "glow-muted", "Dihentikan", "Pemrosesan dihentikan pengguna"
    elif busy_text:
        glow_cls, status_lbl, tip = "glow-amber", busy_text, "Asisten sedang menjalankan analisis"
    else:
        glow_cls, conn_lbl, tip = _resolve_live_connection_badge(overview, active_mode)
        if glow_cls == "glow-green":
            status_lbl = "Siap · Online"
        elif glow_cls == "glow-red":
            status_lbl = "Offline"
        else:
            status_lbl = conn_lbl
    return (
        "<div style='display:flex;align-items:center;gap:10px;'>"
        "<span style='font-size:15px;font-weight:650;color:#1F1F1F;'>Asisten Logistik</span>"
        f"<span title='{tip}' style='display:inline-flex;align-items:center;gap:6px;font-size:11.5px;"
        f"font-weight:550;color:#4E5A52;'>"
        f"<span class='glow-dot {glow_cls}'></span>{status_lbl}</span>"
        "</div>"
    )


def _build_settings_status_html(overview: Dict[str, Any]) -> str:
    """Merender status koneksi Gemini AI & ringkasan Guardrails/AgentOps jujur di dalam modal Pengaturan."""
    from certan_01.observability import AgentOpsTracer

    glow_cls, conn_lbl, _ = _resolve_live_connection_badge(overview)
    model_name = str(overview.get("configured_model") or "gemini-3.5-flash-lite")
    checked_at = str(overview.get("checked_at") or "-")
    recent_traces = AgentOpsTracer().read_recent(limit=500)
    blocked_cnt = sum(1 for t in recent_traces if t.get("guardrail_blocked"))
    return (
        "<div style='background:#F7F7F4;border:1px solid #E6E6DF;border-radius:14px;padding:12px 14px;"
        "font-family:Inter,system-ui,-apple-system,sans-serif;'>"
        "<div style='display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;'>"
        "<span style='font-size:11.5px;font-weight:650;color:#6E6E6A;text-transform:uppercase;letter-spacing:0.04em;'>"
        "Status Mesin AI</span>"
        f"<span style='display:inline-flex;align-items:center;gap:6px;font-size:12px;font-weight:650;color:#1F1F1F;'>"
        f"<span class='glow-dot {glow_cls}'></span>{conn_lbl}</span>"
        "</div>"
        f"<div style='font-size:12px;color:#4A4A46;line-height:1.45;'>"
        f"Model aktif: <b style='color:#1F1F1F;'>{model_name}</b> &middot; Sinkron {checked_at}</div>"
        "<div style='margin-top:8px;padding-top:7px;border-top:1px dashed #DFDFD6;font-size:11.5px;color:#52524D;"
        "display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;'>"
        "<span style='display:inline-flex;align-items:center;gap:6px;'>"
        "<span class='glow-dot glow-green' style='width:6px;height:6px;'></span>Guardrails &amp; AgentOps aktif</span>"
        f"<span style='color:#6E6E6A;'>{len(recent_traces)} jejak &middot; {blocked_cnt} diblokir</span>"
        "</div>"
        "</div>"
    )


def sync_live_telemetry(
    active_page: str = "overview",
    active_mode: str = "Mode Online Penuh",
    force_network_check: bool = False,
) -> Tuple[Dict[str, Any], str, str, str]:
    """Menyinkronkan metrik SQLite & status jaringan nyata untuk topbar, header asisten, dan pengaturan."""
    fresh = get_system_overview(check_network=True, force_network_check=force_network_check)
    return (
        fresh,
        _build_header_html(fresh, active_page=active_page, active_mode=active_mode),
        _build_chat_header_html(fresh, active_mode=active_mode),
        _build_settings_status_html(fresh),
    )


def _rail_logo_html() -> str:
    return """
    <div class="nav-logo" title="PARDALANI — Logistics Intelligence">
      <svg width="38" height="38" viewBox="0 0 64 64" fill="none" aria-label="Logo PARDALANI">
        <rect x="2" y="2" width="60" height="60" rx="18" fill="#1F1F1F"/>
        <path d="M22 47V18h12.5c6.9 0 12 4.3 12 10.7 0 6.4-5.1 10.7-12 10.7H28.5" stroke="#F2DC74" stroke-width="5.6" stroke-linecap="round" stroke-linejoin="round"/>
        <circle cx="22" cy="47" r="3.4" fill="#FFFFFF"/>
        <circle cx="35.5" cy="28.7" r="3.1" fill="#FFFFFF"/>
      </svg>
    </div>
    """


def switch_page(
    target_page: str,
    overview_cache: Optional[Dict[str, Any]] = None,
    active_mode: str = "Otomatis (Disarankan)",
) -> Tuple[Any, ...]:
    """Mengganti halaman aktif pada Bento workspace sekaligus memperbarui highlight sidebar kiri."""
    if target_page not in PAGE_KEYS:
        target_page = "overview"
    ov = overview_cache or get_system_overview(check_network=True)
    header_html = _build_header_html(ov, active_page=target_page, active_mode=active_mode)
    vis_updates = [gr.update(visible=(k == target_page)) for k in PAGE_KEYS]
    btn_updates = [
        gr.update(
            elem_classes=(
                ["rail-btn", f"ico-{k}", "rail-active"]
                if k == target_page
                else ["rail-btn", f"ico-{k}"]
            )
        )
        for k in PAGE_KEYS
    ]
    cta_vis = gr.update(visible=(target_page != "assistant"))
    return (header_html, cta_vis, *vis_updates, *btn_updates)


def switch_page_live(target_page: str, active_mode: str = "Mode Online Penuh") -> Tuple[Any, ...]:
    """Wrapper navigasi UI yang selalu menyinkronkan telemetri SQLite & koneksi terbaru."""
    if target_page not in PAGE_KEYS:
        target_page = "overview"
    fresh = get_system_overview(check_network=True, force_network_check=False)
    base = switch_page(target_page, fresh, active_mode=active_mode)
    chat_hdr = _build_chat_header_html(fresh, active_mode=active_mode)
    set_hdr = _build_settings_status_html(fresh)
    return (*base, target_page, fresh, chat_hdr, set_hdr)


# ---------------------------------------------------------------------------
# Handler Interaktif Utama (Streaming Generator + Multi-Turn State)
# ---------------------------------------------------------------------------

def handle_chat_submit(
    user_message: str,
    chat_history: Optional[List[Dict[str, Any]]],
    traces_history: Optional[List[Dict[str, Any]]],
    mode: str,
    max_steps: int,
) -> Iterator[Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]], str, str, str, str]]:
    """
    Generator streaming untuk percakapan utama:
      Output: (input_box, chatbot, traces_state, mcp_html, trace_html, sources_html, audit_md)
    """
    history = list(chat_history or [])
    traces = list(traces_history or [])
    clean_msg = (user_message or "").strip()

    if not clean_msg:
        yield (
            "",
            history,
            traces,
            render_mcp_status_html(active_phase="Siap Digunakan"),
            render_reasoning_trace_html([]),
            render_grounded_sources_html([]),
            "Status: Silakan tulis pertanyaan terlebih dahulu.",
        )
        return

    prior_context = list(history)
    history.append({"role": "user", "content": clean_msg})
    history.append({"role": "assistant", "content": "*Sedang memeriksa informasi...*"})

    for frame in stream_agent_turn(
        user_message=clean_msg,
        chat_history=prior_context,
        mode=mode,
        max_steps=int(max_steps),
        stream_delay_s=0.012,
    ):
        history[-1] = {"role": "assistant", "content": frame.assistant_text}
        if frame.is_final and frame.result_dict is not None:
            traces.append(frame.result_dict)
        yield (
            "",
            history,
            traces,
            frame.mcp_status_html,
            frame.reasoning_trace_html,
            frame.grounded_sources_html,
            frame.audit_badge_md,
        )


def begin_streaming_buttons(user_message: str) -> Tuple[Any, Any]:
    """Menyembunyikan tombol Kirim dan menampilkan tombol Stop hanya saat pesan valid diproses."""
    if (user_message or "").strip():
        return gr.update(visible=False), gr.update(visible=True)
    return gr.update(visible=True), gr.update(visible=False)


def begin_chat_turn_ui(user_message: str, current_chat: Optional[List[Dict[str, Any]]]) -> Tuple[Any, Any, Any]:
    """Mengatur tombol Kirim/Stop sekaligus menyembunyikan pop-up rekomendasi begitu perintah masuk."""
    if (user_message or "").strip():
        return gr.update(visible=False), gr.update(visible=True), gr.update(visible=False)
    return gr.update(visible=True), gr.update(visible=False), gr.update(visible=not bool(current_chat))


def finish_streaming_buttons() -> Tuple[Any, Any]:
    """Mengembalikan tombol Kirim dan menyembunyikan tombol Stop setelah pemrosesan selesai."""
    return gr.update(visible=True), gr.update(visible=False)


def handle_stop_streaming() -> Tuple[Any, Any, str]:
    """Menangani klik tombol Stop: memulihkan tombol Kirim dan memperbarui status."""
    return (
        gr.update(visible=True),
        gr.update(visible=False),
        "Status: Pemrosesan dihentikan oleh pengguna.",
    )


def handle_reset_session() -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]], str, str, str, str, Any]:
    """Mengatur ulang sesi percakapan multi-turn dan seluruh panel transparansi."""
    return (
        "",
        [],
        [],
        render_mcp_status_html(active_phase="Siap Digunakan"),
        render_reasoning_trace_html([], status_line="Percakapan baru dimulai. Langkah analisis akan tampil di sini."),
        render_grounded_sources_html([]),
        "Status: Percakapan baru siap dimulai.",
        gr.update(value=None, visible=False),
    )


def handle_export_session(
    chat_history: Optional[List[Dict[str, Any]]],
    traces_history: Optional[List[Dict[str, Any]]],
) -> Tuple[Any, str]:
    """Mengekspor riwayat percakapan & catatan analisis ke berkas Markdown siap unduh."""
    path = export_session_transcript(chat_history or [], traces_history or [])
    if not path:
        return gr.update(value=None, visible=False), "Status: Belum ada percakapan untuk diunduh."
    return (
        gr.update(value=path, visible=True),
        f"Status: Riwayat percakapan siap diunduh ({Path(path).name}).",
    )


def refresh_bento_overview(map_status: str, map_style: str = "Berwarna") -> Tuple[str, str, str, str]:
    """Memuat ulang seluruh kartu KPI, peta pengantaran, paket prioritas, dan grafik armada."""
    bento = get_bento_overview_data()
    return (
        render_bento_kpi_cards_html(bento),
        render_osm_overview_map_html(map_status, map_style),
        render_priority_tasks_html(bento),
        render_fleet_utilization_card_html(bento),
    )


def _session_title_from_chat(chat_history: List[Dict[str, Any]], fallback_idx: int) -> str:
    """Membuat judul bersih 1 baris untuk daftar riwayat percakapan (tanpa sufiks berlebih)."""
    for msg in chat_history:
        if str(msg.get("role", "")).lower() == "user":
            raw = msg.get("content", "")
            if isinstance(raw, list):
                raw = " ".join(str(x.get("text", "")) if isinstance(x, dict) else str(x) for x in raw)
            txt = " ".join(str(raw).split()).strip()
            if txt:
                return txt[:48].rstrip()
    return f"Percakapan {fallback_idx}"


def _render_history_empty_html(has_sessions: bool) -> str:
    if has_sessions:
        return ""
    return (
        "<div style='padding:10px 8px;color:#8A8A84;font-size:12px;line-height:1.5;'>"
        "Belum ada percakapan tersimpan."
        "</div>"
    )


def filter_sessions_in_sidebar(
    query: str,
    sessions: Optional[List[Dict[str, Any]]],
    active_sid: Optional[str],
) -> Any:
    """Menyaring daftar riwayat percakapan secara langsung berdasarkan kata kunci pencarian."""
    q = (query or "").strip().lower()
    sess_list = list(sessions or [])
    if q:
        filtered = [s for s in sess_list if q in str(s.get("label", "")).lower()]
    else:
        filtered = sess_list
    choices = [(s["label"], s["id"]) for s in filtered]
    valid_ids = {s["id"] for s in filtered}
    val = active_sid if active_sid in valid_ids else None
    return gr.update(choices=choices, value=val)


def sync_active_session_to_sidebar(
    chat_history: Optional[List[Dict[str, Any]]],
    traces_history: Optional[List[Dict[str, Any]]],
    mcp_html: str,
    trace_html: str,
    sources_html: str,
    audit_md: str,
    sessions: Optional[List[Dict[str, Any]]],
    active_sid: Optional[str],
) -> Tuple[List[Dict[str, Any]], Optional[str], Any, str]:
    """Menyimpan atau memperbarui sesi aktif di sidebar Riwayat Percakapan."""
    hist = list(chat_history or [])
    sess_list = list(sessions or [])
    if not hist:
        choices = [(s["label"], s["id"]) for s in sess_list]
        return sess_list, active_sid, gr.update(choices=choices, value=active_sid), _render_history_empty_html(bool(sess_list))

    sid = active_sid or f"sesi_{len(sess_list) + 1}"
    title = _session_title_from_chat(hist, len(sess_list) + 1)
    entry = {
        "id": sid,
        "label": title,
        "chat": hist,
        "traces": list(traces_history or []),
        "mcp": mcp_html,
        "trace_html": trace_html,
        "sources_html": sources_html,
        "audit": audit_md,
    }
    updated = False
    for i, s in enumerate(sess_list):
        if s["id"] == sid:
            sess_list[i] = entry
            updated = True
            break
    if not updated:
        sess_list.insert(0, entry)

    choices = [(s["label"], s["id"]) for s in sess_list]
    return sess_list, sid, gr.update(choices=choices, value=sid), _render_history_empty_html(True)


def start_new_session_in_sidebar(
    sessions: Optional[List[Dict[str, Any]]],
) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]], str, str, str, str, Any, None, Any, str]:
    """Memulai percakapan baru tanpa menghapus riwayat sesi sebelumnya di sidebar."""
    sess_list = list(sessions or [])
    choices = [(s["label"], s["id"]) for s in sess_list]
    base = handle_reset_session()
    return (*base, None, gr.update(choices=choices, value=None), _render_history_empty_html(bool(sess_list)))


def delete_session_in_sidebar(
    selected_sid: Optional[str],
    active_sid: Optional[str],
    sessions: Optional[List[Dict[str, Any]]],
    search_query: str = "",
) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]], str, str, str, str, List[Dict[str, Any]], None, Any, str]:
    """Menghapus sesi percakapan terpilih dari sidebar Riwayat dan mereset layar chat bila aktif."""
    target_sid = selected_sid or active_sid
    sess_list = [s for s in (sessions or []) if s.get("id") != target_sid] if target_sid else list(sessions or [])
    q = (search_query or "").strip().lower()
    filtered = [s for s in sess_list if q in str(s.get("label", "")).lower()] if q else sess_list
    choices = [(s["label"], s["id"]) for s in filtered]
    base = handle_reset_session()
    return (
        *base,
        sess_list,
        None,
        gr.update(choices=choices, value=None),
        _render_history_empty_html(bool(sess_list)),
    )


def load_session_from_sidebar(
    selected_sid: Optional[str],
    sessions: Optional[List[Dict[str, Any]]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str, str, str, str, Optional[str]]:
    """Memulihkan percakapan & panel transparansi saat pengguna memilih item di sidebar Riwayat."""
    for s in sessions or []:
        if s["id"] == selected_sid:
            return (
                list(s["chat"]),
                list(s["traces"]),
                s["mcp"],
                s["trace_html"],
                s["sources_html"],
                s["audit"],
                selected_sid,
            )
    return (
        [],
        [],
        render_mcp_status_html(active_phase="Siap Digunakan"),
        render_reasoning_trace_html([]),
        render_grounded_sources_html([]),
        "Siap membantu",
        None,
    )


def toggle_inline_settings(is_open: bool) -> Tuple[bool, Any]:
    """Membuka atau menutup panel pengaturan AI di dalam kartu percakapan."""
    nxt = not bool(is_open)
    return nxt, gr.update(visible=nxt)


def toggle_history_sidebar(is_open: bool) -> Tuple[bool, Any, Any]:
    """Membuka atau menutup sidebar Riwayat Percakapan pada halaman Asisten."""
    nxt = not bool(is_open)
    btn_classes = (
        ["icon-circle-btn", "icon-sm", "ico-sidebar", "ico-sidebar-active"]
        if nxt
        else ["icon-circle-btn", "icon-sm", "ico-sidebar"]
    )
    return nxt, gr.update(visible=nxt), gr.update(elem_classes=btn_classes)


# ---------------------------------------------------------------------------
# Konstruktor Aplikasi Web Gradio (gr.Blocks — Bento Grid + Left Icon Rail)
# ---------------------------------------------------------------------------

def create_dashboard() -> gr.Blocks:
    """Membangun dan mengembalikan antarmuka Gradio `gr.Blocks` bergaya Bento Grid modern."""
    load_dotenv()
    overview = get_system_overview()
    bento_init = get_bento_overview_data()

    laguboti_landmarks = [
        "hub_jne_laguboti",
        "pasar_laguboti",
        "it_del_sitoluama",
        "sma_unggul_del",
        "rm_bpk_flyover",
        "spbu_laguboti",
        "klinik_del_sitoluama",
        "kantor_camat",
        "polsek_laguboti",
        "puskesmas_laguboti",
        "smp_negeri_1_laguboti",
        "simpang_balige_jalan",
    ]
    landmark_choices = [
        (FAST_LANDMARK_LABELS.get(k, k.replace("_", " ").title()), k)
        for k in laguboti_landmarks
        if k in FAST_LANDMARK_LABELS
    ]
    vehicle_choices = [
        (VEHICLE_FRIENDLY_LABELS.get(v, v.replace("_", " ").title()), v)
        for v in VALID_VEHICLE_PROFILES
    ]
    status_choices = [
        ("Semua Pengiriman", "SEMUA"),
        ("Di Gudang", "IN_DEPOT"),
        ("Perlu Tindak Lanjut", "ATTENTION"),
        ("Terkirim", "DELIVERED"),
        ("Menunggu Retur", "RTS_PENDING"),
        ("Perlu Cek Khusus", "HOLD_HAZMAT_CHECK"),
    ]
    category_choices = [("Semua Kategori", "SEMUA")] + [
        (CATEGORY_FRIENDLY_LABELS.get(c, c.replace("_", " ").title()), c)
        for c in VALID_SOP_CATEGORIES
    ]
    sample_pkg_choices = [f"PKG-{i:03d}" for i in range(1, 51)]

    with gr.Blocks(
        title="PARDALANI — Logistics Intelligence Dashboard",
        analytics_enabled=False,
        fill_width=True,
    ) as demo:
        traces_state = gr.State([])
        overview_state = gr.State(overview)
        active_page_state = gr.State("overview")
        sessions_state = gr.State([])
        active_sid_state = gr.State(None)
        settings_open_state = gr.State(False)
        history_sidebar_open_state = gr.State(False)
        ship_page_state = gr.State(1)
        live_sync_timer = gr.Timer(value=20.0)

        # Modal Pop-up Pengaturan Asisten di tengah layar dengan backdrop blur penuh
        mode_selector = gr.State("Mode Online Penuh")
        with gr.Column(visible=False, elem_classes=["settings-modal-backdrop"]) as settings_drawer:
            with gr.Column(elem_classes=["settings-popover"]):
                with gr.Row(equal_height=False, elem_classes=["settings-popover-head"]):
                    gr.HTML(
                        "<span style='font-size:15px;font-weight:650;color:#1F1F1F;'>"
                        "Pengaturan Asisten</span>"
                    )
                    settings_close_btn = gr.Button(
                        "",
                        elem_classes=["icon-circle-btn", "icon-sm", "ico-close"],
                        scale=0,
                        min_width=32,
                    )
                settings_status_html = gr.HTML(_build_settings_status_html(overview))
                max_steps_slider = gr.Slider(
                    label="Batas Langkah Analisis",
                    minimum=2,
                    maximum=8,
                    step=1,
                    value=6,
                )
                gr.HTML(
                    "<div style='font-size:12px;color:#6E6E6A;line-height:1.5;'>"
                    "Asisten percakapan menggunakan Gemini AI secara online. "
                    "Untuk cek paket, armada, rute BBM, dan pencarian SOP tanpa internet, "
                    "gunakan menu <b>Paket</b>, <b>Rute</b>, atau <b>Panduan</b> di bilah kiri.</div>"
                )
                settings_done_btn = gr.Button("Selesai", elem_classes=["settings-done-btn"])

        with gr.Row(equal_height=False, elem_classes=["glass-shell"]):
            # ===============================================================
            # SIDEBAR KIRI (LEFT ICON RAIL — SVG MONOKROM + HIGHLIGHT KUNING)
            # ===============================================================
            with gr.Column(scale=0, min_width=82, elem_classes=["nav-rail"]):
                gr.HTML(_rail_logo_html())
                nav_overview_btn = gr.Button(
                    "Ringkasan",
                    elem_classes=["rail-btn", "ico-overview", "rail-active"],
                )
                nav_assistant_btn = gr.Button(
                    "Asisten",
                    elem_classes=["rail-btn", "ico-assistant"],
                )
                nav_fleet_btn = gr.Button(
                    "Paket",
                    elem_classes=["rail-btn", "ico-fleet"],
                )
                nav_route_btn = gr.Button(
                    "Rute",
                    elem_classes=["rail-btn", "ico-route"],
                )
                nav_sop_btn = gr.Button(
                    "Panduan",
                    elem_classes=["rail-btn", "ico-sop"],
                )

            # ===============================================================
            # AREA UTAMA KANAN (TOPBAR SLIM + 5 HALAMAN BENTO GLASSY)
            # ===============================================================
            with gr.Column(scale=12):
                with gr.Row(equal_height=False, elem_classes=["top-header-row"]):
                    with gr.Column(scale=10):
                        topbar_html = gr.HTML(_build_header_html(overview, active_page="overview"))
                    with gr.Column(scale=0, min_width=155, visible=True) as cta_col:
                        open_assistant_cta = gr.Button(
                            "Tanya Asisten",
                            size="sm",
                            elem_classes=["cta-chat-btn"],
                        )

                # -----------------------------------------------------------
                # HALAMAN 1: RINGKASAN BENTO + PETA SEBARAN PENGIRIMAN
                # -----------------------------------------------------------
                with gr.Column(visible=True) as page_overview:
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=8):
                            bento_kpi_panel = gr.HTML(render_bento_kpi_cards_html(bento_init))
                            with gr.Row(elem_classes=["sr-only-row"]):
                                kpi_btn_depot = gr.Button("depot", elem_id="kpi-btn-depot")
                                kpi_btn_attn = gr.Button("attn", elem_id="kpi-btn-attn")
                                kpi_btn_deliv = gr.Button("deliv", elem_id="kpi-btn-deliv")

                            with gr.Column(elem_classes=["bento-card"]):
                                gr.HTML(
                                    _bento_head(
                                        "Peta Sebaran Pengiriman",
                                        "Koridor Laguboti–Balige · Klik lingkaran untuk melihat resi",
                                    )
                                )
                                with gr.Row(equal_height=False, elem_classes=["map-toolbar"]):
                                    map_status_dd = gr.Dropdown(
                                        show_label=False,
                                        choices=status_choices,
                                        value="SEMUA",
                                        scale=4,
                                    )
                                    map_style_dd = gr.Dropdown(
                                        show_label=False,
                                        choices=[("Peta Berwarna", "Berwarna"), ("Peta Minimalis", "Minimalis")],
                                        value="Berwarna",
                                        scale=2,
                                    )
                                    refresh_bento_btn = gr.Button(
                                        "",
                                        elem_classes=["icon-circle-btn", "ico-refresh"],
                                        scale=0,
                                        min_width=38,
                                    )
                                overview_map_panel = gr.HTML(render_osm_overview_map_html("SEMUA", "Berwarna"))

                        with gr.Column(scale=4):
                            priority_tasks_panel = gr.HTML(render_priority_tasks_html(bento_init))
                            fleet_util_panel = gr.HTML(render_fleet_utilization_card_html(bento_init))

                    map_status_dd.change(
                        fn=render_osm_overview_map_html,
                        inputs=[map_status_dd, map_style_dd],
                        outputs=[overview_map_panel],
                    )
                    map_style_dd.change(
                        fn=render_osm_overview_map_html,
                        inputs=[map_status_dd, map_style_dd],
                        outputs=[overview_map_panel],
                    )
                    refresh_bento_btn.click(
                        fn=refresh_bento_overview,
                        inputs=[map_status_dd, map_style_dd],
                        outputs=[
                            bento_kpi_panel,
                            overview_map_panel,
                            priority_tasks_panel,
                            fleet_util_panel,
                        ],
                    )
                    kpi_btn_depot.click(
                        fn=lambda st: ("IN_DEPOT", render_osm_overview_map_html("IN_DEPOT", st)),
                        inputs=[map_style_dd],
                        outputs=[map_status_dd, overview_map_panel],
                    )
                    kpi_btn_attn.click(
                        fn=lambda st: ("ATTENTION", render_osm_overview_map_html("ATTENTION", st)),
                        inputs=[map_style_dd],
                        outputs=[map_status_dd, overview_map_panel],
                    )
                    kpi_btn_deliv.click(
                        fn=lambda st: ("DELIVERED", render_osm_overview_map_html("DELIVERED", st)),
                        inputs=[map_style_dd],
                        outputs=[map_status_dd, overview_map_panel],
                    )

                # -----------------------------------------------------------
                # HALAMAN 2: ASISTEN LOGISTIK (3 KOLOM GLASSY SEIMBANG)
                #   1. Sidebar Riwayat Percakapan
                #   2. Kartu Chat 1-Frame Luas + Pengaturan Inline + Ikon Minimalis
                #   3. Kartu Transparansi Terpadu (Status, Rujukan, Langkah)
                # -----------------------------------------------------------
                with gr.Column(visible=False) as page_assistant:
                    with gr.Row(equal_height=False, elem_classes=["assistant-grid"]):
                        # --- Kolom 1: Sidebar Riwayat Percakapan (Buka-Tutup Minimalis) ---
                        with gr.Column(
                            scale=0,
                            min_width=246,
                            visible=False,
                            elem_classes=["history-sidebar"],
                        ) as history_sidebar_col:
                            with gr.Row(equal_height=False, elem_classes=["sidebar-top-head"]):
                                gr.HTML(
                                    "<span style='font-size:13.5px;font-weight:650;color:#1F1F1F;'>Riwayat</span>"
                                )
                                sidebar_close_btn = gr.Button(
                                    "",
                                    elem_classes=["icon-circle-btn", "icon-sm", "ico-close"],
                                    scale=0,
                                    min_width=32,
                                )
                            sidebar_new_btn = gr.Button(
                                "Percakapan Baru",
                                elem_classes=["sidebar-action-btn"],
                            )
                            history_search_box = gr.Textbox(
                                show_label=False,
                                placeholder="Cari riwayat...",
                                lines=1,
                                max_lines=1,
                                elem_id="history-search-box",
                                elem_classes=["sidebar-search-box"],
                            )
                            with gr.Row(equal_height=False, elem_classes=["sidebar-section-row"]):
                                gr.HTML("<div class='sidebar-section-lbl'><span>Riwayat percakapan</span></div>")
                                delete_session_btn = gr.Button(
                                    "",
                                    elem_classes=["icon-circle-btn", "icon-sm", "ico-trash"],
                                    scale=0,
                                    min_width=28,
                                )
                            history_empty_html = gr.HTML(_render_history_empty_html(False))
                            session_radio = gr.Radio(
                                show_label=False,
                                choices=[],
                                value=None,
                                elem_classes=["session-list"],
                            )

                        # --- Kolom 2: Kartu Chat 1-Frame Luas + Ikon & Pengaturan Inline ---
                        with gr.Column(scale=8, min_width=480, elem_classes=["chat-frame-card"]):
                            with gr.Row(equal_height=False, elem_classes=["chat-card-header"]):
                                with gr.Row(scale=8, equal_height=False, elem_classes=["chat-header-left"]):
                                    history_toggle_btn = gr.Button(
                                        "",
                                        elem_classes=["icon-circle-btn", "icon-sm", "ico-sidebar"],
                                        scale=0,
                                        min_width=34,
                                    )
                                    chat_header_html = gr.HTML(
                                        _build_chat_header_html(overview, active_mode="Mode Online Penuh")
                                    )
                                with gr.Row(scale=0, elem_classes=["chat-header-actions"]):
                                    settings_toggle_btn = gr.Button(
                                        "",
                                        elem_classes=["icon-circle-btn", "icon-sm", "ico-gear"],
                                        scale=0,
                                        min_width=34,
                                    )
                                    export_btn = gr.Button(
                                        "",
                                        elem_classes=["icon-circle-btn", "icon-sm", "ico-download"],
                                        scale=0,
                                        min_width=34,
                                    )

                            with gr.Column(elem_classes=["chat-stage"]):
                                chatbot = gr.Chatbot(
                                    show_label=False,
                                    height=480,
                                    elem_classes=["unified-chat"],
                                    placeholder="",
                                    buttons=["copy"],
                                )

                                # Layar sambutan minimalis: Ikon outline tanpa bg + sapaan + 4 tombol inline transparan di bawah
                                quick_btns = []
                                qa_icon_classes = ["qa-pkg", "qa-claim", "qa-route", "qa-sop"]
                                with gr.Column(visible=True, elem_classes=["quick-glass-tray"]) as quick_tray:
                                    gr.HTML(
                                        """
                                        <div style="display:flex;flex-direction:column;align-items:center;text-align:center;
                                                    gap:12px;font-family:Inter,system-ui,-apple-system,sans-serif;">
                                          <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#262626"
                                               stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"
                                               style="opacity:0.88;">
                                            <path d="M12 3l2.1 5.9L20 11l-5.9 2.1L12 19l-2.1-5.9L4 11l5.9-2.1z"/>
                                            <path d="M19 3v3M17.5 4.5h3" stroke="#B99824" stroke-width="1.5"/>
                                          </svg>
                                          <div style="font-size:21px;font-weight:650;color:#1F1F1F;letter-spacing:-0.025em;line-height:1.25;">
                                            Halo, ada yang bisa dibantu?
                                          </div>
                                        </div>
                                        """,
                                        elem_classes=["welcome-hero-block"],
                                    )
                                    with gr.Row(elem_classes=["quick-inline-row"]):
                                        for idx, (label_btn, _) in enumerate(QUICK_PROMPTS[:4]):
                                            ico_cls = qa_icon_classes[idx] if idx < len(qa_icon_classes) else "qa-pkg"
                                            quick_btns.append(
                                                gr.Button(
                                                    label_btn,
                                                    size="sm",
                                                    variant="secondary",
                                                    scale=0,
                                                    elem_classes=["chip-mini", ico_cls],
                                                )
                                            )

                            # Dock input 1-frame modern dengan tombol ikon Stop & Kirim
                            with gr.Row(equal_height=False, elem_classes=["composer-dock"]):
                                msg_input = gr.Textbox(
                                    show_label=False,
                                    placeholder="Tulis pesan untuk Asisten Logistik...",
                                    lines=1,
                                    max_lines=4,
                                    scale=10,
                                )
                                stop_btn = gr.Button(
                                    "",
                                    elem_classes=["ico-stop-btn"],
                                    visible=False,
                                    scale=0,
                                    min_width=38,
                                )
                                send_btn = gr.Button(
                                    "",
                                    elem_classes=["ico-send-btn"],
                                    visible=True,
                                    scale=0,
                                    min_width=38,
                                )

                            audit_bar = gr.Markdown(
                                "Siap membantu · Klik ikon roda gigi untuk pengaturan atau unduh untuk simpan riwayat.",
                                elem_classes=["status-line"],
                            )
                            export_file = gr.File(
                                label="Berkas Riwayat Percakapan",
                                visible=False,
                                interactive=False,
                            )

                        # --- Kolom 3: Kartu Transparansi Glassy Seimbang ---
                        with gr.Column(scale=5, min_width=330, elem_classes=["transparency-card"]):
                            gr.HTML(_bento_head("Status Layanan", "6 layanan aktif"))
                            mcp_status_panel = gr.HTML(
                                render_mcp_status_html(active_phase="Siap Digunakan"),
                                elem_classes=["trans-mcp-wrap"],
                            )

                            gr.HTML("<div class='trans-divider'></div>")
                            gr.HTML(_bento_head("Sumber Rujukan", "Dokumen resmi"))
                            grounded_sources_panel = gr.HTML(
                                render_grounded_sources_html([]),
                                elem_classes=["trans-scroll"],
                            )
                            # Disembunyikan karena proses berpikir sudah tampil langsung sebagai accordion di bawah jawaban chat
                            reasoning_trace_panel = gr.HTML(
                                render_reasoning_trace_html([]),
                                visible=False,
                            )

                    submit_outputs = [
                        msg_input,
                        chatbot,
                        traces_state,
                        mcp_status_panel,
                        reasoning_trace_panel,
                        grounded_sources_panel,
                        audit_bar,
                    ]
                    sync_inputs = [
                        chatbot,
                        traces_state,
                        mcp_status_panel,
                        reasoning_trace_panel,
                        grounded_sources_panel,
                        audit_bar,
                        sessions_state,
                        active_sid_state,
                    ]
                    sync_outputs = [sessions_state, active_sid_state, session_radio, history_empty_html]

                    def _begin_turn_with_status(msg: str, cur_chat: Any, ov: Dict[str, Any], mode: str):
                        b_send, b_stop, b_tray = begin_chat_turn_ui(msg, cur_chat)
                        hdr = (
                            _build_chat_header_html(ov, active_mode=mode, busy_text="Sedang Memproses...")
                            if (msg or "").strip()
                            else _build_chat_header_html(ov, active_mode=mode)
                        )
                        return b_send, b_stop, b_tray, hdr

                    def _finish_turn_with_sync(pg: str, mode: str):
                        b_send, b_stop = finish_streaming_buttons()
                        fresh_ov, top_h, chat_h, set_h = sync_live_telemetry(pg, mode, force_network_check=False)
                        return b_send, b_stop, fresh_ov, top_h, chat_h, set_h

                    evt_btn = send_btn.click(
                        fn=_begin_turn_with_status,
                        inputs=[msg_input, chatbot, overview_state, mode_selector],
                        outputs=[send_btn, stop_btn, quick_tray, chat_header_html],
                        queue=False,
                    ).then(
                        fn=handle_chat_submit,
                        inputs=[msg_input, chatbot, traces_state, mode_selector, max_steps_slider],
                        outputs=submit_outputs,
                    )
                    evt_btn.then(
                        fn=sync_active_session_to_sidebar,
                        inputs=sync_inputs,
                        outputs=sync_outputs,
                    ).then(
                        fn=_finish_turn_with_sync,
                        inputs=[active_page_state, mode_selector],
                        outputs=[send_btn, stop_btn, overview_state, topbar_html, chat_header_html, settings_status_html],
                        queue=False,
                    )

                    evt_enter = msg_input.submit(
                        fn=_begin_turn_with_status,
                        inputs=[msg_input, chatbot, overview_state, mode_selector],
                        outputs=[send_btn, stop_btn, quick_tray, chat_header_html],
                        queue=False,
                    ).then(
                        fn=handle_chat_submit,
                        inputs=[msg_input, chatbot, traces_state, mode_selector, max_steps_slider],
                        outputs=submit_outputs,
                    )
                    evt_enter.then(
                        fn=sync_active_session_to_sidebar,
                        inputs=sync_inputs,
                        outputs=sync_outputs,
                    ).then(
                        fn=_finish_turn_with_sync,
                        inputs=[active_page_state, mode_selector],
                        outputs=[send_btn, stop_btn, overview_state, topbar_html, chat_header_html, settings_status_html],
                        queue=False,
                    )

                    quick_evts = []
                    for btn, (_, prompt_text) in zip(quick_btns, QUICK_PROMPTS[:4]):
                        ev_q = btn.click(
                            fn=lambda ov, mode, p=prompt_text: (
                                p,
                                gr.update(visible=False),
                                gr.update(visible=True),
                                gr.update(visible=False),
                                _build_chat_header_html(ov, active_mode=mode, busy_text="Sedang Memproses..."),
                            ),
                            inputs=[overview_state, mode_selector],
                            outputs=[msg_input, send_btn, stop_btn, quick_tray, chat_header_html],
                            queue=False,
                        ).then(
                            fn=handle_chat_submit,
                            inputs=[msg_input, chatbot, traces_state, mode_selector, max_steps_slider],
                            outputs=submit_outputs,
                        )
                        ev_q.then(
                            fn=sync_active_session_to_sidebar,
                            inputs=sync_inputs,
                            outputs=sync_outputs,
                        ).then(
                            fn=_finish_turn_with_sync,
                            inputs=[active_page_state, mode_selector],
                            outputs=[send_btn, stop_btn, overview_state, topbar_html, chat_header_html, settings_status_html],
                            queue=False,
                        )
                        quick_evts.append(ev_q)

                    stop_btn.click(
                        fn=lambda ov, mode: (
                            *handle_stop_streaming(),
                            _build_chat_header_html(ov, active_mode=mode, busy_text="Dihentikan"),
                        ),
                        inputs=[overview_state, mode_selector],
                        outputs=[send_btn, stop_btn, audit_bar, chat_header_html],
                        cancels=[evt_btn, evt_enter, *quick_evts],
                        queue=False,
                    )

                    reset_outputs = [*submit_outputs, export_file, active_sid_state, session_radio, history_empty_html]
                    sidebar_new_btn.click(
                        fn=start_new_session_in_sidebar,
                        inputs=[sessions_state],
                        outputs=reset_outputs,
                    ).then(
                        fn=lambda: (gr.update(visible=True), gr.update(visible=False), gr.update(visible=True)),
                        inputs=None,
                        outputs=[send_btn, stop_btn, quick_tray],
                        queue=False,
                    )

                    session_radio.input(
                        fn=load_session_from_sidebar,
                        inputs=[session_radio, sessions_state],
                        outputs=[
                            chatbot,
                            traces_state,
                            mcp_status_panel,
                            reasoning_trace_panel,
                            grounded_sources_panel,
                            audit_bar,
                            active_sid_state,
                        ],
                    ).then(
                        fn=lambda h: gr.update(visible=not bool(h)),
                        inputs=[chatbot],
                        outputs=[quick_tray],
                        queue=False,
                    )

                    history_search_box.change(
                        fn=filter_sessions_in_sidebar,
                        inputs=[history_search_box, sessions_state, active_sid_state],
                        outputs=[session_radio],
                        queue=False,
                    )

                    delete_session_btn.click(
                        fn=delete_session_in_sidebar,
                        inputs=[session_radio, active_sid_state, sessions_state, history_search_box],
                        outputs=[
                            *submit_outputs,
                            export_file,
                            sessions_state,
                            active_sid_state,
                            session_radio,
                            history_empty_html,
                        ],
                        queue=False,
                    ).then(
                        fn=lambda: gr.update(visible=True),
                        inputs=None,
                        outputs=[quick_tray],
                        queue=False,
                    )

                    history_toggle_btn.click(
                        fn=toggle_history_sidebar,
                        inputs=[history_sidebar_open_state],
                        outputs=[history_sidebar_open_state, history_sidebar_col, history_toggle_btn],
                        queue=False,
                    )
                    sidebar_close_btn.click(
                        fn=lambda: (
                            False,
                            gr.update(visible=False),
                            gr.update(elem_classes=["icon-circle-btn", "icon-sm", "ico-sidebar"]),
                        ),
                        inputs=None,
                        outputs=[history_sidebar_open_state, history_sidebar_col, history_toggle_btn],
                        queue=False,
                    )

                    settings_toggle_btn.click(
                        fn=toggle_inline_settings,
                        inputs=[settings_open_state],
                        outputs=[settings_open_state, settings_drawer],
                        queue=False,
                    )
                    settings_close_btn.click(
                        fn=lambda: (False, gr.update(visible=False)),
                        inputs=None,
                        outputs=[settings_open_state, settings_drawer],
                        queue=False,
                    )
                    settings_done_btn.click(
                        fn=lambda: (False, gr.update(visible=False)),
                        inputs=None,
                        outputs=[settings_open_state, settings_drawer],
                        queue=False,
                    )

                    export_btn.click(
                        fn=handle_export_session,
                        inputs=[chatbot, traces_state],
                        outputs=[export_file, audit_bar],
                    )

                # -----------------------------------------------------------
                # HALAMAN 3: PAKET & ARMADA (TABEL MODERN PAGINASI 10 + SEARCH)
                # -----------------------------------------------------------
                init_ship_html, init_ship_page, _, init_ship_info = render_shipments_table_html("", "SEMUA", 1, 10)
                with gr.Column(visible=False) as page_fleet:
                    with gr.Column(elem_classes=["bento-card"]):
                        with gr.Tabs():
                            with gr.Tab("Daftar Paket"):
                                with gr.Row(equal_height=False, elem_classes=["map-toolbar"]):
                                    ship_search = gr.Textbox(
                                        show_label=False,
                                        placeholder="Cari nomor resi, nama barang, tujuan, atau kurir...",
                                        lines=1,
                                        scale=5,
                                    )
                                    status_filter = gr.Dropdown(
                                        show_label=False,
                                        choices=status_choices,
                                        value="SEMUA",
                                        scale=3,
                                    )
                                    refresh_ops_btn = gr.Button(
                                        "",
                                        elem_classes=["icon-circle-btn", "ico-refresh"],
                                        scale=0,
                                        min_width=38,
                                    )

                                shipments_table_panel = gr.HTML(init_ship_html)

                                with gr.Row(equal_height=False, elem_classes=["pager-bar"]):
                                    ship_page_info = gr.HTML(init_ship_info, scale=8)
                                    with gr.Row(scale=0, elem_classes=["chat-header-actions"]):
                                        ship_prev_btn = gr.Button(
                                            "",
                                            elem_classes=["icon-circle-btn", "icon-sm", "ico-prev"],
                                            scale=0,
                                            min_width=34,
                                        )
                                        ship_next_btn = gr.Button(
                                            "",
                                            elem_classes=["icon-circle-btn", "icon-sm", "ico-next"],
                                            scale=0,
                                            min_width=34,
                                        )

                            with gr.Tab("Kapasitas Armada"):
                                with gr.Row(equal_height=False, elem_classes=["map-toolbar"]):
                                    gr.HTML(
                                        "<span style='font-size:13.5px;font-weight:600;color:#1F1F1F;'>"
                                        "Status Kapasitas 5 Armada Depot</span>"
                                    )
                                    refresh_fleet_btn = gr.Button(
                                        "",
                                        elem_classes=["icon-circle-btn", "icon-sm", "ico-refresh"],
                                        scale=0,
                                        min_width=34,
                                    )
                                fleet_table_panel = gr.HTML(render_fleet_table_html())

                            with gr.Tab("Cek Penugasan Armada"):
                                with gr.Row(equal_height=False, elem_classes=["toolbar-inline"]):
                                    csp_pkgs = gr.Dropdown(
                                        label="Nomor Resi",
                                        choices=sample_pkg_choices,
                                        value=["PKG-030"],
                                        multiselect=True,
                                        scale=5,
                                    )
                                    csp_couriers = gr.Dropdown(
                                        label="Armada (kosongkan untuk cek semua)",
                                        choices=list(VALID_COURIER_IDS),
                                        value=["K1_BEBEK", "K3_BOX1"],
                                        multiselect=True,
                                        scale=5,
                                    )
                                    csp_run_btn = gr.Button(
                                        "",
                                        elem_classes=["ico-action-dark", "ico-check-go"],
                                        scale=0,
                                        min_width=40,
                                    )
                                csp_output_md = gr.Markdown(
                                    "Pilih nomor resi dan armada di atas, lalu klik ikon **centang** untuk memeriksa kelayakan.",
                                    elem_classes=["status-line"],
                                )

                    def _load_ship_page(q: str, st: str, target_page: int) -> Tuple[str, int, str]:
                        tbl, cur_p, _tot_p, info = render_shipments_table_html(q, st, target_page, 10)
                        return tbl, cur_p, info

                    ship_search.change(
                        fn=lambda q, st: _load_ship_page(q, st, 1),
                        inputs=[ship_search, status_filter],
                        outputs=[shipments_table_panel, ship_page_state, ship_page_info],
                    )
                    status_filter.change(
                        fn=lambda q, st: _load_ship_page(q, st, 1),
                        inputs=[ship_search, status_filter],
                        outputs=[shipments_table_panel, ship_page_state, ship_page_info],
                    )
                    refresh_ops_btn.click(
                        fn=lambda q, st, p: (*_load_ship_page(q, st, p), render_fleet_table_html()),
                        inputs=[ship_search, status_filter, ship_page_state],
                        outputs=[shipments_table_panel, ship_page_state, ship_page_info, fleet_table_panel],
                    )
                    ship_prev_btn.click(
                        fn=lambda q, st, p: _load_ship_page(q, st, max(1, int(p or 1) - 1)),
                        inputs=[ship_search, status_filter, ship_page_state],
                        outputs=[shipments_table_panel, ship_page_state, ship_page_info],
                    )
                    ship_next_btn.click(
                        fn=lambda q, st, p: _load_ship_page(q, st, int(p or 1) + 1),
                        inputs=[ship_search, status_filter, ship_page_state],
                        outputs=[shipments_table_panel, ship_page_state, ship_page_info],
                    )
                    refresh_fleet_btn.click(
                        fn=render_fleet_table_html,
                        inputs=None,
                        outputs=[fleet_table_panel],
                    )
                    csp_run_btn.click(
                        fn=run_interactive_csp_sim,
                        inputs=[csp_pkgs, csp_couriers],
                        outputs=[csp_output_md],
                    )

                # -----------------------------------------------------------
                # HALAMAN 4: RUTE & BIAYA BBM (KARTU BENTO + PETA JALAN NYATA)
                # -----------------------------------------------------------
                with gr.Column(visible=False) as page_route:
                    with gr.Column(elem_classes=["bento-card"]):
                        gr.HTML(_bento_head("Hitung Rute & Biaya BBM", "Pilih titik keberangkatan, tujuan, dan jenis kendaraan"))
                        with gr.Row(equal_height=False, elem_classes=["toolbar-inline"]):
                            origin_dd = gr.Dropdown(
                                label="Keberangkatan",
                                choices=landmark_choices,
                                value="hub_jne_laguboti",
                                scale=4,
                            )
                            dest_dd = gr.Dropdown(
                                label="Tujuan",
                                choices=landmark_choices,
                                value="sma_unggul_del",
                                scale=4,
                            )
                            veh_dd = gr.Dropdown(
                                label="Kendaraan",
                                choices=vehicle_choices,
                                value="mobil_box_kurir",
                                scale=3,
                            )
                            route_btn = gr.Button(
                                "",
                                elem_classes=["ico-action-dark", "ico-route-go"],
                                scale=0,
                                min_width=40,
                            )

                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5):
                            with gr.Column(elem_classes=["bento-card"]):
                                gr.HTML(_bento_head("Estimasi Perjalanan"))
                                route_cards_panel = gr.HTML(
                                    "<div style='padding:26px;border:1px dashed #DCDCD5;border-radius:16px;"
                                    "background:#FAFAF8;color:#6E6E6A;font-size:13px;text-align:center;'>"
                                    "Klik ikon <b>panah</b> di atas untuk menghitung jarak, waktu tempuh, dan perkiraan biaya BBM.</div>"
                                )
                        with gr.Column(scale=7):
                            with gr.Column(elem_classes=["bento-card"]):
                                gr.HTML(_bento_head("Peta Jalur Pengantaran"))
                                route_map_panel = gr.HTML(
                                    "<div style='padding:26px;border:1px dashed #DCDCD5;border-radius:16px;"
                                    "background:#FAFAF8;color:#6E6E6A;font-size:13px;text-align:center;'>"
                                    "Peta lintasan jalan akan tampil di sini setelah rute dihitung.</div>"
                                )

                    route_btn.click(
                        fn=render_route_cards_and_map,
                        inputs=[origin_dd, dest_dd, veh_dd, map_style_dd],
                        outputs=[route_cards_panel, route_map_panel],
                    )

                # -----------------------------------------------------------
                # HALAMAN 5: PANDUAN & ATURAN PENGIRIMAN (SEARCH BAR MINIMALIS)
                # -----------------------------------------------------------
                with gr.Column(visible=False) as page_sop:
                    with gr.Column(elem_classes=["bento-card"]):
                        gr.HTML(_bento_head("Pencarian Panduan & Ketentuan", "Cari aturan komplain, asuransi, dan pengiriman resmi"))
                        with gr.Row(equal_height=False, elem_classes=["toolbar-inline"]):
                            rag_query = gr.Textbox(
                                label="Kata Kunci",
                                placeholder="Contoh: batas waktu komplain pesanan rusak atau keamanan kiriman...",
                                value="batas waktu pengajuan komplain pesanan rusak dan kewajiban keamanan kiriman",
                                lines=1,
                                scale=6,
                            )
                            rag_cat = gr.Dropdown(
                                label="Kategori",
                                choices=category_choices,
                                value="SEMUA",
                                scale=3,
                            )
                            rag_topk = gr.Dropdown(
                                label="Jumlah",
                                choices=[2, 4, 6, 8],
                                value=4,
                                scale=1,
                            )
                            rag_btn = gr.Button(
                                "",
                                elem_classes=["ico-action-dark", "ico-search-go"],
                                scale=0,
                                min_width=40,
                            )

                    with gr.Column(elem_classes=["bento-card"]):
                        gr.HTML(_bento_head("Dokumen Ditemukan"))
                        rag_output_html = gr.HTML(render_grounded_sources_html([]))

                    rag_btn.click(
                        fn=run_interactive_rag_sim,
                        inputs=[rag_query, rag_cat, rag_topk],
                        outputs=[rag_output_html],
                    )
                    rag_query.submit(
                        fn=run_interactive_rag_sim,
                        inputs=[rag_query, rag_cat, rag_topk],
                        outputs=[rag_output_html],
                    )

        # Wiring Navigasi Sidebar Kiri + Tombol Pintas Asisten + Sinkronisasi Telemetri Live
        nav_live_outputs = [
            topbar_html,
            cta_col,
            page_overview,
            page_assistant,
            page_fleet,
            page_route,
            page_sop,
            nav_overview_btn,
            nav_assistant_btn,
            nav_fleet_btn,
            nav_route_btn,
            nav_sop_btn,
            active_page_state,
            overview_state,
            chat_header_html,
            settings_status_html,
        ]
        for page_key, nav_btn in zip(
            PAGE_KEYS,
            [nav_overview_btn, nav_assistant_btn, nav_fleet_btn, nav_route_btn, nav_sop_btn],
        ):
            nav_btn.click(
                fn=lambda mode, pk=page_key: switch_page_live(pk, mode),
                inputs=[mode_selector],
                outputs=nav_live_outputs,
            )

        open_assistant_cta.click(
            fn=lambda mode: switch_page_live("assistant", mode),
            inputs=[mode_selector],
            outputs=nav_live_outputs,
        )

        # Sinkronisasi real-time: tombol Segarkan dan Timer berkala 20 detik
        live_sync_outputs = [overview_state, topbar_html, chat_header_html, settings_status_html]
        refresh_bento_btn.click(
            fn=lambda pg, mode: sync_live_telemetry(pg, mode, force_network_check=True),
            inputs=[active_page_state, mode_selector],
            outputs=live_sync_outputs,
        )
        refresh_ops_btn.click(
            fn=lambda pg, mode: sync_live_telemetry(pg, mode, force_network_check=True),
            inputs=[active_page_state, mode_selector],
            outputs=live_sync_outputs,
        )
        refresh_fleet_btn.click(
            fn=lambda pg, mode: sync_live_telemetry(pg, mode, force_network_check=True),
            inputs=[active_page_state, mode_selector],
            outputs=live_sync_outputs,
        )
        live_sync_timer.tick(
            fn=lambda pg, mode: sync_live_telemetry(pg, mode, force_network_check=True),
            inputs=[active_page_state, mode_selector],
            outputs=live_sync_outputs,
        )

    # Pasang theme/css/head pada instance Blocks agar mode hot-reload (`gradio app.py`) ikut memperbarui CSS secara otomatis
    demo.theme = APP_THEME
    demo.css = CUSTOM_CSS
    demo.head = FORCE_LIGHT_HEAD
    return demo


def main() -> None:
    """Entry point peluncuran lokal dashboard web Gradio."""
    import tempfile

    export_dir = Path(tempfile.gettempdir()) / "certan01_exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    app = globals().get("demo") or create_dashboard()
    port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    favicon_file = _ROOT / "assets" / "pardalani_logo.svg"
    app.launch(
        server_name="127.0.0.1",
        server_port=port,
        theme=APP_THEME,
        css=CUSTOM_CSS,
        head=FORCE_LIGHT_HEAD,
        favicon_path=str(favicon_file) if favicon_file.exists() else None,
        allowed_paths=[str(export_dir)],
        show_error=True,
    )


if os.getenv("GRADIO_WATCH_DIRS"):
    demo = create_dashboard()


if __name__ == "__main__":
    main()
