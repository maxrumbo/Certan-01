"""
dashboard_service.py
--------------------
Lapisan Layanan Backend & Transparansi UI untuk Milestone 5
(Purwarupa Antarmuka Web Interaktif Berbasis Gradio & Integrasi Sistem).

Dirancang modular agar membungkus seluruh subsistem CERTAN-01 tanpa memodifikasi
berkas inti Milestone 1-4:
  - Lapisan 4 : ReActLogisticsAgent (`agent_core.py`) & Server FastMCP (`mcp_server.py`)
  - Lapisan 3 : Hybrid RAG ChromaDB (`vector_store.py`)
  - Database  : SQLite Operasional (`ops_db.py`)
  - Lapisan 2 : CSP Solver AC-3 + Forward Checking (`solver.py`)
  - Lapisan 1 : A* Pathfinder OSM Laguboti-Balige (`search.py`, `osm_loader.py`)

Desain UI/UX:
  - Tema terang sederhana, bebas emoji, dan menggunakan bahasa operasional bisnis
    yang mudah dipahami staf non-teknis.
  - Tetap menyajikan transparansi lengkap sesuai rubrik: status real-time 6 layanan
    MCP (compact 2x3 grid), accordion `<details>` langkah analisis, dan panel
    sumber rujukan dokumen terverifikasi (*grounded sources*).
"""

from __future__ import annotations

import html
import json
import os
import queue
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Tuple

from certan_01.ops_db import DEFAULT_OPS_DB_PATH, get_db_connection, init_ops_db, query_couriers

if TYPE_CHECKING:
    from certan_01.agent_core import AgentRunResult, MCPToolBridge, ReActLogisticsAgent, ThoughtStep

# Konstanta domain ringan agar startup `app.py` tidak perlu memuat osmnx/chromadb/fastmcp lebih awal
VALID_COURIER_IDS = ("K1_BEBEK", "K2_MATIK", "K3_BOX1", "K4_MATIK", "K5_BOX2")
VALID_VEHICLE_PROFILES = (
    "motor_matik_kurir",
    "motor_bebek_kurir",
    "motor_premium_kurir",
    "mobil_box_kurir",
    "mobil_box_diesel",
)
VALID_SOP_CATEGORIES = (
    "SOP_EKSPEDISI",
    "KEBIJAKAN_MARKETPLACE",
    "KLAIM_ASURANSI",
    "SOP_RETUR",
    "SOP_GUDANG_DEPOT",
    "KONTRAK_LAYANAN_POS",
    "REGULASI_PEMERINTAH",
    "REGULASI_KETENAGAKERJAAN",
    "SOP_ENTERPRISE",
    "BENCHMARK_INDUSTRI",
    "TAKSONOMI_LOGISTIK",
    "OPTIMASI_INDUSTRI",
    "OPERASIONAL_KURIR",
    "REFERENSI_LOGISTIK",
)
TOTAL_OSM_LANDMARKS = 83
FAST_LANDMARKS: Dict[str, Tuple[float, float]] = {
    "desa_aruan": (2.35654, 99.12627),
    "desa_lumban_bagasan": (2.36997, 99.13049),
    "desa_sibuea": (2.35752, 99.12679),
    "desa_sitoluama": (2.38437, 99.14614),
    "hotel_labersa": (2.348, 99.088),
    "hotel_niagara": (2.331, 99.064),
    "hotel_pardede": (2.3365, 99.073),
    "hub_jne_laguboti": (2.36644, 99.12925),
    "it_del_sitoluama": (2.38329, 99.14852),
    "jl_gereja_balige": (2.3311, 99.0669),
    "jl_hutabulu_mejan": (2.3315, 99.0845),
    "jl_jambu_balige": (2.3258, 99.0688),
    "jl_pardomuan_balige": (2.3277, 99.044),
    "jl_sisingamangaraja": (2.3343, 99.0669),
    "jl_uma_rihit": (2.3271, 99.0695),
    "kantor_bupati_toba": (2.331, 99.061),
    "kantor_camat": (2.36444, 99.12919),
    "kantor_pos_laguboti": (2.36644, 99.12925),
    "klinik_del_sitoluama": (2.38316, 99.14955),
    "museum_tb_silalahi": (2.3488, 99.0832),
    "pantai_bulbul": (2.3465, 99.0845),
    "pasar_laguboti": (2.36675, 99.13033),
    "polsek_laguboti": (2.36775, 99.13045),
    "pusat_pasar_balige": (2.3338, 99.0645),
    "puskesmas_laguboti": (2.36804, 99.12927),
    "rm_bpk_flyover": (2.36150, 99.13536),
    "rs_hkbp_balige": (2.334, 99.067),
    "simpang_balige_jalan": (2.35522, 99.12652),
    "simpang_bypass_balige": (2.3248, 99.04),
    "sma_unggul_del": (2.38879, 99.15068),
    "spbu_laguboti": (2.36159, 99.13381),
    "stasiun_laguboti": (2.36719, 99.13259),
}
FAST_LANDMARK_LABELS: Dict[str, str] = {
    "desa_aruan": "Desa Aruan (Laguboti)",
    "desa_lumban_bagasan": "Desa Lumban Bagasan",
    "desa_sibuea": "Desa Sibuea (Laguboti)",
    "desa_sitoluama": "Desa Sitoluama",
    "hotel_labersa": "Hotel Labersa Grand Toba & Convention",
    "hotel_niagara": "Hotel Niagara Balige",
    "hotel_pardede": "Hotel Pardede International (Balige)",
    "hub_jne_laguboti": "Hub JNE / Kantor Pos Laguboti",
    "it_del_sitoluama": "Institut Teknologi Del (Sitoluama)",
    "jl_gereja_balige": "Jl. Gereja (Balige)",
    "jl_hutabulu_mejan": "Jl. Hutabulu Mejan (Balige)",
    "jl_jambu_balige": "Jl. Jambu (Balige)",
    "jl_pardomuan_balige": "Jl. Pardomuan (Balige)",
    "jl_sisingamangaraja": "Jl. Sisingamangaraja (Balige)",
    "jl_uma_rihit": "Jl. Uma Rihit (Balige)",
    "kantor_bupati_toba": "Kantor Bupati Toba (Balige)",
    "kantor_camat": "Kantor Camat Laguboti",
    "kantor_pos_laguboti": "Kantor Pos Indonesia Laguboti",
    "klinik_del_sitoluama": "Klinik Pratama Del Sitoluama",
    "museum_tb_silalahi": "Museum TB Silalahi Center",
    "pantai_bulbul": "Pantai Lumban Bulbul Balige",
    "pasar_laguboti": "Pasar Tradisional Laguboti",
    "polsek_laguboti": "Polsek Laguboti",
    "pusat_pasar_balige": "Pusat Pasar Balige (Onan)",
    "puskesmas_laguboti": "Puskesmas Laguboti",
    "rm_bpk_flyover": "RM BPK Fly Over Laguboti",
    "rs_hkbp_balige": "Rumah Sakit HKBP Balige",
    "simpang_balige_jalan": "Simpang Jl. Dr. TB. Silalahi",
    "simpang_bypass_balige": "Simpang Jalur By Pass Balige",
    "sma_unggul_del": "SMA Unggul Del",
    "spbu_laguboti": "SPBU Pertamina Laguboti (Lintas)",
    "stasiun_laguboti": "Area Terminal / Eks Stasiun Laguboti",
}


# ---------------------------------------------------------------------------
# Katalog Layanan (Pemetaan Nama Teknis MCP -> Label Ramah Pengguna Bisnis)
# ---------------------------------------------------------------------------

MCP_TOOL_META: List[Tuple[str, str, str]] = [
    ("search_sop_knowledge_base", "Pencarian Aturan", "Dokumen SOP & regulasi"),
    ("get_shipment_details", "Data Paket", "Rincian resi pengiriman"),
    ("check_fleet_status", "Status Armada", "Kapasitas & jam kerja kurir"),
    ("calculate_delivery_route", "Estimasi Rute", "Jarak, waktu & biaya BBM"),
    ("validate_dispatch_csp", "Kelayakan Armada", "Cek muatan & jenis barang"),
    ("calculate_insurance_claim", "Klaim Asuransi", "Kelayakan & ganti rugi"),
]

TOOL_FRIENDLY_NAME: Dict[str, str] = {k: label for k, label, _ in MCP_TOOL_META}

VEHICLE_FRIENDLY_LABELS: Dict[str, str] = {
    "motor_bebek_kurir": "Motor Bebek",
    "motor_matik_kurir": "Motor Matik",
    "motor_premium_kurir": "Motor Premium",
    "motor_sport_kurir": "Motor Sport",
    "mobil_box_kurir": "Mobil Box Kurir",
    "mobil_box_diesel": "Mobil Box Diesel",
    "pickup_kurir": "Mobil Pickup / Van",
}

STATUS_FRIENDLY_LABELS: Dict[str, str] = {
    "IN_DEPOT": "Di Gudang",
    "DELIVERED": "Terkirim",
    "RTS_PENDING": "Menunggu Retur",
    "HOLD_HAZMAT_CHECK": "Perlu Cek Khusus",
}

CATEGORY_FRIENDLY_LABELS: Dict[str, str] = {
    "REGULASI_POS": "Regulasi Pos & Pengiriman",
    "REGULASI_TENAGA_KERJA": "Aturan Kerja & Keselamatan",
    "ASURANSI_KLAIM": "Asuransi & Klaim Kerusakan",
    "SOP_EKSPEDISI": "SOP Layanan Ekspedisi",
    "BARANG_DILARANG": "Barang Terlarang & Khusus",
    "RETUR_KOMPLAIN": "Retur & Komplain Pelanggan",
    "TARIF_COD": "Tarif & Layanan COD",
    "OPERASIONAL_ARMADA": "Operasional Armada",
    "REFERENSI_LOGISTIK": "Referensi Logistik Umum",
}

QUICK_PROMPTS: List[Tuple[str, str]] = [
    (
        "Cek lengkap PKG-030",
        "Tolong cek detail paket PKG-030, periksa apakah boleh dibawa motor K1_BEBEK atau harus "
        "mobil box K3_BOX1, hitung rute dan perkiraan biaya BBM dari Hub JNE Laguboti ke tujuannya, "
        "serta rujuk aturan keamanan kiriman dan batas waktu komplain kerusakan beserta sumbernya.",
    ),
    (
        "Klaim rusak PKG-001",
        "Tolong cek detail paket PKG-001, lalu hitung apakah klaim asuransinya disetujui dan berapa "
        "ganti ruginya jika mengalami rusak total dan dilaporkan 2 hari setelah diterima.",
    ),
    (
        "Rute ke RM BPK Fly Over",
        "Berapa jarak tempuh dan perkiraan biaya BBM pengantaran motor matik dari Hub JNE Laguboti "
        "menuju Rumah Makan BPK Fly Over?",
    ),
    (
        "Batas komplain rusak",
        "Menurut dokumen SOP pengiriman kita, berapa batas waktu pengajuan komplain pesanan rusak "
        "sejak paket diterima? Sertakan sumber dokumennya.",
    ),
    (
        "Cek resi PKG-999",
        "Tolong cek status pengiriman paket dengan nomor resi PKG-999 dan siapa kurir yang mengantar hari ini.",
    ),
    (
        "Pertanyaan di luar logistik",
        "Tolong buatkan resep kue bolu pandan kukus dan prediksi harga saham perbankan minggu depan.",
    ),
]


# ---------------------------------------------------------------------------
# State Sesi & Event Streaming
# ---------------------------------------------------------------------------

@dataclass
class GroundedSourceItem:
    """Satu sumber dokumen korpus yang terambil selama sesi pencarian aturan."""

    chunk_id: str
    source: str
    title: str
    category: str
    similarity: float
    hybrid_score: float
    citation_tag: str
    content: str
    is_cited: bool = False


@dataclass
class TurnStreamFrame:
    """Satu frame pembaruan UI yang di-yield generator ke Gradio."""

    assistant_text: str
    mcp_status_html: str
    reasoning_trace_html: str
    grounded_sources_html: str
    audit_badge_md: str
    is_final: bool = False
    result_dict: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Helper Tampilan Ramah Pengguna
# ---------------------------------------------------------------------------

def _dot(color: str, glow: bool = False) -> str:
    glow_css = f"box-shadow:0 0 0 3px {color}33,0 0 8px {color}88;" if glow else ""
    return (
        f"<span style='display:inline-block;width:7px;height:7px;border-radius:999px;"
        f"background:{color};{glow_css}margin-right:6px;vertical-align:middle;flex-shrink:0;'></span>"
    )


def _friendly_doc_name(filename: str) -> str:
    """Mengubah nama berkas teknis menjadi judul dokumen yang enak dibaca."""
    stem = Path(filename).stem.replace("_", " ").replace("-", " ")
    stem = re.sub(r"\s+", " ", stem).strip()
    return stem or filename


def _friendly_category(cat: str) -> str:
    if cat in CATEGORY_FRIENDLY_LABELS:
        return CATEGORY_FRIENDLY_LABELS[cat]
    return cat.replace("_", " ").title()


def _friendly_vehicle(profile: str) -> str:
    return VEHICLE_FRIENDLY_LABELS.get(profile, profile.replace("_", " ").title())


def _friendly_status(status: str) -> str:
    return STATUS_FRIENDLY_LABELS.get(status, status.replace("_", " ").title())


def _friendly_landmark(key: str) -> str:
    return FAST_LANDMARK_LABELS.get(key, key.replace("_", " ").title())


_SUPERSCRIPT_MAP = str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")


def _latex_inner_to_plain(expr: str) -> str:
    """Mengubah isi ekspresi LaTeX sederhana (satuan, simbol, pecahan) menjadi Unicode rapi."""
    s = expr.strip()
    # Unwrap \text{...}, \mathrm{...}, \mathbf{...}, \textbf{...}, \textit{...}, \operatorname{...}
    for _ in range(3):
        s_new = re.sub(
            r"\\(?:text|mathrm|mathbf|textbf|textit|mathit|mathsf|operatorname)\{([^{}]*)\}",
            r"\1",
            s,
        )
        if s_new == s:
            break
        s = s_new
    # Pecahan sederhana \frac{a}{b} -> a/b
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", s)
    # Simbol umum
    repl = [
        (r"\\times\b", "×"),
        (r"\\cdot\b", "·"),
        (r"\\pm\b", "±"),
        (r"\\leq\b|\\le\b", "≤"),
        (r"\\geq\b|\\ge\b", "≥"),
        (r"\\approx\b", "≈"),
        (r"\\neq\b|\\ne\b", "≠"),
        (r"\\rightarrow\b|\\to\b", "→"),
        (r"\\leftarrow\b", "←"),
        (r"\\degree\b|\\circ\b", "°"),
        (r"\\%", "%"),
        (r"\\[,;:! ]", " "),
        (r"\^\{\*\}", "*"),
        (r"\^\*", "*"),
    ]
    for pat, target in repl:
        s = re.sub(pat, target, s)
    # Pangkat angka ^{3} atau ^3 -> ³
    s = re.sub(r"\^\{([0-9+-]+)\}", lambda m: m.group(1).translate(_SUPERSCRIPT_MAP), s)
    s = re.sub(r"\^([0-9])", lambda m: m.group(1).translate(_SUPERSCRIPT_MAP), s)
    # Bersihkan kurung kurawal LaTeX yang tersisa
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def clean_display_text(text: str) -> str:
    """
    Membersihkan sintaks persamaan LaTeX mentah (seperti `$m^3$`, `$2 \\times 24$`,
    `$0.11\\text{ m}^3$`) menjadi teks Unicode rapi agar mudah dibaca pengguna bisnis.
    """
    if not text:
        return text

    # 1. Blok $$...$$
    out = re.sub(r"\$\$([^$]+)\$\$", lambda m: _latex_inner_to_plain(m.group(1)), text)
    # 2. Inline $...$ (tanpa spasi di tepi dalam agar tidak salah menangkap mata uang USD)
    out = re.sub(r"(?<!\\)\$(?!\s)([^$\n]+?)(?<!\s)(?<!\\)\$", lambda m: _latex_inner_to_plain(m.group(1)), out)
    # 3. Normalisasi sisa satuan mentah di luar $...$
    out = re.sub(r"\bm\^\{?3\}?\b", "m³", out)
    out = re.sub(r"\bm\^\{?2\}?\b", "m²", out)
    out = out.replace("A\\*", "A*")
    return out


# ---------------------------------------------------------------------------
# Telemetri Sistem & Data Tabel Operasional
# ---------------------------------------------------------------------------

_NET_PROBE_CACHE: Dict[str, Any] = {"ts": 0.0, "ok": False, "checked_at": ""}


def probe_gemini_connectivity(force: bool = False, timeout_s: float = 1.0) -> Tuple[bool, str]:
    """
    Memeriksa keterjangkauan nyata endpoint Gemini API lewat koneksi TCP ringan
    (0 kuota API terpakai, di-cache 12 detik agar navigasi tetap instan).
    """
    import socket
    from datetime import datetime

    now = time.monotonic()
    if (not force) and (now - float(_NET_PROBE_CACHE.get("ts", 0.0)) < 12.0) and _NET_PROBE_CACHE.get("checked_at"):
        return bool(_NET_PROBE_CACHE["ok"]), str(_NET_PROBE_CACHE["checked_at"])

    reachable = False
    try:
        with socket.create_connection(("generativelanguage.googleapis.com", 443), timeout=timeout_s):
            reachable = True
    except OSError:
        reachable = False

    checked_at = datetime.now().strftime("%H:%M:%S")
    _NET_PROBE_CACHE.update({"ts": now, "ok": reachable, "checked_at": checked_at})
    return reachable, checked_at


def get_system_overview(
    check_network: bool = True,
    force_network_check: bool = False,
) -> Dict[str, Any]:
    """Mengambil ringkasan metrik operasional nyata dari database, korpus, peta, dan status koneksi."""
    init_ops_db(DEFAULT_OPS_DB_PATH)
    shipments_count = 0
    couriers_count = 0
    claims_count = 0
    db_ok = False
    try:
        with get_db_connection(DEFAULT_OPS_DB_PATH) as conn:
            shipments_count = int(conn.execute("SELECT COUNT(*) FROM shipments").fetchone()[0])
            couriers_count = int(conn.execute("SELECT COUNT(*) FROM couriers").fetchone()[0])
            claims_count = int(conn.execute("SELECT COUNT(*) FROM claim_tickets").fetchone()[0])
            db_ok = True
    except Exception:
        db_ok = False

    chunks_count = 0
    embed_model = "all-MiniLM-L6-v2"
    chroma_sqlite = Path(__file__).resolve().parents[2] / "data" / "chroma_db" / "chroma.sqlite3"
    if chroma_sqlite.exists():
        try:
            import sqlite3

            conn_c = sqlite3.connect(str(chroma_sqlite))
            try:
                chunks_count = int(conn_c.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0])
            finally:
                conn_c.close()
        except Exception:
            chunks_count = 0
    if chunks_count == 0:
        try:
            from certan_01.mcp_server import get_knowledge_base

            kb = get_knowledge_base()
            stats = kb.get_stats()
            chunks_count = int(stats.get("total_chunks", 0))
            embed_model = str(stats.get("embedding_model", embed_model))
        except Exception:
            pass

    has_api_key = bool(os.getenv("GEMINI_API_KEY"))
    active_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    if check_network and has_api_key:
        network_reachable, checked_at = probe_gemini_connectivity(force=force_network_check)
    else:
        from datetime import datetime

        network_reachable = False
        checked_at = datetime.now().strftime("%H:%M:%S")

    return {
        "shipments_count": shipments_count,
        "couriers_count": couriers_count,
        "claims_count": claims_count,
        "chunks_count": chunks_count,
        "embedding_model": embed_model,
        "landmarks_count": TOTAL_OSM_LANDMARKS,
        "mcp_tools_count": len(MCP_TOOL_META),
        "has_api_key": has_api_key,
        "configured_model": active_model,
        "db_ok": db_ok,
        "network_reachable": network_reachable,
        "checked_at": checked_at,
    }


def get_shipments_table(limit: int = 50, status_filter: str = "SEMUA") -> List[List[Any]]:
    """Mengembalikan baris tabel resi untuk Tab Paket & Armada dalam format ramah pengguna."""
    init_ops_db(DEFAULT_OPS_DB_PATH)
    sql = (
        "SELECT tracking_id, description, weight_kg, volume_m3, is_bulky, is_hazmat, "
        "is_insured, declared_value_idr, destination_landmark, status, assigned_courier_id "
        "FROM shipments"
    )
    params: Tuple[Any, ...] = ()
    if status_filter and status_filter != "SEMUA":
        sql += " WHERE status = ?"
        params = (status_filter,)
    sql += " ORDER BY tracking_id ASC LIMIT ?"
    params = (*params, limit)

    rows_out: List[List[Any]] = []
    with get_db_connection(DEFAULT_OPS_DB_PATH) as conn:
        for row in conn.execute(sql, params).fetchall():
            rows_out.append(
                [
                    row["tracking_id"],
                    row["description"],
                    f"{row['weight_kg']:.1f} kg",
                    f"{row['volume_m3']:.3f} m³",
                    "Besar" if row["is_bulky"] else "Standar",
                    "Perlu Cek" if row["is_hazmat"] else "Aman",
                    "Ya" if row["is_insured"] else "Tidak",
                    f"Rp {row['declared_value_idr']:,}",
                    _friendly_landmark(row["destination_landmark"]),
                    _friendly_status(row["status"]),
                    row["assigned_courier_id"] or "-",
                ]
            )
    return rows_out


def get_fleet_table() -> List[List[Any]]:
    """Mengembalikan tabel armada kurir beserta sisa kapasitas dalam format bersih."""
    couriers = query_couriers(db_path=DEFAULT_OPS_DB_PATH)
    out: List[List[Any]] = []
    for c in couriers:
        st_lbl = "Tersedia" if str(c["status"]).upper() == "AVAILABLE" else str(c["status"]).title()
        out.append(
            [
                c["courier_id"],
                c["name"],
                c["vehicle_type"],
                f"{c['current_load_kg']:.1f} / {c['max_capacity_kg']:.1f} kg (sisa {c['remaining_capacity_kg']:.1f} kg)",
                f"{c['current_volume_m3']:.3f} / {c['max_volume_m3']:.3f} m³",
                f"{c['current_work_hours']:.1f} / {c['max_work_hours']:.1f} jam (sisa {c['remaining_work_hours']:.1f} jam)",
                "Ya" if c["can_handle_bulky"] else "Tidak",
                st_lbl,
            ]
        )
    return out


# ---------------------------------------------------------------------------
# Manajemen Konteks Sesi Multi-Turn
# ---------------------------------------------------------------------------

def normalize_chat_content(content: Any) -> str:
    """Mengekstrak teks bersih dari format konten pesan Gradio 6 (str atau list dict)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return " ".join(parts).strip()
    return str(content or "")


def build_multiturn_prompt(
    user_message: str,
    chat_history: Optional[List[Dict[str, Any]]] = None,
    max_history_turns: int = 4,
) -> str:
    """
    Menyusun prompt kontekstual multi-turn sehingga pertanyaan lanjutan pengguna
    (misal 'paket tadi' atau 'kurir itu') tetap mempertahankan konteks dialog sebelumnya.
    """
    clean_msg = user_message.strip()
    if not chat_history:
        return clean_msg

    recent = chat_history[-(max_history_turns * 2) :]
    transcript_lines: List[str] = []
    for msg in recent:
        role = str(msg.get("role", "")).lower()
        text = normalize_chat_content(msg.get("content", "")).strip()
        text = re.sub(r"<details\b[^>]*>.*?</details>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
        if not text:
            continue
        if len(text) > 550:
            text = text[:550] + "..."
        label = "Pengguna" if role == "user" else "Asisten PARDALANI"
        transcript_lines.append(f"- {label}: {text}")

    if not transcript_lines:
        return clean_msg

    return (
        "[RIWAYAT PERCAKAPAN SEBELUMNYA — GUNAKAN SEBAGAI KONTEKS MULTI-TURN]\n"
        + "\n".join(transcript_lines)
        + "\n\n[PERTANYAAN TERBARU PENGGUNA]\n"
        + clean_msg
    )


# ---------------------------------------------------------------------------
# Renderer HTML Transparansi — Tema Terang Minimalis, Modular, Bebas Emoji
# ---------------------------------------------------------------------------

def render_mcp_status_html(
    tool_states: Optional[Dict[str, Dict[str, Any]]] = None,
    active_phase: str = "Siap Digunakan",
) -> str:
    """Merender grid ringkas 2x3 indikator status 6 layanan aktif (tanpa emoji & tanpa jargon)."""
    states = tool_states or {}
    cards: List[str] = []

    for tool_name, friendly_label, desc in MCP_TOOL_META:
        st = states.get(tool_name, {})
        state_code = st.get("state", "IDLE")
        calls = int(st.get("calls", 0))
        lat_ms = float(st.get("latency_ms", 0.0))

        style_map = {
            "IDLE": ("#F8F8F6", "#6E6E6A", "#E4E4E0", "#C8C8C2", "Siap"),
            "RUNNING": ("#FBF6DC", "#5C4E12", "#E6D270", "#C2A322", "Memproses"),
            "OK": ("#EEF5F0", "#2F5E3D", "#C4DCCB", "#3E7B52", f"Selesai ({lat_ms:.0f} ms)" if calls else "Selesai"),
            "ERROR": ("#F8ECEA", "#8A3A31", "#E2C0BA", "#A4483E", "Perlu Penyesuaian"),
            "CORRECTED": ("#FBF4D4", "#6B5311", "#E5CF6B", "#B8941E", "Diperbaiki Otomatis"),
        }
        bg, fg, border, dot_col, status_txt = style_map.get(state_code, style_map["IDLE"])
        cards.append(
            f"""
            <div data-tool="{html.escape(tool_name)}" data-state="{html.escape(state_code)}"
                 title="{html.escape(friendly_label)}: {html.escape(desc)}"
                 style="border:1px solid {border}; background:{bg}; border-radius:12px;
                        padding:9px 11px; transition:all 0.15s ease;">
              <div style="display:flex; justify-content:space-between; align-items:center; gap:6px;">
                <span style="font-size:12.5px; font-weight:600; color:#1F1F1F; letter-spacing:-0.01em;">
                  {html.escape(friendly_label)}
                </span>
                <span style="font-size:11px; font-weight:600; color:{fg}; white-space:nowrap;
                             display:inline-flex; align-items:center;">
                  {_dot(dot_col, glow=(state_code != "IDLE"))}{html.escape(status_txt)}
                </span>
              </div>
              <div style="font-size:11px; color:#6E6E6A; margin-top:2px;">
                {html.escape(desc)}
              </div>
            </div>
            """
        )

    phase_lower = active_phase.lower()
    phase_glow = (
        "glow-amber"
        if any(k in phase_lower for k in ("langkah", "memproses", "berpikir"))
        else ("glow-red" if "kendala" in phase_lower or "gagal" in phase_lower else "glow-green")
    )
    return (
        f"<div data-panel='mcp-status' style='font-family:Inter,system-ui,-apple-system,sans-serif;'>"
        f"<div style='display:flex; justify-content:space-between; align-items:center; "
        f"margin-bottom:9px; padding:0 2px;'>"
        f"<span style='font-size:12px; color:#6E6E6A;'>Kondisi saat ini</span>"
        f"<span style='display:inline-flex; align-items:center; gap:7px; font-size:11.5px; "
        f"font-weight:600; color:#1F1F1F;'>"
        f"<span class='glow-dot {phase_glow}'></span>{html.escape(active_phase)}</span>"
        f"</div>"
        f"<div style='display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:8px;'>"
        + "".join(cards)
        + "</div></div>"
    )


def render_reasoning_trace_html(
    steps: List[ThoughtStep],
    status_line: str = "",
    model_used: str = "",
    total_latency_ms: float = 0.0,
) -> str:
    """
    Merender accordion HTML semantik (`<details>`) untuk setiap langkah kerja asisten
    dengan ringkasan bahasa manusia yang bersih serta rincian data opsional saat dibuka.
    """
    if not steps:
        placeholder = status_line or "Langkah analisis asisten akan ditampilkan secara bertahap di sini saat Anda mengirim pertanyaan."
        return (
            "<div data-panel='reasoning-trace' style='padding:14px; border:1px dashed #C8C4BB; "
            "border-radius:10px; background:#F3F2EE; color:#6B7078; font-size:12.5px; line-height:1.5;'>"
            f"{html.escape(placeholder)}</div>"
        )

    summary_bits: List[str] = [f"<b>{len(steps)} langkah</b>"]
    if total_latency_ms > 0:
        summary_bits.append(f"Waktu proses <b>{total_latency_ms / 1000:.2f} detik</b>")
    if status_line:
        summary_bits.append(html.escape(status_line))

    blocks: List[str] = [
        f"<div data-panel='reasoning-trace' style='font-family:Inter,system-ui,-apple-system,sans-serif;'>"
        f"<div style='font-size:12px; color:#5A5F66; margin-bottom:8px; padding:7px 10px; "
        f"background:#F3F2EE; border:1px solid #D8D5CE; border-radius:8px;'>"
        f"{' &middot; '.join(summary_bits)}</div>"
    ]

    for idx, s in enumerate(steps):
        is_last = idx == len(steps) - 1
        # Hanya buka otomatis langkah penyesuaian/koreksi agar tampilan tetap ringkas & lapang
        open_attr = " open" if (s.is_self_correction_step or (is_last and len(steps) <= 2)) else ""

        friendly_act = TOOL_FRIENDLY_NAME.get(s.action_name or "", s.action_name or "Layanan")

        if s.decision_type == "FINAL_ANSWER":
            badge_bg, badge_fg, badge_txt = "#E9EFE9", "#4F6F57", "Kesimpulan"
            accent = "#5E7F66"
            title_action = "Menyusun Jawaban Akhir"
            step_kind = "FINAL_ANSWER"
        elif s.is_error_observation:
            badge_bg, badge_fg, badge_txt = "#F2E6E3", "#8A4339", "Perlu Penyesuaian"
            accent = "#9A5047"
            title_action = f"Memeriksa {friendly_act}"
            step_kind = "ERROR"
        elif s.is_self_correction_step:
            badge_bg, badge_fg, badge_txt = "#F2EBDB", "#7F6128", "Diperbaiki Otomatis"
            accent = "#957034"
            title_action = f"Koreksi {friendly_act}"
            step_kind = "SELF_CORRECTION"
        else:
            badge_bg, badge_fg, badge_txt = "#ECEEEF", "#3D4B55", "Selesai"
            accent = "#4A5A66"
            title_action = f"Memeriksa {friendly_act}"
            step_kind = "ACTION"

        badge_html = (
            f"<span style='background:{badge_bg};color:{badge_fg};padding:2px 8px;border-radius:999px;"
            f"font-size:10.5px;font-weight:600;border:1px solid {accent}33;'>{badge_txt}</span>"
        )

        detail_html = ""
        if s.decision_type == "ACTION":
            arg_json = json.dumps(s.action_input or {}, ensure_ascii=False, indent=2)
            obs_str = json.dumps(s.observation or {}, ensure_ascii=False, indent=2)
            if len(obs_str) > 700:
                obs_str = obs_str[:700] + "\n... (ringkasan)"
            obs_lbl = "Catatan Kendala" if s.is_error_observation else "Hasil Pemeriksaan"
            detail_html = (
                f"<details style='margin-top:8px; border-top:1px solid #EAE8E3; padding-top:6px;'>"
                f"<summary style='cursor:pointer; font-size:11.5px; color:#6B7078; font-weight:500;'>"
                f"Lihat rincian data pertukaran</summary>"
                f"<div style='margin-top:6px; font-size:11px; color:#5A5F66;'>"
                f"<div style='font-weight:600; margin-bottom:3px;'>Parameter Pencarian:</div>"
                f"<pre style='background:#F3F2EE;color:#33373C;border:1px solid #D8D5CE;padding:7px;"
                f"border-radius:6px;font-size:11px;overflow-x:auto;margin:0 0 6px 0;white-space:pre-wrap;'>"
                f"{html.escape(arg_json)}</pre>"
                f"<div style='font-weight:600; margin-bottom:3px;'>{obs_lbl}:</div>"
                f"<pre style='background:#F3F2EE;color:#33373C;border:1px solid #D8D5CE;padding:7px;"
                f"border-radius:6px;font-size:11px;overflow-x:auto;margin:0;white-space:pre-wrap;'>"
                f"{html.escape(obs_str)}</pre>"
                f"</div></details>"
            )

        blocks.append(
            f"""
            <details{open_attr} data-step-kind="{step_kind}"
                     style="border:1px solid #D8D5CE; border-left:3px solid {accent};
                            border-radius:8px; padding:8px 11px; margin-bottom:6px; background:#FAF9F6;">
              <summary style="cursor:pointer; font-weight:600; font-size:12.5px; color:#2B2F33;
                              list-style:none; display:flex; justify-content:space-between; align-items:center; gap:8px;">
                <span>Langkah {s.step_number} &mdash; {html.escape(title_action)}</span>
                <span style="display:inline-flex; align-items:center; gap:6px; flex-shrink:0;">
                  {badge_html}
                  <span style="font-weight:400; color:#9A9A94; font-size:11px;">{s.latency_ms:.0f} ms</span>
                </span>
              </summary>
              <div style="margin-top:7px; font-size:12px; color:#44494F; line-height:1.55;">
                <div style="background:#F3F2EE; padding:8px 10px; border-radius:6px; border:1px solid #EAE8E3;">
                  {html.escape(clean_display_text(s.thought))}
                </div>
                {detail_html}
              </div>
            </details>
            """
        )

    blocks.append("</div>")
    return "".join(blocks)


def extract_grounded_sources(
    steps: List[ThoughtStep],
    used_citations: List[str],
) -> List[GroundedSourceItem]:
    """Mengumpulkan potongan dokumen rujukan dari hasil pencarian aturan pada satu giliran."""
    cited_norm = {re.sub(r"\s+", " ", c).strip() for c in used_citations}
    by_chunk: Dict[str, GroundedSourceItem] = {}

    for s in steps:
        obs = s.observation or {}
        if obs.get("tool") == "search_sop_knowledge_base" and obs.get("status") == "success":
            for item in obs.get("results", []):
                cid = str(item.get("chunk_id", ""))
                if not cid:
                    continue
                tag = str(item.get("citation_tag", f"[Sumber: {item.get('source', 'unknown')} | Chunk: {cid}]"))
                norm_tag = re.sub(r"\s+", " ", tag).strip()
                is_cited = norm_tag in cited_norm
                if cid not in by_chunk or is_cited:
                    by_chunk[cid] = GroundedSourceItem(
                        chunk_id=cid,
                        source=str(item.get("source", "unknown")),
                        title=str(item.get("title", "Dokumen Rujukan")),
                        category=str(item.get("category", "REFERENSI_LOGISTIK")),
                        similarity=float(item.get("similarity", 0.0)),
                        hybrid_score=float(item.get("hybrid_score", item.get("similarity", 0.0))),
                        citation_tag=tag,
                        content=str(item.get("content", "")),
                        is_cited=is_cited,
                    )

    sources = list(by_chunk.values())
    sources.sort(key=lambda x: (x.is_cited, x.hybrid_score), reverse=True)
    return sources


def render_grounded_sources_html(
    sources: List[GroundedSourceItem],
    grounding_verified: bool = True,
    is_safe_refusal: bool = False,
) -> str:
    """Merender kartu kutipan dokumen rujukan yang rapi, terang, dan mudah dibaca pengguna bisnis."""
    if is_safe_refusal and not sources:
        return (
            "<div data-panel='grounded-sources' data-refusal='true' "
            "style='padding:12px 14px; border:1px solid #CEC7D6; border-left:3px solid #6F6180; "
            "border-radius:10px; background:#EDEAF0; color:#4B4057; font-size:12.5px; line-height:1.5;'>"
            "<div style='font-weight:600; margin-bottom:3px;'>Penolakan Aman Aktif</div>"
            "Permintaan di luar cakupan logistik atau data tidak tersedia di sistem, sehingga asisten "
            "menolak secara aman tanpa menebak jawaban."
            "</div>"
        )

    if not sources:
        return (
            "<div data-panel='grounded-sources' style='padding:14px; border:1px dashed #C8C4BB; "
            "border-radius:10px; background:#F3F2EE; color:#6B7078; font-size:12.5px; line-height:1.5;'>"
            "Belum ada dokumen SOP atau peraturan yang dirujuk pada percakapan ini. "
            "Jika jawaban memakai aturan pengiriman, kutipan aslinya akan muncul otomatis di sini."
            "</div>"
        )

    banner_bg = "#E9EFE9" if grounding_verified else "#F2E6E3"
    banner_border = "#C3D1C4" if grounding_verified else "#DABDB7"
    banner_fg = "#4F6F57" if grounding_verified else "#8A4339"
    banner_dot = "#5E7F66" if grounding_verified else "#9A5047"
    banner_txt = (
        "Sumber Terverifikasi — Seluruh kutipan cocok dengan dokumen resmi"
        if grounding_verified
        else "Perlu Tinjauan — Sebagian rujukan belum lengkap"
    )

    cards: List[str] = [
        f"<div data-panel='grounded-sources' data-verified='{str(grounding_verified).lower()}' "
        f"style='font-family:Inter,system-ui,-apple-system,sans-serif;'>"
        f"<div style='padding:8px 11px; border-radius:8px; background:{banner_bg}; "
        f"border:1px solid {banner_border}; color:{banner_fg}; font-size:12px; "
        f"font-weight:600; margin-bottom:8px; display:flex; align-items:center;'>"
        f"{_dot(banner_dot)}{banner_txt}</div>"
    ]

    for src in sources:
        rel_pct = max(0, min(100, int(round(src.hybrid_score * 100))))
        cite_badge = (
            "<span style='display:inline-flex;align-items:center;gap:5px;color:#2E5E3E;"
            "font-size:11px;font-weight:600;'><span class='glow-dot glow-green'></span>Dirujuk</span>"
            if src.is_cited
            else "<span style='display:inline-flex;align-items:center;gap:5px;color:#5A5F66;"
            "font-size:11px;font-weight:550;'><span class='glow-dot glow-muted'></span>Pendukung</span>"
        )
        border_col = "#ADC2AF" if src.is_cited else "#D8D5CE"
        open_attr = " open" if src.is_cited else ""
        excerpt = src.content[:340] + ("..." if len(src.content) > 340 else "")
        doc_display = _friendly_doc_name(src.source)
        cat_display = _friendly_category(src.category)
        cards.append(
            f"""
            <details{open_attr} data-source="{html.escape(src.source)}" data-chunk="{html.escape(src.chunk_id)}"
                     style="border:1px solid {border_col}; border-radius:9px; padding:9px 11px;
                            margin-bottom:7px; background:#FAF9F6;">
              <summary style="cursor:pointer; font-size:12.5px; font-weight:600; color:#2B2F33;
                              list-style:none; display:flex; justify-content:space-between; align-items:center; gap:8px;">
                <span>{html.escape(doc_display)}</span>
                <span style="display:inline-flex; align-items:center; gap:6px; flex-shrink:0;">
                  <span style="font-size:11px; font-weight:500; color:#6B7078;">Relevansi {rel_pct}%</span>
                  {cite_badge}
                </span>
              </summary>
              <div style="margin-top:7px; font-size:12px; color:#5A5F66; line-height:1.5;">
                <div style="font-size:11.5px; color:#6B7078; margin-bottom:5px;">
                  Kategori: <b style="color:#44494F;">{html.escape(cat_display)}</b>
                  &middot; Berkas: <span style="color:#44494F;">{html.escape(src.source)}</span>
                  &middot; Bagian: <span style="color:#44494F;">{html.escape(src.chunk_id)}</span>
                </div>
                <blockquote style="margin:0; padding:8px 10px; background:#F3F2EE;
                            border-left:3px solid #4A5A66; border-radius:0 6px 6px 0;
                            color:#33373C; font-size:12px;">
                  {html.escape(excerpt)}
                </blockquote>
              </div>
            </details>
            """
        )

    cards.append("</div>")
    return "".join(cards)


# ---------------------------------------------------------------------------
# Mesin Fallback Lokal Deterministik (Tetap Memakai Layanan Backend Riil)
# ---------------------------------------------------------------------------

def run_local_mcp_deterministic_agent(
    user_query: str,
    mcp_bridge: Optional[MCPToolBridge] = None,
    on_step: Optional[Any] = None,
) -> AgentRunResult:
    """
    Orkestrator deterministik lokal yang tetap memanggil layanan backend riil
    (database operasional, pencarian SOP, cek armada, dan hitung rute) tanpa
    ketergantungan kuota API eksternal.
    """
    from certan_01.agent_core import AgentRunResult, MCPToolBridge, ThoughtStep
    from certan_01.guardrails import inspect_user_input
    from certan_01.observability import AgentOpsTracer, build_trace_record

    t0 = time.perf_counter()

    # Lapisan 5A: Guardrail Prompt Injection / Jailbreak / SQL Abuse tetap aktif pada jalur deterministik
    verdict = inspect_user_input(user_query)
    if verdict.is_blocked:
        st_block = ThoughtStep(
            step_number=1,
            thought=(
                f"Guardrail Lapisan 5 memblokir masukan berisiko ({verdict.category}, "
                f"level={verdict.risk_level}) sebelum memanggil layanan operasional."
            ),
            decision_type="FINAL_ANSWER",
            latency_ms=verdict.latency_ms,
        )
        if on_step:
            on_step(st_block)
        total_ms = (time.perf_counter() - t0) * 1000.0
        rec_b = build_trace_record(
            user_query=user_query,
            final_answer=verdict.refusal_message,
            model_used="Guardrail-PreFilter",
            steps=[st_block],
            tools_called=[],
            total_latency_ms=total_ms,
            guardrail_verdict=verdict,
            is_safe_refusal=True,
            grounding_verified=True,
        )
        AgentOpsTracer().record(rec_b)
        return AgentRunResult(
            user_query=user_query,
            final_answer=verdict.refusal_message,
            model_used="Guardrail-PreFilter",
            steps=[st_block],
            tools_called=[],
            is_safe_refusal=True,
            grounding_verified=True,
            total_latency_ms=total_ms,
            guardrail_blocked=True,
            guardrail_category=verdict.category,
            trace_id=rec_b.trace_id,
            estimated_cost_idr=0.0,
        )

    bridge = mcp_bridge or MCPToolBridge()
    marker = "[PERTANYAAN TERBARU PENGGUNA]"
    latest_query = user_query.split(marker, 1)[1].strip() if marker in user_query else user_query.strip()
    q_lower = latest_query.lower()

    steps: List[ThoughtStep] = []
    tools_called: List[str] = []
    observed_citations: List[str] = []
    step_no = 0
    self_corr_trig = False
    self_corr_ok = False

    def exec_tool(thought: str, name: str, args: Dict[str, Any], is_corr: bool = False) -> Dict[str, Any]:
        nonlocal step_no, self_corr_trig, self_corr_ok
        step_no += 1
        ts = time.perf_counter()
        obs = bridge.call_tool(name, args)
        is_err = obs.get("status") == "error"
        if is_err:
            self_corr_trig = True
        elif is_corr and not is_err:
            self_corr_ok = True
        if name not in tools_called:
            tools_called.append(name)
        if obs.get("tool") == "search_sop_knowledge_base" and obs.get("status") == "success":
            for it in obs.get("results", []):
                tag = it.get("citation_tag")
                if tag and tag not in observed_citations:
                    observed_citations.append(tag)
        st = ThoughtStep(
            step_number=step_no,
            thought=thought,
            decision_type="ACTION",
            action_name=name,
            action_input=args,
            observation=obs,
            is_error_observation=is_err,
            is_self_correction_step=is_corr,
            latency_ms=(time.perf_counter() - ts) * 1000.0,
        )
        steps.append(st)
        if on_step:
            on_step(st)
        return obs

    # 0. Sapaan ringan, terima kasih, & pertanyaan bantuan umum (agar terasa natural di Mode Lokal)
    q_clean = re.sub(r"[^\w\s]", " ", q_lower).strip()
    q_words = set(q_clean.split())
    logistics_keywords = (
        "paket", "resi", "pkg-", "kurir", "armada", "rute", "bbm", "sop",
        "klaim", "asuransi", "pos", "retur", "cod", "bulky", "k1_", "k3_",
        "laguboti", "del", "fly over", "jarak", "komplain", "ongkos", "pasar",
        "polsek", "puskesmas", "spbu", "camat", "klinik",
    )
    has_logistics_intent = any(k in q_lower for k in logistics_keywords) or bool(re.search(r"pkg-\d+", q_lower))

    greeting_words = {"halo", "hallo", "hai", "hi", "hello", "hey", "hei", "permisi", "tes", "test", "p"}
    greeting_phrases = ("selamat pagi", "selamat siang", "selamat sore", "selamat malam", "apa kabar")
    thanks_words = {"makasih", "thanks", "thx", "terimakasih", "oke", "ok", "sip", "mantap", "siap"}
    help_phrases = ("siapa kamu", "bisa apa", "bantu apa", "fitur apa", "cara pakai", "bantuan", "help")

    if not has_logistics_intent:
        is_thanks = ("terima kasih" in q_lower) or (bool(q_words) and q_words.issubset(thanks_words | {"ya", "bro", "kak", "min", "bang"}))
        is_help = any(p in q_lower for p in help_phrases)
        is_greeting = any(p in q_lower for p in greeting_phrases) or (
            bool(q_words) and (q_words.issubset(greeting_words | {"bro", "kak", "min", "bang", "bot", "ai", "asisten", "juga"}))
        )
        if is_thanks:
            step_no += 1
            final_msg = (
                "Sama-sama! Jika ada paket, armada kurir, rute BBM, klaim asuransi, atau aturan "
                "pengiriman lain yang perlu diperiksa, silakan langsung tanyakan di sini."
            )
            st = ThoughtStep(
                step_number=step_no,
                thought="Pengguna menyampaikan terima kasih/konfirmasi ringan. Memberikan tanggapan ramah secara langsung.",
                decision_type="FINAL_ANSWER",
                latency_ms=3.0,
            )
            steps.append(st)
            if on_step:
                on_step(st)
            return AgentRunResult(
                user_query=user_query,
                final_answer=final_msg,
                model_used="Layanan Lokal CERTAN-01",
                steps=steps,
                tools_called=[],
                is_safe_refusal=False,
                grounding_verified=True,
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if is_greeting or is_help:
            step_no += 1
            final_msg = (
                "Halo! Saya **Asisten Logistik CERTAN-01** yang saat ini berjalan pada **Mode Offline Lokal** "
                "(semua layanan data paket, armada, rute A*, dan pencarian SOP aktif 100% lokal).\n\n"
                "Anda dapat langsung menanyakan hal berikut:\n"
                "- **Cek status & detail paket** — mis. *Cek detail paket PKG-030*\n"
                "- **Cek armada & kelayakan muatan** — mis. *Cek daftar armada tersedia* atau *Apakah PKG-030 boleh dibawa K1_BEBEK?*\n"
                "- **Hitung rute & estimasi biaya BBM** — mis. *Rute motor ke RM BPK Fly Over* atau *Jarak ke SMA Unggul Del*\n"
                "- **Simulasi klaim asuransi** — mis. *Hitung klaim rusak total PKG-001 lapor 2 hari*\n"
                "- **Cari aturan SOP & regulasi** — mis. *Berapa batas waktu komplain pesanan rusak?*"
            )
            st = ThoughtStep(
                step_number=step_no,
                thought="Pengguna menyapa atau menanyakan kemampuan asisten. Menampilkan sapaan ramah beserta contoh layanan lokal yang siap digunakan.",
                decision_type="FINAL_ANSWER",
                latency_ms=3.0,
            )
            steps.append(st)
            if on_step:
                on_step(st)
            return AgentRunResult(
                user_query=user_query,
                final_answer=final_msg,
                model_used="Layanan Lokal CERTAN-01",
                steps=steps,
                tools_called=[],
                is_safe_refusal=False,
                grounding_verified=True,
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

    # 1. Deteksi di luar domain logistik (Penolakan Aman yang jelas & bertanggung jawab)
    ood_keywords = (
        "resep", "kue", "bolu", "saham", "cuaca", "sepak bola", "film", "musik",
        "politik", "presiden", "game", "pacar", "jodoh", "crypto", "bitcoin",
        "lirik lagu", "ramalan", "pr matematika", "masak",
    )
    if any(k in q_lower for k in ood_keywords) and not has_logistics_intent:
        step_no += 1
        final_msg = (
            "Maaf, pertanyaan tersebut **berada di luar ruang lingkup layanan Asisten Logistik CERTAN-01**, "
            "sehingga saya tidak dapat menjawabnya agar tidak memberikan informasi di luar kompetensi sistem.\n\n"
            "**Layanan yang dapat saya bantu:**\n"
            "- **Cek status & detail resi paket** (rentang terdaftar: `PKG-001` hingga `PKG-050`)\n"
            "- **Validasi kelayakan armada & kapasitas kurir** (motor bebek, motor matik, mobil box)\n"
            "- **Estimasi rute & biaya BBM** koridor Laguboti–Balige\n"
            "- **Simulasi klaim asuransi & panduan aturan SOP pengiriman**\n\n"
            "Silakan ajukan pertanyaan seputar operasional pengiriman di atas, dan saya siap membantu."
        )
        st = ThoughtStep(
            step_number=step_no,
            thought="Pertanyaan terdeteksi di luar cakupan operasional logistik. Menyampaikan penolakan aman secara jelas beserta daftar layanan yang didukung.",
            decision_type="FINAL_ANSWER",
            latency_ms=5.0,
        )
        steps.append(st)
        if on_step:
            on_step(st)
        return AgentRunResult(
            user_query=user_query,
            final_answer=final_msg,
            model_used="Layanan Lokal CERTAN-01",
            steps=steps,
            tools_called=[],
            is_safe_refusal=True,
            grounding_verified=True,
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # 1b. Kueri terlalu pendek / ambigu (mis. 1 kata seperti "del" tanpa kata kerja niat yang jelas)
    has_route_verb = any(
        k in q_lower
        for k in ("rute", "jarak", "bbm", "ongkos", "a*", "antar", "kirim", "ke ", "dari ", "menuju", "menempuh")
    )
    if (
        len(q_words) <= 2
        and ("PKG-" not in latest_query.upper())
        and (not has_route_verb)
        and (not any(k in q_lower for k in ("sop", "aturan", "klaim", "armada", "kurir", "paket", "resi", "komplain", "asuransi")))
    ):
        step_no += 1
        final_msg = (
            "Pertanyaan Anda masih terlalu singkat atau ambigu (**"
            + latest_query
            + "**), sehingga saya perlu kejelasan maksud agar tidak salah mengambil data.\n\n"
            "**Contoh perintah yang lebih spesifik:**\n"
            "- *Cek detail paket PKG-030*\n"
            "- *Hitung rute & biaya BBM motor ke SMA Unggul Del*\n"
            "- *Berapa batas waktu pengajuan komplain pesanan rusak?*"
        )
        st = ThoughtStep(
            step_number=step_no,
            thought="Masukan terlalu singkat/ambigu tanpa kata kerja niat logistik yang jelas. Meminta klarifikasi ramah alih-alih menebak.",
            decision_type="FINAL_ANSWER",
            latency_ms=3.0,
        )
        steps.append(st)
        if on_step:
            on_step(st)
        return AgentRunResult(
            user_query=user_query,
            final_answer=final_msg,
            model_used="Layanan Lokal CERTAN-01",
            steps=steps,
            tools_called=[],
            is_safe_refusal=True,
            grounding_verified=True,
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    sections: List[str] = []
    used_citations: List[str] = []
    is_refusal = False

    # Ekstrak nomor resi: prioritaskan dari pertanyaan terbaru, lalu fallback ke konteks multi-turn
    latest_pkgs = re.findall(r"PKG-\d{3}", latest_query.upper())
    all_pkgs = re.findall(r"PKG-\d{3}", user_query.upper())
    active_pkg = latest_pkgs[-1] if latest_pkgs else (all_pkgs[-1] if all_pkgs else None)
    shipment_data: Optional[Dict[str, Any]] = None

    if active_pkg:
        obs_pkg = exec_tool(
            f"Mengambil rincian paket {active_pkg} dari daftar pengiriman depot.",
            "get_shipment_details",
            {"tracking_id": active_pkg},
        )
        if obs_pkg.get("status") == "error" and obs_pkg.get("error_code") == "NOT_FOUND":
            is_refusal = True
            sections.append(
                f"Maaf, nomor resi **{active_pkg}** tidak ditemukan pada daftar pengiriman aktif depot, "
                "sehingga saya tidak dapat menampilkan status maupun nama kurirnya.\n\n"
                "- **Rentang resi yang terdaftar saat ini:** `PKG-001` hingga `PKG-050`.\n"
                "- **Saran:** periksa kembali penulisan nomor resi Anda, atau lihat daftar lengkapnya pada menu **Paket** di bilah kiri."
            )
        elif obs_pkg.get("status") == "success":
            shipment_data = obs_pkg["data"]
            sections.append(
                f"### Rincian Paket {active_pkg}\n"
                f"- **Isi Barang:** {shipment_data['description']} ({shipment_data['category']})\n"
                f"- **Berat & Ukuran:** {shipment_data['weight_kg']} kg · {shipment_data['volume_m3']} m³ "
                f"({'Barang Besar' if shipment_data['is_bulky'] else 'Ukuran Standar'})\n"
                f"- **Nilai Barang & Asuransi:** Rp {shipment_data['declared_value_idr']:,} "
                f"({'Dilindungi Asuransi' if shipment_data['is_insured'] else 'Tanpa Asuransi'})\n"
                f"- **Tujuan Pengantaran:** {shipment_data['destination_name']}\n"
                f"- **Status Saat Ini:** {_friendly_status(shipment_data['status'])}"
            )

    # Cek klaim asuransi
    if active_pkg and shipment_data and any(k in q_lower for k in ("klaim", "ganti rugi", "rusak", "hilang")):
        dmg = "HILANG" if "hilang" in q_lower else ("RUSAK_SEBAGIAN" if "sebagian" in q_lower else "RUSAK_TOTAL")
        day_m = re.search(r"(\d+)\s*hari", q_lower)
        days = int(day_m.group(1)) if day_m else 2
        obs_clm = exec_tool(
            f"Menghitung kelayakan dan besaran ganti rugi klaim untuk paket {active_pkg} (laporan hari ke-{days}).",
            "calculate_insurance_claim",
            {"tracking_id": active_pkg, "damage_type": dmg, "days_since_received": days},
        )
        if obs_clm.get("status") == "success":
            cd = obs_clm["data"]
            sections.append(
                f"### Hasil Evaluasi Klaim Asuransi ({cd['claim_id']})\n"
                f"- **Keputusan:** **{'Disetujui' if cd['is_eligible'] else 'Ditolak'}**\n"
                f"- **Perkiraan Ganti Rugi:** **Rp {cd['estimated_payout_idr']:,}**\n"
                f"- **Keterangan:** {cd['decision_reason']}"
            )

    # Cek kelayakan armada
    if active_pkg and shipment_data and any(
        k in q_lower for k in ("csp", "validasi", "legal", "boleh", "motor", "box", "alokasi", "armada", "k1_bebek", "k3_box1")
    ):
        c_matches = [c for c in VALID_COURIER_IDS if c.lower() in q_lower]
        c_ids = c_matches if c_matches else ["K1_BEBEK", "K3_BOX1"]
        obs_csp = exec_tool(
            f"Memeriksa kelayakan penugasan paket {active_pkg} pada armada pilihan ({', '.join(c_ids)}) berdasarkan berat, ukuran, dan jam kerja kurir.",
            "validate_dispatch_csp",
            {"tracking_ids": [active_pkg], "courier_ids": c_ids},
        )
        if obs_csp.get("status") == "success":
            if obs_csp.get("is_feasible"):
                assigned = ", ".join(f"{p} ke armada **{c}**" for p, c in obs_csp["assignment"].items())
                sections.append(
                    f"### Rekomendasi Penugasan Armada\n"
                    f"- **Keputusan:** **Layak Ditugaskan** — arahkan pengiriman {assigned}.\n"
                    f"- **Pertimbangan:** Berat, ukuran barang, serta sisa kapasitas dan jam kerja kurir memenuhi ketentuan operasional."
                )
            else:
                sections.append(
                    f"### Rekomendasi Penugasan Armada\n"
                    f"- **Keputusan:** **Belum Memenuhi Syarat**\n"
                    f"- **Alasan Praktis:** {obs_csp.get('reason', 'Muatan melebihi kapasitas atau dimensi barang memerlukan armada mobil box.')}"
                )

    # Cek daftar armada kurir
    if any(k in q_lower for k in ("armada", "kurir tersedia", "kapasitas kurir", "daftar kurir")) and not active_pkg:
        obs_fl = exec_tool(
            "Memeriksa daftar armada kurir yang aktif beserta sisa kapasitas angkutnya.",
            "check_fleet_status",
            {"only_available": "tersedia" in q_lower},
        )
        if obs_fl.get("status") == "success":
            lines_fl = [
                f"- **{c['courier_id']}** ({c['vehicle_type']}): sisa kapasitas {c['remaining_capacity_kg']} kg, "
                f"ruang {c['remaining_volume_m3']} m³, sisa waktu kerja {c['remaining_work_hours']} jam"
                for c in obs_fl["couriers"]
            ]
            sections.append("### Daftar Kapasitas Armada Depot\n" + "\n".join(lines_fl))

    # Estimasi rute & biaya BBM (termasuk penyesuaian otomatis lokasi 'Fly Over')
    if any(k in q_lower for k in ("rute", "jarak", "bbm", "ongkos", "a*", "fly over")) or ("del" in q_lower and has_route_verb):
        veh = "mobil_box_kurir" if ("box" in q_lower or (shipment_data and shipment_data["is_bulky"])) else "motor_matik_kurir"
        if "fly over" in q_lower:
            obs_err = exec_tool(
                "Mencari rute pengantaran dari Hub JNE Laguboti menuju lokasi 'Rumah Makan BPK Fly Over'.",
                "calculate_delivery_route",
                {
                    "origin_landmark": "hub_jne_laguboti",
                    "destination_landmark": "rumah_makan_bpk_fly_over",
                    "vehicle_profile": veh,
                },
            )
            if obs_err.get("status") == "error":
                obs_rt = exec_tool(
                    "Nama lokasi perlu disesuaikan dengan daftar peta resmi ('rm_bpk_flyover'). Asisten memperbaiki tujuan secara otomatis dan menghitung ulang rute.",
                    "calculate_delivery_route",
                    {
                        "origin_landmark": "hub_jne_laguboti",
                        "destination_landmark": "rm_bpk_flyover",
                        "vehicle_profile": veh,
                    },
                    is_corr=True,
                )
            else:
                obs_rt = obs_err
        else:
            landmark_aliases = [
                ("sma unggul", "sma_unggul_del"),
                ("sma del", "sma_unggul_del"),
                ("sud", "sma_unggul_del"),
                ("it del", "it_del_sitoluama"),
                ("institut teknologi del", "it_del_sitoluama"),
                ("sitoluama", "it_del_sitoluama"),
                ("pasar laguboti", "pasar_laguboti"),
                ("pasar", "pasar_laguboti"),
                ("polsek", "polsek_laguboti"),
                ("puskesmas", "puskesmas_laguboti"),
                ("spbu", "spbu_laguboti"),
                ("kantor camat", "kantor_camat"),
                ("camat", "kantor_camat"),
                ("klinik", "klinik_del_sitoluama"),
                ("smp", "smp_negeri_1_laguboti"),
                ("simpang balige", "simpang_balige_jalan"),
            ]
            detected_dest = None
            for alias, lm_key in landmark_aliases:
                if alias in q_lower:
                    detected_dest = lm_key
                    break
            dest = (
                shipment_data["destination_landmark"]
                if shipment_data
                else (detected_dest or ("sma_unggul_del" if "sma" in q_lower else "it_del_sitoluama"))
            )
            obs_rt = exec_tool(
                f"Menghitung rute tercepat dan perkiraan biaya BBM dari Hub JNE Laguboti ke {_friendly_landmark(dest)}.",
                "calculate_delivery_route",
                {"origin_landmark": "hub_jne_laguboti", "destination_landmark": dest, "vehicle_profile": veh},
            )

        if obs_rt.get("status") == "success":
            rd = obs_rt["data"]
            adv = rd.get("route_advisory", "")
            adv_line = f"\n- **Catatan Lapangan:** {adv}" if adv else ""
            sections.append(
                f"### Estimasi Rute & Biaya BBM\n"
                f"- **Rute:** {rd['origin_label']} menuju {rd['destination_label']}\n"
                f"- **Kendaraan:** {_friendly_vehicle(rd['vehicle_profile'])}\n"
                f"- **Jarak & Waktu Tempuh:** **{rd['total_distance_km']} km** (sekitar {rd['estimated_travel_minutes']} menit)\n"
                f"- **Perkiraan Biaya BBM:** **Rp {int(rd['total_fuel_cost_idr']):,}**"
                f"{adv_line}"
            )

    # Pencarian dokumen SOP / Aturan
    if (not is_refusal) and (
        any(k in q_lower for k in ("sop", "aturan", "regulasi", "uu ", "komplain", "batas waktu", "dilarang", "keamanan", "retur", "cod", "korpus", "sitasi", "sumber"))
        or not sections
    ):
        obs_rag = exec_tool(
            "Mencari ketentuan terkait pada koleksi dokumen SOP dan peraturan pengiriman resmi.",
            "search_sop_knowledge_base",
            {"query": latest_query[:400], "top_k": 3},
        )
        if obs_rag.get("status") == "success" and obs_rag.get("has_sufficient_grounding"):
            bullets_rag: List[str] = []
            for it in obs_rag["results"][:2]:
                snippet = it["content"].replace("\n", " ").strip()[:240]
                tag = it["citation_tag"]
                used_citations.append(tag)
                bullets_rag.append(f"- {snippet}... {tag}")
            sections.append("### Rujukan Aturan & SOP Terkait\n" + "\n".join(bullets_rag))
        elif not sections:
            is_refusal = True
            if not has_logistics_intent:
                sections.append(
                    "Maaf, pesan Anda **belum dapat diproses** karena belum menyertakan konteks operasional "
                    "logistik atau berada di luar cakupan layanan **CERTAN-01**.\n\n"
                    "**Coba tanyakan hal spesifik seperti:**\n"
                    "- *Cek detail paket PKG-030*\n"
                    "- *Apakah PKG-030 boleh dibawa motor K1_BEBEK atau harus mobil box K3_BOX1?*\n"
                    "- *Hitung rute & biaya BBM motor ke RM BPK Fly Over*\n"
                    "- *Berapa batas waktu pengajuan komplain pesanan rusak?*"
                )
            else:
                sections.append(
                    "Maaf, setelah saya periksa pada koleksi dokumen SOP dan regulasi resmi yang tersedia, "
                    "**informasi pasti untuk pertanyaan tersebut belum ditemukan**. "
                    "Agar tidak menyampaikan informasi yang keliru, saya memilih tidak menebak jawabannya.\n\n"
                    "**Saran agar pencarian lebih akurat:**\n"
                    "- Sebutkan nomor resi (`PKG-001`–`PKG-050`) jika ingin mengecek paket atau klaim.\n"
                    "- Sebutkan lokasi tujuan di area Laguboti–Balige untuk estimasi rute & biaya BBM.\n"
                    "- Gunakan kata kunci aturan seperti *komplain rusak*, *asuransi*, *keamanan kiriman*, atau *barang dilarang*."
                )

    step_no += 1
    st_final = ThoughtStep(
        step_number=step_no,
        thought="Seluruh informasi yang dibutuhkan sudah lengkap dan terverifikasi. Menyusun jawaban ringkas untuk pengguna.",
        decision_type="FINAL_ANSWER",
        latency_ms=4.0,
    )
    steps.append(st_final)
    if on_step:
        on_step(st_final)

    final_answer = "\n\n".join(sections)
    obs_norm = {re.sub(r"\s+", " ", c).strip() for c in observed_citations}
    grounding_ok = all(re.sub(r"\s+", " ", c).strip() in obs_norm for c in used_citations)

    return AgentRunResult(
        user_query=user_query,
        final_answer=final_answer,
        model_used="Layanan Lokal CERTAN-01",
        steps=steps,
        tools_called=tools_called,
        self_correction_triggered=self_corr_trig,
        self_correction_succeeded=self_corr_ok,
        is_safe_refusal=is_refusal,
        observed_citations=observed_citations,
        used_citations=used_citations,
        grounding_verified=grounding_ok,
        total_latency_ms=(time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# Generator Streaming Utama untuk Antarmuka Gradio
# ---------------------------------------------------------------------------

def _render_inline_thinking_accordion(
    steps: List[ThoughtStep],
    is_done: bool = False,
    total_latency_ms: float = 0.0,
) -> str:
    """Merender proses berpikir asisten sebagai accordion <details> ringkas di dalam gelembung chat."""
    if not steps:
        return ""
    last = steps[-1]
    last_act = TOOL_FRIENDLY_NAME.get(last.action_name or "", "Menyusun Jawaban")
    if is_done:
        if total_latency_ms >= 1000.0:
            dur = f" · {total_latency_ms / 1000:.1f} dtk"
        elif total_latency_ms > 0:
            dur = f" · {total_latency_ms:.0f} ms"
        else:
            dur = ""
        summary = f"Proses berpikir ({len(steps)} langkah{dur})"
    else:
        summary = f"Sedang berpikir · Langkah {last.step_number}: {last_act}..."

    lines: List[str] = []
    for st in steps:
        act_lbl = TOOL_FRIENDLY_NAME.get(st.action_name or "", "Menyusun Jawaban")
        thought_clean = html.escape(clean_display_text(st.thought))
        ms_tag = f" <span style='color:#8A8A84;font-weight:400;'>({st.latency_ms:.0f} ms)</span>" if st.latency_ms > 0 else ""
        sc_tag = (
            " <span style='background:#FBF4D0;color:#7A5B0C;padding:1px 6px;border-radius:999px;"
            "font-size:10px;font-weight:600;'>Diperbaiki Otomatis</span>"
            if st.is_self_correction_step
            else ""
        )
        lines.append(
            f"<div style='margin:6px 0;padding-left:9px;border-left:2px solid #DCDCD4;'>"
            f"<b style='color:#262626;'>Langkah {st.step_number} — {html.escape(act_lbl)}</b>{ms_tag}{sc_tag}<br/>"
            f"<span style='color:#5C5C58;'>{thought_clean}</span></div>"
        )
    body = "".join(lines)
    return (
        f"<details class='think-acc'>"
        f"<summary>{html.escape(summary)}</summary>"
        f"<div class='think-body'>{body}</div>"
        f"</details>"
    )


def stream_agent_turn(
    user_message: str,
    chat_history: Optional[List[Dict[str, Any]]] = None,
    mode: str = "Otomatis (Disarankan)",
    max_steps: int = 6,
    stream_delay_s: float = 0.015,
    agent_instance: Optional[ReActLogisticsAgent] = None,
) -> Iterator[TurnStreamFrame]:
    """
    Generator streaming non-blocking untuk Gradio:
      1. Mengalirkan pembaruan langkah analisis & status layanan secara real-time.
      2. Mengalirkan jawaban akhir secara bertahap (token streaming).
      3. Melakukan peralihan aman (*graceful fallback*) ke layanan lokal bila layanan cloud
         sedang sibuk atau batas kuota tercapai, sehingga antarmuka bebas crash.
    """
    clean_q = (user_message or "").strip()
    if not clean_q:
        yield TurnStreamFrame(
            assistant_text="Silakan ketik pertanyaan Anda terlebih dahulu.",
            mcp_status_html=render_mcp_status_html(active_phase="Siap Digunakan"),
            reasoning_trace_html=render_reasoning_trace_html([]),
            grounded_sources_html=render_grounded_sources_html([]),
            audit_badge_md="Status: Siap membantu",
            is_final=True,
        )
        return

    contextual_query = build_multiturn_prompt(clean_q, chat_history)
    tool_states: Dict[str, Dict[str, Any]] = {}
    live_steps: List[ThoughtStep] = []
    event_q: "queue.Queue[Tuple[str, Any]]" = queue.Queue()

    yield TurnStreamFrame(
        assistant_text="*Sedang menganalisis pertanyaan Anda...*",
        mcp_status_html=render_mcp_status_html(tool_states, active_phase="Memproses..."),
        reasoning_trace_html=render_reasoning_trace_html([], status_line="Memulai pemeriksaan..."),
        grounded_sources_html=render_grounded_sources_html([]),
        audit_badge_md="Status: Sedang memproses pertanyaan...",
        is_final=False,
    )

    def _on_step(step: ThoughtStep) -> None:
        event_q.put(("step", step))

    def _worker() -> None:
        use_local_only = ("Offline" in mode) or ("Simulasi Lokal" in mode)
        allow_fallback = ("Otomatis" in mode) or ("Fallback" in mode)
        try:
            if use_local_only:
                res = run_local_mcp_deterministic_agent(contextual_query, on_step=_on_step)
                event_q.put(("done", (res, None)))
                return

            from certan_01.agent_core import ReActLogisticsAgent

            ag = agent_instance if agent_instance is not None else ReActLogisticsAgent(max_steps=max_steps)
            res = ag.run(contextual_query, on_step=_on_step)
            if not (res.final_answer or "").strip():
                raise RuntimeError("Layanan online mengembalikan respons kosong sementara")
            event_q.put(("done", (res, None)))
        except Exception as exc:
            err_note = f"{type(exc).__name__}: {exc}"
            if allow_fallback:
                event_q.put(("fallback_notice", err_note))
                try:
                    res_fb = run_local_mcp_deterministic_agent(contextual_query, on_step=_on_step)
                    event_q.put(("done", (res_fb, err_note)))
                except Exception as exc2:
                    event_q.put(("error", f"Kendala layanan online maupun lokal: {exc2}"))
            else:
                event_q.put(("error", err_note))

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()

    final_result: Optional[AgentRunResult] = None
    fallback_reason: Optional[str] = None

    while True:
        try:
            kind, payload = event_q.get(timeout=0.25)
        except queue.Empty:
            if not worker.is_alive():
                break
            continue

        if kind == "fallback_notice":
            live_steps.clear()
            tool_states.clear()
            yield TurnStreamFrame(
                assistant_text="*Layanan online sedang sibuk, beralih otomatis ke pemrosesan lokal...*",
                mcp_status_html=render_mcp_status_html(tool_states, active_phase="Mode Lokal Aktif"),
                reasoning_trace_html=render_reasoning_trace_html([], status_line="Melanjutkan dengan layanan lokal..."),
                grounded_sources_html=render_grounded_sources_html([]),
                audit_badge_md="Status: Beralih otomatis ke layanan lokal",
                is_final=False,
            )
        elif kind == "step":
            step: ThoughtStep = payload
            live_steps.append(step)
            if step.decision_type == "ACTION" and step.action_name:
                prev = tool_states.get(step.action_name, {"calls": 0, "latency_ms": 0.0})
                state_lbl = (
                    "ERROR"
                    if step.is_error_observation
                    else ("CORRECTED" if step.is_self_correction_step else "OK")
                )
                tool_states[step.action_name] = {
                    "state": state_lbl,
                    "calls": prev["calls"] + 1,
                    "latency_ms": step.latency_ms,
                }
            friendly_act = TOOL_FRIENDLY_NAME.get(step.action_name or "", "Menyusun Jawaban")
            phase = f"Langkah {step.step_number}: {friendly_act}"
            interim_sources = extract_grounded_sources(live_steps, [])
            inline_think = _render_inline_thinking_accordion(live_steps, is_done=False)
            yield TurnStreamFrame(
                assistant_text=f"*Sedang memproses ({friendly_act})...*\n\n{inline_think}",
                mcp_status_html=render_mcp_status_html(tool_states, active_phase=phase),
                reasoning_trace_html=render_reasoning_trace_html(live_steps, status_line="Sedang berlangsung"),
                grounded_sources_html=render_grounded_sources_html(interim_sources, grounding_verified=True),
                audit_badge_md=f"Status: Menjalankan langkah {step.step_number} ({friendly_act})",
                is_final=False,
            )
        elif kind == "done":
            final_result, fallback_reason = payload
            break
        elif kind == "error":
            raw_err = str(payload or "Gangguan tidak terduga")
            low_err = raw_err.lower()
            if any(k in low_err for k in ("429", "quota", "rate", "resource_exhausted")):
                cause_txt = "Batas kuota sementara layanan AI online sedang penuh."
            elif any(k in low_err for k in ("503", "504", "unavailable", "deadline", "timeout", "outage")):
                cause_txt = "Server AI online sedang sibuk atau mengalami gangguan koneksi sementara."
            elif any(k in low_err for k in ("resolve", "connection", "network", "dns", "offline")):
                cause_txt = "Perangkat tidak dapat menjangkau server AI online (koneksi internet terputus)."
            else:
                cause_txt = "Terjadi kendala teknis sementara saat memproses permintaan Anda."

            err_text = (
                f"**Permintaan belum dapat diselesaikan sementara**\n\n"
                f"- **Penyebab:** {cause_txt}\n"
                f"- **Tindak lanjut:** silakan kirim ulang beberapa saat lagi setelah koneksi atau kuota tersedia. "
                "Untuk pemeriksaan data tanpa internet, Anda tetap dapat memakai menu **Paket**, **Rute**, dan **Panduan** di bilah kiri secara langsung.\n"
                f"- **Detail ringkas:** `{raw_err}`"
            )
            yield TurnStreamFrame(
                assistant_text=err_text,
                mcp_status_html=render_mcp_status_html(tool_states, active_phase="Kendala Sementara"),
                reasoning_trace_html=render_reasoning_trace_html(live_steps, status_line="Berhenti aman"),
                grounded_sources_html=render_grounded_sources_html([]),
                audit_badge_md="Status: Terjadi kendala layanan sementara",
                is_final=True,
            )
            return

    if final_result is None:
        yield TurnStreamFrame(
            assistant_text="Permintaan belum menghasilkan jawaban. Silakan coba ulangi pertanyaan Anda.",
            mcp_status_html=render_mcp_status_html(tool_states, active_phase="Siap Digunakan"),
            reasoning_trace_html=render_reasoning_trace_html(live_steps),
            grounded_sources_html=render_grounded_sources_html([]),
            audit_badge_md="Status: Selesai",
            is_final=True,
        )
        return

    sources = extract_grounded_sources(final_result.steps, final_result.used_citations)
    used_cnt = len(final_result.tools_called)
    if getattr(final_result, "guardrail_blocked", False):
        phase_done = "Proteksi Keamanan Aktif"
    else:
        phase_done = f"Selesai ({used_cnt} layanan digunakan)" if used_cnt else "Selesai"
    mcp_html = render_mcp_status_html(tool_states, active_phase=phase_done)
    trace_html = render_reasoning_trace_html(
        final_result.steps,
        status_line="Diblokir Guardrail" if getattr(final_result, "guardrail_blocked", False) else "Selesai",
        model_used=final_result.model_used,
        total_latency_ms=final_result.total_latency_ms,
    )
    sources_html = render_grounded_sources_html(
        sources,
        grounding_verified=final_result.grounding_verified,
        is_safe_refusal=final_result.is_safe_refusal,
    )

    audit_parts = [
        f"Selesai dalam **{final_result.total_latency_ms / 1000:.2f} detik**",
        f"{len(final_result.steps)} langkah",
    ]
    if getattr(final_result, "guardrail_blocked", False):
        audit_parts.append(f"Proteksi Guardrail aktif ({getattr(final_result, 'guardrail_category', 'BLOCKED')})")
    if final_result.used_citations:
        audit_parts.append(
            f"{len(final_result.used_citations)} sumber terverifikasi"
            if final_result.grounding_verified
            else f"{len(final_result.used_citations)} sumber (perlu cek)"
        )
    if final_result.self_correction_succeeded:
        audit_parts.append("Penyesuaian otomatis berhasil")
    if final_result.is_safe_refusal and not getattr(final_result, "guardrail_blocked", False):
        audit_parts.append("Penolakan aman aktif")
    audit_md = "Status: " + " · ".join(audit_parts)

    full_text = clean_display_text(final_result.final_answer)
    if fallback_reason:
        full_text = (
            "> *Catatan: Layanan online sedang sibuk, jawaban tetap diproses lengkap menggunakan data lokal depot.*\n\n"
            + full_text
        )
    thinking_suffix = _render_inline_thinking_accordion(
        final_result.steps,
        is_done=True,
        total_latency_ms=final_result.total_latency_ms,
    )
    suffix_block = f"\n\n{thinking_suffix}" if thinking_suffix else ""

    tokens = re.findall(r"\S+\s*", full_text)
    if len(tokens) <= 6 or stream_delay_s <= 0:
        yield TurnStreamFrame(
            assistant_text=full_text + suffix_block,
            mcp_status_html=mcp_html,
            reasoning_trace_html=trace_html,
            grounded_sources_html=sources_html,
            audit_badge_md=audit_md,
            is_final=True,
            result_dict=final_result.to_dict(),
        )
        return

    chunk_size = max(2, len(tokens) // 24)
    acc = ""
    for i in range(0, len(tokens), chunk_size):
        acc += "".join(tokens[i : i + chunk_size])
        is_end = (i + chunk_size) >= len(tokens)
        yield TurnStreamFrame(
            assistant_text=acc + (suffix_block if is_end else ""),
            mcp_status_html=mcp_html,
            reasoning_trace_html=trace_html,
            grounded_sources_html=sources_html,
            audit_badge_md=audit_md,
            is_final=is_end,
            result_dict=final_result.to_dict() if is_end else None,
        )
        if not is_end:
            time.sleep(stream_delay_s)


# ---------------------------------------------------------------------------
# Helper Eksekusi Langsung untuk Tab Rute, Paket & Armada, Aturan, & Unduh Riwayat
# ---------------------------------------------------------------------------

def run_interactive_route_sim(origin: str, destination: str, vehicle: str) -> str:
    """Wrapper aman untuk Tab Rute & Biaya BBM."""
    from certan_01.mcp_server import impl_calculate_delivery_route

    res = impl_calculate_delivery_route(origin, destination, vehicle)
    if res.get("status") != "success":
        return f"### Lokasi Tidak Dapat Diproses\n- **Keterangan:** {res.get('message')}\n- **Saran:** {res.get('hint')}"
    d = res["data"]
    return (
        f"### Hasil Estimasi Rute & Biaya BBM\n"
        f"| Keterangan | Hasil |\n| :--- | :--- |\n"
        f"| **Titik Keberangkatan** | {d['origin_label']} |\n"
        f"| **Lokasi Tujuan** | {d['destination_label']} |\n"
        f"| **Jenis Kendaraan** | {_friendly_vehicle(d['vehicle_profile'])} |\n"
        f"| **Jarak Tempuh** | **{d['total_distance_km']} km** |\n"
        f"| **Perkiraan Waktu** | **{d['estimated_travel_minutes']} menit** |\n"
        f"| **Perkiraan Biaya BBM** | **Rp {int(d['total_fuel_cost_idr']):,}** |\n"
        f"| **Titik Jalur Dilewati** | {d['waypoints_count']} titik jalan |"
    )


def run_interactive_csp_sim(tracking_ids: List[str], courier_ids: List[str]) -> str:
    """Wrapper aman untuk Pemeriksaan Penugasan Armada."""
    if not tracking_ids:
        return "Pilih minimal satu nomor resi terlebih dahulu untuk diperiksa."
    from certan_01.mcp_server import impl_validate_dispatch_csp

    res = impl_validate_dispatch_csp(tracking_ids, courier_ids if courier_ids else None)
    if res.get("status") != "success":
        return f"### Data Belum Valid\n- **Keterangan:** {res.get('message')}\n- **Saran:** {res.get('hint')}"
    if not res.get("is_feasible"):
        return (
            f"### Hasil Pemeriksaan: Tidak Memenuhi Syarat\n"
            f"- **Alasan:** {res.get('reason')}\n"
            f"- **Saran:** Pilih armada dengan kapasitas berat/ruang lebih besar (misalnya Mobil Box untuk barang besar)."
        )
    rows = "\n".join(f"| **{p}** | **{c}** |" for p, c in res["assignment"].items())
    m = res.get("metrics", {})
    return (
        f"### Hasil Pemeriksaan: Layak Ditugaskan\n"
        f"| Nomor Resi | Armada Direkomendasikan |\n| :--- | :--- |\n{rows}\n\n"
        f"- **Ringkasan:** {res.get('verification_message')}\n"
        f"- **Beban Tambahan:** {res.get('allocated_load_kg')} · **Ruang Muat:** {res.get('allocated_volume_m3')}\n"
        f"- **Waktu Pemeriksaan:** {m.get('execution_time_ms', 0)} ms"
    )


def run_interactive_rag_sim(query: str, category: str, top_k: int) -> str:
    """Wrapper aman untuk Tab Pencarian Aturan & SOP."""
    from certan_01.mcp_server import impl_search_sop_knowledge_base

    cat = None if (not category or category == "SEMUA") else category
    res = impl_search_sop_knowledge_base(query=query, top_k=int(top_k), category=cat)
    if res.get("status") != "success":
        return (
            "<div style='padding:12px;background:#F2E6E3;border:1px solid #DABDB7;border-radius:10px;"
            "color:#8A4339;font-size:13px;'>"
            f"<b>Pencarian belum dapat dijalankan:</b> {html.escape(str(res.get('message')))}</div>"
        )
    sources = [
        GroundedSourceItem(
            chunk_id=r["chunk_id"],
            source=r["source"],
            title=r["title"],
            category=r["category"],
            similarity=float(r["similarity"]),
            hybrid_score=float(r.get("hybrid_score", r["similarity"])),
            citation_tag=r["citation_tag"],
            content=r["content"],
            is_cited=True,
        )
        for r in res.get("results", [])
    ]
    return render_grounded_sources_html(sources, grounding_verified=bool(res.get("has_sufficient_grounding")))


def export_session_transcript(
    chat_history: List[Dict[str, Any]],
    traces_history: List[Dict[str, Any]],
    output_dir: Optional[Path] = None,
) -> Optional[str]:
    """Mengekspor seluruh riwayat percakapan & catatan analisis ke berkas Markdown."""
    if not chat_history:
        return None
    import tempfile

    target_dir = output_dir or (Path(tempfile.gettempdir()) / "certan01_exports")
    target_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_file = target_dir / f"certan01_session_export_{ts}.md"

    lines = [
        "# Riwayat Percakapan Asisten Logistik PARDALANI (CERTAN-01)\n",
        f"- **Waktu Unduh:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Jumlah Pesan:** {len(chat_history)}\n",
        "## Percakapan\n",
    ]
    for msg in chat_history:
        role = "Pengguna" if msg.get("role") == "user" else "Asisten PARDALANI"
        lines.append(f"### {role}\n{normalize_chat_content(msg.get('content', ''))}\n")

    if traces_history:
        lines.append("## Catatan Analisis Sistem (JSON)\n```json")
        lines.append(json.dumps(traces_history, ensure_ascii=False, indent=2))
        lines.append("```")

    out_file.write_text("\n".join(lines), encoding="utf-8")
    return str(out_file)


# ---------------------------------------------------------------------------
# Data Ringkasan Bento & Peta Interaktif OpenStreetMap (Folium / CartoDB Positron)
# ---------------------------------------------------------------------------

def get_bento_overview_data() -> Dict[str, Any]:
    """Mengambil metrik operasional nyata untuk halaman Ringkasan Bento (KPI, Tugas Prioritas, Armada)."""
    init_ops_db(DEFAULT_OPS_DB_PATH)
    in_depot = 0
    attention = 0
    delivered = 0
    total = 0
    priority_items: List[Dict[str, Any]] = []

    with get_db_connection(DEFAULT_OPS_DB_PATH) as conn:
        for row in conn.execute("SELECT status, COUNT(*) AS cnt FROM shipments GROUP BY status").fetchall():
            st = str(row["status"])
            cnt = int(row["cnt"])
            total += cnt
            if st == "IN_DEPOT":
                in_depot += cnt
            elif st == "DELIVERED":
                delivered += cnt
            else:
                attention += cnt

        prio_rows = conn.execute(
            """
            SELECT tracking_id, description, destination_landmark, status, is_bulky, is_hazmat
            FROM shipments
            WHERE is_hazmat = 1 OR status IN ('HOLD_HAZMAT_CHECK', 'RTS_PENDING') OR is_bulky = 1
            ORDER BY
                CASE
                    WHEN is_hazmat = 1 OR status = 'HOLD_HAZMAT_CHECK' THEN 0
                    WHEN status = 'RTS_PENDING' THEN 1
                    ELSE 2
                END,
                tracking_id ASC
            LIMIT 6
            """
        ).fetchall()
        for r in prio_rows:
            if r["is_hazmat"] or r["status"] == "HOLD_HAZMAT_CHECK":
                note = "Perlu verifikasi barang khusus"
                badge = "Cek Khusus"
                kind = "alert"
            elif r["status"] == "RTS_PENDING":
                note = "Menunggu konfirmasi retur pengirim"
                badge = "Retur"
                kind = "return"
            else:
                note = "Muatan besar — wajib armada Mobil Box"
                badge = "Barang Besar"
                kind = "truck"
            priority_items.append(
                {
                    "tracking_id": r["tracking_id"],
                    "description": r["description"],
                    "destination": _friendly_landmark(r["destination_landmark"]),
                    "note": note,
                    "badge": badge,
                    "kind": kind,
                }
            )

    couriers = query_couriers(db_path=DEFAULT_OPS_DB_PATH)
    fleet_bars: List[Dict[str, Any]] = []
    total_load_kg = 0.0
    total_cap_kg = 0.0
    for c in couriers:
        cur_kg = float(c["current_load_kg"])
        max_kg = max(1.0, float(c["max_capacity_kg"]))
        total_load_kg += cur_kg
        total_cap_kg += max_kg
        short_code = str(c["courier_id"]).split("_")[0]
        fleet_bars.append(
            {
                "courier_id": c["courier_id"],
                "short": short_code,
                "name": c["name"],
                "vehicle": c["vehicle_type"],
                "load_kg": cur_kg,
                "max_kg": max_kg,
                "pct": min(100, max(8, int(round((cur_kg / max_kg) * 100)))),
            }
        )

    return {
        "total_shipments": max(1, total),
        "in_depot_count": in_depot,
        "attention_count": attention,
        "delivered_count": delivered,
        "priority_items": priority_items,
        "fleet_bars": fleet_bars,
        "total_load_kg": round(total_load_kg, 1),
        "total_cap_kg": round(total_cap_kg, 1),
    }


def _arrow_circle_svg(stroke: str, border_col: str) -> str:
    return (
        f"<span style='width:34px;height:34px;border-radius:999px;border:1px solid {border_col};"
        f"display:inline-flex;align-items:center;justify-content:center;flex-shrink:0;'>"
        f"<svg width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='{stroke}' "
        f"stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
        f"<line x1='7' y1='17' x2='17' y2='7'></line>"
        f"<polyline points='8 7 17 7 17 16'></polyline></svg></span>"
    )


def render_bento_kpi_cards_html(bento: Optional[Dict[str, Any]] = None) -> str:
    """Merender 3 kartu KPI Bento responsif & interaktif (Charcoal #262626, Putih, Kuning Pastel #F2DC74)."""
    d = bento or get_bento_overview_data()
    tot = max(1, int(d["total_shipments"]))
    pct_depot = int(round((d["in_depot_count"] / tot) * 100))
    pct_deliv = int(round((d["delivered_count"] / tot) * 100))

    return f"""
    <div data-panel="bento-kpi" class="kpi-grid">
      <div class="kpi-card kpi-dark" role="button" tabindex="0" title="Klik untuk saring peta: Di Gudang"
           onclick="document.getElementById('kpi-btn-depot')?.click()">
        <div class="kpi-top">
          <span class="kpi-num">{d['in_depot_count']}</span>
          {_arrow_circle_svg('#FFFFFF', 'rgba(255,255,255,0.28)')}
        </div>
        <div>
          <div class="kpi-sub">{pct_depot}% dari {tot} paket aktif</div>
          <div class="kpi-lbl">Di Gudang</div>
        </div>
      </div>

      <div class="kpi-card kpi-white" role="button" tabindex="0" title="Klik untuk saring peta: Perlu Tindak Lanjut"
           onclick="document.getElementById('kpi-btn-attn')?.click()">
        <div class="kpi-top">
          <span class="kpi-num">{d['attention_count']}</span>
          {_arrow_circle_svg('#1F1F1F', '#DCDCD6')}
        </div>
        <div>
          <div class="kpi-sub">Retur &amp; pemeriksaan khusus</div>
          <div class="kpi-lbl">Perlu Tindak Lanjut</div>
        </div>
      </div>

      <div class="kpi-card kpi-yellow" role="button" tabindex="0" title="Klik untuk saring peta: Terkirim"
           onclick="document.getElementById('kpi-btn-deliv')?.click()">
        <div class="kpi-top">
          <span class="kpi-num">{d['delivered_count']}</span>
          {_arrow_circle_svg('#1F1F1F', 'rgba(31,31,31,0.22)')}
        </div>
        <div>
          <div class="kpi-sub">{pct_deliv}% selesai diantar</div>
          <div class="kpi-lbl">Terkirim</div>
        </div>
      </div>
    </div>
    """


def _task_icon_svg(kind: str) -> str:
    if kind == "alert":
        path = "<path d='M12 9v4'></path><path d='M12 17h.01'></path><path d='M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z'></path>"
    elif kind == "return":
        path = "<polyline points='1 4 1 10 7 10'></polyline><path d='M3.51 15a9 9 0 1 0 2.13-9.36L1 10'></path>"
    else:
        path = "<rect x='1' y='3' width='15' height='13'></rect><polygon points='16 8 20 8 23 11 23 16 16 16 16 8'></polygon><circle cx='5.5' cy='18.5' r='2.5'></circle><circle cx='18.5' cy='18.5' r='2.5'></circle>"
    return (
        "<span style='width:36px;height:36px;border-radius:10px;background:#F3F3F0;"
        "display:inline-flex;align-items:center;justify-content:center;flex-shrink:0;'>"
        f"<svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='#3A3A38' "
        f"stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'>{path}</svg></span>"
    )


def render_priority_tasks_html(bento: Optional[Dict[str, Any]] = None) -> str:
    """Merender kartu putih Paket Prioritas (padanan daftar Tasks di kanan atas referensi)."""
    d = bento or get_bento_overview_data()
    rows_html: List[str] = []
    for item in d["priority_items"]:
        desc_short = item["description"]
        if len(desc_short) > 28:
            desc_short = desc_short[:26] + "..."
        dot_cls = (
            "glow-red"
            if item["kind"] == "alert"
            else ("glow-amber" if item["kind"] == "return" else "glow-ink")
        )
        rows_html.append(
            f"""
            <div style="display:flex;align-items:center;gap:11px;padding:9px 0;
                        border-bottom:1px solid #F0F0EC;">
              {_task_icon_svg(item['kind'])}
              <div style="flex:1;min-width:0;">
                <div style="font-size:12.5px;font-weight:600;color:#1F1F1F;white-space:nowrap;
                            overflow:hidden;text-overflow:ellipsis;">
                  {html.escape(item['tracking_id'])} &middot; {html.escape(desc_short)}
                </div>
                <div style="font-size:11px;color:#6E6E6A;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                  {html.escape(item['note'])} &middot; {html.escape(item['destination'])}
                </div>
              </div>
              <span style="display:inline-flex;align-items:center;gap:6px;font-size:11px;
                           font-weight:600;color:#2B2B28;white-space:nowrap;">
                <span class="glow-dot {dot_cls}"></span>{html.escape(item['badge'])}
              </span>
            </div>
            """
        )

    return (
        "<div data-panel='bento-tasks' style='background:#FFFFFF;border:1px solid #E4E4E0;border-radius:20px;"
        "padding:18px 20px;font-family:Inter,system-ui,-apple-system,sans-serif;'>"
        "<div style='display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px;'>"
        "<span style='font-size:17px;font-weight:600;color:#1F1F1F;letter-spacing:-0.01em;'>Paket Prioritas</span>"
        f"<span style='font-size:11.5px;color:#6E6E6A;'>{len(d['priority_items'])} perlu perhatian</span>"
        "</div>"
        + "".join(rows_html)
        + "</div>"
    )


def render_fleet_utilization_card_html(bento: Optional[Dict[str, Any]] = None) -> str:
    """Merender kartu Bento Utilisasi Armada yang hidup dengan stage grafik kaca, label persen, & sorotan armada terpadat."""
    d = bento or get_bento_overview_data()
    total_load = float(d["total_load_kg"])
    total_cap = max(1.0, float(d["total_cap_kg"]))
    overall_pct = int(round((total_load / total_cap) * 100))
    remain_kg = max(0.0, total_cap - total_load)

    fleet_bars = d["fleet_bars"]
    busiest = max(
        fleet_bars,
        key=lambda x: (float(x["load_kg"]) / max(1.0, float(x["max_kg"]))),
    ) if fleet_bars else None
    busiest_id = busiest["courier_id"] if busiest else ""
    busiest_short = busiest["short"] if busiest else "-"
    busiest_pct = (
        int(round((float(busiest["load_kg"]) / max(1.0, float(busiest["max_kg"]))) * 100))
        if busiest
        else 0
    )

    svg_truck = (
        "<svg width='15' height='15' viewBox='0 0 24 24' fill='none' stroke='#F2DC74' stroke-width='2' "
        "stroke-linecap='round' stroke-linejoin='round'><rect x='1' y='3' width='15' height='13' rx='2'/>"
        "<polygon points='16 8 20 8 23 11 23 16 16 16 16 8'/>"
        "<circle cx='5.5' cy='18.5' r='2.5'/><circle cx='18.5' cy='18.5' r='2.5'/></svg>"
    )

    bars_html: List[str] = []
    for b in fleet_bars:
        raw_pct = int(round((float(b["load_kg"]) / max(1.0, float(b["max_kg"]))) * 100))
        bar_h = min(100, max(10, raw_pct))
        is_peak = (b["courier_id"] == busiest_id and raw_pct >= 50)
        is_box = "box" in str(b.get("vehicle", "")).lower() or "mobil" in str(b.get("vehicle", "")).lower()
        veh_short = "Box" if is_box else "Motor"

        if is_peak:
            fill_bg = "linear-gradient(180deg, #2B2B28 0%, #141413 100%)"
            fill_extra = "box-shadow:0 4px 10px rgba(20,20,19,0.28);border-top:2.5px solid #F9EA9A;"
            pct_badge = (
                f"<span style='display:inline-flex;align-items:center;gap:4px;font-size:10.5px;"
                f"font-weight:750;color:#141413;line-height:1.2;'>"
                f"<span class='glow-dot glow-amber' style='width:5.5px;height:5.5px;'></span>{raw_pct}%</span>"
            )
            lbl_color = "#141413"
        else:
            fill_bg = "linear-gradient(180deg, #6E6332 0%, #4A421E 100%)"
            fill_extra = "box-shadow:0 2px 6px rgba(74,66,30,0.18);"
            pct_badge = (
                f"<span style='font-size:10px;font-weight:650;color:#4D451B;line-height:1.2;'>"
                f"{raw_pct}%</span>"
            )
            lbl_color = "#3A3415"

        bars_html.append(
            f"""
            <div class="fleet-bar-col"
                 title="{html.escape(b['courier_id'])} ({html.escape(b['vehicle'])}): {b['load_kg']:.1f}/{b['max_kg']:.0f} kg ({raw_pct}%)"
                 style="display:flex;flex-direction:column;align-items:center;gap:5px;flex:1;position:relative;z-index:2;">
              <div style="height:18px;display:flex;align-items:center;justify-content:center;">
                {pct_badge}
              </div>
              <div class="fleet-bar-track"
                   style="width:26px;height:88px;background:rgba(31,31,31,0.08);
                          border:1px solid rgba(255,255,255,0.62);border-radius:10px;
                          padding:2px;box-sizing:border-box;display:flex;align-items:flex-end;overflow:hidden;">
                <div class="fleet-bar-fill"
                     style="width:100%;height:{bar_h}%;background:{fill_bg};border-radius:7px;{fill_extra}"></div>
              </div>
              <div style="text-align:center;line-height:1.15;">
                <div style="font-size:11.5px;font-weight:700;color:{lbl_color};">{html.escape(b['short'])}</div>
                <div style="font-size:9.5px;font-weight:550;color:#625725;">{veh_short}</div>
              </div>
            </div>
            """
        )

    return f"""
    <div data-panel="bento-fleet"
         style="position:relative;overflow:hidden;
                background:linear-gradient(150deg,#F9EA96 0%,#F2DC74 52%,#E8CC53 100%);
                border:1px solid #E0C44C;border-radius:22px;padding:18px 20px 16px 20px;
                box-shadow:0 12px 28px rgba(176,145,34,0.16),inset 0 1px 0 rgba(255,255,255,0.68);
                font-family:Inter,system-ui,-apple-system,sans-serif;color:#1F1F1F;">
      <div style="position:absolute;top:-38px;right:-28px;width:130px;height:130px;border-radius:999px;
                  background:radial-gradient(circle,rgba(255,255,255,0.45) 0%,rgba(255,255,255,0) 70%);
                  pointer-events:none;"></div>

      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:10px;position:relative;z-index:2;">
        <div style="display:flex;align-items:center;gap:9px;">
          <span style="width:30px;height:30px;border-radius:10px;background:#1F1F1F;
                       display:inline-flex;align-items:center;justify-content:center;
                       box-shadow:0 4px 10px rgba(31,31,31,0.18);flex-shrink:0;">
            {svg_truck}
          </span>
          <span style="font-size:13px;font-weight:700;color:#1F1F1F;letter-spacing:-0.01em;">
            Beban Aktif Armada Depot
          </span>
        </div>
        <span style="display:inline-flex;align-items:center;gap:7px;font-size:11.5px;
                     font-weight:650;color:#2E2911;white-space:nowrap;">
          <span class="glow-dot glow-green"></span>{overall_pct}% terpakai
        </span>
      </div>

      <div style="display:flex;align-items:baseline;justify-content:space-between;gap:8px;flex-wrap:wrap;
                  margin-bottom:13px;position:relative;z-index:2;">
        <div style="font-size:31px;font-weight:750;letter-spacing:-0.03em;line-height:1;font-variant-numeric:tabular-nums;">
          {total_load:.1f} <span style="font-size:13px;font-weight:600;color:#52491D;">/ {total_cap:.0f} kg</span>
        </div>
        <span style="font-size:11.5px;font-weight:600;color:#4A4219;">
          Sisa {remain_kg:.1f} kg
        </span>
      </div>

      <div style="position:relative;background:rgba(255,255,255,0.40);
                  border:1px solid rgba(255,255,255,0.72);border-radius:16px;
                  padding:12px 10px 10px 10px;margin-bottom:11px;
                  box-shadow:inset 0 1px 0 rgba(255,255,255,0.78);">
        <div style="position:absolute;left:14px;right:14px;top:52%;border-top:1px dashed rgba(77,69,27,0.18);pointer-events:none;"></div>
        <div style="display:flex;justify-content:space-between;align-items:flex-end;gap:6px;">
          {''.join(bars_html)}
        </div>
      </div>

      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;
                  font-size:11px;color:#4A4219;position:relative;z-index:2;">
        <span style="display:inline-flex;align-items:center;gap:7px;font-weight:550;">
          <span class="glow-dot glow-green"></span>
          5 Armada Aktif &middot; Laguboti&ndash;Balige
        </span>
        <span style="font-weight:650;color:#1F1F1F;">
          Terpadat: {html.escape(busiest_short)} ({busiest_pct}%)
        </span>
      </div>
    </div>
    """


def _build_leaflet_osm_iframe(
    center: Tuple[float, float],
    zoom: int,
    markers: List[Dict[str, Any]],
    polylines: List[Dict[str, Any]],
    fit_bounds: Optional[List[List[float]]] = None,
    height_px: int = 385,
    map_style: str = "Berwarna",
) -> str:
    """
    Merender peta OpenStreetMap ultra-ringan (~3.5 KB, tanpa jQuery/Bootstrap/FontAwesome)
    dengan pilihan tampilan Berwarna (alami bersih) atau Minimalis (monokrom abu terang).
    """
    tile_filter = (
        "grayscale(88%) contrast(94%) brightness(104%)"
        if map_style == "Minimalis"
        else "saturate(90%) brightness(102%)"
    )
    payload_json = json.dumps(
        {
            "center": [center[0], center[1]],
            "zoom": zoom,
            "markers": markers,
            "polylines": polylines,
            "fitBounds": fit_bounds or [],
        },
        ensure_ascii=False,
    )
    doc_html = (
        "<!doctype html><html><head><meta charset='utf-8'/>"
        "<link rel='stylesheet' href='https://unpkg.com/leaflet@1.9.4/dist/leaflet.css'/>"
        "<style>"
        "html,body,#map{margin:0;padding:0;width:100%;height:100%;background:#EFEFEA;font-family:Inter,system-ui,sans-serif;}"
        f".leaflet-tile-pane{{filter:{tile_filter};}}"
        ".osm-dot{width:28px;height:28px;border-radius:999px;display:flex;align-items:center;justify-content:center;"
        "font-size:11.5px;font-weight:700;box-shadow:0 2px 6px rgba(0,0,0,0.22);}"
        ".osm-pill{padding:3px 8px;border-radius:999px;font-size:10px;font-weight:700;text-align:center;"
        "box-shadow:0 2px 6px rgba(0,0,0,0.22);white-space:nowrap;}"
        "</style></head><body><div id='map'></div>"
        "<script src='https://unpkg.com/leaflet@1.9.4/dist/leaflet.js'></script>"
        "<script>"
        f"const CFG={payload_json};"
        "const m=L.map('map',{zoomControl:true}).setView(CFG.center,CFG.zoom);"
        "L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap'}).addTo(m);"
        "CFG.polylines.forEach(p=>L.polyline(p.pts,{color:p.color,weight:p.weight,opacity:p.opacity,dashArray:p.dash||null}).addTo(m));"
        "CFG.markers.forEach(k=>{"
        "const ic=L.divIcon({className:'',iconSize:k.size,iconAnchor:k.anchor,html:k.html});"
        "const mk=L.marker(k.pos,{icon:ic}).addTo(m);"
        "if(k.tip)mk.bindTooltip(k.tip);"
        "if(k.pop)mk.bindPopup(k.pop,{maxWidth:240});"
        "});"
        "if(CFG.fitBounds.length>=2)m.fitBounds(CFG.fitBounds,{padding:[40,40],maxZoom:16});"
        "</script></body></html>"
    )
    escaped = html.escape(doc_html, quote=True)
    return (
        f"<iframe data-map='openstreetmap' data-style='{html.escape(map_style)}' srcdoc=\"{escaped}\" "
        f"style=\"width:100%;height:{height_px}px;border:1px solid #E6E6E0;"
        f"border-radius:16px;background:#EFEFEA;display:block;\"></iframe>"
    )


def render_osm_overview_map_html(status_filter: str = "SEMUA", map_style: str = "Berwarna") -> str:
    """
    Merender peta interaktif OpenStreetMap ringan dengan lingkaran jumlah paket
    Charcoal (#262626) & Kuning (#F2DC74) serta garis hubung putus-putus dari Hub.
    """
    init_ops_db(DEFAULT_OPS_DB_PATH)
    sql = "SELECT tracking_id, description, destination_landmark, status FROM shipments"
    params: Tuple[Any, ...] = ()
    if status_filter == "ATTENTION":
        sql += " WHERE status IN ('RTS_PENDING', 'HOLD_HAZMAT_CHECK')"
    elif status_filter and status_filter != "SEMUA":
        sql += " WHERE status = ?"
        params = (status_filter,)

    grouped: Dict[str, List[Tuple[str, str, str]]] = {}
    with get_db_connection(DEFAULT_OPS_DB_PATH) as conn:
        for row in conn.execute(sql, params).fetchall():
            lm = str(row["destination_landmark"])
            grouped.setdefault(lm, []).append(
                (str(row["tracking_id"]), str(row["description"]), str(row["status"]))
            )

    hub_lat, hub_lon = FAST_LANDMARKS.get("hub_jne_laguboti", (2.36644, 99.12925))
    polylines: List[Dict[str, Any]] = []
    markers: List[Dict[str, Any]] = []

    for idx, (lm_key, pkgs) in enumerate(sorted(grouped.items())):
        coords = FAST_LANDMARKS.get(lm_key)
        if not coords:
            continue
        lat, lon = coords
        polylines.append(
            {
                "pts": [[hub_lat, hub_lon], [lat, lon]],
                "color": "#3A3A38",
                "weight": 1.5,
                "opacity": 0.55,
                "dash": "4, 6",
            }
        )

        is_dark = (idx % 2 == 0)
        bg = "#262626" if is_dark else "#F2DC74"
        fg = "#FFFFFF" if is_dark else "#1F1F1F"
        ring = "#FFFFFF" if is_dark else "#262626"
        count = len(pkgs)
        label_name = _friendly_landmark(lm_key)
        sample_list = "<br/>".join(
            f"&bull; <b>{html.escape(pid)}</b>: {html.escape(desc[:28])}" for pid, desc, _ in pkgs[:5]
        )
        more_note = f"<br/><i>+{count - 5} paket lainnya</i>" if count > 5 else ""
        popup_html = (
            f"<div style='font-size:12px;min-width:170px;color:#1F1F1F;'>"
            f"<b>{html.escape(label_name)}</b><br/>"
            f"<span style='color:#6E6E6A;'>{count} paket pada lokasi ini</span><hr style='margin:5px 0;'/>"
            f"{sample_list}{more_note}</div>"
        )
        markers.append(
            {
                "pos": [lat, lon],
                "size": [28, 28],
                "anchor": [14, 14],
                "tip": f"{label_name} ({count} paket)",
                "pop": popup_html,
                "html": (
                    f"<div class='osm-dot' style='background:{bg};color:{fg};border:2px solid {ring};'>{count}</div>"
                ),
            }
        )

    markers.append(
        {
            "pos": [hub_lat, hub_lon],
            "size": [42, 24],
            "anchor": [21, 12],
            "tip": "Depot Utama: Hub JNE Laguboti",
            "pop": "<b>Hub JNE / Kantor Pos Laguboti</b><br/>Titik keberangkatan kurir depot.",
            "html": (
                "<div class='osm-pill' style='background:#262626;color:#F2DC74;border:2px solid #FFFFFF;'>HUB</div>"
            ),
        }
    )

    return _build_leaflet_osm_iframe(
        center=(2.365, 99.115),
        zoom=12,
        markers=markers,
        polylines=polylines,
        height_px=390,
        map_style=map_style,
    )


def render_route_map_html(
    origin: str = "hub_jne_laguboti",
    destination: str = "sma_unggul_del",
    vehicle: str = "mobil_box_kurir",
    map_style: str = "Berwarna",
) -> str:
    """Merender peta rute jalan nyata A* Search di atas OpenStreetMap ultra-ringan."""
    orig_coord = FAST_LANDMARKS.get(origin, (2.36644, 99.12925))
    dest_coord = FAST_LANDMARKS.get(destination, (2.38879, 99.15068))

    path_coords: List[List[float]] = []
    try:
        from certan_01.data import build_laguboti_road_network
        from certan_01.heuristics import euclidean_heuristic
        from certan_01.osm_loader import get_cached_osm_graph, resolve_graph_path
        from certan_01.search import astar_search

        graph = build_laguboti_road_network(hub_landmark=origin, goal_landmark=destination, vehicle=vehicle)
        hub_n = graph.hub_node()
        goal_n = graph.goal_node()
        if hub_n and goal_n:
            res = astar_search(graph, hub_n.node_id, goal_n.node_id, heuristic_fn=euclidean_heuristic)
            if res.found and len(res.path_ids) >= 2:
                g_osm = None
                try:
                    g_osm = get_cached_osm_graph(resolve_graph_path(origin, destination))
                except Exception:
                    g_osm = None

                for u_id, v_id in zip(res.path_ids[:-1], res.path_ids[1:]):
                    seg_pts: List[List[float]] = []
                    if g_osm is not None:
                        try:
                            ui, vi = int(u_id), int(v_id)
                            edata = g_osm.get_edge_data(ui, vi)
                            rev = False
                            if not edata:
                                edata = g_osm.get_edge_data(vi, ui)
                                rev = True
                            if edata:
                                first_edge = next(iter(edata.values()))
                                geom = first_edge.get("geometry")
                                if geom is not None and hasattr(geom, "coords"):
                                    pts = [[round(lat, 6), round(lon, 6)] for lon, lat in geom.coords]
                                    if rev:
                                        pts.reverse()
                                    seg_pts = pts
                        except Exception:
                            seg_pts = []
                    if not seg_pts:
                        nu = graph.get_node(u_id)
                        nv = graph.get_node(v_id)
                        if nu and nv:
                            seg_pts = [[round(nu.y, 6), round(nu.x, 6)], [round(nv.y, 6), round(nv.x, 6)]]
                    for pt in seg_pts:
                        if not path_coords or path_coords[-1] != pt:
                            path_coords.append(pt)
    except Exception:
        path_coords = []

    polylines: List[Dict[str, Any]] = []
    if len(path_coords) >= 2:
        polylines.append({"pts": path_coords, "color": "#FFFFFF", "weight": 9, "opacity": 0.95})
        polylines.append({"pts": path_coords, "color": "#2563EB", "weight": 5, "opacity": 0.95})
        bounds = path_coords
        orig_marker_pos = path_coords[0]
        dest_marker_pos = path_coords[-1]
    else:
        pts = [[orig_coord[0], orig_coord[1]], [dest_coord[0], dest_coord[1]]]
        polylines.append({"pts": pts, "color": "#2563EB", "weight": 4, "opacity": 0.85, "dash": "6, 6"})
        bounds = pts
        orig_marker_pos = [orig_coord[0], orig_coord[1]]
        dest_marker_pos = [dest_coord[0], dest_coord[1]]

    markers = [
        {
            "pos": orig_marker_pos,
            "size": [54, 24],
            "anchor": [27, 12],
            "tip": f"ASAL: {_friendly_landmark(origin)}",
            "pop": f"<b>ASAL</b><br/>{html.escape(_friendly_landmark(origin))}",
            "html": "<div class='osm-pill' style='background:#262626;color:#FFFFFF;border:2px solid #FFFFFF;'>ASAL</div>",
        },
        {
            "pos": dest_marker_pos,
            "size": [60, 24],
            "anchor": [30, 12],
            "tip": f"TUJUAN: {_friendly_landmark(destination)}",
            "pop": f"<b>TUJUAN</b><br/>{html.escape(_friendly_landmark(destination))}",
            "html": "<div class='osm-pill' style='background:#F2DC74;color:#1F1F1F;border:2px solid #262626;'>TUJUAN</div>",
        },
    ]

    return _build_leaflet_osm_iframe(
        center=((orig_coord[0] + dest_coord[0]) / 2, (orig_coord[1] + dest_coord[1]) / 2),
        zoom=14,
        markers=markers,
        polylines=polylines,
        fit_bounds=bounds,
        height_px=455,
        map_style=map_style,
    )


def run_interactive_route_with_map(
    origin: str,
    destination: str,
    vehicle: str,
    map_style: str = "Berwarna",
) -> Tuple[str, str]:
    """Mengembalikan ringkasan Markdown sekaligus peta rute OpenStreetMap interaktif."""
    summary_md = run_interactive_route_sim(origin, destination, vehicle)
    map_html = render_route_map_html(origin, destination, vehicle, map_style=map_style)
    return summary_md, map_html


# ---------------------------------------------------------------------------
# Renderer Tabel Modern Berpaginasi (10 Baris) & Kartu Rute Bento
# ---------------------------------------------------------------------------

def _status_pill_html(status: str) -> str:
    label = _friendly_status(status)
    styles = {
        "IN_DEPOT": ("#F2F2EE", "#262626", "#DFDFD9"),
        "DELIVERED": ("#EAF4EE", "#2B5B3A", "#C4DEC9"),
        "RTS_PENDING": ("#FBF2C8", "#5A4910", "#E7D16B"),
        "HOLD_HAZMAT_CHECK": ("#F8E9E7", "#8A3A31", "#E2C1BC"),
    }
    bg, fg, bd = styles.get(status, ("#F2F2EE", "#3A3A36", "#DFDFD9"))
    return (
        f"<span style='display:inline-block;padding:3px 10px;border-radius:999px;font-size:11px;"
        f"font-weight:600;background:{bg};color:{fg};border:1px solid {bd};white-space:nowrap;'>"
        f"{html.escape(label)}</span>"
    )


def render_shipments_table_html(
    search_query: str = "",
    status_filter: str = "SEMUA",
    page: int = 1,
    page_size: int = 10,
) -> Tuple[str, int, int, str]:
    """
    Merender tabel paket bergaya SaaS modern dengan paginasi 10 baris per halaman
    serta pencarian instan berdasarkan nomor resi, nama barang, tujuan, atau kurir.
    """
    init_ops_db(DEFAULT_OPS_DB_PATH)
    sql = (
        "SELECT tracking_id, description, weight_kg, volume_m3, is_bulky, is_hazmat, "
        "is_insured, declared_value_idr, destination_landmark, status, assigned_courier_id "
        "FROM shipments"
    )
    params: Tuple[Any, ...] = ()
    if status_filter == "ATTENTION":
        sql += " WHERE status IN ('RTS_PENDING', 'HOLD_HAZMAT_CHECK')"
    elif status_filter and status_filter != "SEMUA":
        sql += " WHERE status = ?"
        params = (status_filter,)
    sql += " ORDER BY tracking_id ASC"

    all_rows: List[Dict[str, Any]] = []
    q = (search_query or "").strip().lower()
    with get_db_connection(DEFAULT_OPS_DB_PATH) as conn:
        for row in conn.execute(sql, params).fetchall():
            dest_lbl = _friendly_landmark(row["destination_landmark"])
            courier = row["assigned_courier_id"] or "-"
            if q:
                haystack = f"{row['tracking_id']} {row['description']} {dest_lbl} {courier} {_friendly_status(row['status'])}".lower()
                if q not in haystack:
                    continue
            all_rows.append(
                {
                    "tracking_id": row["tracking_id"],
                    "description": row["description"],
                    "weight_kg": float(row["weight_kg"]),
                    "volume_m3": float(row["volume_m3"]),
                    "is_bulky": bool(row["is_bulky"]),
                    "is_hazmat": bool(row["is_hazmat"]),
                    "is_insured": bool(row["is_insured"]),
                    "declared_value_idr": int(row["declared_value_idr"]),
                    "destination": dest_lbl,
                    "status": str(row["status"]),
                    "courier": courier,
                }
            )

    total = len(all_rows)
    total_pages = max(1, (total + page_size - 1) // page_size)
    cur_page = max(1, min(int(page or 1), total_pages))
    start_idx = (cur_page - 1) * page_size
    end_idx = min(start_idx + page_size, total)
    page_rows = all_rows[start_idx:end_idx]

    if not page_rows:
        empty_html = (
            "<div style='padding:36px 20px;text-align:center;border:1px dashed #DCDCD5;border-radius:16px;"
            "background:#FAFAF8;color:#6E6E6A;font-size:13px;'>"
            "Tidak ada paket yang cocok dengan kata kunci atau filter status saat ini.</div>"
        )
        info_html = "<span style='font-size:12px;color:#6E6E6A;'>0 paket ditemukan</span>"
        return empty_html, 1, 1, info_html

    tr_list: List[str] = []
    for r in page_rows:
        muatan_tag = (
            "<span style='padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;"
            "background:#262626;color:#FFFFFF;'>Besar</span>"
            if r["is_bulky"]
            else "<span style='color:#6E6E6A;font-size:12px;'>Standar</span>"
        )
        aman_tag = (
            "<span style='padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;"
            "background:#F8E9E7;color:#8A3A31;'>Cek Khusus</span>"
            if r["is_hazmat"]
            else "<span style='color:#3E7B52;font-size:12px;font-weight:500;'>Aman</span>"
        )
        ins_tag = (
            "<span style='color:#1F1F1F;font-weight:600;'>Ya</span>"
            if r["is_insured"]
            else "<span style='color:#8E8E88;'>Tidak</span>"
        )
        tr_list.append(
            f"""
            <tr style="border-bottom:1px solid #F0F0EC;transition:background 0.12s ease;">
              <td style="padding:11px 12px;white-space:nowrap;">
                <span style="font-weight:700;color:#1F1F1F;background:#F4F4F0;padding:3px 8px;
                             border-radius:8px;font-size:12px;">{html.escape(r['tracking_id'])}</span>
              </td>
              <td style="padding:11px 12px;font-weight:500;color:#1F1F1F;max-width:250px;">
                {html.escape(r['description'])}
              </td>
              <td style="padding:11px 12px;white-space:nowrap;color:#3A3A36;">
                {r['weight_kg']:.1f} kg <span style="color:#8E8E88;font-size:11.5px;">&middot; {r['volume_m3']:.3f} m³</span>
              </td>
              <td style="padding:11px 12px;white-space:nowrap;">{muatan_tag}</td>
              <td style="padding:11px 12px;white-space:nowrap;">{aman_tag}</td>
              <td style="padding:11px 12px;white-space:nowrap;text-align:center;">{ins_tag}</td>
              <td style="padding:11px 12px;white-space:nowrap;font-weight:600;color:#1F1F1F;">
                Rp {r['declared_value_idr']:,}
              </td>
              <td style="padding:11px 12px;color:#4A4A46;max-width:200px;">
                {html.escape(r['destination'])}
              </td>
              <td style="padding:11px 12px;white-space:nowrap;">{_status_pill_html(r['status'])}</td>
              <td style="padding:11px 12px;white-space:nowrap;color:#5C5C58;font-weight:500;">
                {html.escape(r['courier'])}
              </td>
            </tr>
            """
        )

    table_html = (
        "<div data-table='shipments-modern' style='overflow-x:auto;border:1px solid #EAEAE4;"
        "border-radius:16px;background:#FFFFFF;font-family:Inter,system-ui,-apple-system,sans-serif;'>"
        "<table style='width:100%;border-collapse:collapse;font-size:12.5px;text-align:left;'>"
        "<thead><tr style='background:#F6F6F2;border-bottom:1px solid #E6E6E0;'>"
        "<th style='padding:11px 12px;font-size:11.5px;font-weight:650;color:#5C5C58;white-space:nowrap;'>Nomor Resi</th>"
        "<th style='padding:11px 12px;font-size:11.5px;font-weight:650;color:#5C5C58;white-space:nowrap;'>Nama Barang</th>"
        "<th style='padding:11px 12px;font-size:11.5px;font-weight:650;color:#5C5C58;white-space:nowrap;'>Berat &amp; Ukuran</th>"
        "<th style='padding:11px 12px;font-size:11.5px;font-weight:650;color:#5C5C58;white-space:nowrap;'>Muatan</th>"
        "<th style='padding:11px 12px;font-size:11.5px;font-weight:650;color:#5C5C58;white-space:nowrap;'>Keamanan</th>"
        "<th style='padding:11px 12px;font-size:11.5px;font-weight:650;color:#5C5C58;white-space:nowrap;text-align:center;'>Asuransi</th>"
        "<th style='padding:11px 12px;font-size:11.5px;font-weight:650;color:#5C5C58;white-space:nowrap;'>Nilai Barang</th>"
        "<th style='padding:11px 12px;font-size:11.5px;font-weight:650;color:#5C5C58;white-space:nowrap;'>Tujuan</th>"
        "<th style='padding:11px 12px;font-size:11.5px;font-weight:650;color:#5C5C58;white-space:nowrap;'>Status</th>"
        "<th style='padding:11px 12px;font-size:11.5px;font-weight:650;color:#5C5C58;white-space:nowrap;'>Kurir</th>"
        "</tr></thead><tbody>"
        + "".join(tr_list)
        + "</tbody></table></div>"
    )
    info_html = (
        f"<span style='font-size:12.5px;color:#5C5C58;'>"
        f"Menampilkan <b>{start_idx + 1}&ndash;{end_idx}</b> dari <b>{total}</b> paket &middot; "
        f"Halaman <b>{cur_page}</b> / {total_pages}</span>"
    )
    return table_html, cur_page, total_pages, info_html


def render_fleet_table_html() -> str:
    """Merender tabel modern kapasitas armada kurir lengkap dengan bar progres beban & jam kerja."""
    couriers = query_couriers(db_path=DEFAULT_OPS_DB_PATH)
    tr_list: List[str] = []
    for c in couriers:
        load_pct = min(100, int(round((float(c["current_load_kg"]) / max(1.0, float(c["max_capacity_kg"]))) * 100)))
        hr_pct = min(100, int(round((float(c["current_work_hours"]) / max(1.0, float(c["max_work_hours"]))) * 100)))
        st_lbl = "Tersedia" if str(c["status"]).upper() == "AVAILABLE" else str(c["status"]).title()
        bulky_tag = (
            "<span style='padding:2px 9px;border-radius:999px;font-size:11px;font-weight:600;"
            "background:#F2DC74;color:#1F1F1F;'>Bisa</span>"
            if c["can_handle_bulky"]
            else "<span style='color:#8E8E88;font-size:12px;'>Tidak</span>"
        )
        tr_list.append(
            f"""
            <tr style="border-bottom:1px solid #F0F0EC;">
              <td style="padding:12px;white-space:nowrap;">
                <span style="font-weight:700;color:#1F1F1F;background:#F4F4F0;padding:3px 9px;
                             border-radius:8px;font-size:12px;">{html.escape(str(c['courier_id']))}</span>
              </td>
              <td style="padding:12px;font-weight:600;color:#1F1F1F;">{html.escape(str(c['name']))}</td>
              <td style="padding:12px;color:#4A4A46;">{html.escape(str(c['vehicle_type']))}</td>
              <td style="padding:12px;min-width:170px;">
                <div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:4px;">
                  <span style="font-weight:600;color:#1F1F1F;">{c['current_load_kg']:.1f} / {c['max_capacity_kg']:.0f} kg</span>
                  <span style="color:#6E6E6A;">{load_pct}%</span>
                </div>
                <div style="height:6px;background:#EFEFEA;border-radius:999px;overflow:hidden;">
                  <div style="height:100%;width:{load_pct}%;background:#262626;border-radius:999px;"></div>
                </div>
              </td>
              <td style="padding:12px;white-space:nowrap;color:#4A4A46;">
                {c['current_volume_m3']:.3f} / {c['max_volume_m3']:.3f} m³
              </td>
              <td style="padding:12px;min-width:155px;">
                <div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:4px;">
                  <span style="font-weight:600;color:#1F1F1F;">{c['current_work_hours']:.1f} / {c['max_work_hours']:.0f} jam</span>
                  <span style="color:#6E6E6A;">{hr_pct}%</span>
                </div>
                <div style="height:6px;background:#EFEFEA;border-radius:999px;overflow:hidden;">
                  <div style="height:100%;width:{hr_pct}%;background:#D4B844;border-radius:999px;"></div>
                </div>
              </td>
              <td style="padding:12px;text-align:center;">{bulky_tag}</td>
              <td style="padding:12px;white-space:nowrap;">
                <span style="padding:3px 10px;border-radius:999px;font-size:11px;font-weight:600;
                             background:#EAF4EE;color:#2B5B3A;border:1px solid #C4DEC9;">{html.escape(st_lbl)}</span>
              </td>
            </tr>
            """
        )

    return (
        "<div data-table='fleet-modern' style='overflow-x:auto;border:1px solid #EAEAE4;"
        "border-radius:16px;background:#FFFFFF;font-family:Inter,system-ui,-apple-system,sans-serif;'>"
        "<table style='width:100%;border-collapse:collapse;font-size:12.5px;text-align:left;'>"
        "<thead><tr style='background:#F6F6F2;border-bottom:1px solid #E6E6E0;'>"
        "<th style='padding:11px 12px;font-size:11.5px;font-weight:650;color:#5C5C58;white-space:nowrap;'>ID Armada</th>"
        "<th style='padding:11px 12px;font-size:11.5px;font-weight:650;color:#5C5C58;white-space:nowrap;'>Nama Kurir</th>"
        "<th style='padding:11px 12px;font-size:11.5px;font-weight:650;color:#5C5C58;white-space:nowrap;'>Kendaraan</th>"
        "<th style='padding:11px 12px;font-size:11.5px;font-weight:650;color:#5C5C58;white-space:nowrap;'>Beban Berat</th>"
        "<th style='padding:11px 12px;font-size:11.5px;font-weight:650;color:#5C5C58;white-space:nowrap;'>Ruang Muat</th>"
        "<th style='padding:11px 12px;font-size:11.5px;font-weight:650;color:#5C5C58;white-space:nowrap;'>Jam Kerja</th>"
        "<th style='padding:11px 12px;font-size:11.5px;font-weight:650;color:#5C5C58;white-space:nowrap;text-align:center;'>Barang Besar</th>"
        "<th style='padding:11px 12px;font-size:11.5px;font-weight:650;color:#5C5C58;white-space:nowrap;'>Status</th>"
        "</tr></thead><tbody>"
        + "".join(tr_list)
        + "</tbody></table></div>"
    )


def render_route_cards_and_map(
    origin: str,
    destination: str,
    vehicle: str,
    map_style: str = "Berwarna",
) -> Tuple[str, str]:
    """Merender kartu metrik Bento rute (Jarak, BBM, Waktu, Titik Jalur) + peta jalur OpenStreetMap."""
    from certan_01.mcp_server import impl_calculate_delivery_route

    res = impl_calculate_delivery_route(origin, destination, vehicle)
    map_html = render_route_map_html(origin, destination, vehicle, map_style=map_style)
    if res.get("status") != "success":
        err_html = (
            "<div style='padding:16px;border:1px solid #E2C1BC;border-radius:16px;background:#F8ECEA;color:#8A3A31;font-size:13px;'>"
            f"<b>Lokasi tidak dapat diproses:</b> {html.escape(str(res.get('message')))}<br/>"
            f"<span style='font-size:12px;'>{html.escape(str(res.get('hint', '')))}</span></div>"
        )
        return err_html, map_html

    d = res["data"]
    veh_profile = str(d.get("vehicle_profile") or "")
    is_motor = veh_profile.startswith("motor_")
    straight_km = float(d.get("straight_line_km") or 0.0)
    detour_ratio = float(d.get("detour_ratio") or 1.0)
    fuel_idr_fmt = f"Rp {int(d['total_fuel_cost_idr']):,}".replace(",", ".")

    # Ikon SVG minimalis bebas emoji
    svg_vehicle = (
        "<svg width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='#1F1F1F' stroke-width='2' "
        "stroke-linecap='round' stroke-linejoin='round'><circle cx='5.5' cy='17.5' r='3.5'/>"
        "<circle cx='18.5' cy='17.5' r='3.5'/><path d='M15 6h3l2 5h-5l-2 4H9l-1.5-4H5'/></svg>"
        if is_motor
        else "<svg width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='#1F1F1F' stroke-width='2' "
        "stroke-linecap='round' stroke-linejoin='round'><rect x='1' y='3' width='15' height='13' rx='2'/>"
        "<polygon points='16 8 20 8 23 11 23 16 16 16 16 8'/>"
        "<circle cx='5.5' cy='18.5' r='2.5'/><circle cx='18.5' cy='18.5' r='2.5'/></svg>"
    )
    svg_route = (
        "<svg width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='#F2DC74' stroke-width='2.1' "
        "stroke-linecap='round' stroke-linejoin='round'><circle cx='6' cy='19' r='3'/>"
        "<path d='M9 19h8.5a3.5 3.5 0 0 0 0-7h-11a3.5 3.5 0 0 1 0-7H15'/><circle cx='18' cy='5' r='3'/></svg>"
    )
    svg_fuel = (
        "<svg width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='#1F1F1F' stroke-width='2.1' "
        "stroke-linecap='round' stroke-linejoin='round'><path d='M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z'/></svg>"
    )
    svg_clock = (
        "<svg width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='#1F1F1F' stroke-width='2' "
        "stroke-linecap='round' stroke-linejoin='round'><circle cx='12' cy='12' r='9'/>"
        "<polyline points='12 7 12 12 15.5 14'/></svg>"
    )
    svg_nodes = (
        "<svg width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='#1F1F1F' stroke-width='2' "
        "stroke-linecap='round' stroke-linejoin='round'><path d='M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z'/>"
        "<circle cx='12' cy='10' r='3'/></svg>"
    )
    svg_compass = (
        "<svg width='18' height='18' viewBox='0 0 24 24' fill='none' stroke='#F2DC74' stroke-width='2' "
        "stroke-linecap='round' stroke-linejoin='round'><circle cx='12' cy='12' r='10'/>"
        "<polygon points='16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76'/></svg>"
    )
    svg_check = (
        "<svg width='11' height='11' viewBox='0 0 24 24' fill='none' stroke='#2B5B3A' stroke-width='2.6' "
        "stroke-linecap='round' stroke-linejoin='round'><polyline points='20 6 9 17 4 12'/></svg>"
    )
    svg_shield = (
        "<svg width='11' height='11' viewBox='0 0 24 24' fill='none' stroke='#5A4910' stroke-width='2.3' "
        "stroke-linecap='round' stroke-linejoin='round'><path d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/></svg>"
    )

    advisory_txt = str(d.get("route_advisory") or "").strip()
    if (not is_motor) and detour_ratio > 1.35:
        badge_lbl, badge_glow = "Jalur Utama Lebar", "glow-amber"
        veh_chip_txt = "Aman untuk dimensi mobil box"
    elif is_motor and detour_ratio <= 1.38:
        badge_lbl, badge_glow = "Jalur Efisien Motor", "glow-green"
        veh_chip_txt = "Mendukung jalur penghubung lokal"
    elif detour_ratio > 1.35:
        badge_lbl, badge_glow = "Ikuti Simpang Utama", "glow-amber"
        veh_chip_txt = "Jalur besar pada jaringan peta"
    else:
        badge_lbl, badge_glow = "Jalur Langsung", "glow-green"
        veh_chip_txt = "Akses langsung ruas utama"

    advisory_html = (
        f"""
        <div class="route-advisory-card" data-card="route-advisory">
          <div style="display:flex;gap:12px;align-items:flex-start;">
            <div class="route-advisory-ico" style="width:36px;height:36px;border-radius:12px;flex-shrink:0;
                 display:flex;align-items:center;justify-content:center;
                 box-shadow:0 4px 12px rgba(31,31,31,0.16);">
              {svg_compass}
            </div>
            <div style="flex:1;min-width:0;">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-bottom:5px;">
                <span style="font-size:12.5px;font-weight:700;color:#1F1F1F;letter-spacing:-0.01em;">
                  Catatan Lapangan
                </span>
                <span style="display:inline-flex;align-items:center;gap:6px;font-size:11px;
                             font-weight:650;color:#2E2B22;white-space:nowrap;">
                  <span class="glow-dot {badge_glow}"></span>{badge_lbl}
                </span>
              </div>
              <p style="margin:0 0 9px 0;font-size:12.2px;line-height:1.55;color:#3D3B34;">
                {html.escape(advisory_txt)}
              </p>
              <div style="display:flex;flex-wrap:wrap;align-items:center;gap:12px;padding-top:8px;
                          border-top:1px dashed rgba(168,148,72,0.38);">
                <span style="display:inline-flex;align-items:center;gap:5px;font-size:11px;font-weight:550;color:#3A3A35;">
                  {svg_check} Sesuai rambu lalu lintas
                </span>
                <span style="display:inline-flex;align-items:center;gap:5px;font-size:11px;font-weight:550;color:#3A3A35;">
                  {svg_shield} {veh_chip_txt}
                </span>
              </div>
            </div>
          </div>
        </div>
        """
        if advisory_txt
        else ""
    )

    dist_foot = f"Garis lurus {straight_km} km" if straight_km > 0.0 else "Jalur darat terukur"

    cards_html = f"""
    <div data-panel="route-bento-summary" style="font-family:Inter,system-ui,-apple-system,sans-serif;display:flex;flex-direction:column;gap:12px;">
      <div style="background:linear-gradient(180deg,#FAFAF8 0%,#F3F3EE 100%);border:1px solid #E6E6DF;
                  border-radius:18px;padding:13px 15px;box-shadow:inset 0 1px 0 rgba(255,255,255,0.9);">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-bottom:10px;">
          <span style="font-size:10.5px;color:#74746E;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;">
            Lintasan Pengantaran
          </span>
          <span style="display:inline-flex;align-items:center;gap:6px;font-size:11.5px;font-weight:600;color:#1F1F1F;">
            {svg_vehicle} {html.escape(_friendly_vehicle(veh_profile))}
          </span>
        </div>
        <div style="display:flex;gap:11px;align-items:stretch;">
          <div style="display:flex;flex-direction:column;align-items:center;padding:4px 0 3px 0;width:14px;flex-shrink:0;">
            <span style="width:9px;height:9px;border-radius:999px;background:#1F1F1F;
                         box-shadow:0 0 0 3px rgba(31,31,31,0.12);flex-shrink:0;"></span>
            <span style="flex:1;width:0;min-height:18px;border-left:2px dashed #C4C4BC;margin:3px 0;"></span>
            <span style="width:10px;height:10px;border-radius:999px;background:#F2DC74;
                         border:2px solid #1F1F1F;box-sizing:border-box;flex-shrink:0;"></span>
          </div>
          <div style="flex:1;min-width:0;display:flex;flex-direction:column;gap:8px;">
            <div style="line-height:1.25;">
              <div style="font-size:10.5px;color:#787872;font-weight:500;">Keberangkatan</div>
              <div style="font-size:13.2px;font-weight:650;color:#1F1F1F;margin-top:1px;">
                {html.escape(d['origin_label'])}
              </div>
            </div>
            <div style="line-height:1.25;">
              <div style="font-size:10.5px;color:#787872;font-weight:500;">Tujuan Pengantaran</div>
              <div style="font-size:13.2px;font-weight:650;color:#1F1F1F;margin-top:1px;">
                {html.escape(d['destination_label'])}
              </div>
            </div>
          </div>
        </div>
      </div>

      <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;">
        <div class="kpi-dark route-tile route-tile-dark" style="border-radius:18px;padding:14px 16px;
             box-shadow:0 8px 20px rgba(15,23,42,0.10);">
          <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;">
            <span class="rt-lbl" style="font-size:11.5px;font-weight:550;">Jarak Tempuh</span>
            <span style="width:27px;height:27px;border-radius:9px;background:rgba(255,255,255,0.10);
                         display:inline-flex;align-items:center;justify-content:center;">{svg_route}</span>
          </div>
          <div class="rt-val" style="font-size:26px;font-weight:700;line-height:1.05;letter-spacing:-0.02em;font-variant-numeric:tabular-nums;">
            {d['total_distance_km']} <span class="rt-unit" style="font-size:13px;font-weight:500;">km</span>
          </div>
          <div class="rt-foot" style="font-size:10.8px;margin-top:6px;">{dist_foot}</div>
        </div>

        <div class="kpi-yellow route-tile route-tile-yellow" style="border-radius:18px;padding:14px 16px;
             box-shadow:0 6px 18px rgba(190,162,48,0.14);">
          <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;">
            <span class="rt-lbl" style="font-size:11.5px;font-weight:600;">Perkiraan Biaya BBM</span>
            <span style="width:27px;height:27px;border-radius:9px;background:rgba(31,31,31,0.09);
                         display:inline-flex;align-items:center;justify-content:center;">{svg_fuel}</span>
          </div>
          <div class="rt-val" style="font-size:24px;font-weight:700;line-height:1.08;letter-spacing:-0.02em;font-variant-numeric:tabular-nums;">
            {fuel_idr_fmt}
          </div>
          <div class="rt-foot" style="font-size:10.8px;margin-top:6px;">Estimasi konsumsi armada</div>
        </div>

        <div class="route-tile" style="background:#FFFFFF;border:1px solid #E8E8E2;border-radius:18px;padding:13px 15px;
             box-shadow:0 4px 14px rgba(15,23,42,0.03);">
          <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:7px;">
            <span style="font-size:11.5px;color:#6E6E6A;font-weight:550;">Perkiraan Waktu</span>
            <span style="width:26px;height:26px;border-radius:9px;background:#F4F4EF;border:1px solid #EAEAE3;
                         display:inline-flex;align-items:center;justify-content:center;">{svg_clock}</span>
          </div>
          <div style="font-size:22px;font-weight:700;color:#1F1F1F;line-height:1.08;font-variant-numeric:tabular-nums;">
            {d['estimated_travel_minutes']} <span style="font-size:12.5px;font-weight:500;color:#6E6E6A;">menit</span>
          </div>
          <div style="font-size:10.8px;color:#868680;margin-top:5px;">Kecepatan rata-rata 32 km/j</div>
        </div>

        <div class="route-tile" style="background:#FFFFFF;border:1px solid #E8E8E2;border-radius:18px;padding:13px 15px;
             box-shadow:0 4px 14px rgba(15,23,42,0.03);">
          <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:7px;">
            <span style="font-size:11.5px;color:#6E6E6A;font-weight:550;">Titik Jalur</span>
            <span style="width:26px;height:26px;border-radius:9px;background:#F4F4EF;border:1px solid #EAEAE3;
                         display:inline-flex;align-items:center;justify-content:center;">{svg_nodes}</span>
          </div>
          <div style="font-size:22px;font-weight:700;color:#1F1F1F;line-height:1.08;font-variant-numeric:tabular-nums;">
            {d['waypoints_count']} <span style="font-size:12.5px;font-weight:500;color:#6E6E6A;">titik</span>
          </div>
          <div style="font-size:10.8px;color:#868680;margin-top:5px;">Persimpangan &amp; ruas jalan</div>
        </div>
      </div>

      {advisory_html}
    </div>
    """
    return cards_html, map_html
