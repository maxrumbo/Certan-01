"""
generate_m4_figures.py
----------------------
Menghasilkan 3 gambar publikasi resmi 300 DPI untuk Laporan Milestone 4:
  1. reports/figures/m4_arsitektur_empat_lapisan.png : Diagram Arsitektur 4 Lapisan Terpadu
     (M4 ReAct Agent + FastMCP -> M3 ChromaDB + SQLite Ops + M2 CSP + M1 A*).
  2. reports/figures/m4_react_self_correction_flow.png : Diagram Alur Siklus ReAct
     Thought-Action-Observation & Mekanisme Autonomous Self-Correction (SC04).
  3. reports/figures/m4_evaluation_metrics_chart.png : Grafik Evaluasi Empiris 6 Skenario Live
     (Jumlah Langkah ReAct, Tools Dipanggil, dan Latensi per Skenario dari benchmark_m4_agent.csv).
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
BENCHMARK_CSV = ROOT / "reports" / "benchmark_m4_agent.csv"


def generate_four_layer_architecture() -> None:
    """Gambar 1: Diagram Arsitektur 4 Lapisan Sistem Agen Cerdas CERTAN-01."""
    fig, ax = plt.subplots(figsize=(13.0, 8.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    def draw_box(x, y, w, h, title, subtitle, bg, border, title_color="#0F172A"):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=bg, edgecolor=border, linewidth=1.8, zorder=3
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="center",
                fontsize=10.2, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + (h - 0.50) / 2, subtitle, ha="center", va="center",
                fontsize=8.6, color="#1E293B", linespacing=1.35, zorder=4)

    def draw_arrow(x1, y1, x2, y2, label="", color="#334155"):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=7,head_width=4.5",
            linewidth=1.7, color=color, zorder=5
        )
        ax.add_patch(arr)
        if label:
            ax.text((x1 + x2) / 2 + 0.12, (y1 + y2) / 2, label,
                    fontsize=8.0, fontweight="bold", color=color, ha="left", va="center", zorder=6)

    # Judul utama
    ax.text(6.5, 7.85, "ARSITEKTUR 4 LAPISAN AGEN CERDAS ENTERPRISE CERTAN-01 (MILESTONE 4)",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0F172A")
    ax.text(6.5, 7.50, "Integrasi ReAct Agent (Google Gemini SDK) + FastMCP + ChromaDB RAG (M3) + SQLite + CSP (M2) + A* Search (M1)",
            ha="center", va="center", fontsize=9.2, color="#475569")

    # Lapisan 4A: ReAct Agent Core
    draw_box(
        1.5, 5.75, 10.0, 1.45,
        "LAPISAN 4A — MODUL AGEN REACT OTONOM (src/certan_01/agent_core.py)",
        "LLM: Google Gemini via SDK resmi google-genai (Resilient Flash Fallback)\n"
        "Siklus Thought -> Action -> Observation | Self-Correction Mandiri | Anti-Infinite-Loop Guard\n"
        "Grounded Generation: Sitasi Inline Wajib [Sumber: file | Chunk: id] & Safe Refusal (OOD / Missing Data)",
        bg="#EFF6FF", border="#1D4ED8", title_color="#1E3A8A"
    )

    # Lapisan 4B: FastMCP Server
    draw_box(
        1.5, 3.65, 10.0, 1.45,
        "LAPISAN 4B — SERVER ALAT BISNIS FASTMCP (src/certan_01/mcp_server.py)",
        "Standar Model Context Protocol (FastMCP + fastmcp.Client) | Validasi JSON Ketat (Pydantic v2)\n"
        "6 Tools Modular: search_sop_knowledge_base (Hybrid RAG), get_shipment_details, check_fleet_status,\n"
        "calculate_delivery_route, validate_dispatch_csp, calculate_insurance_claim | Error Hints Anti-Crash",
        bg="#F0FDF4", border="#15803D", title_color="#14532D"
    )

    draw_arrow(5.2, 5.75, 5.2, 5.10, "JSON Action Call", "#1D4ED8")
    draw_arrow(7.8, 5.10, 7.8, 5.75, "Observation + Error Hint", "#15803D")

    # 4 Modul Bawah (Lapisan 3, Ops DB, Lapisan 2, Lapisan 1)
    draw_box(
        0.4, 0.55, 2.85, 2.35,
        "LAPISAN 3 (M3)\nVector KB ChromaDB",
        "28 Dokumen Otoritatif\n2.721 Chunks (12 Kategori)\nall-MiniLM-L6-v2 Offline\nCosine Similarity + Sitasi",
        bg="#FEF3C7", border="#B45309", title_color="#78350F"
    )
    draw_box(
        3.5, 0.55, 2.85, 2.35,
        "DATABASE OPS\nSQLite Transaksional",
        "data/logistics_ops.db\n50 Resi Laguboti-Balige\n5 Armada Kurir & Klaim\nParameterized SQL Aman",
        bg="#F3E8FF", border="#7E22CE", title_color="#581C87"
    )
    draw_box(
        6.6, 0.55, 2.85, 2.35,
        "LAPISAN 2 (M2)\nCSP Solver Armada",
        "AC-3 + Forward Checking\nMRV & Fleet-Tiered LCV\nBerat + Volume m3 + Bulky\nJam Kerja & Istirahat UU13",
        bg="#ECFEFF", border="#0E7490", title_color="#155E75"
    )
    draw_box(
        9.7, 0.55, 2.9, 2.35,
        "LAPISAN 1 (M1)\nA* Pathfinder OSM",
        "Jaringan Jalan OSM\nKoridor Laguboti-Balige\nHeuristik Euclidean Valid\nBiaya BBM Riil per Profil",
        bg="#FFF1F2", border="#BE123C", title_color="#881337"
    )

    for cx, col in [(1.82, "#B45309"), (4.92, "#7E22CE"), (8.02, "#0E7490"), (11.15, "#BE123C")]:
        draw_arrow(cx, 3.65, cx, 2.90, "", col)
        draw_arrow(cx + 0.18, 2.90, cx + 0.18, 3.65, "", col)

    out_path = FIGURES_DIR / "m4_arsitektur_empat_lapisan.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[+] Berhasil membuat: {out_path}")


def generate_react_self_correction_flow() -> None:
    """Gambar 2: Diagram Siklus ReAct & Mekanisme Autonomous Self-Correction (Bukti SC04)."""
    fig, ax = plt.subplots(figsize=(12.5, 6.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(6.25, 5.85, "ALUR PENALARAN REACT & AUTONOMOUS SELF-CORRECTION (SKENARIO SC04)",
            ha="center", va="center", fontsize=12.0, fontweight="bold", color="#0F172A")
    ax.text(6.25, 5.50, "Pemulihan Mandiri dari VALIDATION_ERROR FastMCP Tanpa Intervensi Manusia (Latensi Total: 67,0 detik | 3 Langkah)",
            ha="center", va="center", fontsize=9.0, color="#475569")

    steps = [
        (0.4, 3.1, 3.5, 1.9, "STEP 1 — THOUGHT & ACTION AWAL",
         "User: 'Rute dari Hub JNE ke\nRumah Makan BPK Fly Over'\nAction: calculate_delivery_route\ndest: 'rumah_makan_bpk_fly_over'",
         "#EFF6FF", "#1D4ED8"),
        (4.5, 3.1, 3.5, 1.9, "OBSERVATION 1 — VALIDATION ERROR",
         "FastMCP (Pydantic v2) menolak!\nerror_code: VALIDATION_ERROR\nhint: Gunakan key baku terdekat\n-> ['rm_bpk_flyover']",
         "#FEF2F2", "#DC2626"),
        (8.6, 3.1, 3.5, 1.9, "STEP 2 — SELF-CORRECTION",
         "Agen membaca hint error!\nAction: calculate_delivery_route\ndest: 'rm_bpk_flyover'\nvehicle: 'motor_matik_kurir'",
         "#FFFBEB", "#D97706"),
        (2.4, 0.5, 3.6, 1.85, "OBSERVATION 2 — A* SUKSES",
         "Status: success (M1 A* Search)\nJarak: 1,38 km | BBM: Rp 378\nWaktu: 2,6 menit | 13 waypoints\nNodes expanded: 32 simpul",
         "#F0FDF4", "#15803D"),
        (6.7, 0.5, 3.8, 1.85, "STEP 3 — FINAL ANSWER TERVERIFIKASI",
         "Agen menyintesis jawaban akurat\nberbasis fakta Observation A*.\nSelfCorrection: Triggered=True,\nSucceeded=True | Status=PASS",
         "#F0F9FF", "#0284C7"),
    ]

    for x, y, w, h, title, body, bg, border in steps:
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.10,rounding_size=0.16",
            facecolor=bg, edgecolor=border, linewidth=1.8, zorder=3
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center",
                fontsize=8.8, fontweight="bold", color=border, zorder=4)
        ax.text(x + w / 2, y + (h - 0.42) / 2, body, ha="center", va="center",
                fontsize=8.2, color="#0F172A", linespacing=1.35, zorder=4)

    arrows = [
        (3.9, 4.05, 4.5, 4.05, "#1D4ED8"),
        (8.0, 4.05, 8.6, 4.05, "#DC2626"),
        (10.35, 3.1, 4.2, 2.35, "#D97706"),
        (6.0, 1.42, 6.7, 1.42, "#15803D"),
    ]
    for x1, y1, x2, y2, col in arrows:
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=7,head_width=4.5",
                              linewidth=1.8, color=col, zorder=5)
        ax.add_patch(arr)

    out_path = FIGURES_DIR / "m4_react_self_correction_flow.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[+] Berhasil membuat: {out_path}")


def generate_evaluation_metrics_chart() -> None:
    """Gambar 3: Grafik Evaluasi Empiris 6 Skenario Live dari benchmark_m4_agent.csv."""
    rows: List[Dict[str, str]] = []
    with open(BENCHMARK_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    labels = [
        "SC01: RAG SOP\n(Grounded Citations)",
        "SC02: MCP SQLite\n(Resi & Klaim)",
        "SC03: Multi-Hop\n(DB+RAG+CSP+A*)",
        "SC04: Self-Correction\n(Error -> Recovery)",
        "SC05: Safe Refusal\n(Out-of-Domain)",
        "SC06: Safe Refusal\n(Resi Fiktif)",
    ]
    steps = [int(r["total_steps"]) for r in rows]
    tools = [int(r["tools_count"]) for r in rows]
    lat_sec = [float(r["total_latency_ms"]) / 1000.0 for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    y = np.arange(len(labels))
    bar_h = 0.35

    # Panel kiri: Langkah ReAct & Jumlah Tools Unik
    ax1.set_facecolor("#F8FAFC")
    b1 = ax1.barh(y - bar_h / 2, steps, height=bar_h, color="#1D4ED8", edgecolor="#0F172A", label="Total Langkah ReAct")
    b2 = ax1.barh(y + bar_h / 2, tools, height=bar_h, color="#0D9488", edgecolor="#0F172A", label="Tools MCP Unik Dipanggil")

    for bar in b1:
        w = bar.get_width()
        ax1.text(w + 0.12, bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", fontsize=8.8, fontweight="bold", color="#1E3A8A")
    for bar in b2:
        w = bar.get_width()
        ax1.text(w + 0.12, bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", fontsize=8.8, fontweight="bold", color="#115E59")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8, color="#0F172A")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 7.5)
    ax1.set_xlabel("Jumlah Langkah / Alat MCP", fontsize=9.8, fontweight="bold", color="#0F172A")
    ax1.set_title("Efisiensi Penalaran ReAct & Orkestrasi Tool\n(6/6 Skenario PASS — 0 Infinite Loop)", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax1.grid(axis="x", linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=8.5, facecolor="#FFFFFF")

    # Panel kanan: Latensi End-to-End per Skenario (detik)
    ax2.set_facecolor("#F8FAFC")
    colors = ["#2563EB", "#0284C7", "#0D9488", "#D97706", "#16A34A", "#7C3AED"]
    b3 = ax2.barh(y, lat_sec, height=0.52, color=colors, edgecolor="#0F172A")

    for i, bar in enumerate(b3):
        w = bar.get_width()
        extra = ""
        if rows[i]["self_correction_succeeded"] == "True":
            extra = " [Self-Corrected]"
        elif rows[i]["is_safe_refusal"] == "True":
            extra = " [Safe Refusal]"
        elif int(rows[i]["citations_count"]) > 0:
            extra = f" [{rows[i]['citations_count']} Sitasi]"
        ax2.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}s{extra}", va="center", fontsize=8.5, fontweight="bold", color="#0F172A")

    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in labels])
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(lat_sec) * 1.42)
    ax2.set_xlabel("Latensi End-to-End API Live (Detik)", fontsize=9.8, fontweight="bold", color="#0F172A")
    ax2.set_title("Latensi & Status Audit Grounding per Skenario\n(Eksekusi Live Google Gemini + FastMCP)", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax2.grid(axis="x", linestyle=":", alpha=0.6)

    fig.suptitle("Hasil Benchmark Empiris Orkestrasi Agen Cerdas CERTAN-01 (Milestone 4)",
                 fontsize=12.5, fontweight="bold", color="#0F172A", y=1.02)

    out_path = FIGURES_DIR / "m4_evaluation_metrics_chart.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[+] Berhasil membuat: {out_path}")


def main() -> None:
    generate_four_layer_architecture()
    generate_react_self_correction_flow()
    generate_evaluation_metrics_chart()


if __name__ == "__main__":
    main()
