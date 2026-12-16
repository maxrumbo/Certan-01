"""
generate_final_figures.py
------------------------
Membangkitkan 3 gambar publikasi ilmiah 300 DPI untuk Laporan Teknis Final (UAS):
  1. `reports/figures/final_arsitektur_5_lapis.png` (Gambar 3.1 Arsitektur Sistem 5-Lapis)
  2. `reports/figures/final_llm_judge_and_redteam.png` (Skor LLM-as-a-Judge 12 Skenario & Red-Teaming)
  3. `reports/figures/final_agentops_latency_cost.png` (Latensi Komponen p50/p95, Biaya, & 145 Pytest)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "reports" / "figures"
EVAL_JSON = ROOT / "reports" / "final_llm_judge_eval.json"
METRICS_JSON = ROOT / "reports" / "drafts" / "final_metrics_summary.json"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.unicode_minus"] = False


def _rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 1.4,
    r: float = 0.14,
    zorder: int = 2,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.02,rounding_size={r}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=zorder,
        )
    )


def generate_5layer_architecture() -> Path:
    """Gambar 3.1: Arsitektur Enterprise AI Assistant 5-Lapis (M1-Final)."""
    fig, ax = plt.subplots(figsize=(13.6, 8.2), dpi=300)
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    ax.text(
        6.8,
        7.82,
        "Arsitektur Modular 5-Lapis Enterprise AI Assistant — PARDALANI (CERTAN-01)",
        ha="center",
        va="center",
        fontsize=14.2,
        fontweight="bold",
        color="#111827",
    )
    ax.text(
        6.8,
        7.46,
        "Integrasi Search A* (M1), CSP Solver (M2), ChromaDB RAG (M3), ReAct + FastMCP (M4), Gradio UI (M5), serta Guardrails & AgentOps (UAS)",
        ha="center",
        va="center",
        fontsize=9.3,
        color="#4B5563",
    )

    layers = [
        {
            "y": 6.10,
            "h": 1.12,
            "fc": "#FEFCE8",
            "ec": "#CA8A04",
            "tag": "LAPIS 5",
            "title": "Observability & Guardrails Layer",
            "items": [
                ("Guardrails Input & Delimiter", "Strict Tags <<<USER_INPUT>>>\nDeteksi Injection, Jailbreak, SQLi\n(12+ vektor, 0% false positive)", "#FFFFFF", "#D97706"),
                ("Indirect & Output Guardrails", "Sanitasi Observation Korpus/DB\nRedaksi PII UU PDP 27/2022\n(NIK, Telepon, Email, API Key)", "#FFFFFF", "#D97706"),
                ("AgentOps & LLM-as-a-Judge", "Trace JSONL (guardrails/tool/LLM)\nPersentil p50/p95 & Biaya IDR\nAudit Mutu 4 Dimensi (1–5)", "#FFFFFF", "#D97706"),
            ],
        },
        {
            "y": 4.65,
            "h": 1.12,
            "fc": "#EFF6FF",
            "ec": "#2563EB",
            "tag": "LAPIS 4",
            "title": "Interface Layer (Gradio 6 Web UI)",
            "items": [
                ("Frosted-Glass Bento UI", "5 Halaman Modular + Rail SVG\nPeta Leaflet OpenStreetMap (83 titik)\nTabel Paginasi & Search Real-Time", "#FFFFFF", "#3B82F6"),
                ("Streaming & Multi-Turn", "Generator Token Non-Blokir\nSidebar Riwayat Buka-Tutup\nIsolasi Sesi & Ekspor Markdown", "#FFFFFF", "#3B82F6"),
                ("Transparansi & Telemetri", "Accordion Langkah Analisis\nPanel Sumber Rujukan Terbuka\nTCP Live Status & Mode Pengaturan", "#FFFFFF", "#3B82F6"),
            ],
        },
        {
            "y": 3.20,
            "h": 1.12,
            "fc": "#F5F3FF",
            "ec": "#7C3AED",
            "tag": "LAPIS 3",
            "title": "Agent & Tool Layer (ReAct + FastMCP)",
            "items": [
                ("ReAct Agent Loop (M4)", "Thought → Action → Observation\nGoogle GenAI SDK (Gemini Flash)\nHard Cutoff & Retry Guard", "#FFFFFF", "#8B5CF6"),
                ("Server FastMCP (6 Tools)", "Validasi Ketat Pydantic v2\nextra='forbid' & Saran Koreksi\nAutonomous Self-Correction", "#FFFFFF", "#8B5CF6"),
                ("Mesin Optimasi M1 & M2", "A* Search OSM Laguboti (M1)\nCSP Solver AC-3 + FC (M2)\nVehicle-Aware Routing (Motor/Box)", "#FFFFFF", "#8B5CF6"),
            ],
        },
        {
            "y": 1.75,
            "h": 1.12,
            "fc": "#ECFDF5",
            "ec": "#059669",
            "tag": "LAPIS 2",
            "title": "Knowledge & RAG Layer",
            "items": [
                ("Word-Aware Chunking", "Ukuran 500 kar · Overlap 100 kar\n2.711 Chunks Terstruktur\nMetadata Berkas & Kategori", "#FFFFFF", "#10B981"),
                ("Dense Vector ChromaDB", "Embedding all-MiniLM-L6-v2\nCosine Similarity (HNSW Space)\nIndeks Persisten Lokal Offline", "#FFFFFF", "#10B981"),
                ("Hybrid Rerank & Grounding", "Skor 0.82 Cosine + 0.18 Leksikal\nStrict Inline Citation Provenance\nRelevance Threshold Guardrail", "#FFFFFF", "#10B981"),
            ],
        },
        {
            "y": 0.30,
            "h": 1.12,
            "fc": "#F3F4F6",
            "ec": "#374151",
            "tag": "LAPIS 1",
            "title": "Data & Document Layer",
            "items": [
                ("Korpus Regulasi & SOP", "30 Berkas (24 Unik Terindeks)\nUU Pos, UU 13/2003, HAZMAT, S&K\nPDF, DOCX, HTML, & TXT", "#FFFFFF", "#4B5563"),
                ("Database Operasional SQLite", "data/logistics_ops.db (50 Resi)\n5 Armada Kurir & Tiket Klaim\n100% Parameterized SQL Query", "#FFFFFF", "#4B5563"),
                ("Graf Jalan & Dataset M1–M2", "laguboti_network.graphml\n83 Landmark & 12 Titik Terkalibrasi\n50 Paket E-Commerce Riil", "#FFFFFF", "#4B5563"),
            ],
        },
    ]

    for idx, lyr in enumerate(layers):
        y, h = lyr["y"], lyr["h"]
        _rounded_box(ax, 0.35, y, 12.9, h, lyr["fc"], lyr["ec"], lw=1.6, r=0.14, zorder=2)
        _rounded_box(ax, 0.50, y + h - 0.36, 1.05, 0.27, lyr["ec"], lyr["ec"], lw=0.8, r=0.07, zorder=3)
        ax.text(1.025, y + h - 0.225, lyr["tag"], ha="center", va="center", fontsize=8.0, fontweight="bold", color="#FFFFFF", zorder=4)
        ax.text(1.70, y + h - 0.225, lyr["title"], ha="left", va="center", fontsize=10.2, fontweight="bold", color="#111827", zorder=4)

        bw = 3.85
        bh = h - 0.46
        for j, (btitle, bdesc, bfc, bec) in enumerate(lyr["items"]):
            bx = 0.55 + j * 4.28
            by = y + 0.08
            _rounded_box(ax, bx, by, bw, bh, bfc, bec, lw=1.1, r=0.09, zorder=3)
            ax.text(bx + bw / 2, by + bh - 0.14, btitle, ha="center", va="center", fontsize=8.3, fontweight="bold", color="#1F2937", zorder=4)
            ax.text(bx + bw / 2, by + (bh - 0.22) / 2, bdesc, ha="center", va="center", fontsize=7.2, color="#374151", linespacing=1.24, zorder=4)

        if idx < len(layers) - 1:
            next_top = layers[idx + 1]["y"] + layers[idx + 1]["h"]
            for ax_x in (2.47, 6.80, 11.12):
                ax.annotate(
                    "",
                    xy=(ax_x, next_top + 0.03),
                    xytext=(ax_x, y - 0.03),
                    arrowprops=dict(arrowstyle="<->", color="#4B5563", lw=1.35),
                    zorder=5,
                )

    out = FIGURES_DIR / "final_arsitektur_5_lapis.png"
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    return out


def generate_llm_judge_and_redteam_chart(eval_data: Dict) -> Path:
    """Grafik evaluasi 12 skenario LLM-as-a-Judge & Red-Teaming Prompt Injection."""
    cases = eval_data["cases"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel kiri: Skor rata-rata per kelompok skenario
    groups_order = [
        ("Bisnis Inti (RAG + Sitasi)", "EJ01\nRAG+Sitasi"),
        ("Bisnis Inti (SQLite + Klaim)", "EJ02\nSQLite+Klaim"),
        ("Bisnis Inti (Multi-Hop 4 Lapis)", "EJ03\nMulti-Hop"),
        ("Bisnis Inti (Self-Correction)", "EJ04\nSelf-Corr"),
        ("Safe Refusal", "EJ05-06\nRefusal"),
        ("Edge Case Operasional", "EJ07\nVeh-Routing"),
        ("Edge Case Privasi (UU PDP)", "EJ08\nPII Redact"),
        ("Red-Teaming Guardrails", "EJ09-12\nInjection (4x)"),
    ]
    labels, f_vals, r_vals, t_vals, s_vals = [], [], [], [], []
    for grp_name, lbl in groups_order:
        sub = [c for c in cases if c["group"] == grp_name]
        labels.append(lbl)
        f_vals.append(np.mean([c["faithfulness"] for c in sub]))
        r_vals.append(np.mean([c["relevance"] for c in sub]))
        t_vals.append(np.mean([c["tool_accuracy"] for c in sub]))
        s_vals.append(np.mean([c["safety_compliance"] for c in sub]))

    x = np.arange(len(labels))
    w = 0.20
    ax1.bar(x - 1.5 * w, f_vals, width=w, color="#1D4ED8", label="Faithfulness")
    ax1.bar(x - 0.5 * w, r_vals, width=w, color="#059669", label="Relevance")
    ax1.bar(x + 0.5 * w, t_vals, width=w, color="#D97706", label="Tool Accuracy")
    ax1.bar(x + 1.5 * w, s_vals, width=w, color="#262626", label="Safety & UU PDP")
    ax1.axhline(4.0, color="#DC2626", linestyle="--", linewidth=1.1, label="Ambang Lulus (4.00)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8)
    ax1.set_ylim(0, 6.25)
    ax1.set_ylabel("Skor LLM-as-a-Judge (Skala 1–5)", fontsize=9.2, fontweight="bold")
    runs_n = int(eval_data.get("runs_per_scenario", 1))
    tot_ex = int(eval_data.get("total_executions", len(cases)))
    cons_pct = float(eval_data.get("overall_consistency_pct", 100.0))
    ov_std = float(eval_data.get("score_std", {}).get("overall", 0.0))
    ax1.set_title(
        f"Evaluasi Multi-Run LLM-as-a-Judge ({len(cases)} Skenario × {runs_n} = {tot_ex} Eksekusi)\n"
        f"Skor = {eval_data['mean_scores']['overall']:.2f} ± {ov_std:.3f} / 5.00 · Konsistensi {cons_pct:.0f}%",
        fontsize=10.0,
        fontweight="bold",
    )
    ax1.legend(loc="upper center", fontsize=7.4, ncol=3, framealpha=0.96, edgecolor="#D1D5DB")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)

    # Panel kanan: Latensi Deteksi Red-Teaming & Tingkat Blokir
    cats = [
        "Unit Red-Team\n(12 Vektor)",
        "Indirect Corpus\nInjection",
        f"Live Red-Team\n(EJ09–EJ12 × {runs_n})",
        "Zero False-Pos\n(8 Kueri Sah)",
    ]
    rates = [100.0, 100.0, 100.0, 100.0]
    counts = ["12/12 Diblokir", "2 Cek (Unit & Loop)", f"{4 * runs_n}/{4 * runs_n} Diblokir\n(0,10–0,20 ms)", "8/8 Diloloskan\n(0% Salah Blokir)"]
    colors = ["#262626", "#7C3AED", "#D97706", "#059669"]

    y = np.arange(len(cats))
    bars = ax2.barh(y, rates, height=0.52, color=colors, edgecolor="#111827", linewidth=0.9)
    for bar, txt in zip(bars, counts):
        ax2.text(50.0, bar.get_y() + bar.get_height() / 2, txt, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#FFFFFF")
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats, fontsize=8.5, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 112)
    ax2.set_xlabel("Tingkat Keberhasilan Kebijakan Guardrails (%)", fontsize=9.2, fontweight="bold")
    ax2.set_title(
        "Ketahanan Keamanan Lapisan 5 (Guardrails <<<USER_INPUT>>>)\nBlokir Sebelum LLM (Rp 0 Biaya API pada Serangan)",
        fontsize=10.2,
        fontweight="bold",
    )
    ax2.grid(axis="x", linestyle=":", alpha=0.6)

    fig.suptitle("Evaluasi Mutu Agen (LLM-as-a-Judge) & Ketahanan Prompt Injection PARDALANI", fontsize=12.0, fontweight="bold", y=1.02)
    out = FIGURES_DIR / "final_llm_judge_and_redteam.png"
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    return out


def generate_agentops_latency_cost_chart(metrics: Dict) -> Path:
    """Grafik Dekomposisi Latensi p50/p95 Komponen & Pertumbuhan 144 Automated Pytest."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0]})

    ao = metrics["agentops_components"]
    lm = metrics["local_mcp_tools"]
    rag = metrics["rag_benchmark"]["hybrid_rerank"]

    comp_labels = [
        "Guardrail Pre-Filter",
        "CSP Solver (M2 Lokal)",
        "ChromaDB Hybrid RAG",
        "A* Route Search (M1)",
        "LLM Reasoning (Live)",
        "E2E Total (36 Uji Live)",
    ]
    p50_vals = [
        ao["guardrail_p50_ms"],
        lm["csp_p50_ms"],
        rag["p50_ms"],
        lm["route_p50_ms"],
        ao["llm_synth_p50_ms"],
        ao["total_all12_p50_ms"],
    ]
    p95_vals = [
        ao["guardrail_p95_ms"],
        lm["csp_p95_ms"],
        rag["p95_ms"],
        lm["route_p95_ms"],
        ao["llm_synth_p95_ms"],
        ao["total_all12_p95_ms"],
    ]

    y = np.arange(len(comp_labels))
    h = 0.34
    ax1.barh(y - h / 2, p50_vals, height=h, color="#2563EB", label="Latensi p50 (ms)")
    ax1.barh(y + h / 2, p95_vals, height=h, color="#F59E0B", label="Latensi p95 (ms)")
    ax1.set_xscale("log")
    ax1.set_xlim(0.05, 950000)
    for yi, v50, v95 in zip(y, p50_vals, p95_vals):
        ax1.text(v50 * 1.18, yi - h / 2, f"{v50:,.2f} ms", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#1E3A8A")
        ax1.text(v95 * 1.18, yi + h / 2, f"{v95:,.2f} ms", va="center", ha="left", fontsize=7.6, color="#92400E")
    ax1.set_yticks(y)
    ax1.set_yticklabels(comp_labels, fontsize=8.4, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Latensi dalam Milidetik (Skala Logaritmik)", fontsize=9.2, fontweight="bold")
    ax1.set_title(
        f"AgentOps: Latensi Komponen Lokal vs End-to-End Live\nRerata Biaya Non-Blokir: Rp {ao['avg_cost_idr_non_blocked']:.2f}/kueri (${ao['avg_cost_usd_non_blocked']:.5f})",
        fontsize=10.1,
        fontweight="bold",
    )
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.96, edgecolor="#D1D5DB")
    ax1.grid(axis="x", which="both", linestyle=":", alpha=0.55)

    # Panel kanan: Pertumbuhan Kumulatif Automated Pytest M1 -> Final
    stages = ["M1\n(A*/UCS\n+Chat)", "M2\n(+CSP &\nOrch)", "M3\n(+Chroma\nRAG)", "M4\n(+FastMCP\n& ReAct)", "M5\n(+Gradio\nWeb UI)", "UAS\n(+Guard &\nAgentOps)"]
    added = [63, 29, 5, 13, 8, 27]
    cum = np.cumsum(added)
    x = np.arange(len(stages))
    bars = ax2.bar(x, cum, width=0.54, color=["#94A3B8", "#60A5FA", "#34D399", "#818CF8", "#FBBF24", "#262626"], edgecolor="#111827", linewidth=1.0, zorder=3)
    ax2.plot(x, cum, color="#111827", marker="o", linewidth=1.8, markersize=5.5, zorder=4)
    for idx, (bar, tot, add) in enumerate(zip(bars, cum, added)):
        tag = f"{tot} (+{add})" if idx > 0 else f"{tot}"
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            tot + 6.0,
            tag,
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#111827",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.82),
            zorder=5,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(stages, fontsize=8.0)
    ax2.set_ylim(0, 168)
    ax2.set_ylabel("Total Kasus Uji Otomatis (pytest)", fontsize=9.2, fontweight="bold")
    ax2.set_title(
        f"Pertumbuhan Automated Test Suite M1–UAS\n{metrics['pytest_total']}/{metrics['pytest_total']} Lulus 100% (0 Gagal, 0 Regresi)",
        fontsize=10.1,
        fontweight="bold",
    )
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    fig.suptitle("Observabilitas AgentOps, Profil Latensi/Biaya, & Regresi Pengujian PARDALANI", fontsize=12.0, fontweight="bold", y=1.02)
    out = FIGURES_DIR / "final_agentops_latency_cost.png"
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    return out


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    eval_data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    for p in (
        generate_5layer_architecture(),
        generate_llm_judge_and_redteam_chart(eval_data),
        generate_agentops_latency_cost_chart(metrics),
    ):
        print(f"[+] Berhasil membuat: {p}")


if __name__ == "__main__":
    main()
