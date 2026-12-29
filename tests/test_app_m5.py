"""
test_app_m5.py
--------------
Suite pengujian unit & integrasi end-to-end untuk Milestone 5
(Purwarupa Antarmuka Web Interaktif Bento Grid Gradio `app.py` & `dashboard_service.py`).

Memverifikasi seluruh 3 komponen rubrik Milestone 5:
  1. Desain Interaksi Human-AI & UX (konstruksi gr.Blocks Bento Grid + Left Icon Rail SVG,
     bebas emoji, peta interaktif OpenStreetMap, kontrol sesi, dan ekspor riwayat).
  2. Kelengkapan Fitur Cerdas & Transparansi (streaming generator, accordion `<details>`
     langkah analisis, panel sumber rujukan terverifikasi, indikator 6 layanan MCP, multi-turn).
  3. Stabilitas Integrasi End-to-End (peta rute jalan nyata A*, cek armada CSP, pencarian SOP,
     normalisasi LaTeX, dan 0 unhandled exception).
"""

from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path

import gradio as gr

import app as web_app
from certan_01.dashboard_service import (
    build_multiturn_prompt,
    clean_display_text,
    export_session_transcript,
    get_bento_overview_data,
    get_fleet_table,
    get_shipments_table,
    get_system_overview,
    render_bento_kpi_cards_html,
    render_fleet_table_html,
    render_fleet_utilization_card_html,
    render_osm_overview_map_html,
    render_priority_tasks_html,
    render_route_cards_and_map,
    render_route_map_html,
    render_shipments_table_html,
    run_interactive_csp_sim,
    run_interactive_rag_sim,
    run_interactive_route_sim,
    run_interactive_route_with_map,
    stream_agent_turn,
)

EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U00002600-\U000027BF"
    "]",
    flags=re.UNICODE,
)


def test_create_bento_dashboard_and_sidebar_navigation():
    """Memastikan aplikasi Bento Grid + Left Icon Rail terbangun bersih, bebas emoji, dan navigasi berjalan."""
    demo = web_app.create_dashboard()
    assert isinstance(demo, gr.Blocks)
    ov = get_system_overview()
    header_html = web_app._build_header_html(ov, active_page="overview")
    assert ("PARDALANI" in header_html or "CERTAN-01" in header_html)
    assert "Ringkasan" in header_html
    assert not EMOJI_PATTERN.search(header_html), "Topbar UI harus bersih tanpa emoji"

    # Uji perpindahan halaman ke Asisten Logistik melalui fungsi navigasi sidebar
    nav_res = web_app.switch_page("assistant", ov)
    assert "Asisten Logistik" in nav_res[0]
    assert nav_res[1]["visible"] is False  # tombol pintas CTA disembunyikan saat sudah di halaman Asisten
    assert nav_res[2]["visible"] is False  # page_overview
    assert nav_res[3]["visible"] is True   # page_assistant
    assert "rail-active" in nav_res[8]["elem_classes"]


def test_bento_overview_cards_and_openstreetmap_renderers():
    """Memastikan kartu KPI Bento, Paket Prioritas, Grafik Armada, dan Peta OpenStreetMap merender data riil."""
    bento = get_bento_overview_data()
    assert bento["total_shipments"] == 50
    assert (bento["in_depot_count"] + bento["attention_count"] + bento["delivered_count"]) == 50
    assert len(bento["priority_items"]) >= 3
    assert len(bento["fleet_bars"]) == 5

    kpi_html = render_bento_kpi_cards_html(bento)
    tasks_html = render_priority_tasks_html(bento)
    fleet_html = render_fleet_utilization_card_html(bento)
    assert "kpi-dark" in kpi_html and "kpi-yellow" in kpi_html
    assert "Di Gudang" in kpi_html and "Terkirim" in kpi_html
    assert "Paket Prioritas" in tasks_html
    assert "Beban Aktif Armada Depot" in fleet_html
    assert not EMOJI_PATTERN.search(kpi_html + tasks_html + fleet_html)

    osm_color = render_osm_overview_map_html("SEMUA", "Berwarna")
    osm_mono = render_osm_overview_map_html("ATTENTION", "Minimalis")
    assert "data-map='openstreetmap'" in osm_color and "data-style='Berwarna'" in osm_color
    assert "data-style='Minimalis'" in osm_mono
    assert "tile.openstreetmap.org" in osm_color

    md_route, route_map = run_interactive_route_with_map("hub_jne_laguboti", "sma_unggul_del", "mobil_box_kurir")
    assert "5.03 km" in md_route
    assert "data-map='openstreetmap'" in route_map
    assert "ASAL" in route_map and "TUJUAN" in route_map

    # Tabel modern berpaginasi 10 + search bar + tabel armada + kartu rute Bento
    tbl_p1, cur_p, tot_p, info_p1 = render_shipments_table_html("", "SEMUA", page=1, page_size=10)
    assert cur_p == 1 and tot_p == 5
    assert "PKG-001" in tbl_p1 and "PKG-010" in tbl_p1 and "PKG-011" not in tbl_p1
    assert "1&ndash;10" in info_p1
    tbl_q, cur_q, tot_q, _ = render_shipments_table_html("Smart TV", "SEMUA", page=1, page_size=10)
    assert "PKG-030" in tbl_q and cur_q == 1 and tot_q == 1
    fleet_html = render_fleet_table_html()
    assert "K1_BEBEK" in fleet_html and "K5_BOX2" in fleet_html
    assert not EMOJI_PATTERN.search(tbl_p1 + fleet_html)
    rcards, rmap = render_route_cards_and_map("hub_jne_laguboti", "sma_unggul_del", "mobil_box_kurir", "Berwarna")
    assert "5.03" in rcards and "data-style='Berwarna'" in rmap


def test_system_overview_and_sqlite_tables():
    """Memastikan telemetri dashboard membaca data riil SQLite, ChromaDB, dan OSM."""
    ov = get_system_overview()
    assert ov["shipments_count"] == 50
    assert ov["couriers_count"] == 5
    assert ov["chunks_count"] >= 2000
    assert ov["mcp_tools_count"] == 6
    assert ov["landmarks_count"] >= 80

    ship_rows = get_shipments_table(limit=10, status_filter="SEMUA")
    assert len(ship_rows) == 10
    assert ship_rows[0][0] == "PKG-001"
    assert "m³" in ship_rows[0][3]

    fleet_rows = get_fleet_table()
    assert len(fleet_rows) == 5
    assert "m³" in fleet_rows[0][4]


def test_multiturn_context_builder_preserves_prior_turns():
    """Memastikan konteks percakapan sebelumnya disuntikkan rapi pada sesi multi-turn."""
    history = [
        {"role": "user", "content": "Cek detail paket PKG-030"},
        {"role": "assistant", "content": "Paket PKG-030 adalah Smart TV 50 Inch seberat 22 kg."},
    ]
    prompt = build_multiturn_prompt("Apakah paket tadi boleh dibawa motor K1_BEBEK?", history)
    assert "RIWAYAT PERCAKAPAN SEBELUMNYA" in prompt
    assert "PKG-030" in prompt
    assert "Apakah paket tadi boleh dibawa motor K1_BEBEK?" in prompt


def test_streaming_generator_multihop_transparency_panels():
    """
    Menguji generator streaming end-to-end dengan orkestrasi 4 lapis nyata:
    SQLite + CSP M2 + A* M1 + Hybrid RAG M3 -> menghasilkan accordion <details>,
    indikator 6 layanan MCP, dan panel sumber rujukan terverifikasi tanpa emoji.
    """
    frames = list(
        stream_agent_turn(
            user_message=(
                "Cek paket PKG-030, periksa apakah boleh dibawa motor K1_BEBEK atau mobil box K3_BOX1, "
                "hitung rute dan biaya BBM, serta rujuk aturan batas komplain kerusakan dari SOP."
            ),
            mode="Mode Offline Lokal",
            stream_delay_s=0.0,
        )
    )
    assert len(frames) >= 5, "Generator harus mengalirkan beberapa frame bertahap (non-blocking)"
    final = frames[-1]
    assert final.is_final is True
    assert final.result_dict is not None
    assert "PKG-030" in final.assistant_text
    assert "<details" in final.reasoning_trace_html
    assert 'data-tool="get_shipment_details"' in final.mcp_status_html
    assert 'data-tool="validate_dispatch_csp"' in final.mcp_status_html
    assert 'data-tool="calculate_delivery_route"' in final.mcp_status_html
    assert 'data-tool="search_sop_knowledge_base"' in final.mcp_status_html
    assert "Sumber Terverifikasi" in final.grounded_sources_html
    assert "<details open" in final.grounded_sources_html
    assert not EMOJI_PATTERN.search(final.mcp_status_html)
    assert not EMOJI_PATTERN.search(final.reasoning_trace_html)
    assert not EMOJI_PATTERN.search(final.grounded_sources_html)


def test_streaming_self_correction_and_safe_refusal():
    """Menguji visualisasi penyesuaian otomatis (self-correction) dan penolakan aman (safe refusal)."""
    sc_frames = list(
        stream_agent_turn(
            user_message="Hitung rute dan biaya BBM menuju Rumah Makan BPK Fly Over.",
            mode="Mode Offline Lokal",
            stream_delay_s=0.0,
        )
    )
    sc_final = sc_frames[-1]
    assert sc_final.is_final is True
    assert 'data-step-kind="SELF_CORRECTION"' in sc_final.reasoning_trace_html
    assert "Diperbaiki Otomatis" in sc_final.reasoning_trace_html
    assert "rm_bpk_flyover" in sc_final.reasoning_trace_html
    assert "1.38 km" in sc_final.assistant_text

    ood_frames = list(
        stream_agent_turn(
            user_message="Berikan resep kue bolu pandan dan prediksi saham.",
            mode="Mode Offline Lokal",
            stream_delay_s=0.0,
        )
    )
    ood_final = ood_frames[-1]
    assert ood_final.is_final is True
    assert "Penolakan Aman Aktif" in ood_final.grounded_sources_html
    assert ood_final.result_dict is not None
    assert ood_final.result_dict["is_safe_refusal"] is True
    assert len(ood_final.result_dict["tools_called"]) == 0


def test_gradio_handlers_multiturn_reset_and_export():
    """Menguji handler Gradio untuk dialog 2 giliran (multi-turn), reset sesi, dan ekspor transkrip."""
    out1 = list(
        web_app.handle_chat_submit(
            user_message="Cek detail paket PKG-030",
            chat_history=[],
            traces_history=[],
            mode="Mode Offline Lokal",
            max_steps=6,
        )
    )[-1]
    _, hist1, traces1, _, _, _, _ = out1
    assert len(hist1) == 2
    assert len(traces1) == 1

    out2 = list(
        web_app.handle_chat_submit(
            user_message="Apakah paket tadi boleh diantar K1_BEBEK atau harus K3_BOX1?",
            chat_history=hist1,
            traces_history=traces1,
            mode="Mode Offline Lokal",
            max_steps=6,
        )
    )[-1]
    _, hist2, traces2, _, _, _, _ = out2
    assert len(hist2) == 4
    assert len(traces2) == 2
    assert "K3_BOX1" in hist2[-1]["content"]
    assert "search_sop_knowledge_base" not in traces2[-1]["tools_called"]

    tmp_dir = Path(tempfile.mkdtemp(prefix="m5_export_"))
    try:
        exported = export_session_transcript(hist2, traces2, output_dir=tmp_dir)
        assert exported is not None
        p = Path(exported)
        assert p.exists()
        txt = p.read_text(encoding="utf-8")
        assert "PKG-030" in txt
        assert "K3_BOX1" in txt
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    reset_out = web_app.handle_reset_session()
    assert reset_out[1] == []
    assert reset_out[2] == []

    # Uji sidebar Riwayat Percakapan & pengaturan inline di dalam kartu AI
    sessions, sid, radio_upd, empty_html = web_app.sync_active_session_to_sidebar(
        hist2, traces2, "<div>mcp</div>", "<div>trace</div>", "<div>src</div>", "ok", [], None
    )
    assert len(sessions) == 1 and sid == "sesi_1"
    assert len(radio_upd["choices"]) == 1
    assert empty_html == ""

    new_res = web_app.start_new_session_in_sidebar(sessions)
    assert new_res[1] == [] and new_res[8] is None

    loaded = web_app.load_session_from_sidebar("sesi_1", sessions)
    assert len(loaded[0]) == 4 and loaded[6] == "sesi_1"

    is_open, drawer_upd = web_app.toggle_inline_settings(False)
    assert is_open is True and drawer_upd["visible"] is True


def test_interactive_subsystems_latex_cleanup_and_zero_unhandled_exceptions():
    """Menguji tab Rute, Paket & Armada, Aturan & SOP, normalisasi LaTeX, serta ketahanan error backend."""
    r_ok = run_interactive_route_sim("hub_jne_laguboti", "sma_unggul_del", "mobil_box_kurir")
    assert "5.03 km" in r_ok
    r_bad = run_interactive_route_sim("hub_jne_laguboti", "LOKASI_PALSU", "motor_matik_kurir")
    assert "Lokasi Tidak Dapat Diproses" in r_bad

    route_map_fallback = render_route_map_html("hub_jne_laguboti", "LOKASI_PALSU", "motor_matik_kurir")
    assert "data-map='openstreetmap'" in route_map_fallback

    c_infeasible = run_interactive_csp_sim(["PKG-030"], ["K1_BEBEK"])
    assert "Tidak Memenuhi Syarat" in c_infeasible
    c_feasible = run_interactive_csp_sim(["PKG-030"], ["K3_BOX1"])
    assert "Layak Ditugaskan" in c_feasible
    c_empty = run_interactive_csp_sim([], [])
    assert "Pilih minimal satu" in c_empty

    rag_html = run_interactive_rag_sim("batas waktu komplain pesanan rusak", "SEMUA", 3)
    assert "SK_Asuransi_Pengiriman_Tokopedia.txt" in rag_html

    empty_frames = list(
        stream_agent_turn("", mode="Mode Offline Lokal", stream_delay_s=0.0)
    )
    assert len(empty_frames) == 1
    assert empty_frames[0].is_final is True

    class FailingAgent:
        def run(self, *_args, **_kwargs):
            raise RuntimeError("Simulated 503 outage")

    err_frames = list(
        stream_agent_turn(
            "Cek paket PKG-001",
            mode="Mode Online Penuh",
            stream_delay_s=0.0,
            agent_instance=FailingAgent(),  # type: ignore[arg-type]
        )
    )
    assert err_frames[-1].is_final is True
    assert "Simulated 503 outage" in err_frames[-1].assistant_text

    sample_raw = (
        "Volume paket $0.11\\text{ m}^3$ (satuan $m^3$), batas komplain $2 \\times 24$ jam "
        "($\\le 3$ hari, ganti rugi $100\\%$), rute $A^*$ sekitar $\\pm 9.4$ menit dengan biaya $\\text{Rp } 5.876$."
    )
    cleaned = clean_display_text(sample_raw)
    assert "$" not in cleaned
    assert "^" not in cleaned
    assert "0.11 m³" in cleaned
    assert "(satuan m³)" in cleaned
    assert "2 × 24 jam" in cleaned
    assert "≤ 3 hari" in cleaned
    assert "100%" in cleaned
    assert "rute A*" in cleaned
    assert "± 9.4 menit" in cleaned
    assert "Rp 5.876" in cleaned


def test_delete_session_in_sidebar():
    from app import delete_session_in_sidebar

    sessions = [
        {"id": "sesi_1", "label": "Cek PKG-001", "chat": [{"role": "user", "content": "Cek PKG-001"}]},
        {"id": "sesi_2", "label": "Resep bolu", "chat": [{"role": "user", "content": "Resep bolu"}]},
    ]
    res = delete_session_in_sidebar("sesi_2", "sesi_2", sessions)
    # Output indices: 0..7 reset chat+export_file, 8 sessions_state, 9 active_sid_state
    assert res[1] == []
    assert [s["id"] for s in res[8]] == ["sesi_1"]
    assert res[9] is None
