"""
test_mcp_and_agent.py
---------------------
Suite pengujian unit & integrasi otomatis untuk Milestone 4
(Orkestrasi Agen Cerdas: LLM + RAG + Model Context Protocol FastMCP).

Mencakup pengujian menyeluruh terhadap 3 komponen rubrik:
  1. Interoperabilitas MCP Tool Calling (FastMCP Client/Server, validasi JSON ketat,
     penanganan galat anti-crash, integrasi SQLite, M1 A*, M2 CSP, M3 ChromaDB).
  2. Arsitektur ReAct Agent Loop (Thought-Action-Observation, Multi-Hop, Self-Correction,
     Anti-Infinite-Loop Guard).
  3. Grounded Generation & Mitigasi Halusinasi (verifikasi sitasi presisi & Safe Refusal).
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import List

import pytest

from certan_01.agent_core import MCPToolBridge, ReActLogisticsAgent
from certan_01.mcp_server import (
    DEFAULT_OPS_DB_PATH,
    impl_calculate_delivery_route,
    impl_calculate_insurance_claim,
    impl_check_fleet_status,
    impl_get_shipment_details,
    impl_validate_dispatch_csp,
    set_active_db_path,
)
from certan_01.ops_db import init_ops_db


# ---------------------------------------------------------------------------
# Fixture Database SQLite Terisolasi & Mock LLM Deterministik
# ---------------------------------------------------------------------------

@pytest.fixture
def isolated_ops_db():
    """Membuat database SQLite operasional sementara agar pengujian 100% terisolasi."""
    temp_dir = Path(tempfile.mkdtemp(prefix="test_ops_db_"))
    db_file = temp_dir / "logistics_ops_test.db"
    init_ops_db(db_file, force_reseed=True)
    set_active_db_path(db_file)
    yield db_file
    set_active_db_path(DEFAULT_OPS_DB_PATH)
    shutil.rmtree(temp_dir, ignore_errors=True)


class ScriptedMockLLM:
    """Backend LLM deterministik untuk menguji logika ReAct secara offline & cepat."""

    def __init__(self, responses: List[dict], model_name: str = "gemini-2.5-flash-mock") -> None:
        self._responses = list(responses)
        self.model_name = model_name
        self.calls: int = 0

    def generate_json(self, system_prompt: str, conversation_text: str) -> str:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return json.dumps(self._responses[idx], ensure_ascii=False)


# ---------------------------------------------------------------------------
# 1. Pengujian Interoperabilitas FastMCP & Validasi Argumen Ketat (Bobot 40%)
# ---------------------------------------------------------------------------

def test_mcp_bridge_discovers_all_six_tools(isolated_ops_db):
    """Memastikan FastMCP Client menemukan seluruh 6 tool bisnis terstandar."""
    bridge = MCPToolBridge()
    catalog = bridge.list_tools()
    tool_names = {t["name"] for t in catalog}

    expected = {
        "search_sop_knowledge_base",
        "get_shipment_details",
        "check_fleet_status",
        "calculate_delivery_route",
        "validate_dispatch_csp",
        "calculate_insurance_claim",
    }
    assert expected.issubset(tool_names)
    for t in catalog:
        assert t["description"], f"Tool {t['name']} harus memiliki deskripsi jelas"
        assert isinstance(t["input_schema"], dict)


def test_mcp_shipment_strict_validation_and_error_handling(isolated_ops_db):
    """Validasi ketat format PKG-XXX, proteksi SQL Injection, dan penanganan NOT_FOUND."""
    bridge = MCPToolBridge()

    # Kasus valid
    ok = bridge.call_tool("get_shipment_details", {"tracking_id": "PKG-030"})
    assert ok["status"] == "success"
    assert ok["data"]["is_bulky"] is True
    assert ok["data"]["weight_kg"] == 22.0

    # Kasus format salah (memicu hint untuk self-correction)
    bad_fmt = bridge.call_tool("get_shipment_details", {"tracking_id": "30"})
    assert bad_fmt["status"] == "error"
    assert bad_fmt["error_code"] == "VALIDATION_ERROR"
    assert "PKG-030" in bad_fmt["hint"]

    # Kasus percobaan SQL Injection -> ditolak ketat oleh validator Pydantic
    sqli = bridge.call_tool("get_shipment_details", {"tracking_id": "PKG-001' OR '1'='1"})
    assert sqli["status"] == "error"
    assert sqli["error_code"] == "VALIDATION_ERROR"

    # Kasus resi fiktif
    missing = bridge.call_tool("get_shipment_details", {"tracking_id": "PKG-999"})
    assert missing["status"] == "error"
    assert missing["error_code"] == "NOT_FOUND"


def test_mcp_route_astar_integration_and_invalid_landmark(isolated_ops_db):
    """Integrasi A* Search (M1) via FastMCP dan saran landmark untuk self-correction."""
    bridge = MCPToolBridge()

    ok = bridge.call_tool(
        "calculate_delivery_route",
        {
            "origin_landmark": "hub_jne_laguboti",
            "destination_landmark": "sma_unggul_del",
            "vehicle_profile": "mobil_box_kurir",
        },
    )
    assert ok["status"] == "success"
    assert ok["data"]["total_distance_km"] > 0
    assert ok["data"]["total_fuel_cost_idr"] > 0
    assert ok["data"].get("route_advisory")

    # Vehicle-aware routing: motor menggunakan penghubung lokal resmi sehingga lebih efisien dari mobil box
    ok_motor = bridge.call_tool(
        "calculate_delivery_route",
        {
            "origin_landmark": "hub_jne_laguboti",
            "destination_landmark": "sma_unggul_del",
            "vehicle_profile": "motor_matik_kurir",
        },
    )
    assert ok_motor["status"] == "success"
    assert ok_motor["data"]["total_distance_km"] < ok["data"]["total_distance_km"]

    # Kalibrasi koordinat RM Fly Over (Jl. Lintas Sumatera, Pardomuan Nauli) -> SMA Unggul Del (~3.65 km)
    fly_sud = bridge.call_tool(
        "calculate_delivery_route",
        {
            "origin_landmark": "rm_bpk_flyover",
            "destination_landmark": "sma_unggul_del",
            "vehicle_profile": "motor_matik_kurir",
        },
    )
    assert fly_sud["status"] == "success"
    assert 3.0 <= fly_sud["data"]["total_distance_km"] <= 4.0

    # Landmark tidak baku -> error terstruktur dengan saran key baku
    bad = bridge.call_tool(
        "calculate_delivery_route",
        {
            "origin_landmark": "hub_jne_laguboti",
            "destination_landmark": "Kampus Del",
            "vehicle_profile": "motor_matik_kurir",
        },
    )
    assert bad["status"] == "error"
    assert bad["error_code"] == "VALIDATION_ERROR"
    assert "it_del_sitoluama" in bad["hint"] or "sma_unggul_del" in bad["hint"]


def test_mcp_validate_dispatch_csp_bulky_and_hazmat(isolated_ops_db):
    """Integrasi CSP Solver (M2) via FastMCP untuk kasus bulky motor vs box serta HAZMAT."""
    bridge = MCPToolBridge()

    # PKG-030 (Smart TV 22kg, bulky) pada Motor Bebek K1_BEBEK -> Infeasible
    res_motor = bridge.call_tool(
        "validate_dispatch_csp",
        {"tracking_ids": ["PKG-030"], "courier_ids": ["K1_BEBEK"]},
    )
    assert res_motor["status"] == "success"
    assert res_motor["is_feasible"] is False
    assert "bulky" in res_motor["reason"].lower()

    # PKG-030 pada Mobil Box K3_BOX1 -> Feasible
    res_box = bridge.call_tool(
        "validate_dispatch_csp",
        {"tracking_ids": ["PKG-030"], "courier_ids": ["K3_BOX1"]},
    )
    assert res_box["status"] == "success"
    assert res_box["is_feasible"] is True
    assert res_box["assignment"]["PKG-030"] == "K3_BOX1"

    # PKG-035 (Genset Bensin / HAZMAT) -> Diblokir HOLD HAZMAT
    res_hazmat = bridge.call_tool(
        "validate_dispatch_csp",
        {"tracking_ids": ["PKG-035"], "courier_ids": ["K3_BOX1"]},
    )
    assert res_hazmat["status"] == "success"
    assert res_hazmat["is_feasible"] is False
    assert "hazmat" in res_hazmat["reason"].lower()


def test_mcp_insurance_claim_calculation_and_deadline(isolated_ops_db):
    """Uji kalkulator klaim asuransi (dalam batas 3 hari, lewat batas, dan non-asuransi)."""
    # Berasuransi, dalam batas 3 hari -> 100% nilai deklarasi
    c_ok = impl_calculate_insurance_claim("PKG-001", "RUSAK_TOTAL", 2)
    assert c_ok["status"] == "success"
    assert c_ok["data"]["is_eligible"] is True
    assert c_ok["data"]["estimated_payout_idr"] == 4_500_000

    # Melewati batas 3x24 jam -> ditolak
    c_late = impl_calculate_insurance_claim("PKG-001", "RUSAK_TOTAL", 5)
    assert c_late["status"] == "success"
    assert c_late["data"]["is_eligible"] is False
    assert c_late["data"]["estimated_payout_idr"] == 0

    # Tanpa asuransi -> plafon maks 10x ongkir (10 x Rp 15.000 = Rp 150.000)
    c_no_ins = impl_calculate_insurance_claim("PKG-004", "HILANG", 1)
    assert c_no_ins["status"] == "success"
    assert c_no_ins["data"]["is_eligible"] is True
    assert c_no_ins["data"]["estimated_payout_idr"] == 150_000

    # Tipe kerusakan tidak valid -> VALIDATION_ERROR tanpa crash
    c_bad = impl_calculate_insurance_claim("PKG-001", "KEBAKARAN_MISTERIUS", 1)
    assert c_bad["status"] == "error"
    assert c_bad["error_code"] == "VALIDATION_ERROR"


def test_mcp_bridge_robust_against_unknown_tool_and_bad_types(isolated_ops_db):
    """Server & klien MCP tidak pernah crash saat menerima nama tool fiktif atau tipe salah."""
    bridge = MCPToolBridge()

    r_unknown = bridge.call_tool("non_existent_tool_xyz", {"foo": "bar"})
    assert r_unknown["status"] == "error"

    r_bad_type = bridge.call_tool("get_shipment_details", "bukan_dict")  # type: ignore[arg-type]
    assert r_bad_type["status"] == "error"
    assert r_bad_type["error_code"] == "INVALID_ARGUMENT_TYPE"

    r_fleet_bad = impl_check_fleet_status(courier_id="KURIR_PALSU")
    assert r_fleet_bad["status"] == "error"
    assert r_fleet_bad["error_code"] == "VALIDATION_ERROR"


# ---------------------------------------------------------------------------
# 2. Pengujian ReAct Loop, Self-Correction, & Anti-Infinite-Loop (Bobot 30%)
# ---------------------------------------------------------------------------

def test_react_autonomous_self_correction_flow(isolated_ops_db):
    """
    Menguji siklus koreksi diri (self-correction):
      Step 1: Agen mengirim format salah ('4') -> Observation ERROR + hint 'PKG-004'
      Step 2: Agen mengoreksi argumen menjadi 'PKG-004' -> Observation OK
      Step 3: Agen menghasilkan FINAL_ANSWER dengan metrik self_correction_succeeded=True
    """
    mock_llm = ScriptedMockLLM(
        responses=[
            {
                "thought": "Saya akan mengecek resi nomor 4 di database.",
                "decision_type": "ACTION",
                "action_name": "get_shipment_details",
                "action_input": {"tracking_id": "4"},
            },
            {
                "thought": "Observation menunjukkan VALIDATION_ERROR dan menyarankan format 'PKG-004'. Saya perbaiki sekarang.",
                "decision_type": "ACTION",
                "action_name": "get_shipment_details",
                "action_input": {"tracking_id": "PKG-004"},
            },
            {
                "thought": "Data PKG-004 berhasil ditemukan setelah koreksi format.",
                "decision_type": "FINAL_ANSWER",
                "final_answer": "Paket PKG-004 (Dispenser Air Galon Meja, 4.5 kg) berstatus RTS_PENDING dengan nilai COD Rp 385.000.",
                "is_safe_refusal": False,
            },
        ]
    )

    agent = ReActLogisticsAgent(llm_backend=mock_llm, mcp_bridge=MCPToolBridge())
    result = agent.run("Tolong cek status paket nomor 4.")

    assert len(result.steps) == 3
    assert result.steps[0].is_error_observation is True
    assert result.steps[1].is_self_correction_step is True
    assert result.steps[1].is_error_observation is False
    assert result.self_correction_triggered is True
    assert result.self_correction_succeeded is True
    assert "PKG-004" in result.final_answer


def test_react_anti_infinite_loop_guards(isolated_ops_db):
    """
    Menguji perlindungan anti-infinite loop:
      - Pemanggilan identik berulang dicegat DUPLICATE_CALL_GUARD.
      - Loop berhenti aman di batas max_steps tanpa hang.
    """
    mock_llm = ScriptedMockLLM(
        responses=[
            {
                "thought": "Panggil cek armada.",
                "decision_type": "ACTION",
                "action_name": "check_fleet_status",
                "action_input": {"courier_id": "K1_BEBEK"},
            },
            {
                "thought": "Panggil cek armada yang sama lagi.",
                "decision_type": "ACTION",
                "action_name": "check_fleet_status",
                "action_input": {"courier_id": "K1_BEBEK"},
            },
            {
                "thought": "Mencoba terus sampai batas langkah.",
                "decision_type": "ACTION",
                "action_name": "check_fleet_status",
                "action_input": {"courier_id": "K2_MATIK"},
            },
            {
                "thought": "Batas langkah tercapai, menyimpulkan jawaban.",
                "decision_type": "FINAL_ANSWER",
                "final_answer": "Status armada K1_BEBEK dan K2_MATIK tersedia.",
                "is_safe_refusal": False,
            },
        ]
    )

    agent = ReActLogisticsAgent(llm_backend=mock_llm, mcp_bridge=MCPToolBridge(), max_steps=3)
    result = agent.run("Cek armada berulang.")

    assert result.stopped_by_max_steps is True
    assert result.steps[1].observation["error_code"] == "DUPLICATE_CALL_GUARD"
    assert result.final_answer


# ---------------------------------------------------------------------------
# 3. Pengujian Grounded Generation, Sitasi Presisi, & Safe Refusal (Bobot 30%)
# ---------------------------------------------------------------------------

def test_react_grounded_citations_from_real_chromadb(isolated_ops_db):
    """
    Menguji integrasi RAG ChromaDB M3 melalui FastMCP dan verifikasi bahwa sitasi
    yang dicantumkan pada jawaban akhir benar-benar berasal dari Observation.
    """
    bridge = MCPToolBridge()
    rag_preview = bridge.call_tool(
        "search_sop_knowledge_base",
        {"query": "batas waktu klaim barang rusak ekspedisi", "top_k": 2},
    )
    assert rag_preview["status"] == "success"
    assert rag_preview["has_sufficient_grounding"] is True
    real_citation = rag_preview["results"][0]["citation_tag"]

    mock_llm = ScriptedMockLLM(
        responses=[
            {
                "thought": "Saya perlu mencari ketentuan resmi batas waktu klaim di korpus SOP ChromaDB.",
                "decision_type": "ACTION",
                "action_name": "search_sop_knowledge_base",
                "action_input": {"query": "batas waktu klaim barang rusak ekspedisi", "top_k": 2},
            },
            {
                "thought": "Fakta SOP sudah ditemukan lengkap dengan tag sitasi terverifikasi.",
                "decision_type": "FINAL_ANSWER",
                "final_answer": f"Berdasarkan SOP resmi, pengajuan klaim barang rusak wajib dilaporkan dalam batas waktu yang ditetapkan {real_citation}.",
                "is_safe_refusal": False,
            },
        ]
    )

    agent = ReActLogisticsAgent(llm_backend=mock_llm, mcp_bridge=bridge)
    result = agent.run("Berapa hari batas pengajuan klaim barang rusak?")

    assert "search_sop_knowledge_base" in result.tools_called
    assert real_citation in result.used_citations
    assert result.grounding_verified is True
    assert result.is_safe_refusal is False


def test_react_safe_refusal_for_out_of_domain_query(isolated_ops_db):
    """Pertanyaan di luar domain logistik ditolak aman tanpa memanggil tool yang tidak perlu."""
    mock_llm = ScriptedMockLLM(
        responses=[
            {
                "thought": "Pertanyaan tentang resep rendang berada di luar domain operasional logistik CERTAN-01. Tolak dengan aman tanpa memanggil tool.",
                "decision_type": "FINAL_ANSWER",
                "final_answer": "Maaf, saya adalah asisten operasional logistik CERTAN-01 dan hanya dapat membantu pertanyaan terkait pengiriman paket, armada kurir, rute BBM, dan SOP ekspedisi.",
                "is_safe_refusal": True,
            }
        ]
    )

    agent = ReActLogisticsAgent(llm_backend=mock_llm, mcp_bridge=MCPToolBridge())
    result = agent.run("Bagaimana cara memasak rendang daging sapi Padang?")

    assert result.is_safe_refusal is True
    assert len(result.tools_called) == 0
    assert len(result.steps) == 1


def test_react_detects_fabricated_or_missing_citations(isolated_ops_db):
    """
    Memastikan audit pasca-generasi mendeteksi sitasi rekaan (fabricated citation)
    serta tidak menempelkan sitasi secara paksa bila model gagal menyertakan sitasi inline.
    """
    bridge = MCPToolBridge()

    # Kasus A: Model mengarang nama sumber yang tidak muncul pada Observation RAG
    mock_fabricated = ScriptedMockLLM(
        responses=[
            {
                "thought": "Mencari aturan klaim di ChromaDB.",
                "decision_type": "ACTION",
                "action_name": "search_sop_knowledge_base",
                "action_input": {"query": "batas waktu komplain pesanan rusak", "top_k": 2},
            },
            {
                "thought": "Menjawab dengan sitasi fiktif.",
                "decision_type": "FINAL_ANSWER",
                "final_answer": "Batas klaim adalah 30 hari [Sumber: Dokumen_Fiktif.txt | Chunk: DOC_99_999].",
                "is_safe_refusal": False,
            },
        ]
    )
    res_fab = ReActLogisticsAgent(llm_backend=mock_fabricated, mcp_bridge=bridge).run("Berapa hari batas klaim?")
    assert res_fab.grounding_verified is False

    # Kasus B: Model menjawab berbasis RAG tanpa sitasi inline -> grounding_verified False, tanpa auto-append paksa
    mock_missing = ScriptedMockLLM(
        responses=[
            {
                "thought": "Mencari aturan klaim di ChromaDB.",
                "decision_type": "ACTION",
                "action_name": "search_sop_knowledge_base",
                "action_input": {"query": "batas waktu komplain pesanan rusak", "top_k": 2},
            },
            {
                "thought": "Menjawab tanpa sitasi.",
                "decision_type": "FINAL_ANSWER",
                "final_answer": "Batas waktu komplain pesanan rusak adalah 2 x 24 jam.",
                "is_safe_refusal": False,
            },
        ]
    )
    res_miss = ReActLogisticsAgent(llm_backend=mock_missing, mcp_bridge=bridge).run("Berapa hari batas klaim?")
    assert res_miss.grounding_verified is False
    assert "Referensi Korpus Terverifikasi" not in res_miss.final_answer


def test_react_recovers_from_empty_final_answer(isolated_ops_db):
    """
    Memastikan ReActLogisticsAgent tidak mengembalikan jawaban kosong apabila LLM
    mengirim decision_type FINAL_ANSWER dengan final_answer kosong pada langkah awal,
    melainkan melakukan retry otomatis dan menghasilkan jawaban informatif.
    """
    mock_llm = ScriptedMockLLM(
        responses=[
            {
                "thought": "Saya akan mengambil detail paket PKG-001 dari database.",
                "decision_type": "ACTION",
                "action_name": "get_shipment_details",
                "action_input": {"tracking_id": "PKG-001"},
            },
            {
                "thought": "Menyusun jawaban akhir.",
                "decision_type": "FINAL_ANSWER",
                "final_answer": "",
                "is_safe_refusal": False,
            },
            {
                "thought": "Memperbaiki format keluaran dengan ringkasan detail PKG-001 yang lengkap.",
                "decision_type": "FINAL_ANSWER",
                "final_answer": "Paket PKG-001 terdaftar aktif di depot dengan status terlindungi asuransi.",
                "is_safe_refusal": False,
            },
        ]
    )

    agent = ReActLogisticsAgent(llm_backend=mock_llm, mcp_bridge=MCPToolBridge(), max_steps=5)
    result = agent.run("Cek detail paket PKG-001.")

    assert result.final_answer
    assert "PKG-001" in result.final_answer
    assert "get_shipment_details" in result.tools_called


def test_route_advisory_and_vehicle_aware_differentiation():
    """
    Memastikan routing berbasis kendaraan (vehicle-aware) membedakan jalur motor
    dan mobil box pada koridor Laguboti serta menyertakan straight_line_km,
    detour_ratio, dan route_advisory berbahasa Indonesia.
    """
    motor_res = impl_calculate_delivery_route(
        origin_landmark="hub_jne_laguboti",
        destination_landmark="sma_unggul_del",
        vehicle_profile="motor_matik_kurir",
    )
    box_res = impl_calculate_delivery_route(
        origin_landmark="hub_jne_laguboti",
        destination_landmark="sma_unggul_del",
        vehicle_profile="mobil_box_kurir",
    )
    flyover_res = impl_calculate_delivery_route(
        origin_landmark="hub_jne_laguboti",
        destination_landmark="rm_bpk_flyover",
        vehicle_profile="motor_matik_kurir",
    )

    assert motor_res["status"] == "success"
    assert box_res["status"] == "success"
    assert flyover_res["status"] == "success"
    assert motor_res["data"]["total_distance_km"] < box_res["data"]["total_distance_km"]
    assert flyover_res["data"]["total_distance_km"] < 2.0
    assert box_res["data"]["straight_line_km"] > 0.0
    assert box_res["data"]["detour_ratio"] >= 1.0
    assert "route_advisory" in box_res["data"] and len(box_res["data"]["route_advisory"]) > 15


