"""
mcp_server.py
-------------
Server Alat Bisnis Eksternal berbasis standar Model Context Protocol (FastMCP)
untuk Milestone 4 (CERTAN-01: Orkestrasi Agen Cerdas LLM + RAG + MCP).

Mengintegrasikan seluruh lapisan sistem CERTAN-01 melalui protokol MCP terstandar:
  1. search_sop_knowledge_base : Temu balik semantik RAG pada ChromaDB (Milestone 3).
  2. get_shipment_details      : Query detail resi pengiriman dari SQLite (ops_db.py).
  3. check_fleet_status        : Query ketersediaan & sisa kapasitas armada kurir (SQLite).
  4. calculate_delivery_route  : Perhitungan rute optimal & biaya BBM via A* Search (Milestone 1).
  5. validate_dispatch_csp     : Validasi & alokasi armada legal via CSPSolver (Milestone 2).
  6. calculate_insurance_claim : Kalkulasi kelayakan & nominal klaim ganti rugi/asuransi.

Fitur Keamanan & Ketangguhan (Standar Industri):
  - Validasi argumen JSON ketat menggunakan Pydantic v2 (extra="forbid", regex, bounds).
  - Parameterized SQL queries untuk mencegah SQL Injection.
  - Penanganan galat terstruktur: tidak pernah crash pada input tak terduga dan selalu
    mengembalikan payload JSON berisi `error_code`, `message`, dan `hint` agar agen ReAct
    mampu melakukan koreksi diri (self-correction) secara otonom.

Cara Menjalankan Server Standalone (stdio):
    uv run python -m certan_01.mcp_server
"""

from __future__ import annotations

import difflib
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastmcp import FastMCP
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from certan_01.data import build_laguboti_road_network
from certan_01.heuristics import euclidean_heuristic
from certan_01.ops_db import (
    DEFAULT_OPS_DB_PATH,
    init_ops_db,
    query_couriers,
    query_shipment_by_tracking_id,
    record_claim_evaluation,
)
from certan_01.osm_loader import LANDMARK_LABELS, LANDMARKS
from certan_01.search import astar_search
from certan_01.solver import Courier, CSPSolver, Package
from certan_01.vector_store import ChromaKnowledgeBase


# ---------------------------------------------------------------------------
# Konstanta & Validasi Domain
# ---------------------------------------------------------------------------

VALID_VEHICLE_PROFILES = (
    "motor_matik_kurir",
    "motor_bebek_kurir",
    "motor_premium_kurir",
    "mobil_box_kurir",
    "mobil_box_diesel",
)

VALID_COURIER_IDS = ("K1_BEBEK", "K2_MATIK", "K3_BOX1", "K4_MATIK", "K5_BOX2")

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

# Ambang batas kemiripan minimum hasil kalibrasi Milestone 3
DEFAULT_RAG_MIN_SIMILARITY = 0.35
HIGH_CONFIDENCE_SIMILARITY = 0.55

# Cache singleton untuk ChromaDB dan DB path yang dapat dioverride saat unit test
_KB_SINGLETON: Optional[ChromaKnowledgeBase] = None
_ACTIVE_DB_PATH: Path = DEFAULT_OPS_DB_PATH


def set_active_db_path(db_path: Path) -> None:
    """Mengatur path database SQLite aktif (berguna untuk isolasi pengujian unit)."""
    global _ACTIVE_DB_PATH
    _ACTIVE_DB_PATH = Path(db_path)
    init_ops_db(_ACTIVE_DB_PATH)


def get_knowledge_base() -> ChromaKnowledgeBase:
    """Lazy singleton untuk basis pengetahuan vektor ChromaDB (Milestone 3)."""
    global _KB_SINGLETON
    if _KB_SINGLETON is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        _KB_SINGLETON = ChromaKnowledgeBase()
    return _KB_SINGLETON


# ---------------------------------------------------------------------------
# Skema Validasi Argumen JSON Ketat (Pydantic v2)
# ---------------------------------------------------------------------------

class SearchSOPInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(..., min_length=3, max_length=500, description="Pertanyaan atau kata kunci SOP/regulasi.")
    top_k: int = Field(default=4, ge=1, le=10, description="Jumlah potongan dokumen teratas (1-10).")
    category: Optional[str] = Field(default=None, description="Filter opsional kategori dokumen korpus.")
    min_similarity: float = Field(default=DEFAULT_RAG_MIN_SIMILARITY, ge=0.0, le=1.0)

    @field_validator("category")
    @classmethod
    def validate_category(cls, v: Optional[str]) -> Optional[str]:
        if v is None or v == "":
            return None
        upper = v.upper()
        if upper not in VALID_SOP_CATEGORIES:
            raise ValueError(
                f"Kategori '{v}' tidak dikenal. Pilih salah satu: {', '.join(VALID_SOP_CATEGORIES)}"
            )
        return upper


class GetShipmentInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    tracking_id: str = Field(..., description="Nomor resi berformat ketat 'PKG-XXX', contoh: 'PKG-004'.")

    @field_validator("tracking_id")
    @classmethod
    def validate_tracking_id(cls, v: str) -> str:
        if not re.fullmatch(r"PKG-\d{3}", v):
            raise ValueError(
                f"Format tracking_id '{v}' tidak valid. Wajib menggunakan format ketat 'PKG-XXX' "
                f"(3 digit angka dengan huruf kapital, contoh: 'PKG-004' atau 'PKG-030')."
            )
        return v


class CheckFleetInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    courier_id: Optional[str] = Field(default=None, description="ID kurir spesifik (mis. 'K1_BEBEK') atau kosong.")
    only_available: bool = Field(default=False, description="Jika True, hanya tampilkan kurir berstatus AVAILABLE.")

    @field_validator("courier_id")
    @classmethod
    def validate_courier_id(cls, v: Optional[str]) -> Optional[str]:
        if v is None or v == "":
            return None
        if v not in VALID_COURIER_IDS:
            raise ValueError(
                f"courier_id '{v}' tidak terdaftar. Pilihan kurir resmi: {', '.join(VALID_COURIER_IDS)}"
            )
        return v


class CalculateRouteInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    origin_landmark: str = Field(..., min_length=2, max_length=100)
    destination_landmark: str = Field(..., min_length=2, max_length=100)
    vehicle_profile: str = Field(default="motor_matik_kurir")

    @field_validator("origin_landmark", "destination_landmark")
    @classmethod
    def validate_landmark(cls, v: str) -> str:
        if v not in LANDMARKS:
            suggestions = _suggest_landmarks(v)
            hint_str = ", ".join(suggestions) if suggestions else ", ".join(list(LANDMARKS.keys())[:8])
            raise ValueError(
                f"Landmark '{v}' tidak ditemukan dalam peta OpenStreetMap Laguboti-Balige. "
                f"Gunakan key landmark baku seperti: {hint_str}"
            )
        return v

    @field_validator("vehicle_profile")
    @classmethod
    def validate_vehicle(cls, v: str) -> str:
        if v not in VALID_VEHICLE_PROFILES:
            raise ValueError(
                f"vehicle_profile '{v}' tidak valid. Pilihan resmi: {', '.join(VALID_VEHICLE_PROFILES)}"
            )
        return v


class ValidateDispatchCSPInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tracking_ids: List[str] = Field(..., min_length=1, max_length=20)
    courier_ids: Optional[List[str]] = Field(default=None)

    @field_validator("tracking_ids")
    @classmethod
    def validate_tracking_ids(cls, v: List[str]) -> List[str]:
        cleaned: List[str] = []
        for item in v:
            s = str(item).strip()
            if not re.fullmatch(r"PKG-\d{3}", s):
                raise ValueError(
                    f"Elemen tracking_id '{item}' tidak valid. Semua elemen wajib berformat 'PKG-XXX'."
                )
            if s not in cleaned:
                cleaned.append(s)
        return cleaned

    @field_validator("courier_ids")
    @classmethod
    def validate_courier_ids(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if v is None:
            return None
        if len(v) == 0:
            raise ValueError("courier_ids tidak boleh list kosong; biarkan None untuk seluruh armada.")
        for c in v:
            if c not in VALID_COURIER_IDS:
                raise ValueError(
                    f"courier_id '{c}' tidak terdaftar. Pilihan resmi: {', '.join(VALID_COURIER_IDS)}"
                )
        return v


class CalculateInsuranceClaimInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    tracking_id: str = Field(..., description="Nomor resi berformat 'PKG-XXX'.")
    damage_type: Literal["RUSAK_SEBAGIAN", "RUSAK_TOTAL", "HILANG"] = Field(
        ..., description="Kategori insiden: RUSAK_SEBAGIAN, RUSAK_TOTAL, atau HILANG."
    )
    days_since_received: int = Field(
        ..., ge=0, le=365, description="Selisih hari sejak paket diterima/status terakhir (0-365)."
    )

    @field_validator("tracking_id")
    @classmethod
    def validate_tracking_id(cls, v: str) -> str:
        if not re.fullmatch(r"PKG-\d{3}", v):
            raise ValueError(
                f"Format tracking_id '{v}' tidak valid. Wajib berformat 'PKG-XXX' (contoh: 'PKG-001')."
            )
        return v


# ---------------------------------------------------------------------------
# Utilitas Error Handling & Pencocokan Landmark
# ---------------------------------------------------------------------------

def _suggest_landmarks(query: str, limit: int = 5) -> List[str]:
    """Mencari rekomendasi key landmark terdekat untuk membantu self-correction agen."""
    q = query.lower().strip()
    tokens = [t for t in re.split(r"[\s_\-]+", q) if len(t) >= 2]
    direct_matches: List[str] = []
    for key, label in LANDMARK_LABELS.items():
        haystack = f"{key} {label}".lower()
        if any(tok in haystack for tok in tokens):
            direct_matches.append(key)
    if direct_matches:
        return direct_matches[:limit]
    return difflib.get_close_matches(q, list(LANDMARKS.keys()), n=limit, cutoff=0.3)


def _error_payload(tool_name: str, error_code: str, message: str, hint: str) -> Dict[str, Any]:
    """Membuat respons error JSON yang seragam, aman, dan informatif bagi ReAct Agent."""
    return {
        "status": "error",
        "tool": tool_name,
        "error_code": error_code,
        "message": message,
        "hint": hint,
    }


def _format_validation_error(tool_name: str, exc: ValidationError, hint: str) -> Dict[str, Any]:
    details = "; ".join(f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors())
    return _error_payload(
        tool_name=tool_name,
        error_code="VALIDATION_ERROR",
        message=f"Validasi argumen JSON gagal — {details}",
        hint=hint,
    )


# ---------------------------------------------------------------------------
# Implementasi Logika Inti 6 Alat Bisnis (Terpisah dari Transport MCP)
# ---------------------------------------------------------------------------

_ID_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "untuk", "pada", "dengan", "atau", "apa",
    "apakah", "berapa", "bagaimana", "tentang", "oleh", "adalah", "jika", "bila",
    "serta", "dalam", "saat", "ini", "itu", "sesuai", "menurut", "sebutkan",
}


def _lexical_overlap_score(query: str, text: str) -> float:
    """Menghitung rasio kecocokan kata kunci bermakna untuk hybrid reranking RAG."""
    q_tokens = {
        tok for tok in re.findall(r"[a-z0-9]+", query.lower())
        if len(tok) >= 3 and tok not in _ID_STOPWORDS
    }
    if not q_tokens:
        return 0.0
    t_lower = text.lower()
    matched = sum(1 for tok in q_tokens if tok in t_lower)
    return matched / len(q_tokens)


def impl_search_sop_knowledge_base(
    query: Any,
    top_k: Any = 4,
    category: Any = None,
    min_similarity: Any = DEFAULT_RAG_MIN_SIMILARITY,
) -> Dict[str, Any]:
    """
    Eksekusi pencarian hybrid (Dense Semantic ChromaDB + Lexical Reranking)
    pada basis data vektor persisten Milestone 3.
    """
    tool_name = "search_sop_knowledge_base"
    try:
        validated = SearchSOPInput(
            query=query,
            top_k=top_k,
            category=category,
            min_similarity=min_similarity,
        )
    except ValidationError as exc:
        return _format_validation_error(
            tool_name,
            exc,
            "Pastikan 'query' minimal 3 karakter, 'top_k' antara 1-10, dan 'category' valid atau None.",
        )

    try:
        kb = get_knowledge_base()
        candidate_k = min(max(validated.top_k * 3, 12), 20)
        hits = kb.search_semantic(
            query=validated.query,
            top_k=candidate_k,
            category_filter=validated.category,
            similarity_threshold=validated.min_similarity,
        )
        formatted_hits: List[Dict[str, Any]] = []
        for h in hits:
            meta = h.get("metadata", {})
            lex_score = _lexical_overlap_score(
                validated.query,
                f"{meta.get('title', '')} {h['content']}",
            )
            hybrid_score = round(0.82 * float(h["similarity"]) + 0.18 * lex_score, 4)
            formatted_hits.append(
                {
                    "chunk_id": h["chunk_id"],
                    "source": meta.get("source", "unknown"),
                    "title": meta.get("title", "Dokumen Korpus"),
                    "category": meta.get("category", "REFERENSI_LOGISTIK"),
                    "similarity": h["similarity"],
                    "hybrid_score": hybrid_score,
                    "citation_tag": f"[Sumber: {meta.get('source', 'unknown')} | Chunk: {h['chunk_id']}]",
                    "content": h["content"],
                }
            )

        formatted_hits.sort(key=lambda x: x["hybrid_score"], reverse=True)
        formatted_hits = formatted_hits[: validated.top_k]

        max_sim = max((x["similarity"] for x in formatted_hits), default=0.0)
        has_grounding = len(formatted_hits) > 0 and max_sim >= validated.min_similarity

        return {
            "status": "success",
            "tool": tool_name,
            "query": validated.query,
            "total_hits": len(formatted_hits),
            "max_similarity": max_sim,
            "has_sufficient_grounding": has_grounding,
            "confidence_level": (
                "HIGH" if max_sim >= HIGH_CONFIDENCE_SIMILARITY else ("MEDIUM" if has_grounding else "LOW")
            ),
            "results": formatted_hits,
            "note": (
                "Cantumkan citation_tag secara inline HANYA pada fakta yang benar-benar tertulis pada content chunk tersebut."
                if has_grounding
                else "Tidak ditemukan dokumen korpus yang cukup relevan. Lakukan penolakan aman (safe refusal)."
            ),
        }
    except Exception as exc:
        return _error_payload(
            tool_name,
            "INTERNAL_ERROR",
            f"Gagal mengakses ChromaDB: {type(exc).__name__}: {exc}",
            "Periksa ketersediaan direktori data/chroma_db/.",
        )


def impl_get_shipment_details(tracking_id: Any) -> Dict[str, Any]:
    """Mengambil detail pengiriman paket dari SQLite operational database."""
    tool_name = "get_shipment_details"
    try:
        validated = GetShipmentInput(tracking_id=tracking_id)
    except ValidationError as exc:
        # Buat saran format otomatis jika pengguna mengirim angka atau format P04/pkg-4
        digits = re.findall(r"\d+", str(tracking_id))
        suggestion = f"PKG-{int(digits[0]):03d}" if digits else "PKG-004"
        return _format_validation_error(
            tool_name,
            exc,
            f"Ubah format tracking_id menjadi '{suggestion}' (format wajib 'PKG-XXX', rentang PKG-001 s.d. PKG-050).",
        )

    try:
        shipment = query_shipment_by_tracking_id(validated.tracking_id, db_path=_ACTIVE_DB_PATH)
        if shipment is None:
            return _error_payload(
                tool_name,
                "NOT_FOUND",
                f"Nomor resi '{validated.tracking_id}' tidak ditemukan di database operasional depot.",
                "Pastikan nomor resi benar (resi aktif tersedia pada rentang PKG-001 hingga PKG-050). "
                "Jika pengguna menanyakan resi fiktif, sampaikan secara jujur bahwa data tidak ditemukan.",
            )
        return {
            "status": "success",
            "tool": tool_name,
            "data": shipment,
        }
    except Exception as exc:
        return _error_payload(
            tool_name,
            "INTERNAL_ERROR",
            f"Kesalahan membaca database operasional: {exc}",
            "Coba ulangi pemanggilan atau verifikasi integritas data/logistics_ops.db.",
        )


def impl_check_fleet_status(
    courier_id: Any = None,
    only_available: Any = False,
) -> Dict[str, Any]:
    """Mengecek ketersediaan dan sisa kapasitas armada kurir depot."""
    tool_name = "check_fleet_status"
    try:
        validated = CheckFleetInput(courier_id=courier_id, only_available=only_available)
    except ValidationError as exc:
        return _format_validation_error(
            tool_name,
            exc,
            f"Gunakan courier_id valid ({', '.join(VALID_COURIER_IDS)}) atau kosongkan untuk melihat seluruh armada.",
        )

    try:
        couriers = query_couriers(
            courier_id=validated.courier_id,
            only_available=validated.only_available,
            db_path=_ACTIVE_DB_PATH,
        )
        return {
            "status": "success",
            "tool": tool_name,
            "total_couriers": len(couriers),
            "couriers": couriers,
        }
    except Exception as exc:
        return _error_payload(
            tool_name,
            "INTERNAL_ERROR",
            f"Kesalahan membaca status armada: {exc}",
            "Verifikasi tabel couriers pada database operasional.",
        )


def impl_calculate_delivery_route(
    origin_landmark: Any,
    destination_landmark: Any,
    vehicle_profile: Any = "motor_matik_kurir",
) -> Dict[str, Any]:
    """Menghitung rute optimal dan biaya BBM menggunakan A* Search (Milestone 1)."""
    tool_name = "calculate_delivery_route"
    try:
        validated = CalculateRouteInput(
            origin_landmark=origin_landmark,
            destination_landmark=destination_landmark,
            vehicle_profile=vehicle_profile,
        )
    except ValidationError as exc:
        origin_sugg = _suggest_landmarks(str(origin_landmark))
        dest_sugg = _suggest_landmarks(str(destination_landmark))
        return _format_validation_error(
            tool_name,
            exc,
            f"Gunakan key landmark baku. Saran origin: {origin_sugg[:3]}; saran destination: {dest_sugg[:3]}; "
            f"vehicle_profile valid: {', '.join(VALID_VEHICLE_PROFILES)}.",
        )

    try:
        graph = build_laguboti_road_network(
            hub_landmark=validated.origin_landmark,
            goal_landmark=validated.destination_landmark,
            vehicle=validated.vehicle_profile,
        )
        hub = graph.hub_node()
        goal = graph.goal_node()
        start_id = hub.node_id if hub else None
        goal_id = goal.node_id if goal else None
        if not start_id or not goal_id:
            return _error_payload(
                tool_name,
                "ROUTE_UNAVAILABLE",
                "Simpul asal atau tujuan tidak dapat dipetakan pada graf OSM Laguboti.",
                "Gunakan landmark dalam cakupan koridor Laguboti seperti hub_jne_laguboti, it_del_sitoluama, sma_unggul_del, pasar_laguboti.",
            )

        result = astar_search(graph, start_id, goal_id, heuristic_fn=euclidean_heuristic)
        if not result.found:
            return _error_payload(
                tool_name,
                "ROUTE_NOT_FOUND",
                f"Tidak ditemukan lintasan jalan terhubung antara '{validated.origin_landmark}' dan '{validated.destination_landmark}'.",
                "Periksa apakah kedua landmark berada dalam jaringan jalan Laguboti yang saling terhubung.",
            )

        # Estimasi waktu tempuh (kecepatan rata-rata 32 km/jam untuk koridor sub-urban)
        est_minutes = round((result.total_distance / 32.0) * 60.0, 1)

        # Hitung jarak garis lurus & rasio belokan untuk catatan kondisi lapangan ramah kurir
        import math as _math

        c_orig = LANDMARKS.get(validated.origin_landmark)
        c_dest = LANDMARKS.get(validated.destination_landmark)
        straight_km = 0.0
        detour_ratio = 1.0
        if c_orig and c_dest:
            dlat = _math.radians(c_dest[0] - c_orig[0])
            dlon = _math.radians(c_dest[1] - c_orig[1])
            a_hav = (
                _math.sin(dlat / 2.0) ** 2
                + _math.cos(_math.radians(c_orig[0]))
                * _math.cos(_math.radians(c_dest[0]))
                * _math.sin(dlon / 2.0) ** 2
            )
            straight_km = round(6371.0 * 2.0 * _math.asin(_math.sqrt(a_hav)), 2)
            if straight_km > 0.05:
                detour_ratio = round(result.total_distance / straight_km, 2)

        is_motor = validated.vehicle_profile.startswith("motor_")
        if is_motor and detour_ratio <= 1.38:
            route_advisory = (
                "Rute efisien melalui jalan utama dan jalur penghubung lokal resmi untuk motor "
                "sesuai aturan lalu lintas."
            )
        elif (not is_motor) and detour_ratio > 1.35:
            route_advisory = (
                "Armada mobil diarahkan melalui simpang jalan utama yang lebar agar aman untuk "
                "dimensi kendaraan (tidak masuk gang sempit). Tetap patuhi rambu dan arus lalu lintas."
            )
        elif detour_ratio > 1.35:
            route_advisory = (
                "Rute mengikuti simpang jalan besar pada peta; jika memakai jalan penghubung lokal "
                "resmi di area permukiman, pastikan tetap mematuhi rambu dan arah lalu lintas."
            )
        else:
            route_advisory = "Rute langsung mengikuti ruas jalan utama sesuai aturan lalu lintas."

        return {
            "status": "success",
            "tool": tool_name,
            "algorithm": "A* Search (Admissible Euclidean Heuristic — Milestone 1)",
            "data": {
                "origin_landmark": validated.origin_landmark,
                "origin_label": LANDMARK_LABELS.get(validated.origin_landmark, validated.origin_landmark),
                "destination_landmark": validated.destination_landmark,
                "destination_label": LANDMARK_LABELS.get(
                    validated.destination_landmark, validated.destination_landmark
                ),
                "vehicle_profile": validated.vehicle_profile,
                "total_distance_km": round(result.total_distance, 2),
                "straight_line_km": straight_km,
                "detour_ratio": detour_ratio,
                "route_advisory": route_advisory,
                "total_fuel_cost_idr": round(result.total_cost, 0),
                "estimated_travel_minutes": est_minutes,
                "nodes_expanded": result.nodes_expanded,
                "waypoints_count": len(result.path_ids),
                "runtime_ms": round(result.runtime_ms, 3),
            },
        }
    except Exception as exc:
        return _error_payload(
            tool_name,
            "INTERNAL_ERROR",
            f"Gagal menghitung rute A*: {type(exc).__name__}: {exc}",
            "Coba gunakan landmark utama Laguboti (hub_jne_laguboti, it_del_sitoluama, sma_unggul_del, pasar_laguboti, spbu_laguboti).",
        )


def impl_validate_dispatch_csp(
    tracking_ids: Any,
    courier_ids: Any = None,
) -> Dict[str, Any]:
    """
    Memvalidasi kelayakan alokasi paket ke armada menggunakan CSPSolver (Milestone 2)
    dengan memperhitungkan sisa kapasitas berat, volume kubikasi, kualifikasi bulky,
    status HAZMAT, dan batas jam kerja + jeda istirahat wajib UU No. 13/2003.
    """
    tool_name = "validate_dispatch_csp"
    try:
        validated = ValidateDispatchCSPInput(tracking_ids=tracking_ids, courier_ids=courier_ids)
    except ValidationError as exc:
        return _format_validation_error(
            tool_name,
            exc,
            "Kirim 'tracking_ids' berupa list string berformat 'PKG-XXX' (mis. ['PKG-030']) "
            f"dan opsional 'courier_ids' dari {', '.join(VALID_COURIER_IDS)}.",
        )

    try:
        packages: List[Package] = []
        hazmat_blocked: List[str] = []
        missing_ids: List[str] = []

        for tid in validated.tracking_ids:
            row = query_shipment_by_tracking_id(tid, db_path=_ACTIVE_DB_PATH)
            if row is None:
                missing_ids.append(tid)
                continue
            if row["is_hazmat"]:
                hazmat_blocked.append(f"{tid} ({row['description']})")
            packages.append(
                Package(
                    package_id=tid,
                    destination_node=row["destination_landmark"],
                    weight_kg=float(row["weight_kg"]),
                    is_bulky=bool(row["is_bulky"]),
                    estimated_time_hrs=float(row["estimated_service_time_hrs"]),
                    volume_m3=float(row["volume_m3"]),
                )
            )

        if missing_ids:
            return _error_payload(
                tool_name,
                "NOT_FOUND",
                f"Nomor resi tidak ditemukan di database: {', '.join(missing_ids)}",
                "Periksa nomor resi aktif pada rentang PKG-001 hingga PKG-050.",
            )

        if hazmat_blocked:
            return {
                "status": "success",
                "tool": tool_name,
                "is_feasible": False,
                "reason": (
                    f"DITOLAK (HOLD HAZMAT): Paket terindikasi barang berbahaya/mudah terbakar: "
                    f"{', '.join(hazmat_blocked)}. Wajib verifikasi SOP Dangerous Goods sebelum dispatch."
                ),
                "hazmat_flagged": hazmat_blocked,
                "assignment": None,
            }

        # Bangun armada dari sisa kapasitas riil di SQLite
        all_couriers = query_couriers(db_path=_ACTIVE_DB_PATH)
        selected_rows = (
            [c for c in all_couriers if c["courier_id"] in validated.courier_ids]
            if validated.courier_ids is not None
            else all_couriers
        )

        csp_couriers: List[Courier] = []
        for c in selected_rows:
            csp_couriers.append(
                Courier(
                    courier_id=c["courier_id"],
                    name=c["name"],
                    vehicle_type=c["vehicle_type"],
                    max_capacity_kg=max(0.0, float(c["remaining_capacity_kg"])),
                    max_work_hours=max(0.0, float(c["remaining_work_hours"])),
                    can_handle_bulky=bool(c["can_handle_bulky"]),
                    max_volume_m3=max(0.0001, float(c["remaining_volume_m3"])),
                )
            )

        solver = CSPSolver(packages=packages, couriers=csp_couriers)
        solution = solver.solve(use_ac3_preprocess=True, use_forward_checking=True)

        if solution is None:
            # Berikan penjelasan detail mengapa infeasible
            bulky_pkgs = [p.package_id for p in packages if p.is_bulky]
            has_box = any(c.can_handle_bulky for c in csp_couriers)
            reasons: List[str] = []
            if bulky_pkgs and not has_box:
                reasons.append(
                    f"Paket bulky ({', '.join(bulky_pkgs)}) tidak dapat diangkut oleh armada motor non-bulky."
                )
            if sum(p.weight_kg for p in packages) > sum(c.max_capacity_kg for c in csp_couriers):
                reasons.append("Total bobot muatan melebihi sisa kapasitas berat armada terpilih.")
            if sum(p.volume_m3 for p in packages) > sum(c.max_volume_m3 for c in csp_couriers):
                reasons.append("Total kubikasi muatan melebihi sisa volume boks armada terpilih.")
            if not reasons:
                reasons.append(
                    "Kombinasi kapasitas berat, volume kubikasi, kualifikasi bulky, atau batas jam kerja (UU 13/2003) tidak terpenuhi."
                )

            return {
                "status": "success",
                "tool": tool_name,
                "algorithm": "CSP Solver (AC-3 + Forward Checking + MRV/LCV — Milestone 2)",
                "is_feasible": False,
                "reason": " ".join(reasons),
                "assignment": None,
                "metrics": {
                    "execution_time_ms": round(solver.metrics.execution_time_ms, 3),
                    "backtrack_count": solver.metrics.backtrack_count,
                    "pruned_values": solver.metrics.ac3_pruned_values,
                },
            }

        is_valid, verify_msg = solver.verify_assignment(solution.assignment)
        return {
            "status": "success",
            "tool": tool_name,
            "algorithm": "CSP Solver (AC-3 + Forward Checking + MRV/LCV — Milestone 2)",
            "is_feasible": is_valid,
            "verification_message": verify_msg,
            "assignment": solution.assignment,
            "allocated_load_kg": {k: round(v, 2) for k, v in solution.courier_loads.items() if v > 0},
            "allocated_volume_m3": {k: round(v, 4) for k, v in solution.courier_volumes.items() if v > 0},
            "allocated_time_hrs": {k: round(v, 2) for k, v in solution.courier_times.items() if v > 0},
            "metrics": {
                "execution_time_ms": round(solution.metrics.execution_time_ms, 3),
                "backtrack_count": solution.metrics.backtrack_count,
                "forward_check_pruned": solution.metrics.forward_check_pruned,
            },
        }
    except Exception as exc:
        return _error_payload(
            tool_name,
            "INTERNAL_ERROR",
            f"Kesalahan menjalankan CSP Solver: {type(exc).__name__}: {exc}",
            "Pastikan tracking_ids dan courier_ids valid.",
        )


def impl_calculate_insurance_claim(
    tracking_id: Any,
    damage_type: Any,
    days_since_received: Any,
) -> Dict[str, Any]:
    """
    Menghitung kelayakan dan estimasi kompensasi ganti rugi/klaim asuransi
    berdasarkan data pengiriman di SQLite dan aturan standar ekspedisi (batas lapor 3x24 jam).
    """
    tool_name = "calculate_insurance_claim"
    try:
        validated = CalculateInsuranceClaimInput(
            tracking_id=tracking_id,
            damage_type=damage_type,
            days_since_received=days_since_received,
        )
    except ValidationError as exc:
        return _format_validation_error(
            tool_name,
            exc,
            "Format wajib: tracking_id='PKG-XXX', damage_type salah satu dari "
            "['RUSAK_SEBAGIAN', 'RUSAK_TOTAL', 'HILANG'], days_since_received berupa integer 0-365.",
        )

    try:
        shipment = query_shipment_by_tracking_id(validated.tracking_id, db_path=_ACTIVE_DB_PATH)
        if shipment is None:
            return _error_payload(
                tool_name,
                "NOT_FOUND",
                f"Nomor resi '{validated.tracking_id}' tidak ditemukan di database operasional.",
                "Verifikasi nomor resi sebelum memproses perhitungan klaim.",
            )

        max_claim_days = 3  # Standar batas waktu pelaporan klaim ekspedisi (3 x 24 jam)
        declared_value = int(shipment["declared_value_idr"])
        shipping_fee = int(shipment["shipping_fee_idr"])
        is_insured = bool(shipment["is_insured"])

        if validated.days_since_received > max_claim_days:
            is_eligible = False
            payout = 0
            reason = (
                f"DITOLAK: Pengajuan melewati batas waktu maksimal pelaporan klaim "
                f"({validated.days_since_received} hari > batas {max_claim_days} hari / 3x24 jam)."
            )
        else:
            is_eligible = True
            if is_insured:
                # Paket berasuransi: penggantian sesuai nilai barang (50% jika rusak sebagian, 100% jika rusak total/hilang)
                ratio = 0.50 if validated.damage_type == "RUSAK_SEBAGIAN" else 1.00
                payout = int(min(declared_value * ratio, 20_000_000))
                reason = (
                    f"DISETUJUI (Berasuransi): Pengajuan dalam batas {max_claim_days} hari. "
                    f"Kompensasi {int(ratio * 100)}% dari nilai deklarasi Rp {declared_value:,} "
                    f"(wajib melampirkan video unboxing, foto kerusakan, resi asli, dan invoice)."
                )
            else:
                # Paket non-asuransi: plafon standar maksimal 10x ongkos kirim atau maks Rp 1.000.000
                non_insured_cap = min(shipping_fee * 10, 1_000_000)
                payout = int(min(declared_value, non_insured_cap))
                reason = (
                    f"DISETUJUI TERBATAS (Tanpa Asuransi): Pengajuan dalam batas {max_claim_days} hari. "
                    f"Sesuai plafon non-asuransi maksimal 10x ongkir (10 x Rp {shipping_fee:,} = Rp {shipping_fee * 10:,}, "
                    f"plafon maks Rp 1.000.000)."
                )

        claim_id = f"CLM-{validated.tracking_id}-{validated.damage_type[:3]}"
        record_claim_evaluation(
            claim_id=claim_id,
            tracking_id=validated.tracking_id,
            damage_type=validated.damage_type,
            days_since_received=validated.days_since_received,
            is_eligible=is_eligible,
            estimated_payout_idr=payout,
            decision_reason=reason,
            db_path=_ACTIVE_DB_PATH,
        )

        return {
            "status": "success",
            "tool": tool_name,
            "data": {
                "claim_id": claim_id,
                "tracking_id": validated.tracking_id,
                "item_description": shipment["description"],
                "is_insured": is_insured,
                "declared_value_idr": declared_value,
                "shipping_fee_idr": shipping_fee,
                "damage_type": validated.damage_type,
                "days_since_received": validated.days_since_received,
                "max_claim_window_days": max_claim_days,
                "is_eligible": is_eligible,
                "estimated_payout_idr": payout,
                "decision_reason": reason,
            },
        }
    except Exception as exc:
        return _error_payload(
            tool_name,
            "INTERNAL_ERROR",
            f"Gagal memproses perhitungan klaim: {type(exc).__name__}: {exc}",
            "Pastikan seluruh parameter klaim bertipe valid.",
        )


# ---------------------------------------------------------------------------
# Inisialisasi Server FastMCP Terstandar Industri
# ---------------------------------------------------------------------------

mcp = FastMCP(
    name="PARDALANI (CERTAN-01) Enterprise Logistics MCP Server",
    instructions=(
        "Server Model Context Protocol resmi untuk sistem logistik cerdas PARDALANI "
        "(fondasi CERTAN-01, Koridor Laguboti-Balige). Menyediakan akses tervalidasi ke Basis Pengetahuan SOP "
        "ChromaDB (M3), Database Operasional SQLite, Mesin Rute A* (M1), dan CSP Solver (M2)."
    ),
)


@mcp.tool(
    name="search_sop_knowledge_base",
    description=(
        "Mencari peraturan, SOP ekspedisi (J&T, SiCepat, Pos Indonesia), kebijakan retur/COD, "
        "aturan barang berbahaya (HAZMAT), klaim asuransi, atau UU Ketenagakerjaan (UU 13/2003) "
        "pada Basis Pengetahuan Korpus ChromaDB (Milestone 3). Mengembalikan potongan teks beserta "
        "citation_tag wajib untuk jawaban ter-grounding."
    ),
)
def search_sop_knowledge_base(
    query: str,
    top_k: int = 4,
    category: Optional[str] = None,
    min_similarity: float = DEFAULT_RAG_MIN_SIMILARITY,
) -> Dict[str, Any]:
    return impl_search_sop_knowledge_base(
        query=query,
        top_k=top_k,
        category=category,
        min_similarity=min_similarity,
    )


@mcp.tool(
    name="get_shipment_details",
    description=(
        "Mengambil detail lengkap resi pengiriman (barang, berat kg, volume m3, status bulky/HAZMAT/COD, "
        "nilai deklarasi, asuransi, tujuan landmark, dan status pengiriman) dari database SQLite operasional. "
        "Argumen tracking_id WAJIB berformat ketat 'PKG-XXX' (contoh: 'PKG-004', 'PKG-030')."
    ),
)
def get_shipment_details(tracking_id: str) -> Dict[str, Any]:
    return impl_get_shipment_details(tracking_id=tracking_id)


@mcp.tool(
    name="check_fleet_status",
    description=(
        "Mengecek ketersediaan armada kurir depot Laguboti beserta sisa kapasitas muatan (kg), "
        "sisa volume boks (m3), sisa jam kerja legal (maks 8 jam), dan kualifikasi paket bulky. "
        "ID kurir resmi: K1_BEBEK, K2_MATIK, K3_BOX1, K4_MATIK, K5_BOX2."
    ),
)
def check_fleet_status(
    courier_id: Optional[str] = None,
    only_available: bool = False,
) -> Dict[str, Any]:
    return impl_check_fleet_status(courier_id=courier_id, only_available=only_available)


@mcp.tool(
    name="calculate_delivery_route",
    description=(
        "Menghitung rute pengiriman terpendek dan estimasi biaya BBM riil menggunakan algoritma "
        "A* Search (Milestone 1) pada graf jaringan jalan OpenStreetMap Laguboti-Balige. "
        "Gunakan key landmark baku (mis. 'hub_jne_laguboti', 'it_del_sitoluama', 'sma_unggul_del', "
        "'pasar_laguboti', 'spbu_laguboti') dan vehicle_profile ('motor_matik_kurir', 'motor_bebek_kurir', 'mobil_box_kurir')."
    ),
)
def calculate_delivery_route(
    origin_landmark: str,
    destination_landmark: str,
    vehicle_profile: str = "motor_matik_kurir",
) -> Dict[str, Any]:
    return impl_calculate_delivery_route(
        origin_landmark=origin_landmark,
        destination_landmark=destination_landmark,
        vehicle_profile=vehicle_profile,
    )


@mcp.tool(
    name="validate_dispatch_csp",
    description=(
        "Memvalidasi secara matematis apakah daftar paket (tracking_ids berformat ['PKG-XXX']) "
        "legal dialokasikan ke armada kurir (courier_ids opsional) menggunakan CSP Solver Milestone 2 "
        "(AC-3 + Forward Checking + kapasitas berat, volume m3, kualifikasi bulky, cek HAZMAT, "
        "dan batas jam kerja + jeda istirahat UU No. 13/2003)."
    ),
)
def validate_dispatch_csp(
    tracking_ids: List[str],
    courier_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return impl_validate_dispatch_csp(tracking_ids=tracking_ids, courier_ids=courier_ids)


@mcp.tool(
    name="calculate_insurance_claim",
    description=(
        "Menghitung kelayakan dan estimasi nominal kompensasi ganti rugi/klaim asuransi "
        "berdasarkan database pengiriman SQLite dan ketentuan batas lapor 3x24 jam. "
        "Argumen: tracking_id ('PKG-XXX'), damage_type ('RUSAK_SEBAGIAN'|'RUSAK_TOTAL'|'HILANG'), "
        "days_since_received (integer >= 0)."
    ),
)
def calculate_insurance_claim(
    tracking_id: str,
    damage_type: str,
    days_since_received: int,
) -> Dict[str, Any]:
    return impl_calculate_insurance_claim(
        tracking_id=tracking_id,
        damage_type=damage_type,
        days_since_received=days_since_received,
    )


def main() -> None:
    """Entry point menjalankan server FastMCP melalui transport stdio standar."""
    init_ops_db(_ACTIVE_DB_PATH)
    mcp.run()


if __name__ == "__main__":
    main()
