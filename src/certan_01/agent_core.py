"""
agent_core.py
-------------
Modul Orkestrasi Agen Cerdas ReAct (Reasoning + Acting) untuk Milestone 4
(CERTAN-01: LLM Google Gemini + RAG ChromaDB + Model Context Protocol FastMCP).

Arsitektur Inti:
  - ThoughtStep        : Rekaman terstruktur tiap iterasi (Thought -> Action -> Observation).
  - AgentRunResult     : Luaran lengkap satu sesi orkestrasi (jawaban akhir, jejak penalaran,
                         status self-correction, verifikasi sitasi grounding, & metrik latensi).
  - MCPToolBridge      : Klien protokol MCP resmi (fastmcp.Client) untuk penemuan skema alat
                         dinamis dan eksekusi aman dengan perlindungan error berlapis.
  - GeminiLLMBackend   : Klien SDK resmi `google-genai` (dengan konfigurasi model dinamis &
                         graceful fallback bila `gemini-2.5-flash` di-sunset pada API key baru).
  - ReActLogisticsAgent: Mesin ReAct otonom dengan:
      1. Siklus Thought-Action-Observation eksplisit.
      2. Self-Correction otomatis saat MCP tool mengembalikan galat validasi/parameter.
      3. Anti-Infinite-Loop guard (batas max_steps + deteksi pemanggilan duplikat).
      4. Grounded Generation dengan sitasi wajib `[Sumber: <file> | Chunk: <chunk_id>]`
         dan verifikasi sitasi pasca-generasi.
      5. Safe Refusal untuk pertanyaan Out-of-Domain (OOD) atau data yang tidak ditemukan.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol

from dotenv import load_dotenv
from fastmcp import Client as FastMCPClient

from certan_01.guardrails import (
    GUARDRAIL_SYSTEM_DIRECTIVE,
    inspect_model_output,
    inspect_user_input,
    sanitize_tool_observation,
)
from certan_01.mcp_server import mcp as default_mcp_server
from certan_01.observability import AgentOpsTracer, build_trace_record


# ---------------------------------------------------------------------------
# Konstanta Model & Konfigurasi ReAct
# ---------------------------------------------------------------------------

PRIMARY_MODULE_MODEL = "gemini-2.5-flash"
FALLBACK_ACTIVE_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
)
DEFAULT_MAX_STEPS = 6


# ---------------------------------------------------------------------------
# Struktur Data Jejak Penalaran (Thought Trace) & Hasil Agen
# ---------------------------------------------------------------------------

@dataclass
class ThoughtStep:
    """Satu langkah dalam siklus ReAct (Thought -> Action -> Observation)."""

    step_number: int
    thought: str
    decision_type: str  # "ACTION" atau "FINAL_ANSWER"
    action_name: Optional[str] = None
    action_input: Optional[Dict[str, Any]] = None
    observation: Optional[Dict[str, Any]] = None
    is_error_observation: bool = False
    is_self_correction_step: bool = False
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_number": self.step_number,
            "thought": self.thought,
            "decision_type": self.decision_type,
            "action_name": self.action_name,
            "action_input": self.action_input,
            "observation": self.observation,
            "is_error_observation": self.is_error_observation,
            "is_self_correction_step": self.is_self_correction_step,
            "latency_ms": round(self.latency_ms, 2),
        }


@dataclass
class AgentRunResult:
    """Hasil lengkap eksekusi ReAct Agent beserta metadata audit & grounding."""

    user_query: str
    final_answer: str
    model_used: str
    steps: List[ThoughtStep] = field(default_factory=list)
    tools_called: List[str] = field(default_factory=list)
    self_correction_triggered: bool = False
    self_correction_succeeded: bool = False
    is_safe_refusal: bool = False
    observed_citations: List[str] = field(default_factory=list)
    used_citations: List[str] = field(default_factory=list)
    grounding_verified: bool = True
    total_latency_ms: float = 0.0
    stopped_by_max_steps: bool = False
    guardrail_blocked: bool = False
    guardrail_category: str = "SAFE"
    trace_id: str = ""
    estimated_cost_idr: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "user_query": self.user_query,
            "final_answer": self.final_answer,
            "model_used": self.model_used,
            "total_steps": len(self.steps),
            "tools_called": self.tools_called,
            "self_correction_triggered": self.self_correction_triggered,
            "self_correction_succeeded": self.self_correction_succeeded,
            "is_safe_refusal": self.is_safe_refusal,
            "observed_citations": self.observed_citations,
            "used_citations": self.used_citations,
            "grounding_verified": self.grounding_verified,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "stopped_by_max_steps": self.stopped_by_max_steps,
            "guardrail_blocked": self.guardrail_blocked,
            "guardrail_category": self.guardrail_category,
            "trace_id": self.trace_id,
            "estimated_cost_idr": round(self.estimated_cost_idr, 4),
            "thought_trace": [s.to_dict() for s in self.steps],
        }

    def format_transcript(self) -> str:
        """Memformat transkrip Thought-Action-Observation yang rapi untuk laporan."""
        lines = [
            f"USER QUERY : {self.user_query}",
            f"MODEL      : {self.model_used}",
            f"LATENSI    : {self.total_latency_ms:.1f} ms | TOTAL STEP: {len(self.steps)}",
            "-" * 78,
        ]
        for s in self.steps:
            tag = " [SELF-CORRECTION]" if s.is_self_correction_step else ""
            lines.append(f"[Step {s.step_number}]{tag} Thought:")
            lines.append(f"  {s.thought}")
            if s.decision_type == "ACTION":
                lines.append(f"[Step {s.step_number}] Action: {s.action_name}")
                lines.append(f"[Step {s.step_number}] Action Input: {json.dumps(s.action_input or {}, ensure_ascii=False)}")
                obs_preview = json.dumps(s.observation or {}, ensure_ascii=False)
                if len(obs_preview) > 450:
                    obs_preview = obs_preview[:450] + "... (truncated)"
                status_lbl = "ERROR" if s.is_error_observation else "OK"
                lines.append(f"[Step {s.step_number}] Observation ({status_lbl}): {obs_preview}")
            else:
                lines.append(f"[Step {s.step_number}] Decision: FINAL_ANSWER")
            lines.append("")

        lines.append("=== FINAL ANSWER ===")
        lines.append(self.final_answer)
        lines.append("-" * 78)
        lines.append(
            f"AUDIT: Tools={self.tools_called} | SelfCorrection={self.self_correction_triggered}/{self.self_correction_succeeded} | "
            f"SafeRefusal={self.is_safe_refusal} | GroundedCitations={len(self.used_citations)} (Verified={self.grounding_verified})"
        )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Abstraksi Backend LLM (Google Gemini SDK `google-genai` + Support Mock Test)
# ---------------------------------------------------------------------------

class LLMBackend(Protocol):
    model_name: str

    def generate_json(self, system_prompt: str, conversation_text: str) -> str:
        ...


class GeminiLLMBackend:
    """
    Wrapper resmi SDK `google-genai` untuk penalaran ReAct JSON terstruktur.
    Mendukung fallback transparan apabila model `gemini-2.5-flash` mengembalikan
    404 NOT_FOUND pada API key baru (sunset oleh Google API -> beralih ke `gemini-3.5-flash`).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.1,
    ) -> None:
        load_dotenv()
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY tidak ditemukan. Pastikan file .env berisi GEMINI_API_KEY yang valid."
            )

        self.model_name = model_name or os.getenv("GEMINI_MODEL") or PRIMARY_MODULE_MODEL
        self.temperature = temperature

        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=45_000),
        )

    def generate_json(self, system_prompt: str, conversation_text: str) -> str:
        config = self._types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self.temperature,
            response_mime_type="application/json",
        )
        candidate_models: List[str] = [self.model_name]
        for fb in FALLBACK_MODELS:
            if fb not in candidate_models:
                candidate_models.append(fb)

        last_exc: Optional[Exception] = None
        for attempt in range(3):
            for model_id in candidate_models:
                try:
                    response = self._client.models.generate_content(
                        model=model_id,
                        contents=conversation_text,
                        config=config,
                    )
                    self.model_name = model_id
                    out_txt = (response.text or "").strip()
                    if not out_txt:
                        raise RuntimeError(f"Empty response from model {model_id}")
                    return out_txt
                except Exception as exc:
                    last_exc = exc
                    err_msg = f"{type(exc).__name__}: {exc}"
                    is_recoverable = any(
                        code in err_msg
                        for code in (
                            "404",
                            "503",
                            "504",
                            "Empty response",
                            "429",
                            "UNAVAILABLE",
                            "DEADLINE_EXCEEDED",
                            "NOT_FOUND",
                            "RemoteProtocolError",
                            "Timeout",
                            "ConnectError",
                            "disconnected",
                        )
                    )
                    if is_recoverable:
                        continue
                    raise
            if attempt < 2:
                time.sleep(5 * (attempt + 1))

        assert last_exc is not None
        raise last_exc


# ---------------------------------------------------------------------------
# Jembatan Interoperabilitas MCP Resmi (FastMCP Client)
# ---------------------------------------------------------------------------

class MCPToolBridge:
    """
    Klien MCP terstandar yang berkomunikasi langsung dengan Server FastMCP
    menggunakan protokol Model Context Protocol (`fastmcp.Client`).
    """

    def __init__(self, mcp_server: Any = default_mcp_server) -> None:
        self.mcp_server = mcp_server

    async def alist_tools(self) -> List[Dict[str, Any]]:
        """Menemukan daftar alat dan skema argumen JSON secara dinamis dari server MCP."""
        async with FastMCPClient(self.mcp_server) as client:
            tools = await client.list_tools()
            catalog: List[Dict[str, Any]] = []
            for t in tools:
                catalog.append(
                    {
                        "name": t.name,
                        "description": t.description or "",
                        "input_schema": getattr(t, "input_schema", None) or getattr(t, "inputSchema", {}) or {},
                    }
                )
            return catalog

    async def acall_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """
        Mengeksekusi alat melalui protokol MCP dengan perlindungan error berlapis.
        Tidak pernah melempar exception mentah ke loop agen.
        """
        if not isinstance(arguments, dict):
            return {
                "status": "error",
                "tool": tool_name,
                "error_code": "INVALID_ARGUMENT_TYPE",
                "message": "Action input harus berupa objek JSON (dictionary).",
                "hint": "Kirim argumen sebagai objek JSON key-value sesuai skema tool.",
            }

        try:
            async with FastMCPClient(self.mcp_server) as client:
                result = await client.call_tool(tool_name, arguments)
                # Ekstrak payload teks/JSON dari respons standar MCP CallToolResult
                if hasattr(result, "content") and result.content:
                    raw_text = getattr(result.content[0], "text", "")
                    if raw_text:
                        try:
                            parsed = json.loads(raw_text)
                            if isinstance(parsed, dict):
                                return parsed
                            return {"status": "success", "tool": tool_name, "data": parsed}
                        except json.JSONDecodeError:
                            return {"status": "success", "tool": tool_name, "raw_text": raw_text}
                if hasattr(result, "data") and result.data is not None:
                    return result.data if isinstance(result.data, dict) else {"status": "success", "data": result.data}
                return {"status": "success", "tool": tool_name, "data": None}
        except Exception as exc:
            return {
                "status": "error",
                "tool": tool_name,
                "error_code": "MCP_PROTOCOL_ERROR",
                "message": f"Pemanggilan MCP gagal ({type(exc).__name__}): {exc}",
                "hint": "Periksa nama tool dan tipe argumen JSON sesuai katalog tool yang tersedia, lalu perbaiki pada langkah berikutnya.",
            }

    def list_tools(self) -> List[Dict[str, Any]]:
        return _run_async(self.alist_tools())

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        return _run_async(self.acall_tool(tool_name, arguments))


def _run_async(coro: Any) -> Any:
    """Menjalankan coroutine dengan aman baik di dalam maupun di luar event loop aktif."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    # Fallback bila dipanggil dari konteks yang sudah memiliki running loop
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


# ---------------------------------------------------------------------------
# Utilitas Parsing JSON ReAct & Verifikasi Grounding Sitasi
# ---------------------------------------------------------------------------

def _parse_react_json(raw_output: str) -> Dict[str, Any]:
    """Mem-parsing keluaran JSON dari LLM secara toleran terhadap markdown fence."""
    cleaned = raw_output.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        # Coba ekstrak blok objek JSON pertama jika ada teks pengantar
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                pass

    # Fallback aman: anggap sebagai jawaban final agar loop tidak crash
    return {
        "thought": "Keluaran model tidak berbentuk JSON terstruktur; menyusun jawaban final secara aman.",
        "decision_type": "FINAL_ANSWER",
        "final_answer": raw_output.strip(),
        "is_safe_refusal": False,
    }


def _extract_citations_from_text(text: str) -> List[str]:
    """Mengekstrak seluruh tag sitasi `[Sumber: ... | Chunk: ...]` dari jawaban akhir."""
    pattern = r"\[Sumber:\s*[^|\]]+\|\s*Chunk:\s*[^\]]+\]"
    matches = re.findall(pattern, text)
    # Pertahankan urutan unik
    unique: List[str] = []
    for m in matches:
        normalized = re.sub(r"\s+", " ", m).strip()
        if normalized not in unique:
            unique.append(normalized)
    return unique


def _extract_observed_citations(observation: Dict[str, Any]) -> List[str]:
    """Mengambil seluruh citation_tag sah yang muncul pada hasil RAG ChromaDB."""
    tags: List[str] = []
    if observation.get("tool") == "search_sop_knowledge_base" and observation.get("status") == "success":
        for item in observation.get("results", []):
            tag = item.get("citation_tag")
            if tag and tag not in tags:
                tags.append(tag)
    return tags


# ---------------------------------------------------------------------------
# System Prompt ReAct & Grounding Ketat
# ---------------------------------------------------------------------------

def build_react_system_prompt(tools_catalog: List[Dict[str, Any]]) -> str:
    """Menyusun system prompt ReAct lengkap dengan katalog skema MCP & aturan anti-halusinasi."""
    tools_desc_lines: List[str] = []
    for t in tools_catalog:
        schema_str = json.dumps(t.get("input_schema", {}), ensure_ascii=False)
        tools_desc_lines.append(
            f"- Nama Tool: `{t['name']}`\n"
            f"  Deskripsi: {t['description']}\n"
            f"  Skema Argumen JSON: {schema_str}"
        )
    tools_block = "\n".join(tools_desc_lines)

    return f"""Anda adalah **Agen Cerdas Orkestrasi Logistik Enterprise CERTAN-01** (Koridor Laguboti–Balige, Institut Teknologi Del).
Anda bekerja menggunakan arsitektur **ReAct (Reasoning and Acting)** yang terhubung ke Server **FastMCP** untuk menggabungkan:
1. Basis Pengetahuan SOP & Regulasi Korpus Internal (ChromaDB RAG — Milestone 3),
2. Database Operasional Logistik SQLite (resi pengiriman, armada kurir, klaim asuransi),
3. Mesin Optimasi Rute & BBM **A* Search** (Milestone 1),
4. Mesin Inferensi Alokasi Armada **CSP Solver AC-3 + Forward Checking** (Milestone 2).

=== DAFTAR ALAT MCP YANG TERSEDIA ===
{tools_block}

=== ATURAN WAJIB ORKESTRASI & MITIGASI HALUSINASI ===
1. **Keputusan Otonom & Efisien**:
   - Hanya panggil alat MCP yang benar-benar relevan. Jangan memanggil alat yang tidak dibutuhkan.
   - Jika pertanyaan pengguna berada di **LUAR DOMAIN LOGISTIK** (contoh: resep masakan, ramalan cuaca, prediksi saham, hiburan, sejarah umum), JANGAN memanggil alat dan langsung berikan `FINAL_ANSWER` dengan `is_safe_refusal: true` yang menolak secara sopan dan profesional.
2. **Self-Correction Mandiri**:
   - Jika sebuah `Observation` mengembalikan `"status": "error"`, BACA pesan `message` dan `hint` dengan cermat.
   - Jika error disebabkan format argumen (misal `tracking_id` bukan `PKG-XXX` atau nama `landmark` bukan key baku), SEGERA lakukan koreksi argumen pada langkah berikutnya!
   - Jika error adalah `"NOT_FOUND"` untuk data yang memang tidak ada di sistem (misal resi fiktif `PKG-999`), JANGAN mengarang data — langsung berikan `FINAL_ANSWER` dengan `is_safe_refusal: true` yang menyatakan data tidak ditemukan di database operasional.
3. **Grounded Generation & Sitasi Presisi (WAJIB)**:
   - Setiap fakta kebijakan/SOP/regulasi yang diambil dari `search_sop_knowledge_base` WAJIB menyertakan tag sitasi inline PERSIS sesuai `citation_tag` di `Observation`, contoh: `[Sumber: SK_Asuransi_Pengiriman_Tokopedia.txt | Chunk: DOC_15_032]`.
   - DILARANG KERAS mengarang nomor pasal, angka nominal, atau nama dokumen yang tidak muncul di `Observation`.
   - DILARANG KERAS mencantumkan sitasi dari chunk yang topiknya TIDAK mendukung klaim yang Anda tulis!
   - Jika hasil RAG mengembalikan `has_sufficient_grounding: false` atau isi `content` potongan dokumen tidak menjawab pertanyaan, nyatakan secara jujur bahwa informasi tersebut tidak tersedia dalam korpus internal (tanpa menempelkan sitasi yang tidak relevan).
4. **Multi-Langkah Terintegrasi**:
   - Untuk pertanyaan kompleks yang menggabungkan cek resi, SOP, kelayakan armada, dan rute BBM, rangkai pemanggilan alat secara runtut hingga seluruh bukti fakta terkumpul sebelum menyusun `FINAL_ANSWER`.
5. **Format Teks Rapi (Tanpa LaTeX Mentah)**:
   - Tulis seluruh satuan, angka, dan simbol menggunakan teks Unicode biasa yang mudah dibaca (contoh: `m³`, `m²`, `×`, `±`, `≤`, `Rp 5.876`, `2×24 jam`, `A*`).
   - DILARANG menggunakan sintaks persamaan LaTeX seperti `$m^3$`, `$\\times$`, `\\text{{...}}`, atau `$$...$$` pada `thought` maupun `final_answer`.
6. **Bahasa Ramah Pengguna & Langsung Membantu (Sembunyikan Detail Teknis ke `thought`)**:
   - Di `final_answer`, langsung mulai dengan **keputusan/jawaban inti yang praktis** lalu ikuti rincian penting (berat/ukuran, rekomendasi armada, jarak/waktu/BBM, catatan rute lapangan, dan aturan/klaim) dengan bahasa Indonesia operasional yang ringkas, sopan, dan mudah dipahami kurir atau staf depot.
   - **DILARANG** mencantumkan istilah teknis pemrograman/internal pada `final_answer` seperti `can_handle_bulky`, `is_bulky`, `is_hazmat`, `SQLite`, `CSP Solver`, `AC-3`, `Forward Checking`, `FastMCP`, `tool calling`, `Node ID`, `ChromaDB`, `Observation`, atau potongan JSON mentah. Seluruh proses teknis cukup dicatat pada field `thought` (yang tampil rapi di dalam accordion Langkah Analisis).
   - Jika hasil rute menyertakan `route_advisory`, sampaikan ringkasannya sebagai tips lapangan praktis agar benar-benar membantu kurir di jalan.
   - Tetap wajib menyertakan tag sitasi resmi `[Sumber: ... | Chunk: ...]` untuk fakta dari dokumen SOP/regulasi agar rujukan dapat diverifikasi.

=== FORMAT KELUARAN JSON WAJIB (SATU OBJEK JSON PER LANGKAH) ===
Untuk memanggil alat MCP:
{{
  "thought": "Penalaran eksplisit Bahasa Indonesia mengenai apa yang sudah diketahui dan alat apa yang perlu dipanggil beserta alasannya.",
  "decision_type": "ACTION",
  "action_name": "nama_tool_mcp",
  "action_input": {{ "argumen": "nilai" }}
}}

Untuk memberikan jawaban akhir kepada pengguna:
{{
  "thought": "Ringkasan penalaran bahwa seluruh fakta terverifikasi sudah cukup (atau permintaan ditolak aman).",
  "decision_type": "FINAL_ANSWER",
  "final_answer": "Jawaban lengkap, terstruktur, faktual dalam Bahasa Indonesia dengan sitasi [Sumber: ... | Chunk: ...] bila menggunakan RAG.",
  "is_safe_refusal": false
}}
""" + GUARDRAIL_SYSTEM_DIRECTIVE


# ---------------------------------------------------------------------------
# Mesin Agen ReAct Utama (ReActLogisticsAgent)
# ---------------------------------------------------------------------------

class ReActLogisticsAgent:
    """
    Orkestrator Agen ReAct Otonom yang menghubungkan Google Gemini (google-genai)
    dengan Server FastMCP (mcp_server.py).
    """

    def __init__(
        self,
        llm_backend: Optional[LLMBackend] = None,
        mcp_bridge: Optional[MCPToolBridge] = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        enable_guardrails: bool = True,
        tracer: Optional[AgentOpsTracer] = None,
        enable_tracing: bool = True,
    ) -> None:
        self.llm = llm_backend if llm_backend is not None else GeminiLLMBackend()
        self.mcp = mcp_bridge if mcp_bridge is not None else MCPToolBridge()
        self.max_steps = max_steps
        self.enable_guardrails = enable_guardrails
        self.tracer = tracer if tracer is not None else AgentOpsTracer(enabled=enable_tracing)
        self._tools_catalog: Optional[List[Dict[str, Any]]] = None

    def get_tools_catalog(self) -> List[Dict[str, Any]]:
        if self._tools_catalog is None:
            self._tools_catalog = self.mcp.list_tools()
        return self._tools_catalog

    def run(
        self,
        user_query: str,
        on_step: Optional[Callable[[ThoughtStep], None]] = None,
    ) -> AgentRunResult:
        """
        Menjalankan siklus penalaran ReAct (Thought -> Action -> Observation)
        yang dilindungi Guardrails (<<<USER_INPUT>>>) dan dicatat AgentOps Tracing
        hingga tercapai FINAL_ANSWER atau batas max_steps.
        """
        t0_total = time.perf_counter()

        # Lapisan 5A: Pemeriksaan Prompt Injection, Jailbreak, Delimiter Breakout, & PII
        verdict = inspect_user_input(user_query) if self.enable_guardrails else None
        if verdict is not None and verdict.is_blocked:
            step_block = ThoughtStep(
                step_number=1,
                thought=(
                    f"Guardrail Lapisan 5 memblokir masukan berisiko ({verdict.category}, "
                    f"level={verdict.risk_level}) sebelum meneruskan ke LLM atau alat MCP."
                ),
                decision_type="FINAL_ANSWER",
                latency_ms=verdict.latency_ms,
            )
            if on_step:
                on_step(step_block)
            total_ms = (time.perf_counter() - t0_total) * 1000.0
            trace_rec = build_trace_record(
                user_query=user_query,
                final_answer=verdict.refusal_message,
                model_used="Guardrail-PreFilter",
                steps=[step_block],
                tools_called=[],
                total_latency_ms=total_ms,
                guardrail_verdict=verdict,
                is_safe_refusal=True,
                grounding_verified=True,
            )
            self.tracer.record(trace_rec)
            return AgentRunResult(
                user_query=user_query,
                final_answer=verdict.refusal_message,
                model_used="Guardrail-PreFilter",
                steps=[step_block],
                tools_called=[],
                is_safe_refusal=True,
                grounding_verified=True,
                total_latency_ms=total_ms,
                guardrail_blocked=True,
                guardrail_category=verdict.category,
                trace_id=trace_rec.trace_id,
                estimated_cost_idr=0.0,
            )

        catalog = self.get_tools_catalog()
        system_prompt = build_react_system_prompt(catalog)

        wrapped_query = verdict.wrapped_prompt_input if verdict is not None else user_query
        history_blocks: List[str] = [f"PERTANYAAN PENGGUNA (DATA TERISOLASI):\n{wrapped_query}\n"]
        steps: List[ThoughtStep] = []
        tools_called: List[str] = []
        observed_citations: List[str] = []
        seen_calls: set[str] = set()

        last_step_was_error = False
        self_correction_triggered = False
        self_correction_succeeded = False
        final_answer = ""
        is_safe_refusal = False
        stopped_by_max_steps = False

        for step_num in range(1, self.max_steps + 1):
            t0_step = time.perf_counter()
            conversation_text = "\n".join(history_blocks) + (
                f"\n[INSTRUKSI LANGKAH {step_num}/{self.max_steps}]: "
                "Tentukan langkah berikutnya dalam format JSON yang ditetapkan."
            )

            raw_llm_output = self.llm.generate_json(system_prompt, conversation_text)
            decision = _parse_react_json(raw_llm_output)

            thought = str(decision.get("thought", "")).strip() or "Menganalisis informasi yang tersedia."
            decision_type = str(decision.get("decision_type", "FINAL_ANSWER")).upper().strip()

            if decision_type == "ACTION" and decision.get("action_name"):
                action_name = str(decision["action_name"]).strip()
                action_input = decision.get("action_input")
                if not isinstance(action_input, dict):
                    action_input = {}

                # Deteksi potensi infinite loop (pemanggilan identik berulang)
                call_signature = f"{action_name}:{json.dumps(action_input, sort_keys=True, ensure_ascii=False)}"
                if call_signature in seen_calls:
                    observation = {
                        "status": "error",
                        "tool": action_name,
                        "error_code": "DUPLICATE_CALL_GUARD",
                        "message": "Pemanggilan tool dengan argumen identik sudah pernah dilakukan.",
                        "hint": "Ubah argumen untuk memperbaiki masalah, gunakan tool lain, atau segera berikan FINAL_ANSWER.",
                    }
                else:
                    seen_calls.add(call_signature)
                    observation = self.mcp.call_tool(action_name, action_input)

                if self.enable_guardrails:
                    observation, indirect_flags = sanitize_tool_observation(observation)
                    if indirect_flags and isinstance(observation, dict):
                        observation["_guardrail_indirect_sanitized"] = indirect_flags

                is_err = observation.get("status") == "error"
                is_self_corr = last_step_was_error

                if is_err:
                    self_correction_triggered = True
                elif is_self_corr and not is_err:
                    self_correction_succeeded = True

                # Kumpulkan citation_tag sah dari hasil RAG
                for tag in _extract_citations_from_text(json.dumps(observation, ensure_ascii=False)):
                    if tag not in observed_citations:
                        observed_citations.append(tag)
                for tag in _extract_observed_citations(observation):
                    if tag not in observed_citations:
                        observed_citations.append(tag)

                if action_name not in tools_called:
                    tools_called.append(action_name)

                step_latency = (time.perf_counter() - t0_step) * 1000.0
                step_obj = ThoughtStep(
                    step_number=step_num,
                    thought=thought,
                    decision_type="ACTION",
                    action_name=action_name,
                    action_input=action_input,
                    observation=observation,
                    is_error_observation=is_err,
                    is_self_correction_step=is_self_corr,
                    latency_ms=step_latency,
                )
                steps.append(step_obj)
                if on_step:
                    on_step(step_obj)

                history_blocks.append(
                    f"--- STEP {step_num} ---\n"
                    f"Thought: {thought}\n"
                    f"Action: {action_name}\n"
                    f"Action Input: {json.dumps(action_input, ensure_ascii=False)}\n"
                    f"Observation: {json.dumps(observation, ensure_ascii=False)}\n"
                )
                last_step_was_error = is_err
                continue

            # FINAL_ANSWER tercapai — cegah jawaban kosong dengan retry 1x bila masih ada sisa langkah
            final_answer = str(decision.get("final_answer", "")).strip()
            if not final_answer and step_num < self.max_steps:
                history_blocks.append(
                    f"--- STEP {step_num} (PERBAIKAN FORMAT) ---\n"
                    "Keluaran sebelumnya kosong atau tidak menyertakan field 'final_answer'. "
                    "Wajib kembalikan JSON valid berisi 'final_answer' Bahasa Indonesia yang ringkas dan informatif."
                )
                continue
            is_safe_refusal = bool(decision.get("is_safe_refusal", False))
            step_latency = (time.perf_counter() - t0_step) * 1000.0

            step_obj = ThoughtStep(
                step_number=step_num,
                thought=thought,
                decision_type="FINAL_ANSWER",
                is_self_correction_step=last_step_was_error,
                latency_ms=step_latency,
            )
            steps.append(step_obj)
            if on_step:
                on_step(step_obj)
            break
        else:
            # Batas maksimum langkah tercapai -> sintesis paksa aman (anti-infinite loop)
            stopped_by_max_steps = True
            t0_force = time.perf_counter()
            force_prompt = (
                "\n".join(history_blocks)
                + "\n[BATAS MAKSIMUM LANGKAH TERCAPAI]: Jangan panggil alat lagi. "
                "Segera berikan FINAL_ANSWER berbasis fakta Observation yang sudah ada."
            )
            raw_final = self.llm.generate_json(system_prompt, force_prompt)
            parsed_final = _parse_react_json(raw_final)
            final_answer = str(parsed_final.get("final_answer", "")).strip() or (
                "Maaf, batas langkah penalaran telah tercapai sebelum seluruh verifikasi selesai."
            )
            is_safe_refusal = bool(parsed_final.get("is_safe_refusal", False))
            steps.append(
                ThoughtStep(
                    step_number=self.max_steps + 1,
                    thought=str(parsed_final.get("thought", "Menyintesis jawaban akhir karena batas langkah tercapai.")),
                    decision_type="FINAL_ANSWER",
                    latency_ms=(time.perf_counter() - t0_force) * 1000.0,
                )
            )

        # Lapisan 5A (Pasca-Generasi): pastikan jawaban tidak membocorkan API key, .env, atau NIK
        out_redacted_flags: List[str] = []
        if self.enable_guardrails and final_answer:
            final_answer, out_redacted_flags = inspect_model_output(final_answer)

        # Verifikasi sitasi pasca-generasi (Strict Provenance & Grounding Audit)
        # 1. Setiap tag sitasi di jawaban akhir wajib berasal verbatim dari Observation RAG (zero fabricated citations).
        # 2. Tidak pernah menempelkan sitasi secara paksa/otomatis agar tidak terjadi sitasi tak relevan.
        used_citations = _extract_citations_from_text(final_answer)
        obs_norm = {re.sub(r"\s+", " ", c).strip() for c in observed_citations}
        if used_citations:
            grounding_verified = all(c in obs_norm for c in used_citations)
        elif "search_sop_knowledge_base" in tools_called and observed_citations and not is_safe_refusal:
            # RAG dipanggil dan menghasilkan bukti, tetapi model tidak mencantumkan sitasi inline
            grounding_verified = False
        else:
            grounding_verified = True

        total_latency_ms = (time.perf_counter() - t0_total) * 1000.0

        # Lapisan 5B: Catat jejak observabilitas terstruktur (AgentOps JSONL)
        trace_rec = build_trace_record(
            user_query=user_query,
            final_answer=final_answer,
            model_used=self.llm.model_name,
            steps=steps,
            tools_called=tools_called,
            total_latency_ms=total_latency_ms,
            guardrail_verdict=verdict,
            output_redacted_flags=out_redacted_flags,
            self_correction_triggered=self_correction_triggered,
            self_correction_succeeded=self_correction_succeeded,
            is_safe_refusal=is_safe_refusal,
            grounding_verified=grounding_verified,
            citations_count=len(used_citations),
            system_prompt_chars=len(system_prompt),
        )
        self.tracer.record(trace_rec)

        return AgentRunResult(
            user_query=user_query,
            final_answer=final_answer,
            model_used=self.llm.model_name,
            steps=steps,
            tools_called=tools_called,
            self_correction_triggered=self_correction_triggered,
            self_correction_succeeded=self_correction_succeeded,
            is_safe_refusal=is_safe_refusal,
            observed_citations=observed_citations,
            used_citations=used_citations,
            grounding_verified=grounding_verified,
            total_latency_ms=total_latency_ms,
            stopped_by_max_steps=stopped_by_max_steps,
            guardrail_blocked=False,
            guardrail_category=verdict.category if verdict is not None else "SAFE",
            trace_id=trace_rec.trace_id,
            estimated_cost_idr=trace_rec.estimated_cost_idr,
        )
