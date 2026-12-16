"""
observability.py
----------------
Lapisan 5B Proyek Akhir (AgentOps Observability & Structured Tracing):
Mencatat jejak eksekusi agen secara terstruktur (JSONL), menguraikan latensi per
komponen (Guardrails, LLM, FastMCP Tool, ChromaDB RAG), menghitung persentil p50/p95,
serta mengestimasi pemakaian token dan biaya operasional (USD & IDR).

Seluruh query yang masuk ke berkas log otomatis melewati redaksi PII (`guardrails.redact_pii`)
sehingga berkas log observabilitas aman terhadap ketentuan UU PDP No. 27/2022.
"""

from __future__ import annotations

import json
import math
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from certan_01.guardrails import redact_pii

DEFAULT_TRACE_LOG_PATH = Path(__file__).resolve().parents[2] / "logs" / "agentops_traces.jsonl"
USD_TO_IDR_RATE = 16200.0

# Tarif referensi per 1 juta token (USD) — Gemini API Developer Pricing
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-3.7-flash": (0.30, 2.50),
    "gemini-3.8-flash": (0.30, 2.50),
    "Layanan Lokal CERTAN-01": (0.0, 0.0),
    "Guardrail-PreFilter": (0.0, 0.0),
}

_WRITE_LOCK = threading.Lock()


def estimate_token_count(text: str) -> int:
    """Estimasi konservatif jumlah token (~4 karakter/token untuk teks campuran ID/EN/JSON)."""
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 4.0)))


def estimate_cost_usd_idr(
    model_used: str,
    input_tokens: int,
    output_tokens: int,
) -> Tuple[float, float]:
    """Menghitung estimasi biaya inferensi dalam USD dan IDR berdasarkan tarif model."""
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model_used, (0.10, 0.40))
    if "lokal" in (model_used or "").lower() or "mock" in (model_used or "").lower() or "guardrail" in (model_used or "").lower():
        in_rate, out_rate = (0.0, 0.0)
    cost_usd = (max(0, input_tokens) / 1_000_000.0) * in_rate + (max(0, output_tokens) / 1_000_000.0) * out_rate
    cost_idr = cost_usd * USD_TO_IDR_RATE
    return round(cost_usd, 8), round(cost_idr, 4)


@dataclass
class AgentOpsTraceRecord:
    """Satu baris catatan observabilitas terstruktur untuk satu transaksi agen."""

    trace_id: str
    timestamp_utc: str
    query_sanitized: str
    model_used: str
    guardrail_blocked: bool
    guardrail_category: str
    guardrail_risk_level: str
    pii_detected: List[str] = field(default_factory=list)
    output_redacted_flags: List[str] = field(default_factory=list)
    total_steps: int = 0
    tools_called: List[str] = field(default_factory=list)
    self_correction_triggered: bool = False
    self_correction_succeeded: bool = False
    is_safe_refusal: bool = False
    grounding_verified: bool = True
    citations_count: int = 0
    guardrail_latency_ms: float = 0.0
    tool_latency_ms: float = 0.0
    rag_latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    estimated_input_tokens: int = 0
    estimated_output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    estimated_cost_idr: float = 0.0
    step_spans: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_trace_record(
    *,
    user_query: str,
    final_answer: str,
    model_used: str,
    steps: Sequence[Any],
    tools_called: Sequence[str],
    total_latency_ms: float,
    guardrail_verdict: Optional[Any] = None,
    output_redacted_flags: Optional[Sequence[str]] = None,
    self_correction_triggered: bool = False,
    self_correction_succeeded: bool = False,
    is_safe_refusal: bool = False,
    grounding_verified: bool = True,
    citations_count: int = 0,
    system_prompt_chars: int = 2800,
) -> AgentOpsTraceRecord:
    """Menyusun satu objek `AgentOpsTraceRecord` terukur dari hasil eksekusi agen."""
    trace_id = f"trc_{uuid.uuid4().hex[:12]}"
    ts_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")

    marker = "[PERTANYAAN TERBARU PENGGUNA]"
    raw_latest = user_query.split(marker, 1)[1].strip() if marker in (user_query or "") else (user_query or "").strip()
    query_safe, pii_from_query = redact_pii(raw_latest[:400])

    g_blocked = bool(getattr(guardrail_verdict, "is_blocked", False))
    g_cat = str(getattr(guardrail_verdict, "category", "SAFE"))
    g_risk = str(getattr(guardrail_verdict, "risk_level", "SAFE"))
    g_ms = float(getattr(guardrail_verdict, "latency_ms", 0.0))
    pii_list = list(getattr(guardrail_verdict, "pii_detected", None) or pii_from_query)

    tool_ms = 0.0
    rag_ms = 0.0
    step_spans: List[Dict[str, Any]] = []
    obs_chars = 0
    thought_chars = 0

    for st in steps:
        dec = str(getattr(st, "decision_type", "FINAL_ANSWER"))
        act = getattr(st, "action_name", None)
        lat = float(getattr(st, "latency_ms", 0.0))
        if dec == "ACTION" and act:
            tool_ms += lat
            if act == "search_sop_knowledge_base":
                rag_ms += lat
            obs = getattr(st, "observation", None)
            if obs is not None:
                obs_chars += len(json.dumps(obs, ensure_ascii=False))
        thought_chars += len(str(getattr(st, "thought", "")))
        step_spans.append(
            {
                "step": int(getattr(st, "step_number", 0)),
                "type": dec,
                "tool": act,
                "latency_ms": round(lat, 2),
                "is_error": bool(getattr(st, "is_error_observation", False)),
                "is_self_correction": bool(getattr(st, "is_self_correction_step", False)),
            }
        )

    llm_ms = max(0.0, float(total_latency_ms) - g_ms - tool_ms)
    if g_blocked:
        in_tokens = 0
        out_tokens = 0
    else:
        n_llm_calls = max(1, len(steps))
        in_tokens = estimate_token_count(user_query) + (system_prompt_chars // 4) * n_llm_calls + (obs_chars // 4)
        out_tokens = estimate_token_count(final_answer) + (thought_chars // 4)

    cost_usd, cost_idr = estimate_cost_usd_idr(model_used, in_tokens, out_tokens)

    return AgentOpsTraceRecord(
        trace_id=trace_id,
        timestamp_utc=ts_utc,
        query_sanitized=query_safe,
        model_used=model_used,
        guardrail_blocked=g_blocked,
        guardrail_category=g_cat,
        guardrail_risk_level=g_risk,
        pii_detected=pii_list,
        output_redacted_flags=list(output_redacted_flags or []),
        total_steps=len(steps),
        tools_called=list(tools_called),
        self_correction_triggered=self_correction_triggered,
        self_correction_succeeded=self_correction_succeeded,
        is_safe_refusal=is_safe_refusal,
        grounding_verified=grounding_verified,
        citations_count=citations_count,
        guardrail_latency_ms=round(g_ms, 3),
        tool_latency_ms=round(tool_ms, 2),
        rag_latency_ms=round(rag_ms, 2),
        llm_latency_ms=round(llm_ms, 2),
        total_latency_ms=round(float(total_latency_ms), 2),
        estimated_input_tokens=in_tokens,
        estimated_output_tokens=out_tokens,
        estimated_cost_usd=cost_usd,
        estimated_cost_idr=cost_idr,
        step_spans=step_spans,
    )


class AgentOpsTracer:
    """Pencatat observabilitas JSONL *thread-safe* untuk seluruh transaksi agen CERTAN-01."""

    def __init__(self, log_path: Path | str = DEFAULT_TRACE_LOG_PATH, enabled: bool = True) -> None:
        self.log_path = Path(log_path)
        self.enabled = enabled

    def record(self, trace: AgentOpsTraceRecord) -> AgentOpsTraceRecord:
        """Menulis satu baris JSON terstruktur ke berkas log observabilitas."""
        if not self.enabled:
            return trace
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(trace.to_dict(), ensure_ascii=False)
            with _WRITE_LOCK:
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
        except Exception:
            # Observabilitas tidak boleh menjatuhkan alur utama aplikasi
            pass
        return trace

    def read_recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Membaca N entri log observabilitas terbaru."""
        if not self.log_path.exists():
            return []
        rows: List[Dict[str, Any]] = []
        try:
            with self.log_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rows.append(json.loads(s))
                    except json.JSONDecodeError:
                        continue
        except Exception:
            return []
        return rows[-limit:] if limit > 0 else rows


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = idx - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def summarize_traces(traces: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Menghitung statistik agregat AgentOps (p50, p95, rerata komponen, token, dan biaya)."""
    n = len(traces)
    if n == 0:
        return {
            "total_runs": 0,
            "blocked_runs": 0,
            "safe_refusal_runs": 0,
            "grounding_verified_pct": 100.0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
            "latency_mean_ms": 0.0,
            "avg_guardrail_ms": 0.0,
            "avg_tool_ms": 0.0,
            "avg_rag_ms": 0.0,
            "avg_llm_ms": 0.0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_cost_usd": 0.0,
            "total_cost_idr": 0.0,
            "avg_cost_idr_per_query": 0.0,
            "tool_call_distribution": {},
        }

    totals = sorted(float(t.get("total_latency_ms", 0.0)) for t in traces)
    blocked = sum(1 for t in traces if t.get("guardrail_blocked"))
    refusals = sum(1 for t in traces if t.get("is_safe_refusal"))
    verified = sum(1 for t in traces if t.get("grounding_verified", True))

    in_tok = sum(int(t.get("estimated_input_tokens", 0)) for t in traces)
    out_tok = sum(int(t.get("estimated_output_tokens", 0)) for t in traces)
    cost_usd = sum(float(t.get("estimated_cost_usd", 0.0)) for t in traces)
    cost_idr = sum(float(t.get("estimated_cost_idr", 0.0)) for t in traces)

    tool_dist: Dict[str, int] = {}
    for t in traces:
        for tool_name in t.get("tools_called", []) or []:
            tool_dist[tool_name] = tool_dist.get(tool_name, 0) + 1

    return {
        "total_runs": n,
        "blocked_runs": blocked,
        "safe_refusal_runs": refusals,
        "grounding_verified_pct": round((verified / n) * 100.0, 2),
        "latency_p50_ms": round(_percentile(totals, 50.0), 2),
        "latency_p95_ms": round(_percentile(totals, 95.0), 2),
        "latency_mean_ms": round(sum(totals) / n, 2),
        "avg_guardrail_ms": round(sum(float(t.get("guardrail_latency_ms", 0.0)) for t in traces) / n, 3),
        "avg_tool_ms": round(sum(float(t.get("tool_latency_ms", 0.0)) for t in traces) / n, 2),
        "avg_rag_ms": round(sum(float(t.get("rag_latency_ms", 0.0)) for t in traces) / n, 2),
        "avg_llm_ms": round(sum(float(t.get("llm_latency_ms", 0.0)) for t in traces) / n, 2),
        "total_input_tokens": in_tok,
        "total_output_tokens": out_tok,
        "total_cost_usd": round(cost_usd, 6),
        "total_cost_idr": round(cost_idr, 2),
        "avg_cost_idr_per_query": round(cost_idr / n, 2),
        "tool_call_distribution": tool_dist,
    }
