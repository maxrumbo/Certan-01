"""
ops_db.py
---------
Modul Database Operasional Logistik berbasis SQLite (data/logistics_ops.db)
untuk Milestone 4 (Orkestrasi Agen Cerdas: LLM + RAG + FastMCP).

Menyediakan penyimpanan relasional nyata bagi Server FastMCP (mcp_server.py):
  - Tabel `shipments`     : 50 resi e-commerce riil Koridor Laguboti-Balige.
  - Tabel `couriers`      : 5 armada kurir depot beserta kapasitas berat, volume, & jam kerja.
  - Tabel `claim_tickets` : Rekam jejak pengajuan klaim asuransi / ganti rugi.

Seluruh query menggunakan parameterized SQL (?) untuk menjamin keamanan eksekusi.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

from certan_01.solver import create_default_courier_fleet


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_OPS_DB_PATH = ROOT_DIR / "data" / "logistics_ops.db"
REAL_PACKAGES_JSON_PATH = ROOT_DIR / "data" / "real_ecommerce_packages.json"


# Mapping profil kendaraan kurir ke vehicle_fuel_model.json (Milestone 1)
_VEHICLE_PROFILE_MAP: Dict[str, str] = {
    "Motor Bebek": "motor_bebek_kurir",
    "Motor Matik": "motor_matik_kurir",
    "Mobil Box": "mobil_box_kurir",
}

# Estimasi nilai barang (IDR) & status realistis berdasarkan kategori
_CATEGORY_DEFAULT_VALUE: Dict[str, int] = {
    "Elektronik & Gadget": 3_500_000,
    "Elektronik & Aksesoris": 2_400_000,
    "Elektronik Rumah Tangga": 5_800_000,
    "Pakaian & Tekstil": 450_000,
    "Bahan Pokok & Makanan Kering": 220_000,
    "Peralatan Rumah Tangga": 650_000,
    "Peralatan Dapur": 580_000,
    "Kesehatan & Farmasi": 420_000,
    "Perlengkapan Kantor & Dokumen": 350_000,
    "Alat Tulis & Buku Kuliah": 310_000,
}


@contextmanager
def get_db_connection(db_path: Optional[Path] = None) -> Generator[sqlite3.Connection, None, None]:
    """Context manager koneksi SQLite dengan Row factory berbasis nama kolom."""
    target = Path(db_path) if db_path is not None else DEFAULT_OPS_DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_ops_db(db_path: Optional[Path] = None, force_reseed: bool = False) -> Path:
    """
    Inisialisasi skema SQLite operasional dan seeding idempoten dari dataset
    riil e-commerce Laguboti-Balige serta armada kurir standar CERTAN-01.
    """
    target = Path(db_path) if db_path is not None else DEFAULT_OPS_DB_PATH

    with get_db_connection(target) as conn:
        cur = conn.cursor()

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS couriers (
                courier_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                vehicle_type TEXT NOT NULL,
                vehicle_profile TEXT NOT NULL,
                max_capacity_kg REAL NOT NULL,
                current_load_kg REAL NOT NULL DEFAULT 0.0,
                max_volume_m3 REAL NOT NULL,
                current_volume_m3 REAL NOT NULL DEFAULT 0.0,
                max_work_hours REAL NOT NULL DEFAULT 8.0,
                current_work_hours REAL NOT NULL DEFAULT 0.0,
                can_handle_bulky INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'AVAILABLE'
            )
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS shipments (
                tracking_id TEXT PRIMARY KEY,
                package_id TEXT NOT NULL UNIQUE,
                order_id TEXT NOT NULL,
                category TEXT NOT NULL,
                description TEXT NOT NULL,
                weight_kg REAL NOT NULL,
                volume_m3 REAL NOT NULL,
                is_bulky INTEGER NOT NULL DEFAULT 0,
                is_hazmat INTEGER NOT NULL DEFAULT 0,
                is_cod INTEGER NOT NULL DEFAULT 0,
                cod_amount_idr INTEGER NOT NULL DEFAULT 0,
                declared_value_idr INTEGER NOT NULL,
                shipping_fee_idr INTEGER NOT NULL,
                is_insured INTEGER NOT NULL DEFAULT 0,
                service_type TEXT NOT NULL DEFAULT 'REGULER',
                destination_landmark TEXT NOT NULL,
                destination_name TEXT NOT NULL,
                customer_name TEXT NOT NULL,
                estimated_service_time_hrs REAL NOT NULL DEFAULT 0.3,
                status TEXT NOT NULL DEFAULT 'IN_DEPOT',
                assigned_courier_id TEXT,
                FOREIGN KEY (assigned_courier_id) REFERENCES couriers(courier_id)
            )
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS claim_tickets (
                claim_id TEXT PRIMARY KEY,
                tracking_id TEXT NOT NULL,
                damage_type TEXT NOT NULL,
                days_since_received INTEGER NOT NULL,
                is_eligible INTEGER NOT NULL,
                estimated_payout_idr INTEGER NOT NULL,
                decision_reason TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (tracking_id) REFERENCES shipments(tracking_id)
            )
            """
        )

        if force_reseed:
            cur.execute("DELETE FROM claim_tickets")
            cur.execute("DELETE FROM shipments")
            cur.execute("DELETE FROM couriers")

        courier_count = cur.execute("SELECT COUNT(*) FROM couriers").fetchone()[0]
        if courier_count == 0:
            _seed_couriers(cur)

        shipment_count = cur.execute("SELECT COUNT(*) FROM shipments").fetchone()[0]
        if shipment_count == 0:
            _seed_shipments(cur)

    return target


def _seed_couriers(cur: sqlite3.Cursor) -> None:
    """Mengisi tabel armada kurir standar depot Hub JNE Laguboti."""
    fleet = create_default_courier_fleet(fleet_size=5)
    # Beban aktif awal realistis di pagi hari (sebagian sudah memuat paket gelombang pagi)
    initial_state = {
        "K1_BEBEK": (4.2, 0.011, 1.5, "AVAILABLE"),
        "K2_MATIK": (6.5, 0.018, 2.0, "AVAILABLE"),
        "K3_BOX1": (48.0, 0.320, 2.4, "AVAILABLE"),
        "K4_MATIK": (18.5, 0.058, 6.2, "NEAR_CAPACITY"),
        "K5_BOX2": (24.0, 0.160, 1.2, "AVAILABLE"),
    }

    for c in fleet:
        load_kg, vol_m3, hrs, status = initial_state.get(c.courier_id, (0.0, 0.0, 0.0, "AVAILABLE"))
        profile = _VEHICLE_PROFILE_MAP.get(c.vehicle_type, "motor_matik_kurir")
        cur.execute(
            """
            INSERT INTO couriers (
                courier_id, name, vehicle_type, vehicle_profile,
                max_capacity_kg, current_load_kg, max_volume_m3, current_volume_m3,
                max_work_hours, current_work_hours, can_handle_bulky, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                c.courier_id,
                c.name,
                c.vehicle_type,
                profile,
                c.max_capacity_kg,
                load_kg,
                c.max_volume_m3,
                vol_m3,
                c.max_work_hours,
                hrs,
                1 if c.can_handle_bulky else 0,
                status,
            ),
        )


def _seed_shipments(cur: sqlite3.Cursor) -> None:
    """Mengisi tabel resi pengiriman dari data/real_ecommerce_packages.json."""
    if not REAL_PACKAGES_JSON_PATH.exists():
        return

    with open(REAL_PACKAGES_JSON_PATH, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    packages = raw_data.get("packages", [])
    for idx, p in enumerate(packages, start=1):
        tracking_id = f"PKG-{idx:03d}"
        weight = float(p["weight_kg"])
        is_bulky = bool(p.get("is_bulky", False))
        desc = str(p["description"])
        cat = str(p["category"])

        # Volume kubikasi selaras dengan model Package pada solver.py
        if is_bulky:
            volume_m3 = max(0.080, round(weight * 0.005, 4))
        else:
            volume_m3 = round(max(0.001, weight * 0.0025), 4)

        # Deteksi potensi HAZMAT pada deskripsi barang
        desc_lower = desc.lower()
        is_hazmat = any(k in desc_lower for k in ("genset", "bensin", "aki", "baterai", "kimia", "aerosol"))

        # Nilai barang, ongkir, asuransi, COD, dan status realistis
        declared_value = _CATEGORY_DEFAULT_VALUE.get(cat, 500_000)
        if is_bulky:
            declared_value = max(declared_value, 4_800_000)

        shipping_fee = int(max(12_000, round(weight * 8_500, -3)))
        is_insured = 1 if (declared_value >= 1_000_000 or is_bulky) else 0
        is_cod = 1 if (idx % 4 == 0 and not is_bulky) else 0
        cod_amount = (declared_value + shipping_fee) if is_cod else 0
        service_type = "CARGO_BOX" if is_bulky else ("EXPRESS" if idx % 3 == 0 else "REGULER")
        status = "IN_DEPOT"
        assigned_courier: Optional[str] = None

        # Override skenario kunci yang representatif untuk evaluasi bisnis
        if tracking_id == "PKG-001":
            declared_value = 4_500_000
            shipping_fee = 18_000
            is_insured = 1
            status = "DELIVERED"
            assigned_courier = "K2_MATIK"
        elif tracking_id == "PKG-004":
            declared_value = 370_000
            shipping_fee = 15_000
            is_cod = 1
            cod_amount = 385_000
            is_insured = 0
            status = "RTS_PENDING"
            assigned_courier = "K1_BEBEK"
        elif tracking_id == "PKG-030":
            declared_value = 7_200_000
            shipping_fee = 145_000
            is_insured = 1
            status = "IN_DEPOT"
            assigned_courier = None
        elif tracking_id == "PKG-035":
            declared_value = 6_400_000
            shipping_fee = 180_000
            is_insured = 1
            is_hazmat = True
            status = "HOLD_HAZMAT_CHECK"
            assigned_courier = None

        cur.execute(
            """
            INSERT INTO shipments (
                tracking_id, package_id, order_id, category, description,
                weight_kg, volume_m3, is_bulky, is_hazmat, is_cod, cod_amount_idr,
                declared_value_idr, shipping_fee_idr, is_insured, service_type,
                destination_landmark, destination_name, customer_name,
                estimated_service_time_hrs, status, assigned_courier_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tracking_id,
                p["package_id"],
                p["order_id"],
                cat,
                desc,
                weight,
                volume_m3,
                1 if is_bulky else 0,
                1 if is_hazmat else 0,
                is_cod,
                cod_amount,
                declared_value,
                shipping_fee,
                is_insured,
                service_type,
                p["destination_landmark"],
                p["destination_name"],
                p["customer_name"],
                float(p.get("estimated_service_time_hrs", 0.3)),
                status,
                assigned_courier,
            ),
        )


# ---------------------------------------------------------------------------
# Fungsi Query Terparameterisasi untuk Server MCP
# ---------------------------------------------------------------------------

def query_shipment_by_tracking_id(
    tracking_id: str,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Mengambil 1 baris detail pengiriman berdasarkan tracking_id (mis. PKG-001)."""
    init_ops_db(db_path)
    with get_db_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM shipments WHERE tracking_id = ?",
            (tracking_id,),
        ).fetchone()
        if row is None:
            return None
        result = dict(row)
        for flag in ("is_bulky", "is_hazmat", "is_cod", "is_insured"):
            result[flag] = bool(result[flag])
        return result


def query_couriers(
    courier_id: Optional[str] = None,
    only_available: bool = False,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Mengambil daftar armada kurir beserta sisa kapasitas berat, volume, dan jam kerja."""
    init_ops_db(db_path)
    sql = "SELECT * FROM couriers WHERE 1=1"
    params: List[Any] = []

    if courier_id is not None:
        sql += " AND courier_id = ?"
        params.append(courier_id)
    if only_available:
        sql += " AND status = ?"
        params.append("AVAILABLE")

    sql += " ORDER BY courier_id ASC"

    with get_db_connection(db_path) as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()
        results: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["can_handle_bulky"] = bool(item["can_handle_bulky"])
            item["remaining_capacity_kg"] = round(item["max_capacity_kg"] - item["current_load_kg"], 2)
            item["remaining_volume_m3"] = round(item["max_volume_m3"] - item["current_volume_m3"], 4)
            item["remaining_work_hours"] = round(item["max_work_hours"] - item["current_work_hours"], 2)
            results.append(item)
        return results


def record_claim_evaluation(
    claim_id: str,
    tracking_id: str,
    damage_type: str,
    days_since_received: int,
    is_eligible: bool,
    estimated_payout_idr: int,
    decision_reason: str,
    db_path: Optional[Path] = None,
) -> None:
    """Menyimpan jejak audit perhitungan klaim ke tabel claim_tickets."""
    init_ops_db(db_path)
    with get_db_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO claim_tickets (
                claim_id, tracking_id, damage_type, days_since_received,
                is_eligible, estimated_payout_idr, decision_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                claim_id,
                tracking_id,
                damage_type,
                days_since_received,
                1 if is_eligible else 0,
                estimated_payout_idr,
                decision_reason,
            ),
        )
