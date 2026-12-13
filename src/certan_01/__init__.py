"""
certan_01 — Sistem Optimasi Rute Kurir Pengiriman Paket E-Commerce
Berbasis Algoritma Uniform Cost Search (UCS) dan A* Search.

Entri Utama:
  main() -> dipanggil oleh perintah `uv run certan-01`
"""

def main() -> None:
    """Lazy entry point agar impor submodul ringan (mis. ops_db/dashboard) tidak memuat osmnx."""
    from certan_01.cli import main as _cli_main

    return _cli_main()


__all__ = ["main"]
