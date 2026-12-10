# Pemodelan lapisan gold (justifikasi)

**Bentuk:** tabel lebar (wide table) per pasangan (aset, varian), disimpan sebagai Parquet di `data/gold/real/`.
Data acuan (kisi jam penuh, harga penutupan bersih, penanda valid) di `data/gold/reference/`.

**Grain:** satu baris per slot jam (V3) atau per baris data (V1, V2). Kolom: waktu, slot, tujuh fitur,
`close_base`, `y_next_logret` (target log-return jam berikutnya), `imputed`.

**Mengapa bukan star schema atau Data Vault:** (1) hanya ada satu jenis fakta (kline) dan satu dimensi
bermakna (aset) yang cukup menjadi partisi/kolom; (2) konsumen utama adalah model sekuens yang membaca
jendela fitur berurutan per aset, sehingga join antar tabel hanya menambah biaya; (3) Data Vault
bermanfaat untuk banyak sumber yang berubah, sedangkan sumber di sini satu (Binance) dengan skema tetap.

**Mengapa Parquet:** kolumnar dan terkompresi, skema bertipe, dibaca langsung oleh DuckDB tanpa server,
dan sesuai untuk pemrosesan batch lokal.

**V4:** ditandai dan di-winsorize per lipatan dari data latih saja (tests/test_etl.py::test_variants_and_leakage),
sehingga tidak dimaterialisasi sebagai satu tabel; dasarnya adalah tabel V3.
