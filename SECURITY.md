# Kebijakan keamanan

- Data adalah data pasar publik (kline Binance); tidak ada data pribadi.
- Endpoint kline publik tidak memerlukan kunci API. Bila suatu saat dipakai, kunci hanya disimpan di `.env`
  (masuk `.gitignore`, tidak pernah di-commit) dengan izin baca data pasar saja, tanpa izin trading atau penarikan.
- Dashboard hanya membaca (volume Docker `:ro`), tidak mengubah data.
- Lapisan bronze append-only; kode tidak menimpa atau menghapus data mentah.
- Versi pustaka dikunci pada requirements dan dicatat per run (commit git, seed, hash data) di `logs/runs.jsonl`.
- Bila kunci bocor: cabut di akun Binance, buat baru, hapus dari riwayat Git.
