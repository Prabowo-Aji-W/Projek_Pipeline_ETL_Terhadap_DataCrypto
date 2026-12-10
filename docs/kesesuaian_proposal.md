# Kesesuaian kode dengan proposal (diperiksa terhadap Bab III proposal UTS)

## Sesuai
- Data: 6 aset, 1 jam, 2021-2025; bronze (payload mentah, parameter, waktu UTC, status HTTP, batch_id, hash, commit git, versi skema), silver, gold; Parquet.
- Aturan R1-R8 (R1-R7 karantina dengan kode alasan, R8 menandai); watermark + tumpang tindih 24 slot; retry eksponensial + jitter maks 5; upsert.
- V1-V4 sesuai tabel perlakuan kumulatif (V1: median data latih; V3: forward fill kausal + penanda imputasi; V4: Isolation Forest/aturan statistik, winsorize persentil 1/99 data latih, ditandai tanpa dihapus).
- Injeksi G1-G4c (1/5/10%), 5 seed, ablasi data-latih-saja BTCUSDT 5%, sensitivitas dua rentang alternatif G4, 13 kondisi per aset.
- Deteksi: aturan / Isolation Forest / gabungan, contamination tetap, P/R/F1, PR-AUC; G3 pada level slot.
- Target log-return 1 jam, rekonstruksi harga, fitur kausal; naif, XGBoost (vektor datar), LSTM (1-2 lapis, Adam, MSE, early stopping 5, L dari {24,48}, PyTorch).
- Walk-forward 6 blok semester, validasi 3 bulan, jeda L jam; scaler/IF/winsorize hanya data latih (diuji).
- Uji: MAE/RMSE harga dan return, rasio terhadap naif; DM (HAC Newey-West + HLN, t(n-1)); Holm; bootstrap blok 24 jam 1.000 resampel; Wilcoxon per lipatan; ADF; korelasi antaraset (deskriptif).
- Pipeline: idempotensi (hash), replay inkremental (Jan 2021-Jun 2025 lalu bulanan), performa (median 5 run), kegagalan sengaja menghentikan tahap, pytest + uji kebocoran; log run menyimpan konfigurasi, seed, commit git, hash data, versi pustaka.
- Eksperimen A: Isolation Forest hanya menghasilkan kandidat tinjauan (`kandidat_anomali.csv`), tanpa P/R/F1.

## Penyimpangan / keputusan implementasi (catat di naskah)
1. Kerangka deep learning: PyTorch (proposal: TensorFlow atau PyTorch, dipilih saat implementasi).
2. Ketepatan waktu dihitung hanya pada baris hasil ingestion langsung (jeda <= 24 jam); data historis: tidak berlaku (sesuai "hanya run inkremental").
3. Evaluasi memakai irisan slot yang sama untuk semua varian dan model (agar DM berpasangan valid); cakupan per varian dilaporkan (`coverage`).
4. DM dan bootstrap dihitung pada galat gabungan seluruh lipatan; selisih per lipatan dilaporkan lewat Wilcoxon dan tabel per lipatan. (Proposal: bootstrap "per kondisi, model, dan lipatan": belum per lipatan.)
5. Hyperparameter disetel sekali pada V2, BTCUSDT, lipatan 1 (blok latih + validasi), lalu dibekukan untuk semua varian.
6. V4 tidak dimaterialisasi satu kali di gold karena dipelajari per lipatan; dasarnya V3. Gold berisi data nyata; label gangguan dan indeks lipatan dibangkitkan ulang secara deterministik dari seed (belum disimpan sebagai tabel).
7. Silver menyimpan semua baris dengan penanda; penanda slot hilang dan skor anomali Isolation Forest tidak disimpan di silver (slot hilang diturunkan dari kisi di gold/V3; skor anomali dihitung saat deteksi).
8. LOF (opsional di proposal) tidak diimplementasikan.
9. Uji kebocoran mencakup scaler, median, Isolation Forest, winsorizing; hyperparameter dijamin oleh desain (hanya blok latih+validasi lipatan 1), belum ada uji otomatis tersendiri.
