# Laporan Pemeriksaan Data

Dibuat 2026-11-18 dari korpus commit `55ba2636801b2bd90aa8c782b013c314f77c389f` oleh `data.write_data_report` (main.ipynb bagian 1). Jangan diedit manual.

## Ringkasan per split

| split | penutur | file | segmen | jam | rata2_segmen_s | maks_segmen_s |
|---|---|---|---|---|---|---|
| train | 12 | 199 | 850 | 1.91 | 8.1 | 23.8 |
| val | 4 | 61 | 280 | 0.7 | 9.0 | 24.2 |
| test | 4 | 66 | 373 | 0.68 | 6.6 | 16.8 |

## Pemeriksaan file

### Di metadata tetapi tidak ada di disk: OK

### Ada di disk tetapi tidak di metadata: OK

### Path metadata dan split.csv tidak sama: OK

### File audio tidak bisa dibaca: 1 temuan

| path | error |
|---|---|
| audio/K3/S05/S05_T04_005.wav | Error opening 'C:\\Users\\ASUS\\tubes-speech-asr\\ASR_Bahasa_Jawa_wav2vec2\\corpus\\data\\audio\\K3\\S05\\S05_T04_005.wav': Format not recognised. |

### Format bukan 16 kHz / mono / PCM_16: 3 temuan

| path | sample_rate | channels | subtype |
|---|---|---|---|
| audio/K3/S05/S05_T02_004.wav | 48000 | 1 | PCM_16 |
| audio/K3/S05/S05_T04_006.wav | 48000 | 1 | PCM_16 |
| audio/K3/S05/S05_T05_001.wav | 48000 | 1 | PCM_16 |

### duration_s di metadata beda > 0,5 s dari durasi asli: 9 temuan

| path | duration_s | actual_duration | duration_diff |
|---|---|---|---|
| audio/K7/S02/S02_T04_001.wav | 44.9 | 42.16825 | -2.73 |
| audio/K7/S02/S02_T04_002.wav | 42.61 | 41.2515625 | -1.36 |
| audio/K7/S02/S02_T04_003.wav | 97.08 | 95.5286875 | -1.55 |
| audio/K7/S03/S03_T04_004.wav | 31.78 | 44.0836875 | 12.3 |
| audio/K7/S03/S03_T04_005.wav | 27.65 | 37.96375 | 10.31 |
| audio/K7/S09/S09_T07_001.wav | 29.45 | 39.452125 | 10.0 |
| audio/K7/S10/S10_T05_003.wav | 55.0 | 55.9036875 | 0.9 |
| audio/K3/S04/S04_T01_001.wav | 27.57 | 21.733 | -5.84 |
| audio/K3/S10/S10_T03_002.wav | 44.29 | 43.779875 | -0.51 |

### File tanpa annotation: OK

### Annotation tanpa file di metadata: OK

### Penutur muncul di lebih dari satu split: OK

### Nomor segmen kosong di annotation: 1 temuan

| kelompok | file_asli | seg | start | end |
|---|---|---|---|---|
| K7 | S02_T01_001.wav | <NA> | 74.59 | 84.7 |

### Nomor segmen ganda dalam satu file: 8 temuan

| kelompok | file_asli | seg | start | end |
|---|---|---|---|---|
| K3 | S06_T03_004.wav | 2 | 5.59 | 10.4 |
| K3 | S06_T03_004.wav | 3 | 10.4 | 16.43 |
| K3 | S06_T03_004.wav | 2 | 16.43 | 21.21 |
| K3 | S06_T03_004.wav | 3 | 21.21 | 24.6 |
| K3 | S10_T03_001.wav | 2 | 5.34 | 15.06 |
| K3 | S10_T03_001.wav | 2 | 15.06 | 22.28 |
| K3 | S10_T03_004.wav | 3 | 11.65 | 23.76 |
| K3 | S10_T03_004.wav | 3 | 23.76 | 39.0 |

### Segmen tumpang tindih dengan segmen sebelumnya: OK

### Transkrip kosong: OK

## Segmen yang dibuang (3)

| utt_id | path | start | end | duration | text | reason |
|---|---|---|---|---|---|---|
| K3_S05_T04_005_s001 | audio/K3/S05/S05_T04_005.wav | 0.0 | 13.62 | 13.62 | mbiyen pas cilik aku seneng mangan onde onde karo klepon soale klepon kui manis manis ngenyangke terus murah | file audio tidak bisa dibaca |
| K3_S05_T04_005_s002 | audio/K3/S05/S05_T04_005.wav | 13.62 | 23.16 | 9.54 | biasane aku karo ibuku tuku ndek pasar onok akeh da jajanan pasar liyane sing aku seneng yoiku nogo nogo sari | file audio tidak bisa dibaca |
| K7_S01_T07_002_s009 | audio/K7/S01/S01_T07_002.wav | 51.98 | 52.12 | 0.14 | amarga saka kebanjiran iki cukup parah | segmen < 0.5 s |

## Segmen yang perlu dicek manual (10)

Segmen ini tetap dipakai. Dengarkan audionya dan pastikan transkrip serta batas segmennya benar.

| utt_id | path | start | end | duration | text | reason |
|---|---|---|---|---|---|---|
| K3_S02_T06_001_s016 | audio/K3/S02/S02_T06_001.wav | 135.67 | 147.43 | 11.76 | koyo soko vendor consulting terus vendor opo jenenge koyo L2 sing ngurusi DevOps dan lain lainnya | berisi angka (cek bacaan lisan) |
| K3_S04_T02_002_s001 | audio/K3/S04/S04_T02_002.wav | 0.0 | 6.37 | 6.37 | sing ketelu kegiatan opo sing akhir-akhir iki sering sampeyan laterus pas akhir-akhir iki sering sampeyan lakoke iso terkait hobi utowo kebiasaan sabendino | > 20 karakter/detik (cek batas segmen) |
| K3_S04_T04_006_s001 | audio/K3/S04/S04_T04_006.wav | 0.0 | 18.64 | 18.64 | pas SD iku duwe gebetan [berdeham] dadi aku tau nembak cewek nah cewek iku koyok salah satu sing paling pinter sing ayune pol ning SMA ku ya dan pasti iku ku sempet pacaran nganti SMP hehe anjay [tertawa] | berisi penanda non-ujaran |
| K3_S10_T02_003_s004 | audio/K3/S10/S10_T02_003.wav | 31.67 | 34.24 | 2.57 | terus onokneh matkul sing aku seneng iku matematika diskrit  | > 20 karakter/detik (cek batas segmen) |
| K3_S10_T02_005_s003 | audio/K3/S10/S10_T02_005.wav | 21.34 | 31.40775 | 10.068 | terus aku baru fix pingin nde ITB iku pas kelas telu pas wis SNBP soale aku gak roh maneh arep daftar nang ndi yo ngono sih terus yo mergo tak delok delok ITB oh okelah apik yowis aku coba ae lah nde kene | > 20 karakter/detik (cek batas segmen) |
| K3_S10_T03_003_s002 | audio/K3/S10/S10_T03_003.wav | 10.13 | 15.22 | 5.09 | aku ra eroh sebenere pecel iku ko ngendi cuman menurutku pecel ning daerahku kambek pecel nang kene iku bedo  | > 20 karakter/detik (cek batas segmen) |
| K3_S10_T03_003_s007 | audio/K3/S10/S10_T03_003.wav | 46.5 | 54.0 | 7.5 | tapi menurutku iku lebih enak banget daripada opor dadi le misalkan kalian maen nde daerahku nko kalian kudu nyoba nyoba makan gado gado eh kok gado gado sih | > 20 karakter/detik (cek batas segmen) |
| K7_S01_T03_003_s004 | audio/K7/S01/S01_T03_003.wav | 18.64 | 20.38 | 1.74 | langkah-langkahne kuwi cukup singkat | > 20 karakter/detik (cek batas segmen) |
| K7_S08_T06_002_s002 | audio/K7/S08/S08_T06_002.wav | 16.82 | 24.35 | 7.53 | cara sinau ne ketoke gak enek, soale ndek arsitektur i, awak dewe sinau, bareng karo praktek langsung. dadi ketoke gak enek sing sinau tenanan maca wuku, terus | > 20 karakter/detik (cek batas segmen) |
| K7_S09_T06_001_s002 | audio/K7/S09/S09_T06_001.wav | 12.52 | 18.55 | 6.03 | terus ki aku ning oceanografi ki kaya mempelajari mekanikal fluida, ngitung-ngitung, ngoding, permodelan. nah kuwi ki aku asline ga pathek seneng soale akeh itungan soale aku tipe sing ga pathek seneng itungan kan | > 20 karakter/detik (cek batas segmen) |
