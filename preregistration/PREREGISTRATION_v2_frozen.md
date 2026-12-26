# ÖN-KAYIT (v2): FIFO-GARANTİLİ ZAMANA BAĞLI TSP İÇİN 3×2 YIKIM × EKLEME ABLASYONU

- **Proje dizini:** `C:\Users\ozgurbaris\Desktop\uludagV2\td_tsp_v2`
- **Dondurulmuş kod:** `td_rr_v2.py` — **SHA-256:** `085B1776FBC6490F442EE22D5C0FE7DD1881ED5047E028CBEA053CFEF1970EC2`
- **Kayıt zamanı (tune/dev/test/alpha koşularından önce, araştırmacı beyanı):** 2026-10-29T23:33:00+03:00
- **Önceki çalışma:** `..\td_tgrr_tsp` (v1). Bu belge v1'in yerine geçmez; v1'deki eleştirilere yanıt veren yeni ve bağımsız bir deneyi tanımlar.

## 0. Bu kayıttan önce yapılanlar (açıklama)
1. v1 deneyinde (sürekli sinüs modeli) dev haritaları (`eil51`, `berlin52`, `kroA100`, `ch150`, `a280`, `lin318`) ve v1 test haritaları (`u724`, `rat783`, `vm1084`) kullanıldı. v2'nin dev seti aynı 6 haritadır; v2 test seti bu projede hiç koşulmamış üç yeni haritadır.
2. v1 modelinde, bu kayıttan önce `eil51` ve `kroA100` üzerinde 10'ar koşuluk bir keşif testi yapıldı (Radyal+TD-ekleme ≈ 703.2 / 35175.1; Gerilim+TD-ekleme ≈ 709.7 / 34441.3). Bu sonuç v2 hipotezlerinin yönünü belirlemek için kullanılmadı; H3 iki yönlü test edilir.
3. v1 modelinde FIFO ihlali ölçüldü (5-NN kenarlarında, `D·Ā·π/T_v1 > 1`): berlin52'de α=1'de %8.1; α=2'de eil51 %25.5, berlin52 %44.6, kroA100 %4.6. Bu nedenle v2'de model değiştirildi.
4. v2 kodunda yalnızca doğruluk sınamaları yapıldı (`selftest`: 0 hata) ve ILS-TD yerel aramasının `lin318`'de yakınsadığı kontrol edildi (0.47 sn). Yöntemler arası performans karşılaştırması yapılmadı.

## 1. Zaman modeli (FIFO garantili)
- Ichoua–Gendreau–Potvin (2003) tipi parça parça sabit hız modeli. Her kenar için zaman ekseni Z = 8 bölgeye ayrılır. Bölge uzunluğu T_per/8, kenara özgü faz kayması s_uv = (φ_u+φ_v)/(4π).
- k. bölgede birim mesafe başına süre: 1 + A_uv·g_k, g_k = 0.5 + 0.5·sin(2π(k+0.5)/8), A_u = α(1 + 1.8·e^{−3r_u²}).
- T_per = 1.0·n·d̄_NN. v1'deki 0.45 katsayısı, turda 4–6 dalga oluşturduğu için 1.0'a çıkarıldı.
- **FIFO:** Hız her bölgede pozitif olduğundan varış zamanı çıkış zamanının kesin artan fonksiyonudur.
- **Bağımsız alt sınır:** LB = (1 + A_min·g_min)·OPT_statik(TSPLIB). Birincil metrik %LB-fazla = (C/LB − 1)·100. ref_best (tüm koşuların minimumu) yalnızca ikincil olarak raporlanır.

## 2. Yöntemler (10)
- **Dış rakipler:**
  - ILS-TD: FIFO-budanmış kesin TD 2-opt + Or-opt (1–3), double-bridge.
  - SA-TD: önek önbellekli kesin TD 2-opt.
  - ILS-Vekil: statik 2-opt, TD kabul.
  - Memetik GA-Vekil.
- **3×2 R&R ablasyonu:** Yıkım {Rastgele, Radyal, Gerilim-Radyal} × Ekleme {Statik, TD-saat}.
  - Kabul kuralı (RRT), ekleme sırası, `forbid_c0_old` ve hiperparametreler altı kolda aynıdır.
  - Radyal yıkım: rastgele merkez + en yakın m−1 komşu (K_RAD = 40).
  - Gerilim-Radyal: v1'deki gerilim turnuvası ve komşu seçimi, değiştirilmeden.
  - `RR[Rad|Stat]` Standart R&R'dir. `RR[Rad|TD]` TD-ekleme yapan güçlü tabandır.

## 3. Veri, bütçe, paralellik
- **Dev:** eil51, berlin52, kroA100, ch150, a280, lin318.
- **Test (yeni, yalnızca bir kez koşulacak):** pcb442 (OPT 50778), rat575 (6773), pr1002 (259045).
- **Bütçe T(n):** ≤60 → 1 sn; ≤160 → 2 sn; ≤300 → 5 sn; ≤400 → 7 sn; ≤800 → 10 sn; >800 → 14 sn. Duvar saati.
- **Paralellik:** `workers = 15` (< 16 fiziksel çekirdek).
  - Bir haritanın tüm (koşu × yöntem) görevleri tek havuza, koşu-öncelikli serpiştirilmiş sırayla gönderilir.
  - 10 yöntem × 30 koşu = 300 görev = 20 tam dalga. Eşzamanlılık sabittir.
  - Her görevin dalga indeksi ham CSV'ye yazılır.
- **Tohumlar:** dev 2.000.000 + 1000(r+1); test 3.000.000 + 1000(r+1); alpha 4.000.000 + 1000(r+1). Tüm yöntemler aynı tohum indeksini kullanır.

## 4. Hiperparametre protokolü
- `tune` aşaması `RR[Rad|TD]` (güçlü taban) için mmax ∈ {12, 20, 28} × dev0 ∈ {0.01, 0.02, 0.04} ızgarasını eil51 ve kroA100'de 20 koşuyla tarar.
- İki haritanın ortalama %LB-fazlasını en aza indiren hücre `tuned_params.json`'a yazılır. Bu değer dev, test ve alpha aşamalarında **otomatik olarak** altı R&R kolunun tamamına uygulanır.
- Gerilim kolu ayrıca ayarlanmaz. Bu seçim H3 açısından tabanı kayıran, muhafazakâr bir tercihtir.

## 5. Hipotezler ve karar kuralı
- **H1:** `RR[Rad|TD]` ve `RR[Ger|TD]`, dört dış rakibi 9 haritanın tamamında anlamlı biçimde geçer (harita içi 8'li Holm aile).
- **H2 (doğrulayıcı):** TD-saat ekleme, radyal yıkım altında anlamlı iyileşme sağlar (`RR[Rad|TD]` vs `RR[Rad|Stat]`), test haritalarında.
- **H3 (doğrulayıcı, iki yönlü):** Gerilim-radyal yıkım, TD ekleme altında radyal yıkımdan farklıdır (`RR[Ger|TD]` vs `RR[Rad|TD]`), test haritalarında.
- **H4 (ikincil):** Yerellik etkisi. Radyal yıkım, rastgele yıkımdan iyidir (Statik ve TD altında). Harita içi 7'li ablasyon ailesinde raporlanır.
- **H5 (alpha):**
  - `RR[Rad|TD]`'nin `RR[Rad|Stat]` ve ILS-Vekil'e karşı **göreli** üstünlüğü (Δ% = (a−b)/b) α ∈ {0.5, 1, 2} boyunca monoton artar.
  - α = 0'da TD ve Statik ekleme özdeştir, dolayısıyla anlamlı fark beklenmez.
  - Haritalar eil51, kroA100, a280; 20 koşu. Tüm alpha tablosu tek Holm ailesidir.
- **Doğrulayıcı aile:** H2 ve H3 × 3 test haritası = 6 Mann-Whitney testi, Holm.
  - H3 için ayrıca eşdeğerlik testi uygulanır: Welch TOST, marj ±%1 (taban ortalamasına göre), 3 harita Holm.
- **İsimlendirme kuralı (koşulardan önce sabitlenmiştir):**
  - `RR[Ger|TD]`, `RR[Rad|TD]`'den doğrulayıcı ailede (p_Holm < 0.05) en az 2/3 test haritasında anlamlı biçimde iyi ve hiçbir haritada anlamlı biçimde kötü ise önerilen yöntemin adı **TG-R&R** olur.
  - Aksi halde önerilen yöntem `RR[Rad|TD]`, adı **CA-R&R (Clock-Aware Ruin & Recreate, Saat-Duyarlı R&R)** olur. Gerilim bileşeni "katkısı gösterilemedi" diye raporlanır; TOST anlamlıysa "±%1 içinde eşdeğer" diye raporlanır.
- **İstatistik:** iki yönlü Mann-Whitney U, Holm-Bonferroni, Vargha-Delaney A12, göreli fark için bootstrap %95 GA (10.000 örnek).

## 6. Bilinen sınırlar (koşulardan önce)
- Duvar saati bütçesi donanıma bağlıdır. i7-14650HX hibrit P/E çekirdek yapısına sahiptir. Yöntemler görev sırasında serpiştirildiği için çekirdek ataması yöntemler arasında rastgelelenir, ama tam tekrarlanabilirlik garanti edilmez.
- Zaman modeli sentetiktir. LB gevşek bir alt sınırdır (optimum değildir).
