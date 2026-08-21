import json

# Yeni Altın Standart LIMA dosyamız
dosya_yolu = "final_qwen_egitim_verisi.jsonl"
print(f"'{dosya_yolu}' detaylı veri doğrulama testine giriyor...\n")

hatali_satir = 0

with open(dosya_yolu, "r", encoding="utf-8") as f:
    for i, satir in enumerate(f, 1):
        satir = satir.strip()
        if not satir: 
            continue
        try:
            veri = json.loads(satir)
            # Qwen ChatML format doğrulaması
            if "messages" not in veri or not isinstance(veri["messages"], list):
                hatali_satir += 1
                print(f"[HATA] Satır {i} Qwen formatına uymuyor (messages listesi eksik).")
        except Exception as e:
            hatali_satir += 1
            print(f"[JSON HATASI] Satır {i} okunamadı. Sebep: {e}")

if hatali_satir == 0:
    print("[MÜKEMMEL] Dosya %100 kusursuz! Veri seti eğitime tamamen hazır.")
else:
    print(f"\n[DİKKAT] Toplam {hatali_satir} adet bozuk satır bulundu! Eğitime geçmeden önce temizlenmeli.")