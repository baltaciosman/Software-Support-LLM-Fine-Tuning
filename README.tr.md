[🇬🇧 English version](README.md)

# Software Support LLM Fine-Tuning

Kurumsal IT ve yazılım destek ekipleri, tutarlı ve adım adım yönlendirme gerektiren rutin destek taleplerini sürekli olarak yanıtlamak zorunda kalır. Bu proje, `Qwen/Qwen2.5-1.5B-Instruct` modelini kısıtlı VRAM'e sahip yerel GPU donanımında Türkçe kurumsal yazılım destek uzmanı rolüne uyarlamak için 4-bit QLoRA ince ayar (fine-tuning), veri doğrulama ve çıkarım (inference) hattı sunar.

## Temel Özellikler

- **4-Bit QLoRA İnce Ayar (`train.py`)**: `Qwen/Qwen2.5-1.5B-Instruct` modelini BitsAndBytes NF4 çift kuantizasyon ile yükler ve dikkat katmanları (`q_proj`, `k_proj`, `v_proj`, `o_proj`) üzerinde `trl.SFTTrainer` kullanarak LoRA adaptörleri (`r=8`, `lora_alpha=16`) eğitir.
- **Düşük VRAM ve Float16 Donanım Uyumluluğu**: `batch_size=1`, `gradient_accumulation_steps=4` ve `paged_adamw_32bit` kullanır; BF16 desteklemeyen GPU'lar için eğitim öncesinde tüm `bfloat16` parametre ve tamponlarını açıkça `float16` türüne dönüştürür.
- **ChatML Veri Seti Doğrulaması (`kontrol.py`)**: Eğitim öncesinde JSONL sözdizimini ve Qwen ChatML `messages` şemasını denetleyerek bozuk satırları erken aşamada tespit eder.
- **Optimize Edilmiş Çıkarım Betiği (`test.py`)**: Kaydedilen LoRA adaptörünü (`yazilim_botu_son`) temel modele bağlar ve `temperature=0.6`, `top_p=0.90`, `top_k=40`, `repetition_penalty=1.0` parametreleriyle yanıt üretir.
- **Gizlilik Odaklı Örnek Veri (`ornek_veri_seti.jsonl`)**: Orijinal 800 satırlık kurumsal destek veri seti gizlilik (NDA) nedeniyle hariç tutulmuştur; beklenen şemayı göstermek için sentetik bir ChatML örnek dosyası eklenmiştir.

## Teknoloji Yığını

- Python
- PyTorch
- Hugging Face Transformers
- PEFT (LoRA)
- TRL (`SFTTrainer`)
- BitsAndBytes (4-bit NF4 kuantizasyon)
- Hugging Face Datasets

## Mimari / Önizleme

```text
ChatML JSONL Veri Seti ──► kontrol.py (Şema Doğrulama)
                                  │
                                  ▼
Qwen2.5-1.5B-Instruct + 4-bit NF4 + LoRA ──► train.py (SFTTrainer) ──► yazilim_botu_son/
                                                                                │
                                                                                ▼
                                                            test.py (CUDA Üzerinde PEFT Çıkarım)
```

<!-- TODO: Add screenshot here -->

## Kurulum

1. **Repoyu klonlayın ve bağımlılıkları kurun** (CUDA destekli PyTorch ortamı gereklidir):

```bash
git clone https://github.com/baltaciosman/Software-Support-LLM-Fine-Tuning.git
cd Software-Support-LLM-Fine-Tuning
pip install torch transformers datasets peft trl bitsandbytes accelerate
```

2. **Veri setini hazırlayın** (`train.py` ve `kontrol.py` dosyaları `final_qwen_egitim_verisi.jsonl` dosyasını okur; hattı örnek veriyle test etmek için):

```bash
cp ornek_veri_seti.jsonl final_qwen_egitim_verisi.jsonl
```

3. **JSONL veri seti formatını doğrulayın**:

```bash
python kontrol.py
```

4. **LoRA eğitimini başlatın** (adaptör ve tokenizer `yazilim_botu_son/` klasörüne kaydedilir):

```bash
python train.py
```

5. **Eğitilen adaptörle çıkarım testini çalıştırın**:

```bash
python test.py
```
