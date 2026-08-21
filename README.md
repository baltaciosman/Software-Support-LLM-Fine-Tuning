# Software Department Support Bot (LLM Fine-Tuning POC) 🚀

This project is a Proof of Concept (POC) designed to automate corporate software support processes by fine-tuning the **Qwen-2.5-1.5B-Instruct** Large Language Model (LLM). Utilizing **LoRA** (Low-Rank Adaptation), the model is aligned to adopt a specific persona: a Senior Software Support Specialist capable of providing structured, step-by-step technical solutions to software-related tickets.

## 🛠 Architecture & Technologies
* **Base Model:** Qwen/Qwen2.5-1.5B-Instruct
* **Training Method:** PEFT / LoRA (4-bit Quantization via BitsAndBytes)
* **Dataset:** 800-entry synthetic ChatML dataset aligned with LIMA (Less Is More for Alignment) principles.
* **Environment:** WSL 2 (Ubuntu), Python, PyTorch, Hugging Face Transformers, TRL (SFTTrainer)

## 📌 Challenges & Optimizations
1. **VRAM Optimization:** Mitigated OOM (Out of Memory) errors by implementing Gradient Accumulation (`gradient_accumulation_steps=4`) with `batch_size=1`.
2. **Catastrophic Forgetting & Token Leakage:** Addressed Chinese token leakage caused by intense fine-tuning on a small-parameter model. Resolved in the generation phase using strict hyperparameter tuning (`top_k=40`, `top_p=0.90`, and `repetition_penalty=1.0`).
3. **Float16/BFloat16 Conflict:** Identified hardware bottlenecks where the local GPU did not support BFloat16 tensors; resolved by manually casting to Float16.

## 📁 Project Structure
* `train.py`: Main script for loading the dataset, configuring 4-bit quantization, and training the model via SFTTrainer.
* `test.py`: Inference script integrating the trained LoRA weights with the base model, utilizing optimized hyperparameters for response generation.
* `kontrol.py`: Validation tool verifying the JSONL dataset's compatibility with the ChatML format prior to training.

> 🔒 **Data Privacy Note:** Due to Corporate Non-Disclosure Agreements (NDA), the original 800-entry dataset containing actual software department support tickets, email addresses, and sensitive logs has been excluded from this repository. A synthetic sample file, `ornek_veri_seti.jsonl`, is provided to demonstrate the expected data structure.

---

# [TÜRKÇE] Yazılım Departmanı Destek Botu (LLM Fine-Tuning POC) 🚀

Bu proje, kurumsal yazılım destek süreçlerini otomatize etmek amacıyla **Qwen-2.5-1.5B-Instruct** büyük dil modelinin (LLM) spesifik bir persona'ya (Kıdemli Yazılım Destek Uzmanı) bürünmesi için **LoRA** (Low-Rank Adaptation) yöntemiyle ince ayardan (Fine-Tuning) geçirilmiş kavram kanıtı (POC) çalışmasıdır.

## 🛠 Mimari ve Teknolojiler
* **Model:** Qwen-2.5-1.5B-Instruct
* **Eğitim Yöntemi:** PEFT / LoRA (4-bit Quantization - BitsAndBytes)
* **Veri Seti:** 800 satırlık sentetik LIMA (Less Is More for Alignment) ChatML formatı
* **Geliştirme Ortamı:** WSL 2 (Ubuntu), Python, PyTorch, Hugging Face Transformers, TRL (SFTTrainer)

## 📌 Karşılaşılan Sorunlar ve Çözümler
1. **VRAM Optimizasyonu:** Gradient Accumulation (`gradient_accumulation_steps=4`) ve `batch_size=1` kullanılarak OOM (Out of Memory) hataları önlenmiştir.
2. **Catastrophic Forgetting (Yıkıcı Unutma):** Küçük parametreli modelde yoğun eğitim sonucu Türkçe token sızıntıları (Chinese Token Leakage) yaşanmış; bu sorun `top_k=40`, `top_p=0.90` ve `repetition_penalty=1.0` hiperparametre optimizasyonlarıyla üretim aşamasında çözülmüştür.
3. **Float16/BFloat16 Çakışması:** Yerel GPU'nun desteklemediği BFloat16 tensörleri tespit edilip manuel olarak Float16'ya cast edilerek donanım darboğazı aşılmıştır.

## 📁 Proje Dosyaları
* `train.py`: Veri setini yükleyen, 4-bit kuantizasyon ayarlarını yapan ve SFTTrainer ile modeli eğiten ana betik.
* `test.py`: Eğitilen LoRA ağırlıklarını ana modele bağlayıp çıkarım (inference) testleri yapan hiperparametre optimizasyonlu betik.
* `kontrol.py`: Eğitim öncesi JSONL veri setinin ChatML formatına uygunluğunu ve hatalı satırları denetleyen doğrulama aracı.

> 🔒 **Veri Gizliliği Notu (Data Privacy):** Bu modelin eğitiminde kullanılan 800 satırlık orijinal veri seti, yazılım departmanı destek biletleri, e-posta adresleri ve hassas log kayıtları içerdiğinden Kurumsal Veri Gizliliği (NDA) kuralları gereği paylaşılmamıştır. Veri yapısını inceleyebilmeniz için projeye `ornek_veri_seti.jsonl` adında sentetik bir dosya eklenmiştir.