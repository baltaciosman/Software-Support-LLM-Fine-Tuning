import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 1. Temel Modeli ve Tokenizer'ı Yükle
model_id = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
base_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype=torch.float16
)

# 2. PROJE FİNALİ: Kendi Eğittiğimiz LoRA Zekasını Aktifleştiriyoruz!
model = PeftModel.from_pretrained(base_model, "yazilim_botu_son")

# 3. Test Sorusu
mesajlar = [
    {
        "role": "system", 
        "content": "Sen kurumsal bir şirkette çalışan Kıdemli IT Destek Uzmanısın. Gelen taleplere Türkçe, dilbilgisi kurallarına uygun, net ve adım adım teknik çözümler sunarsın. Asla kod uydurma veya anlamsız kelimeler kullanma."
    },
    {
        "role": "user", 
        "content": "Merhaba, epostanız iletilemedi hatası alıyorum. Bu hatayı çözmek için hangi adımları izlemeliyim?"
    }
]

# 4. Modeli Konuşturma (LoRA için En İdeal Üretim Ayarları)
text = tokenizer.apply_chat_template(mesajlar, tokenize=False, add_generation_prompt=True)
inputs = tokenizer([text], return_tensors="pt").to("cuda")

print("\n" + "*"*50)
print("  YAZILIM BOTU V1.0 - LORA AKTİF (FİNAL TESTİ)")
print("*"*50 + "\n")

outputs = model.generate(
    inputs.input_ids,
    max_new_tokens=256,
    temperature=0.6,          # Doğal akış için esneklik
    top_p=0.90,               # Halüsinasyon filtresi
    top_k=40,                 # Yabancı kelime bariyeri
    repetition_penalty=1.0,   # Türkçe eklerin serbest bırakılması
    do_sample=True,
    pad_token_id=tokenizer.eos_token_id
)

# 5. Sadece Botun Cevabını Filtrele
alinan_cevap = tokenizer.decode(outputs[0], skip_special_tokens=True)
botun_cevabi = alinan_cevap.split("assistant\n")[-1].strip()

print("BOTUN CEVABI:\n" + "-"*40)
print(botun_cevabi)
print("-"*40)