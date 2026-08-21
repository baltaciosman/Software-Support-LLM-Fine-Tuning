import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer

# 1. Model Seçimi
model_id = "Qwen/Qwen2.5-1.5B-Instruct"

# 2. 4-Bit Sıkıştırma Ayarları
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

print("Model yükleniyor...")
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16
)
model.config.torch_dtype = torch.float16

# 3. LoRA Ayarları
model = prepare_model_for_kbit_training(model)
peft_config = LoraConfig(
    r=8, 
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# 4. Veri Setini Yükleme (800 Verilik Sentetik LIMA Dosyamız)
print("Eğitim verisi hazırlanıyor...")
dataset = load_dataset("json", data_files="final_qwen_egitim_verisi.jsonl", split="train")

def format_chat(ornek):
    raw_text = tokenizer.apply_chat_template(ornek["messages"], tokenize=False, add_generation_prompt=False)
    tokens = tokenizer.encode(raw_text, truncation=True, max_length=512)
    ornek["text"] = tokenizer.decode(tokens)
    return ornek

dataset = dataset.map(format_chat)

# 5. Eğitim Ayarları (POC OPTİMİZASYONLU)
training_args = TrainingArguments(
    output_dir="./yazilim_botu_modeli",
    per_device_train_batch_size=1,     
    gradient_accumulation_steps=4,     
    optim="paged_adamw_32bit",         
    save_steps=100,                     # Her 100 adımda yedek alır
    logging_steps=10,
    learning_rate=2e-4,
    fp16=False,                         
    bf16=False,                         
    num_train_epochs=3,                 # 800 veriyi 3 kez okur
    warmup_steps=10,
    lr_scheduler_type="constant"
)

# 6. Eğitmen Kurulumu
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    processing_class=tokenizer,
    args=training_args,
)

# 7. ULTIMATE GHOSTBUSTER (Eğitimden Hemen Önce!)
print("Ultimate Ghostbuster: Eğitmene sızan son BFloat16'lar temizleniyor...")
for name, param in trainer.model.named_parameters():
    if param.dtype == torch.bfloat16:
        param.data = param.data.to(torch.float16)
        
for name, buffer in trainer.model.named_buffers():
    if buffer.dtype == torch.bfloat16:
        buffer.data = buffer.data.to(torch.float16)

# 8. Eğitimi Başlat
print("Eğitim başlıyor! Şalter kaldırıldı...")
trainer.train()

# 9. Adaptörü Kaydet
trainer.model.save_pretrained("yazilim_botu_son")
tokenizer.save_pretrained("yazilim_botu_son")
print("Eğitim başarıyla tamamlandı ve model kaydedildi!")