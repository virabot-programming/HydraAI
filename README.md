# Hydra AI 1

**Dil / Language:** [Türkçe](#türkçe) | [English](#english)

## Türkçe

Hydra AI 1, PyTorch ile hazırlanmış, yerel çalışan ve Türkçe/İngilizce metinlerle sıfırdan eğitilen küçük bir dil modeli demosudur. Önceden eğitilmiş model ağırlığı kullanmaz.

### Arayüzü başlat ve eğit

Projeyi bir kez kur:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Ardından başlat:

```bash
hydra-ai-1
```

Arayüz http://127.0.0.1:7860 adresinde açılır. İlk çalıştırmada Türkçe ve İngilizce Wikipedia'dan küçük bir metin koleksiyonu otomatik indirilir, kaynak atıfları kaydedilir ve küçük Transformer modeli sıfırdan eğitilir. Eğitim arka planda sürerken arayüzden durumunu izleyebilirsin. Sunucu yalnızca yerel bilgisayarda erişime açıktır.

Arayüzün sağ üstündeki **TR** ve **EN** düğmeleri README ve arayüz dilinden bağımsız olarak arayüz metinlerini Türkçe/İngilizce değiştirir. Bu seçim model çıktısının dilini garanti etmez.

Varsayılan çalışma klasörü `~/.hydra-ai-1` olur. İndirilen metinler, `data/ATTRIBUTION.txt`, tokenizer, eğitim günlüğü ve model checkpoint'i burada tutulur. Korpus Wikipedia içeriğini CC BY-SA 4.0 lisansıyla kullanır; korpusu yeniden dağıtırken atıf dosyasını sakla.

Başka klasör veya port seçmek için:

```bash
hydra-ai-1 --workspace ./hydra-data --port 7861
```

### Windows kurulumu (PowerShell)

Windows'ta Python 3 ve internet bağlantısı gerekir.

Proje klasöründe PowerShell açıp aşağıdaki adımları uygula:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\hydra-ai-1.exe
```

Ardından http://127.0.0.1:7860 adresini aç.

İlk çalıştırmada eğitim verileri indirilir ve model eğitimi başlatılır.

Bu komutlar sanal ortamı etkinleştirmeden çalışır.

İstersen önce aşağıdaki komutla ortamı etkinleştirebilirsin:

```powershell
.\.venv\Scripts\Activate.ps1
```

PowerShell yürütme ilkeleri etkinleştirmeyi engelliyorsa yukarıdaki doğrudan çalıştırma yöntemini kullan.

### Sınırlamalar

Bu, sıfırdan eğitim için küçük bir demodur; genel amaçlı sohbet veya profesyonel çeviri modeli değildir.

Model indirilen örnek metinlerden devam üretir ve çıktıları hatalı veya düşük kaliteli olabilir.

Kullanışlı dil modelleri çok daha fazla lisanslı veri, eğitim süresi ve hesaplama gücü gerektirir.

Arayüzde girilen metinler saklanmaz ve eğitim verisine eklenmez.

Özel korpuslarla komut satırı araçları da kullanılabilir:

```bash
ans-tokenizer --input corpus.txt --output artifacts/tokenizer.json
ans-train --config configs/small.yaml
ans-generate --checkpoint artifacts/checkpoints/final.pt --prompt "Merhaba"
```

### Proje yapısı

- `src/advanced_ai/model/` - Decoder-only Transformer ve dikkat bileşenleri
- `src/advanced_ai/data/` - Tokenizer ve dil modeli veri kümeleri
- `src/advanced_ai/training/` - Eğitim döngüsü, zamanlayıcı ve checkpoint'ler
- `src/advanced_ai/ui/` - Yerel web arayüzü ve otomatik korpus hazırlama
- `src/advanced_ai/cli/` - Eğitim ve metin üretimi komutları
- `configs/` - Eğitim yapılandırmaları

---

## English

Hydra AI 1 is a small, local language-model training demo built with PyTorch. It trains from scratch on Turkish and English text and does not use pretrained model weights.

### Launch the UI and train

Install the project once:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Then launch it:

```bash
hydra-ai-1
```

The UI opens at http://127.0.0.1:7860.

On first launch, it automatically downloads a small Turkish and English Wikipedia corpus, records source attributions, and trains a small Transformer from scratch.

Training runs in the background and its status is available in the UI.

The server is accessible only from the local machine.

Use the **TR** and **EN** buttons in the UI's top-right corner to switch its interface text between Turkish and English.

This changes the interface only; it does not guarantee the language of generated text.

The default workspace is `~/.hydra-ai-1`.

It stores the downloaded text, `data/ATTRIBUTION.txt`, tokenizer, training log, and model checkpoint.

The corpus uses Wikipedia content under CC BY-SA 4.0; retain the attribution file when redistributing the corpus.

To choose another workspace or port:

```bash
hydra-ai-1 --workspace ./hydra-data --port 7861
```

### Windows installation (PowerShell)

On Windows, install Python 3 and ensure you have an internet connection.

Open PowerShell in the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\hydra-ai-1.exe
```

Then visit http://127.0.0.1:7860.

The first run downloads the training corpus and starts model training.

These commands work without activating the virtual environment.

Optionally, activate it with:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell execution policies prevent activation, use the direct executable commands above.

### Limitations

This is a small from-scratch training demo, not a general-purpose chat or professional translation model.

It generates continuations from the downloaded sample and may produce low-quality or incorrect text.

Useful language models require substantially more licensed data, training time, and compute.

Text entered in the UI is not stored or added to the training set.

Command-line tools are also available for custom corpora:

```bash
ans-tokenizer --input corpus.txt --output artifacts/tokenizer.json
ans-train --config configs/small.yaml
ans-generate --checkpoint artifacts/checkpoints/final.pt --prompt "Hello"
```

### Project structure

- `src/advanced_ai/model/` - Decoder-only Transformer and attention components
- `src/advanced_ai/data/` - Tokenizer and language-model datasets
- `src/advanced_ai/training/` - Training loop, scheduler, and checkpoints
- `src/advanced_ai/ui/` - Local web UI and automatic corpus setup
- `src/advanced_ai/cli/` - Training and text-generation commands
- `configs/` - Training configurations
