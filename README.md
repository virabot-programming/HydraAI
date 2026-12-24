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

Arayüz http://127.0.0.1:7860 adresinde açılır.

İlk çalıştırmada Türkçe ve İngilizce Wikipedia'dan küçük bir metin koleksiyonu otomatik indirilir, kaynak atıfları kaydedilir ve küçük Transformer modeli sıfırdan eğitilir.

Eğitim arka planda sürerken arayüzden durumunu izleyebilirsin.

Sunucu yalnızca yerel bilgisayarda erişime açıktır.

Arayüzün sağ üstündeki **TR** ve **EN** düğmeleri README ve arayüz dilinden bağımsız olarak arayüz metinlerini Türkçe/İngilizce değiştirir.

Bu seçim model çıktısının dilini garanti etmez.

Varsayılan çalışma klasörü `~/.hydra-ai-1` olur.

İndirilen metinler, `data/ATTRIBUTION.txt`, tokenizer, eğitim günlüğü ve model checkpoint'i burada tutulur.

Korpus Wikipedia içeriğini CC BY-SA 4.0 lisansıyla kullanır; korpusu yeniden dağıtırken atıf dosyasını sakla.

Başka klasör veya port seçmek için:

```bash
hydra-ai-1 --workspace ./hydra-data --port 7861
```

### Sorun giderme

#### Python bulunamıyor

Windows'ta Python kurulumunu kontrol et:

```powershell
py --version
```

Linux/macOS üzerinde:

```bash
python --version
```

Python kurulu değilse aşağıdaki adresten yükle:

https://www.python.org/downloads/

#### Bağımlılıklar yüklenmiyor

Sanal ortamın Python yorumlayıcısını kullandığından emin ol ve hata çıktısını incele.

Gerekirse:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

#### hydra-ai-1 komutu bulunamıyor

Sanal ortamın etkin olduğundan emin ol.

Windows'ta aşağıdaki dosyayı doğrudan çalıştırabilirsin:

```powershell
.\.venv\Scripts\hydra-ai-1.exe
```

#### Arayüz açılmıyor

Uygulamanın çalıştığını ve portun boş olduğunu kontrol et.

Alternatif port:

```bash
hydra-ai-1 --port 7861
```

Ardından şu adresi aç:

http://127.0.0.1:7861

#### İlk korpus indirmesi başarısız

- İnternet bağlantısını kontrol et.
- Terminaldeki hata mesajlarını incele.
- Çalışma klasörüne yazma iznini kontrol et.

#### Eğitim yavaş veya sonuçlar hatalı

Bu, küçük bir modeli sıfırdan eğiten deneysel bir demodur.

Donanıma ve veri miktarına göre eğitim süresi değişir.

Çıktıların doğru olması garanti değildir.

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
- `src/advanced_ai/data modeli veri kümeleri
- `src/advanced_ai/training/` - Eğitim döngüsü, zamanlayıcı ve checkpoint'ler
- `src/advanced_ai/ui/` - Yerel web arayüzü ve otomatik korpus hazırlama
- `src/advanced_ai/cli/` - Eğitim ve metin üretimi komutları
- `configs/` - Eğitim yapılandırmaları

---

## English

Hydra AI 1 is a small, local language-model training demo built with PyTorch.

It trains from scratch on Turkish and English text and does not use pretrained model weights.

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

### Troubleshooting

#### Python Is Not Found

Check your Python installation.

Windows:

```powershell
py --version
```

Linux/macOS:

```bash
python --version
```

If Python is unavailable, download it from:

https://www.python.org/downloads/

#### Dependency Installation Fails

Confirm that you are using the virtual environment's Python interpreter.

Inspect the installation error messages.

If necessary, try:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

#### hydra-ai-1 Command Is Not Found

Make sure the virtual environment is active.

On Windows, you can directly run:

```powershell
.\.venv\Scripts\hydra-ai-1.exe
```

#### Web Interface Does Not Open

Confirm that the application is running and the configured port is available.

Try another port:

```bash
hydra-ai-1 --port 7861
```

Then visit:

http://127.0.0.1:7861

#### Initial Corpus Download Fails

- Check your internet connection.
- Review terminal error messages.
- Verify that the workspace is writable.

#### Training Is Slow or Generated Text Is Inaccurate

Hydra AI is an experimental language-model training demo.

Training performance depends on hardware and dataset size.

Generated text may be incomplete, inaccurate, or inconsistent.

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
