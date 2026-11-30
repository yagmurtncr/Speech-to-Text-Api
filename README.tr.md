# 🎤 Speech-to-Text API: kayıtları aranabilir, konuşmacısı belli metinlere dönüştürmek

<p>
  <img src="https://github.com/yagmurtncr/Speech-to-Text-Api/actions/workflows/ci.yml/badge.svg" alt="CI" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/WhisperX%20%7C%20NeMo%20%7C%20Parakeet-ASR-EE4C2C" />
  <img src="https://img.shields.io/badge/Kafka-231F20?logo=apachekafka&logoColor=white" />
  <img src="https://img.shields.io/badge/MongoDB-47A248?logo=mongodb&logoColor=white" />
  <img src="https://img.shields.io/badge/Elasticsearch-005571?logo=elasticsearch&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green.svg" />
</p>

[English](README.md) · **Türkçe**

## Bu nedir?

Toplantılar, görüşmeler ve aramalar kaydedildikten sonra içlerinde arama yapmak zordur. Bir kayıt yükleyin; bu servis söylenenleri yazıya döker, **kimin** söylediğini, **nasıl** bir tonla konuştuğunu ve kısa bir özeti çıkarır, sonra her şeyi daha sonra aranabilecek şekilde saklar. Gerçek bir üretim sistemi gibi kurulmuştur: işler sıraya alınır, arka planda işlenir ve iki veritabanına kaydedilir.

- **Tek API'de üç konuşma tanıma motoru:** her istekte WhisperX, WhisperX + NeMo ya da NVIDIA Parakeet seçilebilir.
- **Kim ne dedi:** konuşmacılar ayrılır ve etiketlenir; sonradan yeniden adlandırılabilir.
- **Kelimelerden fazlası:** her bölüme 6 duygudan biri atanır, kaydın tamamı için bir özet çıkarılır.
- **Tek komutla başlar:** Docker Compose; Kafka, MongoDB ve Elasticsearch'i birlikte ayağa kaldırır.

![Bir kayıttan aranabilir bir metne](docs/images/how_it_works_tr.svg)

## ✨ Özellikler

**Konuşma tanıma motorları** (her istekte biri seçilir):
- **WhisperX** (`whisperx`): kelime düzeyinde hizalamalı OpenAI Whisper large-v3
- **WhisperX + NeMo** (`whisperx_nemo`): WhisperX yazıya dökme + NVIDIA NeMo, daha zengin çok dilli destek
- **NVIDIA Parakeet** (`parakeet`): NVIDIA'nın NeMo tabanlı, kurumsal düzeyde motoru

**Analiz**
- 🎤 **Konuşmacı ayrıştırma:** Pyannote.audio ile hassas bölümleme ve etiketleme; konuşmacıları yeniden adlandırma, gruplama ve zaman sırasına koyma
- 🧠 **Duygu analizi:** her bölüm için 6 sınıf (öfke, korku, sevinç, üzüntü, şaşkınlık, nötr), HuggingFace tabanlı
- 📝 **Son işleme ve özetleme:** hipotez düzeltme ve özet üretimi

**Platform**
- 🚀 **Olay güdümlü:** Kafka ile eşzamansız işleme
- 💾 **Çift depolama:** MongoDB (üst veri ve bölümler) + Elasticsearch (arama ve dizinleme)
- 🌐 **FastAPI:** otomatik OpenAPI belgeli REST API ve Jinja2 web arayüzü
- ⚡ **Paralellik:** işlem hacmi için `ProcessPoolExecutor` / `ThreadPoolExecutor`
- 🎬 **Biçimler:** MP3, MP4, WAV, WebM, M4A
- 🐳 **Docker Compose:** tek komutla tüm servisler

## 🛠️ Kurulum

**1. Altyapıyı başlat**
```bash
docker-compose up -d
docker-compose ps
```

**2. Python bağımlılıklarını kur**
```bash
python -m venv venv
venv\Scripts\activate        # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements-312-app.txt
# Yalnızca CPU için PyTorch (ayrı bir dizin gerekir):
pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0+cpu" "torchaudio==2.6.0+cpu"
```

**3. Ortamı yapılandır:** bir `.env` dosyası oluştur:
```env
# MongoDB
MONGO_URI=mongodb://mongoadmin:secret123@localhost:27017
MONGO_DB=speech_to_text
# Elasticsearch
ELASTIC_URL=http://localhost:9200
# Kafka
KAFKA_BOOTSTRAP=localhost:9093
KAFKA_TOPIC=media_processed
# HuggingFace anahtarı (duygu analizi için)
HF_TOKEN=your_hf_token
```

## 🚀 Çalıştır

```bash
docker-compose up -d
python -m uvicorn api:app --host 0.0.0.0 --port 8000 --reload
# Web arayüzü: http://localhost:8000
```

## 🌐 API uç noktaları

| Yöntem | Uç nokta | Açıklama |
|--------|----------|----------|
| `GET`  | `/` | Ana sayfa (HTML arayüz) |
| `GET`  | `/health` | Servis sağlık kontrolü |
| `POST` | `/transcribe` | Ses dosyası yükle ve işlemeyi başlat |
| `GET`  | `/results/{media_id}` | İşlenmiş sonuçları getir |
| `GET`  | `/speakers/{media_id}` | Konuşmacı dağılımı ve istatistikleri |
| `POST` | `/speakers/{media_id}/rename` | Konuşmacıları toplu yeniden adlandır |

**Örnek: yükle ve sonucu al**
```python
import requests

# işlemeyi başlat
with open("audio.mp3", "rb") as f:
    media_id = requests.post("http://localhost:8000/transcribe", files={"file": f}).json()["media_id"]

# sonuçları getir
result = requests.get(f"http://localhost:8000/results/{media_id}").json()
```

## 🧪 Testler ve CI

```bash
ruff check .     # lint
pytest -q        # bağımlılıksız birim testleri (bölüm birleştirme, hipotez çıkarma)
```

GitHub Actions her push/PR'da `ruff` + `pytest` çalıştırır. `tests/*.py` altındaki betikler canlı entegrasyon kontrolleridir (Kafka / Mongo / modeller) ve CI birim testlerinden ayrı tutulur.

<details>
<summary><b>📁 Proje yapısı</b></summary>

```text
api.py                 FastAPI uygulaması, rotalar, arka plan görevleri
engines/               WhisperX / WhisperX+NeMo / Parakeet motorları
services/              yazıya dökme, konuşmacı ve depolama servisleri
kafka_producer.py      medya olaylarını yayımlar
kafka_consumer.py      hattı çalıştıran işçi
post_processor.py      bölüm birleştirme ve temizlik
hypothesis_fixer.py    metin hipotezi çıkarma
emotion_detection.py   6 sınıflı duygu analizi
text_summarizer.py     özetleme
save_to_mongo.py       MongoDB'ye kayıt
save_to_elastic.py     Elasticsearch dizinleme
tests/unit/            hızlı, bağımlılıksız birim testleri (CI'da çalışır)
docker-compose.yml     Kafka, MongoDB, Elasticsearch
```
</details>

## 🚀 Üretim notları

- Ağır konuşma tanıma ve konuşmacı ayrıştırma modelleri için GPU önerilir.
- İşçi / iş parçacığı havuzu boyutlarını ve Elasticsearch/MongoDB dizinlerini yükünüze göre ayarlayın.
- Gizli bilgileri ortam değişkenleriyle yönetin; `.env` dosyasını asla depoya eklemeyin.

## 📄 Lisans

[MIT Lisansı](LICENSE) ile yayımlanmıştır.
