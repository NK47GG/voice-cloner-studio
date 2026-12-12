# Voice Cloner Studio — Streamlit 24/7 (Gratis) + AI Auto-Director

Aplikasi voice cloning Bahasa Indonesia yang berjalan **24/7 gratis di Streamlit Community Cloud** (tidak bergantung Google Colab dan nol beban GPU/RAM laptop), lengkap dengan **AI Auto-Director** yang membaca konteks kalimat untuk mengatur emosi, tempo (cepat/pelan), serta jeda antar kalimat.

---

## Fitur Utama
1. **AI Auto-Director Emosi & Tempo:**
   - Otomatis memecah naskah panjang menjadi segmen kalimat pendek (<= 380 karakter) dan memilih `role`, `emotion`, tag ekspresi (`[excited]`, `[emphasis]`, `[calm]`, `[whisper]`, `[chuckle]`), `speed`, dan `pause_after_ms`.
   - Mendukung **Gemini API (`gemini-2.5-flash`, gratis di Google AI Studio)**, **OpenRouter**, atau **Rule-Based Smart Director** (langsung jalan tanpa API Key).
   - Tabel interaktif (`st.data_editor`) untuk mengubah emosi/kecepatan sebelum suara dibuat, plus fitur **Regenerate per kalimat** bila ada 1 segmen yang kurang pas.
2. **2 Engine Voice Cloning Gratis di Dropdown:**
   - **Fish Audio API (`s3-pro-free`):** Cepat, stabil di Streamlit Cloud, mendukung tag emosi langsung, ada kuota gratis bulanan (~7 menit/bln).
   - **Hugging Face Spaces (`Qwen/Qwen3-TTS`, `FunAudioLLM/Fun-CosyVoice3-0.5B`, `ResembleAI/chatterbox`):** 100% open-source gratis lewat GPU Hugging Face.

---

## Persiapan Akun & Kredensial (Semua Ada Jalur Gratis)

### 1. Siapkan Suara di Fish Audio (Disarankan untuk Kecepatan & Stabilitas)
1. Daftar gratis di [fish.audio](https://fish.audio).
2. Buka menu pembuatan suara baru (**Create Voice / Clone**), lalu **upload 15–45 detik rekaman suaramu yang mentah dan jernih** (contohnya dari `MyDrive/AI_Voice_Clone_Finetune/raw_audio/`, **jangan** pakai file hasil filter `noisereduce` agresif).
3. Setelah selesai, salin **Reference ID** (kode heksadesimal pada URL/detail voice modelmu).
4. Buka menu **API Keys** di Fish Audio dan buat 1 API Key.

### 2. Ambil Gemini API Key Gratis (untuk AI Auto-Director)
1. Buka [aistudio.google.com/apikey](https://aistudio.google.com/apikey).
2. Klik **Create API Key** (gratis).

### 3. Ambil Hugging Face Token Gratis (Opsional, untuk Engine HF Spaces)
1. Buka [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
2. Buat token **Read** gratis (membantu kuota antrean ZeroGPU lebih longgar saat memakai `Qwen3-TTS` / `CosyVoice3`).

---

## Cara Deploy 24/7 Gratis ke Streamlit Community Cloud

1. **Push folder `streamlit_voice_cloner/` ini ke repository GitHub** (boleh Public atau Private).
   - Pastikan file `.streamlit/secrets.toml` **tidak ikut ter-push** (sudah diblokir oleh `.gitignore`).
2. Buka [share.streamlit.io](https://share.streamlit.io) -> login dengan GitHub -> klik **Create app**.
3. Pilih repo GitHub-mu, branch (`main`), dan **Main file path**: `app.py` (atau `streamlit_voice_cloner/app.py` jika di dalam subfolder repo).
4. Klik **Advanced settings -> Secrets**, lalu tempel isi dari `.streamlit/secrets.toml.example` dengan API Key milikmu:
   ```toml
   FISH_API_KEY = "isi_api_key_fish_audio"
   FISH_REFERENCE_ID = "isi_reference_id_suaramu"
   GEMINI_API_KEY = "isi_gemini_api_key"
   HF_TOKEN = "isi_hf_token_opsional"
   ```
5. Klik **Deploy!** — Streamlit Cloud otomatis menginstal `ffmpeg` (dari `packages.txt`) dan paket Python (dari `requirements.txt`). Setelah selesai, URL aplikasimu aktif 24/7 dan bisa dibuka dari laptop maupun HP.

---

## Cara Menjalankan di Lokal (Opsional)
```bash
cd streamlit_voice_cloner
pip install -r requirements.txt
streamlit run app.py
```
