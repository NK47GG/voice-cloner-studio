"""Streamlit Voice Cloner 24/7 (Gratis) + AI Auto-Director Emosi & Tempo."""

from __future__ import annotations

import os
import tempfile
import pandas as pd
import streamlit as st

from audio_utils import TARGET_SR, decode_audio_bytes, stitch_segments
from director import VALID_EMOTIONS, VALID_FISH_TAGS, VALID_ROLES, direct_script
from tts_engines import HF_SPACE_PRESETS, synthesize_fish_audio, synthesize_hf_space

st.set_page_config(
    page_title="Voice Cloner Studio — Emosi & Tempo Otomatis",
    page_icon="🎙️",
    layout="wide",
)


def _get_secret(key: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(key, os.environ.get(key, default)))
    except Exception:
        return str(os.environ.get(key, default))


if "directed_df" not in st.session_state:
    st.session_state["directed_df"] = None
if "segment_audios" not in st.session_state:
    st.session_state["segment_audios"] = {}
if "final_audio" not in st.session_state:
    st.session_state["final_audio"] = None

st.title("🎙️ Voice Cloner Studio (24/7 Cloud + AI Auto-Director)")
st.caption(
    "Ketik naskahmu -> AI Auto-Director otomatis atur emosi, kecepatan (cepat/pelan), dan jeda per kalimat -> "
    "Generate suara tanpa membebani laptop & tanpa bergantung Google Colab."
)

with st.expander("💡 Tips Rekaman Referensi Agar 95%+ Mirip Suaramu", expanded=False):
    st.markdown(
        """
- **Pakai rekaman mentah yang jernih (15–45 detik), JANGAN pakai filter `noisereduce` agresif** karena bisa menggeser karakter vokal aslimu.
- Rekam dengan intonasi ngobrol natural yang kamu pakai di video (tidak terlalu pelan atau berbisik datar).
- Jika memakai **Hugging Face Engine**, pastikan teks transkrip referensi **100% sesuai kata per kata** tanpa typo.
- Jika memakai **Fish Audio Free Tier**, upload sample suaramu di dashboard Fish Audio lalu salin **Reference ID**-nya ke sidebar.
        """
    )

# ================= SIDEBAR KONFIGURASI =================
with st.sidebar:
    st.header("⚙️ Mesin & Kredensial")

    engine_choice = st.radio(
        "Engine Voice Cloning (Gratis)",
        ["Fish Audio API (Cepat & Stabil)", "Hugging Face Spaces (Open-Source Gratis)"],
        index=0,
    )

    if engine_choice.startswith("Fish Audio"):
        fish_api_key = st.text_input(
            "Fish Audio API Key",
            value=_get_secret("FISH_API_KEY"),
            type="password",
            help="Daftar gratis di fish.audio -> API Keys.",
        )
        fish_ref_id = st.text_input(
            "Fish Reference ID (Suaramu)",
            value=_get_secret("FISH_REFERENCE_ID"),
            help="ID model suara yang sudah kamu upload di Fish Audio.",
        )
        fish_model = st.selectbox(
            "Model Fish Audio",
            ["s3-pro-free", "s3-pro", "drama-3", "s2.1-pro"],
            index=0,
            help="Gunakan 's3-pro-free' untuk kuota gratis.",
        )
        hf_space_id = ""
        hf_token = ""
        hf_ref_path = ""
        hf_ref_text = ""
    else:
        preset_keys = list(HF_SPACE_PRESETS.keys()) + ["Custom Space ID"]
        selected_preset = st.selectbox(
            "Pilih Model Hugging Face",
            preset_keys,
            format_func=lambda k: HF_SPACE_PRESETS[k]["label"] if k in HF_SPACE_PRESETS else k,
        )
        hf_space_id = (
            st.text_input("Custom Space ID", value="Qwen/Qwen3-TTS")
            if selected_preset == "Custom Space ID"
            else selected_preset
        )
        hf_token = st.text_input(
            "HF Token (Opsional, direkomendasikan)",
            value=_get_secret("HF_TOKEN"),
            type="password",
            help="Token gratis Hugging Face memberi kuota ZeroGPU lebih longgar.",
        )
        uploaded_ref = st.file_uploader(
            "Upload Suara Referensi Bersih (WAV/MP3, 10-45 dtk)",
            type=["wav", "mp3", "m4a"],
        )
        hf_ref_text = st.text_area(
            "Transkrip Persis Suara Referensi",
            height=80,
            placeholder="Ketik kata per kata sesuai isi rekaman referensimu...",
        )
        hf_ref_path = ""
        if uploaded_ref is not None:
            tmp_ref_dir = os.path.join(tempfile.gettempdir(), "st_vc_refs")
            os.makedirs(tmp_ref_dir, exist_ok=True)
            hf_ref_path = os.path.join(tmp_ref_dir, uploaded_ref.name)
            with open(hf_ref_path, "wb") as f:
                f.write(uploaded_ref.getvalue())
        fish_api_key, fish_ref_id, fish_model = "", "", "s3-pro-free"

    st.divider()
    st.subheader("🧠 AI Auto-Director (Konteks & Emosi)")
    director_choice = st.selectbox(
        "Otak Pengarah Emosi",
        ["Gemini API (Gratis — Google AI Studio)", "OpenRouter API", "Otomatis Tanpa API Key (Rule-Based)"],
        index=0,
    )
    if director_choice.startswith("Gemini"):
        dir_provider = "gemini"
        dir_api_key = st.text_input("Gemini API Key", value=_get_secret("GEMINI_API_KEY"), type="password")
        dir_model = st.text_input("Model Gemini", value="gemini-2.5-flash")
    elif director_choice.startswith("OpenRouter"):
        dir_provider = "openrouter"
        dir_api_key = st.text_input("OpenRouter API Key", value=_get_secret("OPENROUTER_API_KEY"), type="password")
        dir_model = st.text_input("Model OpenRouter", value="google/gemini-2.5-flash")
    else:
        dir_provider = "rule_based"
        dir_api_key = ""
        dir_model = ""


def _synthesize_one(seg: dict) -> bytes:
    if engine_choice.startswith("Fish Audio"):
        return synthesize_fish_audio(
            text=str(seg["text"]),
            api_key=fish_api_key,
            reference_id=fish_ref_id,
            model=fish_model,
            fish_tag=str(seg.get("fish_tag", "")),
            output_format="wav",
        )
    return synthesize_hf_space(
        text=str(seg["text"]),
        ref_audio_path=hf_ref_path,
        ref_text=hf_ref_text,
        instruct_prompt=str(seg.get("instruct_prompt", "")),
        space_id=hf_space_id,
        hf_token=hf_token,
    )


# ================= TAHAP 1: INPUT NASKAH & AI DIRECTOR =================
st.subheader("1️⃣ Tulis Naskah & Arahkan Emosi")
default_script = (
    "Banyak orang mengira bikin sistem otomasi AI itu harus jago coding dari nol! "
    "Padahal, yang paling menentukan bukan seberapa rumit kodenya... melainkan seberapa jelas alur kerja yang mau diotomatisasi. "
    "Bayangkan pekerjaan admin yang biasanya makan waktu tiga jam setiap hari, sekarang bisa selesai dalam hitungan menit. "
    "Mau tahu langkah praktisnya? Simak sampai habis ya!"
)
script_input = st.text_area("Naskah Voiceover (Bahasa Indonesia)", value=default_script, height=150)

col_btn1, col_btn2 = st.columns([1, 2])
with col_btn1:
    analyze_clicked = st.button("🎯 Arahkan Emosi & Tempo (AI Director)", type="primary", use_container_width=True)

if analyze_clicked:
    active_provider = dir_provider
    if dir_provider in ("gemini", "openrouter") and not dir_api_key.strip():
        st.warning("API Key LLM belum diisi, otomatis dialihkan ke Rule-Based Smart Director.")
        active_provider = "rule_based"

    with st.spinner("Menganalisis konteks kalimat, emosi, dan tempo..."):
        try:
            segs, status_msg = direct_script(
                script_input,
                provider=active_provider,  # type: ignore[arg-type]
                api_key=dir_api_key,
                model=dir_model,
            )
            st.session_state["directed_df"] = pd.DataFrame(segs)
            st.session_state["segment_audios"] = {}
            st.session_state["final_audio"] = None
            st.success(status_msg)
        except Exception as e:
            st.error(f"Gagal mengarahkan naskah: {e}")

# ================= TAHAP 2: TABEL EDITOR & GENERATE =================
if st.session_state["directed_df"] is not None and not st.session_state["directed_df"].empty:
    st.subheader("2️⃣ Review & Edit Arahan Per Kalimat (Opsional)")
    edited_df = st.data_editor(
        st.session_state["directed_df"],
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "text": st.column_config.TextColumn("Teks Segmen (maks 380 char)", width="large"),
            "role": st.column_config.SelectboxColumn("Peran", options=list(VALID_ROLES)),
            "emotion": st.column_config.SelectboxColumn("Emosi", options=list(VALID_EMOTIONS)),
            "fish_tag": st.column_config.SelectboxColumn("Tag Fish Audio", options=list(VALID_FISH_TAGS)),
            "instruct_prompt": st.column_config.TextColumn("Instruksi Gaya (Qwen/CosyVoice)", width="medium"),
            "speed": st.column_config.NumberColumn("Speed", min_value=0.80, max_value=1.25, step=0.02, format="%.2f"),
            "pause_after_ms": st.column_config.NumberColumn("Jeda (ms)", min_value=0, max_value=1200, step=20),
        },
        key="director_editor",
    )

    out_name = st.text_input("Nama File Output", value="voiceover_final")
    gen_all_clicked = st.button("🔊 Generate Full Voiceover", type="primary")

    if gen_all_clicked:
        rows = edited_df.to_dict(orient="records")
        progress = st.progress(0.0, text="Memulai sintesis suara...")
        seg_map: dict[int, bytes] = {}
        try:
            for idx, row in enumerate(rows):
                progress.progress((idx) / max(1, len(rows)), text=f"Membuat segmen {idx + 1}/{len(rows)}...")
                raw_bytes = _synthesize_one(row)
                seg_map[idx] = raw_bytes
            progress.progress(1.0, text="Menggabungkan segmen & mengatur tempo/jeda...")

            waves, speeds, pauses = [], [], []
            for idx, row in enumerate(rows):
                w, _ = decode_audio_bytes(seg_map[idx], target_sr=TARGET_SR)
                waves.append(w)
                speeds.append(float(row.get("speed", 1.0)))
                pauses.append(int(row.get("pause_after_ms", 220)))

            wav_bytes, mp3_bytes, dur_sec = stitch_segments(waves, speeds=speeds, pauses_ms=pauses, sr=TARGET_SR)
            st.session_state["segment_audios"] = seg_map
            st.session_state["directed_df"] = edited_df
            st.session_state["final_audio"] = {
                "wav": wav_bytes,
                "mp3": mp3_bytes,
                "dur": dur_sec,
                "name": out_name.strip() or "voiceover_final",
            }
            progress.empty()
            st.success(f"Selesai! Total durasi audio: {dur_sec:.1f} detik.")
        except Exception as e:
            progress.empty()
            st.error(f"Gagal saat generate suara: {e}")

# ================= HASIL GABUNGAN & PREVIEW PER SEGMEN =================
if st.session_state["final_audio"] is not None:
    fin = st.session_state["final_audio"]
    st.subheader("3️⃣ Hasil Voiceover Lengkap")
    st.audio(fin["wav"], format="audio/wav")

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "⬇️ Download WAV",
            data=fin["wav"],
            file_name=f"{fin['name']}.wav",
            mime="audio/wav",
            use_container_width=True,
        )
    with dl2:
        if fin["mp3"] is not None:
            st.download_button(
                "⬇️ Download MP3 (192 kbps)",
                data=fin["mp3"],
                file_name=f"{fin['name']}.mp3",
                mime="audio/mpeg",
                use_container_width=True,
            )
        else:
            st.info("MP3 butuh ffmpeg (di Streamlit Cloud otomatis aktif via packages.txt).")

if st.session_state["segment_audios"] and st.session_state["directed_df"] is not None:
    with st.expander("🎚️ Preview & Regenerate Per Kalimat (Kalau Ada 1 Kalimat Kurang Pas)", expanded=False):
        rows = st.session_state["directed_df"].to_dict(orient="records")
        for idx, row in enumerate(rows):
            c1, c2, c3 = st.columns([3, 2, 1])
            with c1:
                st.markdown(f"**#{idx + 1} [{row['emotion']} | {row['speed']}x]:** {row['text']}")
            with c2:
                if idx in st.session_state["segment_audios"]:
                    st.audio(st.session_state["segment_audios"][idx], format="audio/wav")
            with c3:
                if st.button("🔄 Ulangi", key=f"regen_{idx}"):
                    try:
                        with st.spinner(f"Regenerate #{idx + 1}..."):
                            st.session_state["segment_audios"][idx] = _synthesize_one(row)
                            waves, speeds, pauses = [], [], []
                            for i, r in enumerate(rows):
                                w, _ = decode_audio_bytes(st.session_state["segment_audios"][i], target_sr=TARGET_SR)
                                waves.append(w)
                                speeds.append(float(r.get("speed", 1.0)))
                                pauses.append(int(r.get("pause_after_ms", 220)))
                            wb, mb, dur = stitch_segments(waves, speeds=speeds, pauses_ms=pauses, sr=TARGET_SR)
                            st.session_state["final_audio"] = {
                                "wav": wb,
                                "mp3": mb,
                                "dur": dur,
                                "name": out_name.strip() or "voiceover_final",
                            }
                        st.rerun()
                    except Exception as e:
                        st.error(f"Gagal regenerate #{idx + 1}: {e}")
