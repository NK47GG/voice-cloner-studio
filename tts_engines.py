"""Engine Voice Cloning Gratis: Fish Audio API & Hugging Face Spaces (Qwen3-TTS / CosyVoice3 / Chatterbox)."""

from __future__ import annotations

import os
from typing import Any

import requests

FISH_TTS_ENDPOINT = "https://api.fish.audio/v1/tts"

HF_SPACE_PRESETS = {
    "Qwen/Qwen3-TTS": {
        "label": "Qwen3-TTS (Alibaba — Paham Emosi & Bahasa Alami)",
        "kind": "qwen3",
    },
    "FunAudioLLM/Fun-CosyVoice3-0.5B": {
        "label": "Fun-CosyVoice3-0.5B (Zero-Shot + Instruksi Gaya)",
        "kind": "cosyvoice",
    },
    "ResembleAI/chatterbox": {
        "label": "Chatterbox Multilingual (Ekspresif + Emotion Control)",
        "kind": "chatterbox",
    },
}


def format_fish_text(text: str, fish_tag: str = "", model: str = "s3-pro-free") -> str:
    """Sisipkan tag emosi Fish Audio secara bersih sesuai model."""
    clean_text = " ".join((text or "").strip().split())
    tag = (fish_tag or "").strip()
    if not tag:
        return clean_text

    # Untuk model s3-pro / drama-3, tag aksi seperti [excited], [emphasis], [calm], [chuckle]
    # dan [whisper] -> <whisper> ... </whisper> didukung langsung.
    if model in ("s3-pro-free", "s3-pro", "drama-3") and tag == "[whisper]":
        return f"<whisper> {clean_text} </whisper>"
    return f"{tag} {clean_text}"


def synthesize_fish_audio(
    text: str,
    api_key: str,
    reference_id: str,
    model: str = "s3-pro-free",
    fish_tag: str = "",
    output_format: str = "wav",
    timeout_sec: int = 60,
) -> bytes:
    """Panggil Fish Audio TTS API dan kembalikan bytes audio (WAV/MP3)."""
    if not api_key or not api_key.strip():
        raise ValueError("Fish Audio API Key belum diisi.")
    if not reference_id or not reference_id.strip():
        raise ValueError("Fish Audio Reference ID (ID suara kloningmu) belum diisi.")

    formatted_text = format_fish_text(text, fish_tag=fish_tag, model=model)
    if len(formatted_text) > 490:
        raise ValueError(
            f"Segmen teks terlalu panjang ({len(formatted_text)} karakter) untuk batas 500 karakter Fish Audio Free Tier. Persingkat atau pecah segmen."
        )

    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
        "model": model,
    }
    payload = {
        "text": formatted_text,
        "reference_id": reference_id.strip(),
        "format": output_format,
        "normalize": True,
    }

    resp = requests.post(FISH_TTS_ENDPOINT, headers=headers, json=payload, timeout=timeout_sec)

    if resp.status_code == 200:
        return resp.content

    detail = resp.text[:300]
    if resp.status_code == 401:
        raise RuntimeError("Fish Audio API Key tidak valid atau kedaluwarsa (401 Unauthorized).")
    if resp.status_code in (402, 429):
        raise RuntimeError(
            f"Kuota Fish Audio habis atau kena rate-limit ({resp.status_code}). Cek sisa kredit di dashboard Fish Audio atau switch sementara ke Hugging Face Engine."
        )
    if resp.status_code == 404:
        raise RuntimeError(
            f"Reference ID '{reference_id}' tidak ditemukan di Fish Audio (404). Pastikan ID suara sudah benar dan aktif."
        )
    raise RuntimeError(f"Fish Audio error {resp.status_code}: {detail}")


def _extract_audio_path(result: Any) -> str:
    """Ambil path file audio lokal dari berbagai bentuk output gradio_client."""
    if isinstance(result, str) and os.path.exists(result):
        return result
    if isinstance(result, dict):
        for key in ("value", "path", "url", "name"):
            val = result.get(key)
            if isinstance(val, str) and os.path.exists(val):
                return val
    if isinstance(result, (list, tuple)):
        for item in result:
            try:
                return _extract_audio_path(item)
            except FileNotFoundError:
                continue
    raise FileNotFoundError(f"Output audio tidak ditemukan pada respons Gradio: {result!r}")


def synthesize_hf_space(
    text: str,
    ref_audio_path: str,
    ref_text: str = "",
    instruct_prompt: str = "",
    space_id: str = "Qwen/Qwen3-TTS",
    hf_token: str = "",
    language: str = "Indonesian",
) -> bytes:
    """Panggil Hugging Face Space publik secara gratis via gradio_client dan kembalikan bytes audio."""
    if not ref_audio_path or not os.path.exists(ref_audio_path):
        raise ValueError("File audio referensi belum diunggah atau tidak ditemukan.")

    from gradio_client import Client, handle_file

    token_arg = hf_token.strip() if hf_token and hf_token.strip() else None
    try:
        client = Client(space_id, token=token_arg)
    except Exception as e:
        raise RuntimeError(f"Gagal terhubung ke Hugging Face Space '{space_id}': {e}") from e

    # Inspeksi endpoint Space secara dinamis agar tangguh terhadap variasi parameter Space publik
    try:
        api_info = client.view_api(return_format="dict")
        named_endpoints = api_info.get("named_endpoints", {})
    except Exception:
        named_endpoints = {}

    chosen_api = None
    chosen_params: list[dict[str, Any]] = []
    priority_names = ("/voice_clone", "/generate_voice_clone", "/clone", "/inference", "/generate", "/predict")
    for candidate in priority_names:
        if candidate in named_endpoints:
            chosen_api = candidate
            chosen_params = named_endpoints[candidate].get("parameters", [])
            break

    if chosen_api is None and named_endpoints:
        chosen_api, meta = next(iter(named_endpoints.items()))
        chosen_params = meta.get("parameters", [])

    if chosen_api is None:
        chosen_api = "/predict"

    # Bangun kwargs/args cerdas berdasarkan nama parameter yang diekspos Space
    kwargs: dict[str, Any] = {}
    for p in chosen_params:
        pname = str(p.get("parameter_name") or p.get("label") or "").lower()
        if any(k in pname for k in ("ref_audio", "prompt_audio", "reference_audio", "audio_prompt", "speaker_audio")):
            kwargs[p["parameter_name"]] = handle_file(ref_audio_path)
        elif any(k in pname for k in ("ref_text", "prompt_text", "reference_text")):
            kwargs[p["parameter_name"]] = ref_text.strip()
        elif any(k in pname for k in ("target_text", "gen_text", "tts_text", "input_text", "text")) and "ref" not in pname and "prompt" not in pname:
            kwargs[p["parameter_name"]] = text.strip()
        elif any(k in pname for k in ("instruct", "style", "emotion_prompt")):
            kwargs[p["parameter_name"]] = instruct_prompt.strip()
        elif "lang" in pname:
            kwargs[p["parameter_name"]] = language

    try:
        if kwargs:
            result = client.predict(**kwargs, api_name=chosen_api)
        else:
            result = client.predict(
                handle_file(ref_audio_path),
                ref_text.strip(),
                text.strip(),
                language,
                api_name=chosen_api,
            )
    except Exception as e:
        msg = str(e)
        if "ZeroGPU" in msg or "quota" in msg.lower() or "queue" in msg.lower():
            raise RuntimeError(
                f"Kuota/antrean GPU gratis di Space '{space_id}' sedang penuh. Coba lagi sebentar, masukkan HF Token gratis, atau gunakan Fish Audio Engine."
            ) from e
        raise RuntimeError(f"Gagal memanggil Hugging Face Space '{space_id}' ({chosen_api}): {e}") from e

    audio_file = _extract_audio_path(result)
    with open(audio_file, "rb") as f:
        return f.read()
