"""AI Auto-Director untuk memecah naskah Bahasa Indonesia dan menentukan emosi, tempo, serta jeda tiap segmen."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

import requests

ProviderType = Literal["gemini", "openrouter", "rule_based"]

VALID_ROLES = ("hook", "penjelasan", "cerita", "penekanan", "cta")
VALID_EMOTIONS = ("antusias", "santai", "serius", "penasaran", "tegas", "berbisik")
VALID_FISH_TAGS = ("", "[excited]", "[emphasis]", "[calm]", "[whisper]", "[chuckle]")

EMOTION_DEFAULTS: dict[str, dict[str, Any]] = {
    "antusias": {
        "fish_tag": "[excited]",
        "instruct_prompt": "Bicara bersemangat, energik, intonasi naik, tempo agak cepat.",
        "speed": 1.07,
        "pause_after_ms": 220,
    },
    "santai": {
        "fish_tag": "",
        "instruct_prompt": "Bicara santai, natural seperti ngobrol, tempo normal.",
        "speed": 1.0,
        "pause_after_ms": 220,
    },
    "serius": {
        "fish_tag": "[calm]",
        "instruct_prompt": "Bicara tenang, serius, artikulasi jelas, tempo sedikit pelan.",
        "speed": 0.94,
        "pause_after_ms": 340,
    },
    "penasaran": {
        "fish_tag": "",
        "instruct_prompt": "Nada bertanya yang memancing rasa penasaran, sedikit jeda di akhir.",
        "speed": 1.02,
        "pause_after_ms": 380,
    },
    "tegas": {
        "fish_tag": "[emphasis]",
        "instruct_prompt": "Bicara tegas, penuh penekanan pada kata kunci, tempo mantap.",
        "speed": 0.96,
        "pause_after_ms": 320,
    },
    "berbisik": {
        "fish_tag": "[whisper]",
        "instruct_prompt": "Nada rendah, intim seperti membisikkan rahasia, tempo pelan.",
        "speed": 0.92,
        "pause_after_ms": 420,
    },
}

DIRECTOR_SYSTEM_PROMPT = """Kamu adalah Voiceover Director profesional untuk konten Bahasa Indonesia (Reels, TikTok, YouTube).
Tugasmu: membaca naskah dari pengguna, memecahnya menjadi segmen kalimat pendek yang alami (MAKSIMAL 360 karakter per segmen), lalu menentukan arahan akting suara untuk setiap segmen agar terdengar hidup dan paham konteks.

Aturan wajib:
1. Jangan mengubah makna teks asli. Perbaiki hanya spasi/tanda baca bila perlu, dan jika satu kalimat terlalu panjang (>360 karakter), pecah di tanda koma/penghubung secara alami.
2. Pilih `role` dari: hook, penjelasan, cerita, penekanan, cta.
3. Pilih `emotion` dari: antusias, santai, serius, penasaran, tegas, berbisik.
4. Pilih `fish_tag` dari: "", "[excited]", "[emphasis]", "[calm]", "[whisper]", "[chuckle]".
5. Tulis `instruct_prompt` singkat dalam Bahasa Indonesia untuk model TTS berbasis instruksi (mis. Qwen3-TTS / CosyVoice3).
6. Atur `speed` antara 0.88 sampai 1.15 (hook/antusias lebih cepat ~1.05-1.10; penekanan/fakta penting lebih pelan ~0.90-0.95; penjelasan normal ~0.98-1.02).
7. Atur `pause_after_ms` antara 120 sampai 650 (jeda lebih panjang setelah pertanyaan atau sebelum poin penting/punchline).

Keluarkan HANYA JSON array valid tanpa markdown atau teks tambahan, format tiap elemen:
{
  "text": "...",
  "role": "...",
  "emotion": "...",
  "fish_tag": "...",
  "instruct_prompt": "...",
  "speed": 1.0,
  "pause_after_ms": 240
}"""


def split_text_smart(script: str, max_chars: int = 360) -> list[str]:
    """Pecah naskah panjang menjadi segmen kalimat <= max_chars tanpa memotong kata."""
    cleaned = re.sub(r"\s+", " ", (script or "").strip())
    if not cleaned:
        return []

    raw_sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    segments: list[str] = []

    for sent in raw_sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) <= max_chars:
            segments.append(sent)
            continue

        # Pecah kalimat panjang berdasarkan koma / titik koma terlebih dahulu
        clauses = re.split(r"(?<=[,;:])\s+", sent)
        current = ""
        for clause in clauses:
            clause = clause.strip()
            if not clause:
                continue
            if len(clause) > max_chars:
                if current:
                    segments.append(current)
                    current = ""
                words = clause.split(" ")
                buf = ""
                for w in words:
                    cand = f"{buf} {w}".strip()
                    if len(cand) <= max_chars:
                        buf = cand
                    else:
                        if buf:
                            segments.append(buf)
                        buf = w[:max_chars]
                if buf:
                    segments.append(buf)
                continue

            cand = f"{current} {clause}".strip()
            if len(cand) <= max_chars:
                current = cand
            else:
                if current:
                    segments.append(current)
                current = clause
        if current:
            segments.append(current)

    return segments


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _normalize_segment(raw: dict[str, Any], fallback_text: str = "") -> dict[str, Any]:
    text = re.sub(r"\s+", " ", str(raw.get("text", fallback_text)).strip())
    if len(text) > 380:
        text = text[:377].rstrip() + "..."

    role = str(raw.get("role", "penjelasan")).strip().lower()
    if role not in VALID_ROLES:
        role = "penjelasan"

    emotion = str(raw.get("emotion", "santai")).strip().lower()
    if emotion not in VALID_EMOTIONS:
        emotion = "santai"

    defaults = EMOTION_DEFAULTS[emotion]
    fish_tag = str(raw.get("fish_tag", defaults["fish_tag"])).strip()
    if fish_tag not in VALID_FISH_TAGS:
        fish_tag = defaults["fish_tag"]

    instruct_prompt = str(raw.get("instruct_prompt", defaults["instruct_prompt"])).strip()
    if not instruct_prompt:
        instruct_prompt = defaults["instruct_prompt"]

    try:
        speed = round(_clamp(float(raw.get("speed", defaults["speed"])), 0.85, 1.20), 2)
    except (TypeError, ValueError):
        speed = defaults["speed"]

    try:
        pause_ms = int(_clamp(float(raw.get("pause_after_ms", defaults["pause_after_ms"])), 100, 700))
    except (TypeError, ValueError):
        pause_ms = defaults["pause_after_ms"]

    return {
        "text": text,
        "role": role,
        "emotion": emotion,
        "fish_tag": fish_tag,
        "instruct_prompt": instruct_prompt,
        "speed": speed,
        "pause_after_ms": pause_ms,
    }


def _extract_json_array(raw_text: str) -> list[dict[str, Any]]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]

    data = json.loads(cleaned)
    if isinstance(data, dict) and "segments" in data:
        data = data["segments"]
    if not isinstance(data, list):
        raise ValueError("Output LLM bukan JSON array.")
    return [item for item in data if isinstance(item, dict) and str(item.get("text", "")).strip()]


def direct_rule_based(script: str) -> list[dict[str, Any]]:
    """Fallback cerdas tanpa API Key berdasarkan posisi kalimat, tanda baca, dan kata kunci."""
    chunks = split_text_smart(script, max_chars=360)
    total = len(chunks)
    if total == 0:
        return []

    emphasis_words = ("rahasia", "padahal", "faktanya", "bayangkan", "ternyata", "kunci", "wajib", "jangan", "nol", "fatal")
    cta_words = ("follow", "subscribe", "komen", "komentar", "share", "simpan", "klik", "cek", "link", "coba sekarang")

    directed: list[dict[str, Any]] = []
    for idx, ch in enumerate(chunks):
        low = ch.lower()
        is_first = idx == 0
        is_last = idx == total - 1 and total > 2

        if "?" in ch:
            role, emotion = ("hook" if is_first else "penjelasan"), "penasaran"
        elif is_first:
            role, emotion = "hook", "antusias"
        elif is_last and any(w in low for w in cta_words):
            role, emotion = "cta", "antusias"
        elif "!" in ch or any(w in low for w in emphasis_words):
            role, emotion = "penekanan", "tegas"
        elif "..." in ch or any(w in low for w in ("sebenarnya", "jujur", "pelan-pelan", "hati-hati")):
            role, emotion = "cerita", "serius"
        else:
            role, emotion = "penjelasan", "santai"

        d = EMOTION_DEFAULTS[emotion]
        directed.append(
            _normalize_segment(
                {
                    "text": ch,
                    "role": role,
                    "emotion": emotion,
                    "fish_tag": d["fish_tag"],
                    "instruct_prompt": d["instruct_prompt"],
                    "speed": d["speed"],
                    "pause_after_ms": d["pause_after_ms"],
                }
            )
        )
    return directed


def direct_with_gemini(script: str, api_key: str, model: str = "gemini-2.5-flash") -> list[dict[str, Any]]:
    """Gunakan Google Gemini API (google-genai) untuk mengarahkan emosi & tempo."""
    if not api_key.strip():
        raise ValueError("Gemini API Key masih kosong.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key.strip())
    response = client.models.generate_content(
        model=model,
        contents=f"{DIRECTOR_SYSTEM_PROMPT}\n\nNASKAH:\n{script.strip()}",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.3,
        ),
    )
    items = _extract_json_array(response.text or "")
    normalized = [_normalize_segment(item) for item in items]
    # Pastikan tidak ada segmen melebihi 380 char
    final_segments: list[dict[str, Any]] = []
    for seg in normalized:
        if len(seg["text"]) <= 380:
            final_segments.append(seg)
        else:
            for sub in split_text_smart(seg["text"], max_chars=360):
                copy_seg = dict(seg)
                copy_seg["text"] = sub
                final_segments.append(copy_seg)
    return final_segments


def direct_with_openrouter(
    script: str,
    api_key: str,
    model: str = "google/gemini-2.5-flash",
) -> list[dict[str, Any]]:
    """Gunakan OpenRouter API untuk mengarahkan emosi & tempo."""
    if not api_key.strip():
        raise ValueError("OpenRouter API Key masih kosong.")

    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "temperature": 0.3,
            "messages": [
                {"role": "system", "content": DIRECTOR_SYSTEM_PROMPT},
                {"role": "user", "content": f"NASKAH:\n{script.strip()}"},
            ],
        },
        timeout=45,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"OpenRouter error {resp.status_code}: {resp.text[:300]}")

    content = resp.json()["choices"][0]["message"]["content"]
    items = _extract_json_array(content)
    return [_normalize_segment(item) for item in items]


def direct_script(
    script: str,
    provider: ProviderType = "rule_based",
    api_key: str = "",
    model: str = "",
) -> tuple[list[dict[str, Any]], str]:
    """Jalankan Auto-Director sesuai provider; kembalikan (segments, info_status)."""
    if not script or not script.strip():
        return [], "Naskah masih kosong."

    if provider == "gemini":
        chosen_model = model.strip() or "gemini-2.5-flash"
        segs = direct_with_gemini(script, api_key=api_key, model=chosen_model)
        return segs, f"Berhasil diarahkan dengan Gemini ({chosen_model}) — {len(segs)} segmen."

    if provider == "openrouter":
        chosen_model = model.strip() or "google/gemini-2.5-flash"
        segs = direct_with_openrouter(script, api_key=api_key, model=chosen_model)
        return segs, f"Berhasil diarahkan dengan OpenRouter ({chosen_model}) — {len(segs)} segmen."

    segs = direct_rule_based(script)
    return segs, f"Diarahkan otomatis (Rule-Based Smart Director) — {len(segs)} segmen."
