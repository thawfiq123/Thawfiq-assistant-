import io
import os
from typing import Optional

VOICE_PRESETS = {
    "Default (Alloy / Neutral)": "alloy",
    "Clear Male (Adam)": "adam",
    "Warm Female (Rachel)": "rachel",
}


def transcribe_audio_fast(audio_bytes: bytes) -> Optional[str]:
    if not audio_bytes:
        return None
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        try:
            from groq import Groq

            client = Groq(api_key=groq_key)
            audio_file = io.BytesIO(audio_bytes)
            audio_file.name = "input.wav"
            transcription = client.audio.transcriptions.create(
                file=audio_file,
                model="whisper-large-v3-turbo",
            )
            return getattr(transcription, "text", None)
        except Exception:
            return None
    return None


def synthesize_speech_fast(text: str, voice_id: str = "alloy") -> Optional[bytes]:
    if not text:
        return None
    try:
        import asyncio
        import edge_tts

        voice_map = {
            "alloy": "en-US-AriaNeural",
            "adam": "en-US-GuyNeural",
            "rachel": "ta-IN-PallaviNeural",
        }
        chosen_voice = voice_map.get(voice_id, "en-US-AriaNeural")
        clean_text = text[:600]

        async def _gen() -> bytes:
            communicate = edge_tts.Communicate(clean_text, chosen_voice)
            buf = io.BytesIO()
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    buf.write(chunk["data"])
            return buf.getvalue()

        return asyncio.run(_gen())
    except Exception:
        return None
