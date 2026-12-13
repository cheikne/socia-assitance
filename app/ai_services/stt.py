from groq import Groq

from app.core.config import get_settings

settings = get_settings()
_client = Groq(api_key=settings.groq_api_key)

WHISPER_MODEL = "whisper-large-v3-turbo"


def transcribe_audio(audio_bytes: bytes, filename: str = "audio.wav") -> str:
    transcription = _client.audio.transcriptions.create(
        file=(filename, audio_bytes),
        model=WHISPER_MODEL,
    )
    return transcription.text
