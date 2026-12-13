from elevenlabs import ElevenLabs

from app.core.config import get_settings

settings = get_settings()
_client = ElevenLabs(api_key=settings.elevenlabs_api_key)

# Curated rather than fetched from ElevenLabs' /voices endpoint: the
# account's API key is scoped without voices_read, and a small fixed list
# is exactly what the Settings picker needs anyway. Each id verified to
# work against this account's key before being added here. Category is a
# UX grouping for the picker (loosely based on ElevenLabs' own descriptors
# for these premade voices — calm/deep, soft/warm, strong/crisp,
# emotional/raspy), not a claim about the account's actual metadata.
AVAILABLE_VOICES = [
    {"id": "21m00Tcm4TlvDq8ikWAM", "name": "Rachel", "category": "Calm"},
    {"id": "AZnzlk1XvdvUeBnXmlld", "name": "Domi", "category": "Professional"},
    {"id": "EXAVITQu4vr4xnSDxMaL", "name": "Bella", "category": "Friendly"},
    {"id": "ErXwobaYiN019PkySvjV", "name": "Antoni", "category": "Friendly"},
    {"id": "MF3mGyEYCl7XYWbV9V6O", "name": "Elli", "category": "Energetic"},
    {"id": "TxGEqnHWrfWFTfGW9XjX", "name": "Josh", "category": "Calm"},
    {"id": "VR6AewLTigWG4xSOukaG", "name": "Arnold", "category": "Professional"},
    {"id": "pNInz6obpgDQGcFmaJgB", "name": "Adam", "category": "Calm"},
    {"id": "yoZ06aMxZJJ28mfd3POQ", "name": "Sam", "category": "Energetic"},
]
AVAILABLE_VOICE_IDS = {voice["id"] for voice in AVAILABLE_VOICES}


def synthesize_speech(text: str, voice_id: str | None = None) -> bytes:
    audio_stream = _client.text_to_speech.convert(
        voice_id=voice_id or settings.elevenlabs_voice_id,
        model_id=settings.elevenlabs_model_id,
        text=text,
        output_format="mp3_44100_128",
    )
    return b"".join(audio_stream)
