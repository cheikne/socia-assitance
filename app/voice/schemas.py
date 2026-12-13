from pydantic import BaseModel


class TranscribeResponse(BaseModel):
    text: str


class SpeakRequest(BaseModel):
    text: str
    # Optional override for previewing a voice before saving it as the
    # preference — omitted, /speak falls back to the user's saved choice.
    voice_id: str | None = None


class VoiceOption(BaseModel):
    id: str
    name: str
    category: str


class VoiceListResponse(BaseModel):
    voices: list[VoiceOption]
    selected_voice_id: str


class VoicePreferenceUpdate(BaseModel):
    voice_id: str


class VoicePreferenceResponse(BaseModel):
    selected_voice_id: str
