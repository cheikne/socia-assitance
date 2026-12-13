import json
import time
import uuid

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import Response
from sqlalchemy.orm import Session
from starlette.status import WS_1008_POLICY_VIOLATION

from app.ai_services.stt import transcribe_audio
from app.ai_services.tts import AVAILABLE_VOICE_IDS, AVAILABLE_VOICES, synthesize_speech
from app.auth.dependencies import get_current_user
from app.core.config import get_settings
from app.core.database import get_db
from app.core.security import decode_access_token
from app.users.context_models import get_or_create_user_context
from app.users.models import User
from app.voice.schemas import (
    SpeakRequest,
    TranscribeResponse,
    VoiceListResponse,
    VoicePreferenceResponse,
    VoicePreferenceUpdate,
)
from app.voice.timing import TurnTimer
from app.voice.vad import SAMPLE_RATE, VadSession, decode_chunk_to_pcm, pcm_to_wav_bytes

router = APIRouter(prefix="/voice", tags=["voice"])
settings = get_settings()


@router.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
) -> TranscribeResponse:
    audio_bytes = await file.read()
    text = transcribe_audio(audio_bytes, filename=file.filename or "audio.wav")
    return TranscribeResponse(text=text)


@router.post("/speak")
def speak(
    payload: SpeakRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    if payload.voice_id is not None:
        if payload.voice_id not in AVAILABLE_VOICE_IDS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail="Unknown voice_id."
            )
        voice_id = payload.voice_id
    else:
        user_context = get_or_create_user_context(db, current_user.id)
        voice_id = user_context.voice_id

    t8 = time.monotonic()
    print("[voice-timing] T8_tts_generate_start")
    audio_bytes = synthesize_speech(payload.text, voice_id=voice_id)
    print(f"[voice-timing] T8b_tts_generate_done elapsed={(time.monotonic() - t8) * 1000:.0f}ms")
    return Response(content=audio_bytes, media_type="audio/mpeg")


@router.get("/voices", response_model=VoiceListResponse)
def list_voices(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> VoiceListResponse:
    user_context = get_or_create_user_context(db, current_user.id)
    return VoiceListResponse(
        voices=AVAILABLE_VOICES,
        selected_voice_id=user_context.voice_id or settings.elevenlabs_voice_id,
    )


@router.patch("/preference", response_model=VoicePreferenceResponse)
def update_voice_preference(
    payload: VoicePreferenceUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> VoicePreferenceResponse:
    if payload.voice_id not in AVAILABLE_VOICE_IDS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Unknown voice_id."
        )
    user_context = get_or_create_user_context(db, current_user.id)
    user_context.voice_id = payload.voice_id
    db.commit()
    return VoicePreferenceResponse(selected_voice_id=payload.voice_id)


async def _send_utterance_end(websocket: WebSocket, pcm, timer: TurnTimer | None) -> None:
    recording_duration_ms = len(pcm) / SAMPLE_RATE * 1000
    print(f"[voice-timing] recording duration={recording_duration_ms:.0f}ms")

    if len(pcm) == 0:
        if timer:
            timer.mark("T5_no_speech_captured")
            timer.summary()
        await websocket.send_json({"type": "utterance_end", "transcript": ""})
        return
    try:
        if timer:
            timer.mark("T5_whisper_request_sent")
        transcript = transcribe_audio(pcm_to_wav_bytes(pcm), filename="utterance.wav")
        if timer:
            timer.mark("T6_whisper_transcript_received", transcript_length=len(transcript))
            timer.summary()
    except Exception:
        if timer:
            timer.mark("T6_whisper_error")
            timer.summary()
        await websocket.send_json({"type": "error", "message": "Transcription failed"})
        return
    await websocket.send_json({"type": "utterance_end", "transcript": transcript})


@router.websocket("/stream")
async def voice_stream(websocket: WebSocket, db: Session = Depends(get_db)) -> None:
    token = websocket.query_params.get("token")
    subject = decode_access_token(token) if token else None
    user = db.get(User, uuid.UUID(subject)) if subject else None
    if user is None:
        await websocket.close(code=WS_1008_POLICY_VIOLATION)
        return

    await websocket.accept()
    session = VadSession()
    last_chunk_at: float | None = None
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            if message.get("bytes") is not None:
                now = time.monotonic()
                gap_ms = (now - last_chunk_at) * 1000 if last_chunk_at is not None else 0
                last_chunk_at = now
                print(
                    f"[voice-timing] T1_chunk_arrived size={len(message['bytes'])}B "
                    f"gap_since_previous={gap_ms:.0f}ms"
                )

                pcm = decode_chunk_to_pcm(message["bytes"])
                event = session.process_chunk(pcm)
                if event:
                    if event["type"] == "utterance_end":
                        await _send_utterance_end(websocket, event["pcm"], event.get("timer"))
                    else:
                        await websocket.send_json(event)
            elif message.get("text") is not None:
                control = json.loads(message["text"])
                if control.get("type") == "mode":
                    session.set_mode(control["mode"])
                elif control.get("type") == "force_stop":
                    event = session.force_stop()
                    await _send_utterance_end(websocket, event["pcm"], event.get("timer"))
    except WebSocketDisconnect:
        pass
