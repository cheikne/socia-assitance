import io
import wave
from typing import Literal

import av
import numpy as np
import torch
from silero_vad import VADIterator, load_silero_vad

from app.voice.timing import TurnTimer

SAMPLE_RATE = 16000
# Silero's model is trained on this window size at 16kHz; feeding larger
# windows works but degrades accuracy, so each incoming chunk is sliced back
# down to this before being fed to the model.
WINDOW_SAMPLES = 512
# 600ms was cutting off utterances on natural mid-sentence pauses (users
# pausing to find a word) before they'd actually finished speaking.
SILENCE_HANGOVER_MS = 900
# Stricter than VADIterator's default (0.5) and required to hold for several
# consecutive windows — there's no acoustic echo cancellation in this stack,
# so a single loud window from the assistant's own voice leaking out of the
# speaker must not be enough to count as the user interrupting.
BARGE_IN_THRESHOLD = 0.75
BARGE_IN_SUSTAIN_WINDOWS = 11  # ~11 * 32ms ≈ 350ms

Mode = Literal["idle", "listening", "barge_in_watch"]


def decode_chunk_to_pcm(audio_bytes: bytes) -> np.ndarray:
    """Decodes one client-recorded chunk (small AAC/m4a container) to mono
    int16 PCM at SAMPLE_RATE."""
    container = av.open(io.BytesIO(audio_bytes), mode="r")
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    frames = []
    for frame in container.decode(audio=0):
        for resampled in resampler.resample(frame):
            frames.append(resampled.to_ndarray())
    container.close()
    if not frames:
        return np.array([], dtype=np.int16)
    return np.concatenate(frames, axis=1).flatten()


def pcm_to_wav_bytes(pcm: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.astype(np.int16).tobytes())
    return buf.getvalue()


class VadSession:
    """Per-WebSocket-connection VAD state. Never share one instance across
    connections — Silero's model carries mutable recurrent state between
    calls, so concurrent streams would corrupt each other's detection."""

    def __init__(self) -> None:
        self._listen_model = load_silero_vad(onnx=True)
        self._iterator = VADIterator(
            self._listen_model,
            sampling_rate=SAMPLE_RATE,
            min_silence_duration_ms=SILENCE_HANGOVER_MS,
            # Padding kept on the edges of detected speech so soft trailing
            # consonants right before the silence cutoff aren't clipped.
            speech_pad_ms=250,
        )
        # Separate model instance so barge-in's raw probability polling never
        # shares (and corrupts) the listening iterator's recurrent state.
        self._barge_in_model = load_silero_vad(onnx=True)

        self.mode: Mode = "idle"
        self._utterance_frames: list[np.ndarray] = []
        self._in_utterance = False
        self._barge_in_run = 0
        self._timer: TurnTimer | None = None

    def set_mode(self, mode: Mode) -> None:
        if mode == "listening" and self.mode != "listening":
            # Silero's recurrent hidden state otherwise carries over from the
            # previous turn's speech/silence into this one, biasing detection
            # right at the start of a new utterance (word loss / missed
            # speech-start on turn 2+). `reset_states()` clears it along with
            # the iterator's own `triggered`/`temp_end` bookkeeping.
            self._iterator.reset_states()
        self.mode = mode
        self._barge_in_run = 0
        if mode != "listening":
            self._in_utterance = False
            self._utterance_frames = []

    def process_chunk(self, pcm: np.ndarray) -> dict | None:
        """Feeds one client chunk's PCM through VAD in model-sized windows.
        Returns at most one event dict for the client (the last one
        produced, if several windows triggered something in this chunk)."""
        event = None
        chunk_duration_ms = len(pcm) / SAMPLE_RATE * 1000
        usable_len = len(pcm) - (len(pcm) % WINDOW_SAMPLES)
        for offset in range(0, usable_len, WINDOW_SAMPLES):
            frame = pcm[offset : offset + WINDOW_SAMPLES]
            tensor = torch.from_numpy(frame.astype(np.float32) / 32768.0)

            if self.mode == "listening":
                if self._in_utterance:
                    self._utterance_frames.append(frame)
                result = self._iterator(tensor)
                if result and "start" in result:
                    self._in_utterance = True
                    self._utterance_frames = [frame]
                    self._timer = TurnTimer()
                    self._timer.mark("T2_vad_speech_start")
                elif result and "end" in result and self._in_utterance:
                    self._in_utterance = False
                    if self._timer:
                        t4 = self._timer.mark("T4_hangover_expired")
                        # Not independently observed — VADIterator's 'end'
                        # event fires exactly SILENCE_HANGOVER_MS after the
                        # last speech-classified window, so this is derived
                        # rather than a separate measurement.
                        t3 = t4 - SILENCE_HANGOVER_MS
                        print(f"[voice-timing] turn T3_last_speech (derived) at {t3:.0f}ms")
                    event = {
                        "type": "utterance_end",
                        "pcm": self._take_utterance_pcm(),
                        "timer": self._timer,
                    }
                    self._timer = None
            elif self.mode == "barge_in_watch":
                with torch.no_grad():
                    prob = self._barge_in_model(tensor, SAMPLE_RATE).item()
                if prob >= BARGE_IN_THRESHOLD:
                    self._barge_in_run += 1
                    if self._barge_in_run >= BARGE_IN_SUSTAIN_WINDOWS:
                        self._barge_in_run = 0
                        event = {"type": "speech_started"}
                else:
                    self._barge_in_run = 0

        print(
            f"[voice-timing] chunk processed: duration={chunk_duration_ms:.0f}ms "
            f"mode={self.mode} vad_state={'in_utterance' if self._in_utterance else 'idle'}"
        )
        return event

    def force_stop(self) -> dict:
        """Manual tap-to-stop fallback — process whatever's buffered now
        instead of waiting for the silence hangover."""
        self._in_utterance = False
        pcm = self._take_utterance_pcm()
        self._iterator.reset_states()
        timer = self._timer
        if timer:
            timer.mark("T4_force_stop")
        self._timer = None
        return {"type": "utterance_end", "pcm": pcm, "timer": timer}

    def _take_utterance_pcm(self) -> np.ndarray:
        pcm = (
            np.concatenate(self._utterance_frames)
            if self._utterance_frames
            else np.array([], dtype=np.int16)
        )
        self._utterance_frames = []
        return pcm
