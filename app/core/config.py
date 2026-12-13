from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Social AI Assistant"
    environment: str = "development"

    database_url: str = "postgresql+psycopg2://postgres:postgres@localhost:5432/social_ai_assistant"
    secret_key: str = "change-me"
    access_token_expire_minutes: int = 60 * 24

    anthropic_api_key: str | None = None
    # Model for the chat + voice agent (env CLAUDE_MODEL). Biggest cost lever:
    # claude-opus-5 $5/$25, claude-sonnet-5-5 $2/$10, claude-haiku-5-5
    # $0.10/$0.50 per million input/output tokens.
    claude_model: str = "claude-opus-5"
    groq_api_key: str | None = None
    elevenlabs_api_key: str | None = None
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"
    elevenlabs_model_id: str = "eleven_flash_v2_5"

    meta_app_id: str | None = None
    meta_app_secret: str | None = None
    meta_redirect_uri: str | None = None
    meta_login_config_id: str | None = None

    frontend_origin: str = "http://localhost:5173"

    # Local disk directory for draft media uploads (see app/media/) — files
    # are deleted once a publish succeeds, so this never needs to hold much.
    media_storage_dir: str = "media_storage"
    # This backend's own public HTTPS origin, e.g. https://your-domain.example.com
    # — needed so the photo/video publish flow (Phase 4) can hand Meta's
    # Graph API an absolute URL it can fetch. Unset in local dev, where
    # nothing outside the machine can reach it anyway.
    public_base_url: str | None = None

    # See app/voice_agent/ — how long a service-token minted for a
    # third-party voice platform (currently ElevenLabs' Custom LLM config)
    # stays valid. Long by design: it lives in that platform's own
    # dashboard config, not something re-issued per session.
    voice_agent_token_expire_days: int = 1825

    # Public YouTube Data API v3 key — used by app/youtube/ to collect
    # public channel/video stats for the RL scheduling study (no OAuth, no
    # user data). Daily quota is 10,000 units per Google Cloud project.
    youtube_api_key: str | None = None
    youtube_daily_quota: int = 10_000


@lru_cache
def get_settings() -> Settings:
    return Settings()
