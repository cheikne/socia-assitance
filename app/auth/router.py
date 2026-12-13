from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.auth.dependencies import get_current_user
from app.auth.schemas import LoginRequest, SignupRequest, Token
from app.core.config import get_settings
from app.core.database import get_db
from app.core.security import create_access_token, create_service_token, hash_password, verify_password
from app.users.models import User

router = APIRouter(prefix="/auth", tags=["auth"])
settings = get_settings()


@router.post("/signup", response_model=Token, status_code=status.HTTP_201_CREATED)
def signup(payload: SignupRequest, db: Session = Depends(get_db)) -> Token:
    if db.query(User).filter(User.email == payload.email).first() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="Email already registered"
        )

    user = User(
        email=payload.email,
        hashed_password=hash_password(payload.password),
        full_name=payload.full_name,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    return Token(access_token=create_access_token(str(user.id)))


@router.post("/service-token", response_model=Token)
def create_voice_agent_service_token(
    current_user: User = Depends(get_current_user),
) -> Token:
    """Mints a long-lived token scoped to app/voice_agent/'s Custom-LLM
    endpoint — meant to be copied once into a third-party platform's own
    dashboard config (currently ElevenLabs), not re-issued per session."""
    token = create_service_token(
        str(current_user.id),
        purpose="voice_agent",
        expires_delta=timedelta(days=settings.voice_agent_token_expire_days),
    )
    return Token(access_token=token)


@router.post("/login", response_model=Token)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> Token:
    user = db.query(User).filter(User.email == payload.email).first()
    if user is None or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
        )

    return Token(access_token=create_access_token(str(user.id)))
