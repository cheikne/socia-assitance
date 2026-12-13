import logging
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Depends
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from app.auth.dependencies import get_current_user
from app.core.config import get_settings
from app.core.database import get_db
from app.core.security import create_oauth_state, verify_oauth_state
from app.meta_integration import graph_client
from app.meta_integration.models import SocialAccount
from app.meta_integration.schemas import ConnectResponse, SocialAccountResponse
from app.users.models import User

router = APIRouter(prefix="/meta", tags=["meta_integration"])

logger = logging.getLogger("app.meta_integration")

settings = get_settings()

APP_CALLBACK_SCHEME = "sociafront://meta-callback"


@router.get("/connect", response_model=ConnectResponse)
def connect(current_user: User = Depends(get_current_user)) -> ConnectResponse:
    state = create_oauth_state(current_user.id)
    params = {
        "client_id": settings.meta_app_id,
        "redirect_uri": settings.meta_redirect_uri,
        "state": state,
        "config_id": settings.meta_login_config_id,
        "response_type": "code",
    }
    return ConnectResponse(
        authorize_url=f"https://www.facebook.com/v21.0/dialog/oauth?{urlencode(params)}"
    )


def _upsert_social_account(
    db: Session,
    user_id,
    platform: str,
    external_account_id: str,
    name: str | None,
    access_token: str,
) -> None:
    account = (
        db.query(SocialAccount)
        .filter(
            SocialAccount.user_id == user_id,
            SocialAccount.platform == platform,
            SocialAccount.external_account_id == external_account_id,
        )
        .first()
    )
    if account is None:
        account = SocialAccount(
            user_id=user_id,
            platform=platform,
            external_account_id=external_account_id,
        )
        db.add(account)
    account.name = name
    account.access_token = access_token
    account.status = "connected"


@router.get("/callback")
def callback(
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    db: Session = Depends(get_db),
) -> RedirectResponse:
    if error or not code or not state:
        logger.warning("meta callback: missing code/state or Facebook error=%s", error)
        return RedirectResponse(f"{APP_CALLBACK_SCHEME}?status=error")

    user_id = verify_oauth_state(state)
    if user_id is None:
        logger.warning("meta callback: invalid or expired state")
        return RedirectResponse(f"{APP_CALLBACK_SCHEME}?status=error")

    try:
        short_lived_token = graph_client.exchange_code_for_token(code)
        logger.warning("meta callback: got short-lived token")
        long_lived_token = graph_client.exchange_for_long_lived_token(short_lived_token)
        logger.warning("meta callback: got long-lived token")
        pages = graph_client.get_user_pages(long_lived_token)
        logger.warning("meta callback: found %d pages", len(pages))

        for page in pages:
            _upsert_social_account(
                db, user_id, "facebook", page["id"], page.get("name"), page["access_token"]
            )
            ig_account = graph_client.get_instagram_business_account(
                page["id"], page["access_token"]
            )
            if ig_account:
                _upsert_social_account(
                    db,
                    user_id,
                    "instagram",
                    ig_account["id"],
                    ig_account.get("username"),
                    page["access_token"],
                )
    except graph_client.GraphAPIError as exc:
        logger.error("meta callback: %s", exc)
        db.rollback()
        return RedirectResponse(f"{APP_CALLBACK_SCHEME}?status=error")
    except httpx.HTTPError as exc:
        logger.error("meta callback: HTTP error %s", exc)
        db.rollback()
        return RedirectResponse(f"{APP_CALLBACK_SCHEME}?status=error")

    db.commit()
    if not pages:
        logger.warning("meta callback: authenticated but no Pages found")
        return RedirectResponse(f"{APP_CALLBACK_SCHEME}?status=no_pages")

    logger.warning("meta callback: success, committed accounts")
    return RedirectResponse(f"{APP_CALLBACK_SCHEME}?status=success")


@router.get("/accounts", response_model=list[SocialAccountResponse])
def list_accounts(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[SocialAccount]:
    return (
        db.query(SocialAccount).filter(SocialAccount.user_id == current_user.id).all()
    )
