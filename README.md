# socia-back
# 12304
FastAPI backend for the AI Social Media Assistant. See the root `CLAUDE.md` (in the parent `social-ai-assistant` folder) for the full product spec and architecture.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

## Run

```bash
.venv/bin/uvicorn app.main:app --reload
```

Health check: `GET /health`.

## Migrations

```bash
.venv/bin/alembic revision --autogenerate -m "message"
.venv/bin/alembic upgrade head
```

## Deployment (OVH VPS, Docker Compose)

Postgres + the backend run as `docker compose` services, fronted by Caddy for automatic HTTPS. Assumes a domain already DNS-pointed at the VPS's IP.

There's no git checkout on the VPS at all — the app code lives entirely in the Docker image (built and pushed by CI, see below), and the two orchestration files (`docker-compose.yml`, `Caddyfile`) are shipped there by `scp`. The VPS only needs Docker and one hand-created secrets file.

**First-time setup — install Docker on the VPS, then run this from your local `socia-back/` checkout** (it has the repo; the VPS doesn't need to):

```bash
ssh <vps_user>@<vps_host> "curl -fsSL https://get.docker.com | sh"

ssh <vps_user>@<vps_host> "mkdir -p ~/socia-back/deploy"
scp deploy/.env.example <vps_user>@<vps_host>:~/socia-back/deploy/.env
scp deploy/docker-compose.yml deploy/Caddyfile <vps_user>@<vps_host>:~/socia-back/deploy/

ssh <vps_user>@<vps_host>
nano ~/socia-back/deploy/.env
# fill in real secrets, POSTGRES_* credentials, META_REDIRECT_URI,
# FRONTEND_ORIGIN, and DEPLOY_DOMAIN — all set to the real domain

cd ~/socia-back/deploy
docker compose up -d --build   # first run only — no image in the registry yet
```

Migrations (`alembic upgrade head`) run automatically on every container start — see `docker-entrypoint.sh`. Verify with:

```bash
curl https://<domain>/health
```

**Redeploying manually (without CI):** re-run the two `scp` lines above for any changed orchestration files, then on the VPS: `cd ~/socia-back/deploy && docker compose up -d --build`.

**Backups:** `deploy/backup.sh` dumps the DB to `deploy/backups/<timestamp>.sql` and keeps the last 14. Add to crontab on the VPS, e.g. nightly at 3am:

```
0 3 * * * /path/to/socia-back/deploy/backup.sh
```

**After going live:** update the Meta App Dashboard's OAuth redirect URI / webhook URL to the real domain (can't be scripted from here), and point the Expo app's `EXPO_PUBLIC_API_URL` at `https://<domain>` — `voiceStreamUrl()` in the frontend already turns that into the correct `wss://` URL for voice mode.

### CI/CD (GitLab)

`.gitlab-ci.yml` has two stages:
- **`build`** (automatic, every push to `main`) — builds the backend image and pushes it to this project's GitLab Container Registry, tagged with the commit SHA and `latest`. Building doesn't touch production, so no gate on this one.
- **`deploy`** (**manual** — click "Run" on the job in the GitLab pipeline UI, only on `main`) — `scp`s `docker-compose.yml`/`Caddyfile` to the VPS, `docker compose pull`s the image the `build` stage just pushed, and restarts the stack (`alembic upgrade head` still runs on container start, via `docker-entrypoint.sh`), then hits `/health`. No git involved on the VPS side. Manual because there's no staging environment to catch a bad migration before it hits the live DB — delete `when: manual` from the `deploy` job once that's less of a risk.

**One-time setup, before the first pipeline run** — this generates the deploy keypair CI uses to SSH into the VPS (separate from any personal/GitLab-auth SSH key) and pushes all the CI/CD variables via [`glab`](https://gitlab.com/gitlab-org/cli) instead of pasting them into the web UI one by one:

```bash
# Install glab (macOS) and authenticate once, interactively
brew install glab
glab auth login

# Generate a dedicated deploy keypair — CI uses this to SSH into the VPS,
# it's unrelated to any key you use to `git push` to GitLab
ssh-keygen -t ed25519 -f ~/.ssh/vps_ci_deploy_key -N "" -C "gitlab-ci-deploy"

# Authorize it on the VPS (prompts for that account's normal password/key once)
ssh-copy-id -i ~/.ssh/vps_ci_deploy_key.pub <vps_user>@<vps_host>

# Push all 5 CI/CD variables to the project in one go (run from inside
# socia-back/, or add -R Cheikne90/socia-back to each). --masked hides the
# value in job logs; --protected restricts it to protected branches (main).
glab variable set VPS_SSH_PRIVATE_KEY -f ~/.ssh/vps_ci_deploy_key --masked --protected
glab variable set VPS_HOST --value "<vps_host_or_ip>" --masked --protected
glab variable set VPS_USER --value "<vps_user>" --masked --protected
glab variable set VPS_APP_DIR --value "/home/<vps_user>/socia-back" --masked --protected
glab variable set DEPLOY_DOMAIN --value "<api.yourdomain.com>" --protected

# Sanity check
glab variable list

# Clean up the local private key copy — it's now only in the VPS's
# authorized_keys and in GitLab's variable store
rm ~/.ssh/vps_ci_deploy_key
```

`glab variable set -f <file>` reads the value from a file, which avoids the private key ever touching shell history — do the same for any value you'd rather not have logged.

## Layout

Each domain lives under `app/<module>/` with its own `router.py`, `models.py`, `schemas.py`:
`auth`, `users`, `ai_services`, `conversations`, `voice`, `meta_integration`, `scheduler`, `analytics`, `tasks`, `notifications`.

Shared config and DB session setup live in `app/core/`.

## Roadmap: wiring up conversation memory + tool-calling

Current state: auth, STT (Groq), TTS (ElevenLabs), and the Meta OAuth connect flow (`meta_integration`) all work end-to-end. `conversations`/`messages`/`tasks` tables exist but aren't used yet — `/ai/chat` still does a single stateless call to Claude with no history and no tools. This is the next phase, in order:

- [x] **Conversation memory**: wire `/ai/chat` to create/load a `Conversation`, persist each `Message` (user + assistant), and replay prior history to Claude on every call instead of a single bare message.
- [x] **Define Claude tools**: first batch done — `list_connected_accounts` (read-only) and `publish_post` (Facebook Page, text-only) in `app/ai_services/chat.py` (`TOOLS`) + `app/ai_services/tools.py` (dispatch).
- [x] **Tool-calling loop in `ai_services/chat.py`**: `generate_reply` loops on `tool_use`/`tool_result` (capped at `MAX_TOOL_ITERATIONS`), `ai_services/router.py` persists every turn (including tool_use/tool_result blocks via `Message.content_blocks`) so history replays correctly across `/ai/chat` calls.
- [x] **Implement each tool's real execution**: `publish_post` calls `graph_client.publish_text_post` for real (`POST /{page_id}/feed`); `list_connected_accounts` reads `SocialAccount` directly. Verified end-to-end via curl against a real connected Page (list works; publish's success path pending the user's own in-app test — failure path already verified: bad account id → graceful error + `Task(status="failed")`).
- [x] **Audit log**: `publish_post` creates a `Task` row (`task_type="publish_post"`, status/result/timestamps) per call; read-only tools intentionally don't (no side effect to audit).
- [ ] **Surface results back to the user**: basic case already works (Claude relays what it did in its own text reply), but there's no code-enforced publish confirmation UI yet (relies on the system prompt telling Claude to confirm before publishing — see caveat below) and the frontend doesn't visually distinguish tool activity from plain conversation.

**Known gaps / next up**: Instagram publishing + photo/video posts (needs a media upload pipeline that doesn't exist in the frontend yet), `schedule_post`/`get_page_insights`/`reply_to_comment` (same pattern, just more tools), a real preview/confirm UI before publishing (today's guard is prompt-level only), and conversation history compaction for long conversations (flagged in `FUTURE.md` — tool-calling turns burn through context faster, so this gets more relevant sooner).

Each checkbox above is roughly one focused pass — tackle them in order since each one depends on the previous being in place.

## Voice mode: server-side VAD (`WS /api/voice/stream`)

Hands-free voice mode's turn-taking (when has the user stopped talking? are they interrupting the assistant?) used to be a client-side dB-threshold heuristic. It's now a real Voice Activity Detector (Silero, `app/voice/vad.py`) running here, since there's no mature cross-platform Expo/RN binding for it and getting raw PCM out of `expo-audio` for on-device inference isn't supported without ejecting to a prebuild workflow.

**Protocol** (auth via `?token=<JWT>` query param — WebSocket clients can't set custom headers pre-handshake, so this reuses `decode_access_token` directly instead of the header-based `get_current_user`):
- Client → server: binary frames = one ~300ms recorded chunk (any container `PyAV`/ffmpeg can decode — the frontend sends `expo-audio` AAC/m4a chunks); JSON text frames for control — `{"type":"mode","mode":"listening"|"barge_in_watch"|"idle"}` and `{"type":"force_stop"}` (manual tap-to-stop fallback).
- Server → client: `{"type":"speech_started"}` (sustained speech confirmed during `barge_in_watch`), `{"type":"utterance_end","transcript":"..."}` (silence hangover or `force_stop` — empty string if nothing meaningful was captured), `{"type":"error","message":"..."}`.

**Important limitation**: this fixes turn-taking accuracy in noisy environments (a real speech classifier vs. raw volume), but does **not** fix barge-in's echo risk — Silero correctly classifies the assistant's own TTS leaking from the speaker into the mic as "speech" (it is, acoustically), since this stack has no acoustic echo cancellation. Barge-in still uses a stricter threshold + a required sustained-speech run (`BARGE_IN_THRESHOLD`/`BARGE_IN_SUSTAIN_WINDOWS` in `vad.py`) to reduce false positives — same mitigation as before, just fed a better signal.

**Dependencies**: `silero-vad` (loaded with `load_silero_vad(onnx=True)` to use the ONNX Runtime backend — note this does *not* avoid installing `torch`/`torchaudio`, they're the package's own hard dependencies regardless of inference backend used), `onnxruntime`, `av` (PyAV — bundles its own ffmpeg libs, so no system `ffmpeg` binary is required on the VPS, unlike `pydub`).

## User-context manifest, code-enforced confirmation, media library, photo/video publishing

Four things Claude's tool-calling loop was missing, built together since each depended on the last: real awareness of what's actually connected/callable (vs. a static 2-tool list with no concept of the user), a confirmation guarantee that lives in code instead of a system-prompt sentence the model could ignore, somewhere to put an uploaded photo/video before it's posted, and the actual publish flow for both (Facebook is one call; Instagram requires a two-step container→publish flow).

### The manifest (`app/ai_services/context.py`)

`build_user_context(db, user)` is called on every `/ai/chat` request and appended as a JSON block after `SYSTEM_PROMPT` (see `generate_reply` in `chat.py`). It's read-only — it never creates a `UserContext` row, only reflects one if it already exists. Full shape, with realistic example values:

```json
{
  "connected_accounts": {
    "facebook": [
      { "account_id": "3f2a1c9e-...", "name": "My Page", "status": "connected" }
    ],
    "instagram": [
      { "account_id": "9b7d4e21-...", "name": "my_ig_handle", "status": "connected" }
    ]
  },
  "tools_available": [
    "confirm_pending_task",
    "get_post_details",
    "list_connected_accounts",
    "list_media_assets",
    "publish_media",
    "publish_post",
    "update_learned_preference"
  ],
  "capability_gaps": [
    { "capability": "get_page_insights", "status": "not_implemented" }
  ],
  "settings": {
    "auto_publish_without_confirmation": false,
    "preferred_caption_length": null,
    "prefers_emoji": null
  },
  "guardrails": {
    "avoid_topics": []
  },
  "brand_voice": {
    "value": null,
    "sample_count": 0,
    "confidence": "none"
  },
  "content_pillars": {
    "value": [],
    "sample_count": 0,
    "confidence": "none"
  },
  "content_library": {
    "draft_count": 0,
    "scheduled_count": 0
  }
}
```

Two deliberate design choices:
- **`tools_available` is derived from `TOOL_DISPATCH.keys()`**, never hand-maintained — it can't drift from what's actually dispatchable. `capability_gaps` is hand-maintained (shrinks as each capability ships; today just `get_page_insights`, deferred — see below).
- **`confidence` (`none`/`low`/`medium`/`high`) is derived from `sample_count`** at read time rather than stored, so it can't get out of sync with how much signal actually backs a learned trait.

`brand_voice`/`content_pillars` fill in silently — no onboarding form. Two sources, both already wired: Claude calls `update_learned_preference` when the user states something clearly ("always keep captions short"), and every successful publish bumps `sample_count` on whichever of the two already has a value (`_reinforce_learned_profile` in `tools.py`) — it never invents a value from analyzing caption text, that's real extraction work, left for later.

### Code-enforced confirmation

`publish_post`/`publish_media` no longer publish the moment Claude calls them. Unless `user_context.auto_publish_without_confirmation` is `True` (default `False`), the tool creates a `Task(status="pending_confirmation")` and stops — the Graph API is never touched. The **only** way it actually publishes is a separate `confirm_pending_task(task_id)` call, which re-checks the task is still `pending_confirmation` before doing anything (closes the double-confirm race). This is a real backend gate, not a system-prompt instruction the model could skip — `SYSTEM_PROMPT` tells Claude about the flow, but the guarantee doesn't depend on the model reading it correctly.

### Media library (`app/media/`)

Uploads via `POST /api/media` land in local disk storage (`MEDIA_STORAGE_DIR`, a Docker volume in `deploy/docker-compose.yml` so drafts survive redeploys) and are served back at `/media-files/<uuid>` for the frontend's Media tab. **Files are deleted once a publish succeeds** — Meta hosts the media from then on (`get_post_details` looks it up there), so there's no need to keep a second copy; a failed or still-processing publish leaves the file untouched for a retry.

### Publishing (`app/meta_integration/graph_client.py`)

- Facebook photo/video: one call each (`POST /{page-id}/photos` / `/videos`).
- Instagram: the required two-step flow — `create_media_container` (`POST /{ig-user-id}/media`) then, once ready, `publish_media_container` (`POST /{ig-user-id}/media_publish`). Video containers process asynchronously on Meta's side; `wait_for_container_ready` polls with a bounded ~30s timeout (this runs synchronously inside one tool call) rather than waiting indefinitely — if it's still processing, `confirm_pending_task` can just be called again shortly after.
- Both need a fetchable absolute URL to hand Meta, hence `PUBLIC_BASE_URL` in `deploy/.env` (this backend's own public HTTPS origin) — unset in local dev, where nothing outside the machine could fetch it anyway.

### Deferred (not built)

- `performance_snapshot` (needs `get_page_insights` — refresh/caching strategy not designed yet).
- `learned_patterns`/`recent_friction` tracking (needs a "proposed vs. accepted" concept that doesn't exist anywhere in the data model yet).
- An ElevenLabs voice picker in Settings — unrelated feature (TTS output voice, not content brand voice) raised in the same conversation but orthogonal to all of the above.
