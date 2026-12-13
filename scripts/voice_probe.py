"""Send one ElevenLabs-shaped request to the voice endpoint and print when
each streamed chunk arrives — to check a fix locally before deploying.

    VOICE_TOKEN=<service token> python scripts/voice_probe.py "Which accounts are connected?"
    VOICE_URL=https://<domain>/api/voice-agent/chat/completions VOICE_TOKEN=... python scripts/voice_probe.py "hi"

VOICE_URL defaults to the local backend. Get a token from POST
/api/auth/service-token (the /docs page, logged in), or reuse the one saved
in the ElevenLabs agent's Custom LLM settings.

What to look for: the first chunk should arrive in well under a second
(otherwise ElevenLabs retries the turn and eventually hangs up), then
": keep-alive" lines, then the reply.
"""

import json
import os
import sys
import time

import httpx

url = os.environ.get("VOICE_URL", "http://localhost:8000/api/voice-agent/chat/completions")
token = os.environ.get("VOICE_TOKEN")
if not token:
    sys.exit("Set VOICE_TOKEN (see the docstring).")
text = " ".join(sys.argv[1:]) or "Hi, which accounts are connected?"

payload = {
    "model": "claude",
    "stream": True,
    "messages": [
        {"role": "system", "content": "(ElevenLabs system prompt — ignored by the backend)"},
        {"role": "assistant", "content": "Hello! How can I help you today?"},
        {"role": "user", "content": text},
    ],
}

start = time.monotonic()
with httpx.stream("POST", url, json=payload, timeout=60,
                  headers={"Authorization": f"Bearer {token}"}) as response:
    print(f"{time.monotonic() - start:5.2f}s  HTTP {response.status_code}")
    if response.status_code != 200:
        print(response.read().decode()[:500])
        sys.exit(1)
    for line in response.iter_lines():
        if not line:
            continue
        stamp = f"{time.monotonic() - start:5.2f}s"
        if line.startswith("data: {"):
            delta = json.loads(line[6:])["choices"][0]["delta"]
            print(stamp, "chunk", json.dumps(delta, ensure_ascii=False)[:150])
        else:
            print(stamp, line[:80])
