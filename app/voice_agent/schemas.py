from pydantic import BaseModel, ConfigDict


class OpenAIChatMessage(BaseModel):
    # extra="allow": ElevenLabs' exact message shape is only partially
    # documented (see the plan's Phase 0) — tolerate whatever extra fields
    # it sends rather than 422ing on them.
    model_config = ConfigDict(extra="allow")

    role: str
    content: str | None = None


class OpenAIChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[OpenAIChatMessage]
    stream: bool | None = None
