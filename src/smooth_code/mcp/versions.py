from pydantic import BaseModel, Field


class ToolVersion(BaseModel):
    server: str
    tool: str
    server_version: str
    protocol: str
    fingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")
