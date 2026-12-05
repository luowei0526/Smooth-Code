class SmoothCodeError(Exception):
    """A failure with a message safe to display at the CLI boundary."""


class ConfigError(SmoothCodeError):
    pass


class RequestError(SmoothCodeError):
    pass


class APIError(SmoothCodeError):
    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class ProtocolError(APIError):
    pass


class AgentError(SmoothCodeError):
    pass


class StepLimitError(AgentError):
    pass


class TurnTimeoutError(AgentError):
    pass


class SessionError(SmoothCodeError):
    pass


class MemoryStoreError(SmoothCodeError):
    pass


class TeamError(SmoothCodeError):
    pass
