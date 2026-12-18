class ArtifactUnavailable(Exception):
    """A required local artifact is missing; carries the command that creates it."""

    def __init__(self, message: str, hint: str | None = None):
        super().__init__(message)
        self.hint = hint
