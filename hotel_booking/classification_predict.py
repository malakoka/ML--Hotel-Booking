"""Compatibility entry point for cancellation prediction."""

from .classification.predict import (
    ROOT,
    ClassificationPredictor,
    main,
    read_configuration,
    register_artifact,
    validate_pipeline,
)


if __name__ == "__main__":
    main()
