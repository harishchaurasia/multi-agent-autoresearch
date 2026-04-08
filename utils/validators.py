"""Schema validation helpers used by the orchestrator.

The orchestrator calls ``validate_output`` on every agent result before
forwarding it to the next stage.
"""

from __future__ import annotations

from typing import Type, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class ValidationError_(Exception):
    """Raised when an agent output fails schema validation."""


def validate_output(data: BaseModel, schema_class: Type[T]) -> T:
    """Validate that *data* conforms to *schema_class*.

    If *data* is already an instance of *schema_class* it is returned as-is.
    Otherwise a re-validation is attempted from its dict representation.

    Raises
    ------
    ValidationError_
        When the data does not match the expected schema.
    """
    if isinstance(data, schema_class):
        return data

    try:
        return schema_class.model_validate(data.model_dump())
    except ValidationError as exc:
        raise ValidationError_(
            f"Output does not match {schema_class.__name__}: {exc}"
        ) from exc
