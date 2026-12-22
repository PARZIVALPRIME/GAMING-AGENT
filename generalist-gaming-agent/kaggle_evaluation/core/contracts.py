"""What a host declares about a handler it serves to participant code, and how that is enforced.

Most of the enforcement is not here. `serialization` already holds a caller to a handler's
annotations: every argument is deserialized against the type its own parameter declares, so
`Annotated[int, Field(ge=1, le=8)]` refuses 9, a model is rebuilt only where the host named one, and
a `DeserializationError` is raised against the caller for anything that doesn't fit. A handler's
signature is therefore already the contract. This module covers the two things that leaves.

The first is the annotations a host never wrote. An unannotated parameter, `*args`, or a bare `Any`
accepts whatever arrives, so a host reading their own declaration sees a contract that isn't being
enforced -- a fail-open wearing the costume of a contract. `check_annotation` refuses those where the
contract is written rather than in production, along with annotations no caller could ever satisfy.

The second is attribution. A handler that refuses a call blames the caller; a handler that breaks
blames the host, and the two are reported to opposite parties. `enforce_signature` is the only point
that can tell them apart, because it is the only point that knows whether the handler's own body was
what raised.

This module knows nothing about gRPC or the wire format; `relay` applies it.
"""

import dataclasses
import enum
import functools
import inspect
import json
import math
import warnings
from types import FunctionType, MethodType, UnionType
from typing import Annotated, Any, Literal, Protocol, Union, cast, get_args, get_origin, get_type_hints

import pydantic
import pydantic.json_schema
import pydantic_core
from pydantic.fields import FieldInfo

from kaggle_evaluation.core.serialization import CARRIED_LEAF_TYPES, ENUM_VALUE_TYPES, serialize


class SchemaViolation(Exception):
    """A caller sent a request that does not match the declared contract.

    Also what a handler raises to refuse a call its signature could not have caught, such as an id
    that is the right type and names nothing.
    """


class BudgetExceeded(Exception):
    """A caller has exhausted a budget the host allotted it.

    Lives here beside `SchemaViolation` because the two are the refusals: both mean the caller asked
    for something it wasn't allowed, and both are reported back to it. A handler enforcing a budget
    of the competition's own -- fifty searches, one guess per turn -- raises this for itself.
    """


class HandlerFailed(Exception):
    """A handler served to participant code raised. The host's bug, not the caller's.

    Distinguished from a refusal because the two are attributed to opposite parties: a refusal means
    the caller asked for something it wasn't allowed, while this means the caller asked correctly and
    the host could not answer. Carries the original exception as its `__cause__`.
    """


# Annotations the wire format carries happily and that constrain nobody. Compared by identity rather
# than hashed, since an annotation such as `Annotated[str, {'description': ...}]` is unhashable.
_UNCONSTRAINING_ANNOTATIONS = (Any, object, list, tuple, set, frozenset, dict)
# Containers whose element annotations carry the real contract, so they are followed rather than trusted.
_CONTAINER_ORIGINS = frozenset({list, tuple, set, frozenset, dict})


def check_annotation(annotation: Any, description: str, enclosing_types: frozenset[type] = frozenset()) -> None:
    """Refuse an annotation a caller could not satisfy, or that would not constrain it.

    Two failures, both the host's and both silent otherwise. `Any`, `object` and a bare `list`/`dict`
    accept whatever arrives, so the declaration promises a check that never happens. A type the wire
    format cannot carry is the opposite: no caller can ever satisfy it, so every call fails
    deserialization and the caller is blamed for a parameter it had no way to fill.

    Enums, stdlib dataclasses and `pydantic.BaseModel` are the supported ways to declare a structured
    type. Each is built by the host's own class out of the plain data the caller sent -- a member
    value for an enum, a dict of fields for the other two -- so the caller never names anything to
    import. Their fields are checked recursively, since a model with an `Any` field is the same
    fail-open one level down.

    Raises:
        ValueError describing the offending annotation and, where one exists, the alternative.
    """
    if annotation is None:
        annotation = type(None)  # `-> None` reaches inspect as the value, not the type.
    origin = get_origin(annotation)
    # A bare `typing.List` or `typing.Dict` has a container origin but no arguments to follow, so it
    # is the same unconstrained container as `list` under another name.
    if any(annotation is unconstraining for unconstraining in _UNCONSTRAINING_ANNOTATIONS) or (
        origin in _CONTAINER_ORIGINS and not get_args(annotation)
    ):
        raise ValueError(
            f'{description} is annotated {annotation}, which places no constraint on the caller. Annotate a specific type; '
            f'parameterize containers (list[str], not list).'
        )

    if origin is Annotated:
        # Field(...) constraints ride along in the metadata; only the underlying type needs checking.
        check_annotation(get_args(annotation)[0], description, enclosing_types)
    elif origin in (Union, UnionType):
        for member in get_args(annotation):
            check_annotation(member, description, enclosing_types)
    elif origin is Literal:
        return  # The args are permitted values rather than types, and pydantic compares against them.
    elif origin in _CONTAINER_ORIGINS:
        if origin is dict and get_args(annotation)[0] is not str:
            raise ValueError(f'{description} is a dict keyed by {get_args(annotation)[0]}, but the wire format only carries str keys.')
        # Ellipsis is the tail marker in tuple[X, ...] rather than a type.
        for argument in get_args(annotation):
            if argument is not Ellipsis:
                check_annotation(argument, description, enclosing_types)
    elif not isinstance(annotation, type):
        raise ValueError(f'{description} is annotated {annotation}, which is not a type the wire format can carry.')
    elif issubclass(annotation, enum.Enum):
        # Ahead of the leaf check, which an IntEnum or StrEnum would otherwise satisfy through its
        # mixin and skip. A member travels as its value, so a value the wire cannot carry would send
        # but never reconstruct -- caught here rather than at the first call involving that member.
        unsendable = sorted(member.name for member in annotation if not isinstance(member.value, ENUM_VALUE_TYPES))
        if unsendable:
            raise ValueError(
                f'{description} is the enum {annotation.__name__}, whose members {unsendable} have values the wire format cannot '
                f'carry. Enum values must be str, int, float, or bool.'
            )
    elif issubclass(annotation, pydantic.BaseModel):
        if annotation in enclosing_types:
            return  # A model that refers to itself; its fields are already being checked.
        for field_name, field in annotation.model_fields.items():
            check_annotation(field.annotation, f'{description} -> {annotation.__name__}.{field_name}', enclosing_types | {annotation})
    elif dataclasses.is_dataclass(annotation):
        if annotation in enclosing_types:
            return  # As above: a dataclass that refers to itself.
        # get_type_hints rather than field.type, which is a string under `from __future__ import
        # annotations` and would silently skip the recursion.
        try:
            hints = get_type_hints(annotation)
        except Exception as err:
            raise ValueError(f'{description} is the dataclass {annotation.__name__}, whose annotations do not resolve: {err}') from err
        for field in dataclasses.fields(annotation):
            check_annotation(hints[field.name], f'{description} -> {annotation.__name__}.{field.name}', enclosing_types | {annotation})
    elif not issubclass(annotation, CARRIED_LEAF_TYPES):
        raise ValueError(
            f'{description} is annotated {annotation.__name__}, which the wire format cannot carry, so no caller could satisfy it. '
            f'Declare it as a pydantic model, a dataclass or an enum, or use one of {[t.__name__ for t in CARRIED_LEAF_TYPES]}.'
        )


# extra='forbid' makes the schema say `additionalProperties: false`, as the signature does by refusing
# an unknown keyword. protected_namespaces=(): a parameter named `model_validate` is the host's to
# choose, and pydantic refusing it as a field name would refuse a tool that serves fine.
_TOOL_SCHEMA_CONFIG = pydantic.ConfigDict(extra='forbid', protected_namespaces=())

# What a JSON scalar decodes to. Serialization holds a declared type to exactly what arrives (see
# `serialization._match_wire_case`), so these are the only leaves an MCP call can satisfy.
_JSON_LEAF_TYPES = (str, int, float, bool, type(None))


def _json_can_satisfy(annotation: Any) -> bool:
    """Whether some JSON value an MCP client sends would deserialize into `annotation`.

    An allowlist rather than a list of what JSON lacks, since nearly every carried type lacks it: a
    model, dataclass or enum must arrive as the host's own class, rebuilt from a class name and its
    fields; bytes, a tuple, a set, a numpy scalar or a DataFrame must arrive as exactly that; and JSON
    has only objects, arrays, strings and numbers. That holds at any depth, so `list[np.int64]` is as
    unreachable as `np.int64`.

    Over-cautious for a union with a JSON-able alternative, such as `str | bytes`: describing such a
    parameter as not callable over MCP costs an agent one way of calling it, while advertising a
    member no MCP call can satisfy would cost it calls that are refused every time.
    """
    origin = get_origin(annotation)
    if origin is Annotated:
        return _json_can_satisfy(get_args(annotation)[0])
    if origin is Literal:
        # Exact types, so that an enum member, which subclasses its value's type, is not taken for one.
        return all(type(value) in _JSON_LEAF_TYPES for value in get_args(annotation))
    if origin in (list, dict, Union, UnionType):
        return all(_json_can_satisfy(argument) for argument in get_args(annotation))
    return annotation in _JSON_LEAF_TYPES


class _ToolJsonSchema(pydantic.json_schema.GenerateJsonSchema):
    """Drops a default the catalog cannot carry rather than failing to describe the tool over it.

    A default is only advice to the agent; the handler applies its own whether or not the catalog
    mentions it. `max_km: float = math.inf` would go out as `Infinity`, which is not JSON and which a
    strict parser rejects the whole catalog over, and `seed: int = 2**64` is past what the wire carries.
    """

    # pydantic already drops a default it cannot encode, such as `np.int64(3)`, but warns the host about
    # it, for a parameter that serves fine.
    ignored_warning_kinds: set[pydantic.json_schema.JsonSchemaWarningKind] = {'skipped-choice', 'non-serializable-default'}  # noqa: RUF012 -- pydantic's own instance-style annotation.

    def int_schema(self, schema: Any) -> Any:
        # The wire carries an int as a sint64, so JSON Schema's unbounded integer would offer the agent
        # 2**63 and the call would be refused on its way out. Clamped rather than replaced, since a
        # host's own `Field(ge=...)` is usually the tighter bound.
        json_schema = super().int_schema(schema)
        # An integer's exclusive bound is the inclusive one beside it, folded in so that it is clamped too.
        if 'exclusiveMinimum' in json_schema:
            json_schema['minimum'] = max(json_schema.get('minimum', -math.inf), math.floor(json_schema.pop('exclusiveMinimum')) + 1)
        if 'exclusiveMaximum' in json_schema:
            json_schema['maximum'] = min(json_schema.get('maximum', math.inf), math.ceil(json_schema.pop('exclusiveMaximum')) - 1)
        json_schema['minimum'] = max(json_schema.get('minimum', -(2**63)), -(2**63))
        json_schema['maximum'] = min(json_schema.get('maximum', 2**63 - 1), 2**63 - 1)
        return json_schema

    def default_schema(self, schema: Any) -> Any:
        json_schema = super().default_schema(schema)
        try:
            json.dumps(json_schema.get('default'), allow_nan=False)
            serialize(json_schema.get('default'))
        except (TypeError, ValueError):
            json_schema.pop('default', None)
        return json_schema


def tool_schema(func: FunctionType | MethodType, signature: inspect.Signature, hints: dict[str, Any]) -> dict[str, Any]:
    """Describe a handler the way a tool-using agent framework expects to be told about it.

    The keys are MCP's, because a `tools/list` response is the same information a host has already
    given by annotating the handler, and deriving it here keeps that from becoming a second source of
    truth an MCP shim could drift from. `signature` and `hints` are the ones `enforce_signature`
    holds the caller to, passed in so the two cannot diverge.

    A parameter no JSON value satisfies (see `_json_can_satisfy`) is described as not callable over
    MCP. Saying so beats advertising a shape that every MCP call would fail, and `self.kaggle_tools`
    still reaches the tool with the real type.

    Raises:
        ValueError if the schema cannot be described or carried, caught here at registration rather
        than at an agent's first `tools/list`, where it would fail the catalog for every tool.
    """
    parameters = signature.parameters
    unreachable = [name for name in parameters if not _json_can_satisfy(hints[name])]
    fields = {
        name: (hints[name], ... if parameter.default is inspect.Parameter.empty else parameter.default)
        for name, parameter in parameters.items()
        if name not in unreachable
    }
    with warnings.catch_warnings():
        # A parameter named `copy`, `json`, `schema` and the like shadows a BaseModel attribute, which
        # pydantic warns about but still describes correctly. The names it absorbs outright are caught below.
        warnings.filterwarnings('ignore', message='Field name .* shadows an attribute', category=UserWarning)
        try:
            arguments_model = pydantic.create_model(func.__name__, __config__=_TOOL_SCHEMA_CONFIG, **fields)  # ty: ignore[no-matching-overload]
        except pydantic_core.SchemaError as err:
            # pydantic-core cannot build a validator for some constraints, such as `Field(ge=1.5)` on an int
            # or a `max_length` past 64 bits. Neither SchemaError nor its base is a ValueError.
            raise ValueError(f'Endpoint {func.__name__} has a parameter constraint pydantic cannot enforce: {err}') from err
    input_schema = arguments_model.model_json_schema(schema_generator=_ToolJsonSchema)
    undescribed = [name for name in fields if name not in input_schema.get('properties', {})]
    if undescribed:
        # Pydantic quietly absorbs or renames some fields: `model_config` becomes configuration rather
        # than a parameter, a leading underscore makes a private attribute, and a `Field(alias=...)`
        # moves the property to a name the handler doesn't take. The handler still requires the argument
        # under its own name, so the catalog would promise a call that is refused every time -- the
        # drift deriving this from the signature is supposed to make impossible. Checked generically
        # rather than against a list of pydantic's rules, which are theirs to change.
        raise ValueError(
            f'Endpoint {func.__name__} has parameters {undescribed} that cannot be described to an agent under their own names: '
            f'pydantic reserves the name, treats a leading underscore as private, or a Field alias renames it. Rename them or drop the alias.'
        )
    for name in unreachable:
        description = f'Not callable over MCP: no JSON value satisfies {hints[name]}. Call it through `self.kaggle_tools` instead.'
        input_schema.setdefault('properties', {})[name] = {'description': description}
        if parameters[name].default is inspect.Parameter.empty:
            input_schema.setdefault('required', []).append(name)
    schema = {'name': func.__name__, 'description': inspect.getdoc(func) or '', 'inputSchema': input_schema}
    try:
        # Defaults are vetted by `_ToolJsonSchema`, but `Field(examples=...)` and `json_schema_extra` are
        # copied in as the host wrote them, `Infinity` and all.
        json.dumps(schema, allow_nan=False)
        serialize(schema)
    except (TypeError, ValueError) as err:
        raise ValueError(f'Endpoint {func.__name__} cannot be described to an agent: {err}') from err
    return schema


class ToolHandler(Protocol):
    """A handler wrapped by `enforce_signature`: callable as the original, plus the schema derived from it."""

    __name__: str
    tool_schema: dict[str, Any]

    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...


def enforce_signature(func: FunctionType | MethodType) -> ToolHandler:
    """Wrap a handler so its own signature is the whole contract, and so blame lands on the right party.

    Argument *types* are not checked here. `serialization` has already validated each one against the
    annotation of the parameter it is bound for, including the value bounds in any
    `Annotated[..., Field(...)]`, before the handler is reached. What is left of the signature is its
    shape: too many positional arguments, or a keyword the handler doesn't take. Those reach a plain
    Python call as a TypeError indistinguishable from one the handler's body raised, so they are
    caught by binding the signature first. A handler that takes no arguments rejects every argument by
    saying nothing, which is the safe direction to fail.

    Unannotated and variadic parameters are refused rather than served without validation, since
    `serialization` treats an undeclared parameter as taking whatever arrives -- precisely the
    fail-open case. `check_annotation` then rules on the annotations that are present. A return
    annotation is required but not checked: the host is the author of the response and
    `serialize` will refuse at send time anything it cannot carry, but a participant reading the
    catalog needs to know what to declare as their `response_type`, and half a signature doesn't say.

    The derived tool schema is attached to the wrapper rather than discarded, so runtime tool
    discovery has the annotations to work from without the host declaring them twice.
    """
    signature = inspect.signature(func)
    # Positional-only parameters are refused alongside variadic ones: the catalog names every
    # parameter, and an MCP call passes arguments by name, so one would fail every MCP call.
    unvalidatable = [
        parameter.name
        for parameter in signature.parameters.values()
        if parameter.annotation is inspect.Parameter.empty
        or parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD, parameter.POSITIONAL_ONLY)
    ]
    if unvalidatable:
        raise ValueError(
            f'Endpoint {func.__name__} is served to participant code, so every parameter needs a type annotation, and '
            f'*args/**kwargs and positional-only parameters are not allowed. Offending parameters: {unvalidatable}'
        )
    try:
        # Resolved rather than read off the signature, where `from __future__ import annotations`
        # leaves every annotation a string that check_annotation would report as an uncarriable type.
        hints = get_type_hints(func, include_extras=True)
    except Exception as err:
        raise ValueError(f'Endpoint {func.__name__} has annotations that do not resolve: {err}') from err
    if signature.return_annotation is inspect.Signature.empty:
        raise ValueError(f'Endpoint {func.__name__} is served to participant code, so it needs a return annotation to describe it by.')

    for parameter in signature.parameters.values():
        description = f'Endpoint {func.__name__} parameter {parameter.name!r}'
        hint = hints[parameter.name]
        check_annotation(hint, description)
        # An argument is deserialized against its annotation alone and only if it arrives, so pydantic
        # never sees a parameter's default. A FastAPI-style `x: int = Field(ge=1)` would go unchecked and
        # an omitted `x` would arrive as the FieldInfo, and `Annotated[..., Field(default=...)]` would
        # make the catalog call optional a parameter the signature requires.
        metadata = get_args(hint)[1:] if get_origin(hint) is Annotated else ()
        if isinstance(parameter.default, FieldInfo) or any(isinstance(item, FieldInfo) and not item.is_required() for item in metadata):
            raise ValueError(
                f'{description} declares its default through a pydantic Field, which the handler would never receive. Put '
                f'constraints in the annotation and the default on the parameter: `x: Annotated[int, Field(ge=1)] = 3`.'
            )

    @functools.wraps(func)
    def call_with_validation(*args: Any, **kwargs: Any) -> Any:
        try:
            signature.bind(*args, **kwargs)
        except TypeError as err:
            raise SchemaViolation(f'Call to {func.__name__} does not fit its signature: {err}. It takes {list(signature.parameters)}.') from err
        try:
            return func(*args, **kwargs)
        except (SchemaViolation, BudgetExceeded):
            # A refusal the handler issued itself, for a call the signature could not have caught:
            # an id that is a str but names nothing, a budget only the competition knows about.
            # Passed through as the caller's fault rather than swept into the host's, which is the
            # only way a host can refuse on anything but a type.
            raise
        except Exception as err:
            # The call satisfied the contract and the handler still failed, so blaming the caller for
            # it would send a host's bug to the one party that can neither see nor fix it. Marked as
            # the host's here, at the only point that knows the handler's own body was what raised.
            raise HandlerFailed(f'Endpoint {func.__name__} raised {type(err).__name__}: {err}') from err

    handler = cast(ToolHandler, call_with_validation)
    handler.tool_schema = tool_schema(func, signature, hints)
    return handler
