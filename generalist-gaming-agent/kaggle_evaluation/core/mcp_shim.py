"""Speaks MCP on the agent's behalf, so a framework that only knows MCP can call the host's tools.

An agent framework in the submission container expects to launch a tool server as a subprocess and
talk JSON-RPC to it over stdin and stdout. That is all this module is. A `tools/call` becomes one
relay call on a `ToolClient`, and a `tools/list` returns the catalog the host's annotations already
produced, so MCP is a presentation layer over the brokered tools rather than a second description of
them.

Nothing here is part of the trust boundary. The shim runs inside the container that already executes
participant code, reaching the same guarded endpoints that code could dial itself; the contract is
enforced on the host's side of the wire either way.

Written against the JSON-RPC wire rather than the `mcp` package because Hearth adds no dependency the
Kaggle image does not already ship, and the handful of methods an agent framework needs is short.
"""

import functools
import io
import json
import math
import os
import sys
from typing import IO, Any

import kaggle_evaluation
from kaggle_evaluation.core.contracts import BudgetExceeded, SchemaViolation
from kaggle_evaluation.core.relay import ToolClient
from kaggle_evaluation.core.serialization import DeserializationError

# The MCP revisions the shim serves, newest first. A client asking for any other is offered the
# newest, as MCP's version negotiation requires, and decides for itself whether to go on. 2025-03-26
# is the one revision with JSON-RPC batches, which the shim refuses, but it is still what many clients
# ask for, and they never send one.
_PROTOCOL_VERSIONS = ('2025-06-18', '2025-03-26', '2024-11-05')

_PARSE_ERROR = -32700
_INVALID_REQUEST = -32600
_METHOD_NOT_FOUND = -32601
_INVALID_PARAMS = -32602
_INTERNAL_ERROR = -32603


class _InvalidParams(Exception):
    """A request whose params MCP's own schema rules out, which is the framework's error rather than the model's."""


class _MethodNotFound(Exception):
    """A request for a method the shim does not serve.

    Its own class rather than a LookupError, which a `KeyError` from inside a method it does serve
    would also be, reported as a method that doesn't exist.
    """


def _content(text: str, *, is_error: bool = False) -> dict[str, Any]:
    return {'content': [{'type': 'text', 'text': text}], 'isError': is_error}


@functools.cache
def _catalog(tools: ToolClient) -> list[dict[str, Any]]:
    """The host's tools, fetched once rather than ahead of every `tools/call`: they are fixed once the host serves them."""
    return tools.list_tools()


def _as_declared(value: Any, schema: Any) -> Any:
    """Return `value` with every integral float turned into an int wherever `schema` wants an integer.

    JSON Schema counts 3.0 as an integer, and some clients send one: a path through protobuf's Struct
    carries every number as a double. Serialization holds an `int` parameter to an int, so without
    this the model is refused a call its schema told it was valid, in terms it cannot act on. Done here
    rather than in serialization because it is a fact about JSON, and `self.kaggle_tools` stays strict.

    The converse for the same reason: an int past the wire's 64 bits becomes a float wherever a float
    is accepted. The host would convert a narrower one itself, but this one would be refused on its
    way out, though the schema offered it.
    """
    if not isinstance(schema, dict):
        return value
    branches = schema.get('anyOf', [schema])
    types = {branch.get('type') for branch in branches}
    if isinstance(value, float):
        return int(value) if value.is_integer() and 'integer' in types and 'number' not in types else value
    if isinstance(value, int) and not isinstance(value, bool):
        return float(value) if 'number' in types and not -(2**63) <= value < 2**63 else value
    if isinstance(value, list):
        items = next((branch.get('items') for branch in branches if branch.get('type') == 'array'), None)
        return [_as_declared(item, items) for item in value]
    if isinstance(value, dict):
        shape = next((branch for branch in branches if branch.get('type') == 'object'), {})
        properties, extra = shape.get('properties', {}), shape.get('additionalProperties')
        return {key: _as_declared(item, properties.get(key, extra)) for key, item in value.items()}
    return value


def _call_tool(params: dict[str, Any], tools: ToolClient) -> dict[str, Any]:
    """Make one tool call and describe the outcome the way MCP describes a tool result.

    A refusal comes back as an errored result rather than a JSON-RPC error, because MCP draws the same
    line Hearth does: a protocol error is the framework's to handle, while a tool that says no is the
    model's to read and work around. Every refusal is the second kind -- wrong arguments, an argument
    that didn't decode, a budget the host rationed -- and an agent that never sees one cannot back
    off from it.

    Raises:
        _InvalidParams if `name` is not a string or `arguments` not an object, which MCP requires.
    """
    # A missing name is as malformed as a numeric one; `or {}` would have passed `[]` off as no arguments.
    name = params.get('name')
    arguments = {} if params.get('arguments') is None else params['arguments']
    if not isinstance(name, str) or not isinstance(arguments, dict):
        raise _InvalidParams(f'Expected a string name and object arguments, got {type(name).__name__} and {type(arguments).__name__}.')
    if name.startswith('_') or hasattr(type(tools), name):
        # `close` and `list_tools` are the handle's own methods and shadow any host tool of the same
        # name, so forwarding a call by name would let a framework close the agent's own connection.
        return _content(f'No tool named {name!r}.', is_error=True)
    if 'response_type' in arguments:
        # The handle would take it as the type to decode the result into, and no tool may declare it,
        # so it is an argument the model invented. Refused in the host's terms rather than whatever
        # decoding against a string would raise.
        return _content(f'SchemaViolation: no tool takes an argument named response_type; {name!r} was not called.', is_error=True)

    try:
        # An unknown name finds no schema, and the host refuses the call in its own terms.
        schema = next((tool['inputSchema'] for tool in _catalog(tools) if tool['name'] == name), {})
        result = getattr(tools, name)(**_as_declared(arguments, schema))
        # A tool may legitimately return a DataFrame, which MCP has no content type for; `default` renders
        # whatever JSON cannot as its repr rather than failing the call over the presentation. Inside the
        # try because a result `default` cannot rescue, such as a dict with non-string keys, is still a
        # failed call the model should read, not a protocol error.
        return _content(result if isinstance(result, str) else json.dumps(result, default=repr))
    except (SchemaViolation, BudgetExceeded, DeserializationError) as refusal:
        return _content(f'{type(refusal).__name__}: {refusal}', is_error=True)
    except Exception as err:  # noqa: BLE001 -- a tool the host broke is still the agent's to survive.
        return _content(f'{type(err).__name__}: {err}', is_error=True)


def _dispatch(method: str, params: dict[str, Any], tools: ToolClient) -> dict[str, Any]:
    """Answer one MCP method.

    Raises:
        _MethodNotFound if the method is not one this shim serves.
    """
    match method:
        case 'initialize':
            requested = params.get('protocolVersion')
            return {
                'protocolVersion': requested if requested in _PROTOCOL_VERSIONS else _PROTOCOL_VERSIONS[0],
                'capabilities': {'tools': {}},
                'serverInfo': {'name': 'kaggle-evaluation', 'version': kaggle_evaluation.__version__},
            }
        case 'ping':
            return {}
        case 'tools/list':
            return {'tools': _catalog(tools)}
        case 'tools/call':
            return _call_tool(params, tools)
        case _:
            raise _MethodNotFound(method)


def _finite_float(token: str) -> float:
    number = float(token)
    if not math.isfinite(number):
        raise ValueError(f'{token} is not a finite number.')
    return number


def respond(line: str, tools: ToolClient) -> dict[str, Any] | None:
    """Map one line of JSON-RPC to the reply it deserves, or None if it deserves none."""
    try:
        # Python's parser takes NaN and Infinity, which are not JSON, and reads 1e400 as infinity;
        # accepted, an `"id": NaN` would be echoed into a reply no strict client can parse, and a
        # non-finite argument would reach a tool the catalog never offered it to.
        message = json.loads(line, parse_float=_finite_float, parse_constant=_finite_float)
    except (ValueError, RecursionError) as err:
        # Not just JSONDecodeError: an integer past Python's digit limit is a bare ValueError, and
        # RecursionError is how the parser reports nesting deeper than the interpreter's stack.
        # Uncaught, either would end `serve_stdio` over one line.
        return {'jsonrpc': '2.0', 'id': None, 'error': {'code': _PARSE_ERROR, 'message': f'{type(err).__name__}: {err}'}}
    if not isinstance(message, dict):
        # Valid JSON that isn't a request object: a JSON-RPC batch, which is an array and which MCP
        # dropped in 2025-06-18, or a bare scalar. Reported rather than left to reach `.get`, where an
        # AttributeError would escape `serve_stdio` and take the agent's tools down with the shim.
        return {
            'jsonrpc': '2.0',
            'id': None,
            'error': {'code': _INVALID_REQUEST, 'message': f'Expected a JSON-RPC object, got {type(message).__name__}.'},
        }

    if 'id' not in message:
        # A notification, such as `notifications/initialized`, which JSON-RPC forbids answering. None of
        # MCP's needs anything from the shim, and acting on one anyway would be worse than useless: a
        # `tools/call` sent without an id would run the tool, spend the agent's budget and record any
        # refusal against it, all with no reply to tell the model so. An explicit `"id": null` is a
        # request, if a malformed one, and its client is waiting on a reply.
        return None

    method = message.get('method', '')
    # As with `arguments` in `_call_tool`, `or {}` would pass a falsy `[]`, `''` or `0` off as no params.
    params = {} if message.get('params') is None else message['params']
    error, result = None, None
    try:
        if not isinstance(params, dict):
            # By-position params are JSON-RPC but not MCP, whose every method names its parameters.
            raise _InvalidParams(f'Expected params to be an object, got {type(params).__name__}.')
        result = _dispatch(method, params, tools)
    except _InvalidParams as err:
        error = {'code': _INVALID_PARAMS, 'message': str(err)}
    except _MethodNotFound:
        error = {'code': _METHOD_NOT_FOUND, 'message': f'Unknown method {method!r}'}
    except Exception as err:  # noqa: BLE001 -- the shim reports its own failures rather than dying on them.
        error = {'code': _INTERNAL_ERROR, 'message': f'{type(err).__name__}: {err}'}
    return {'jsonrpc': '2.0', 'id': message['id'], **({'error': error} if error else {'result': result})}


def serve_stdio(tools: ToolClient, stdin: IO[str] = sys.stdin, stdout: IO[str] = sys.stdout) -> None:
    """Answer MCP requests on `stdin` until it closes, writing each reply to `stdout`.

    Nothing else may write to `stdout` for the life of the process: the transport is one JSON message
    per line, and a stray print is a parse error at the other end.
    """
    for line in stdin:
        if not line.strip():
            continue
        reply = respond(line, tools)
        if reply is not None:
            stdout.write(json.dumps(reply) + '\n')
            stdout.flush()


def main(argv: list[str]) -> None:
    address, port = argv[0], int(argv[1])
    tools = ToolClient(address, port=port)
    # The transport gets a descriptor of its own, and descriptor 1 is pointed at stderr, so a stray
    # print, native extension or subprocess writing to stdout is only noise in the client's logs rather
    # than bytes landing mid-message. Both directions are UTF-8, as MCP's stdio transport is whatever
    # the locale says; decoding by the locale would end the shim at the first non-ASCII character a
    # client sent under a C or Latin-1 locale.
    transport = open(os.dup(sys.stdout.fileno()), 'w', encoding='utf-8')  # noqa: SIM115 -- open for the life of the process.
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    try:
        serve_stdio(tools, stdin=io.TextIOWrapper(sys.stdin.buffer, encoding='utf-8'), stdout=transport)
    finally:
        tools.close()


if __name__ == '__main__':
    main(sys.argv[1:])
