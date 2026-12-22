"""
Core implementation of the client module, implementing generic communication
patterns with Python in / Python out supporting many (nested) primitives +
special data science types like DataFrames or np.ndarrays, with gRPC + protobuf
as a backing implementation.
"""

import functools
import inspect
import json
import os
import pathlib
import site
import socket
import sys
import threading
import time
import typing
from concurrent import futures
from types import FunctionType, MethodType
from typing import Any

import grpc

from kaggle_evaluation.core import proto_compiler, telemetry
from kaggle_evaluation.core.contracts import BudgetExceeded, HandlerFailed, SchemaViolation, enforce_signature
from kaggle_evaluation.core.serialization import DeserializationError, deserialize, serialize

# Compile the protobuf / gRPC stubs into a temp dir on sys.path so the gateway
# and inference server can run on different docker-python image versions without
# protobuf/grpcio version-mismatch errors.
proto_compiler.ensure_compiled()

import kaggle_evaluation_pb2 as kaggle_evaluation_proto  # ty: ignore[unresolved-import]
import kaggle_evaluation_pb2_grpc as kaggle_evaluation_grpc  # ty: ignore[unresolved-import]


class GRPCDeadlineError(Exception):
    pass


class ServerDiedError(Exception):
    pass


# gRPC throws away an exception's type and hands the caller a generic UNKNOWN error carrying only
# English, so the status code carries the type instead: an agent that runs out of budget can catch
# that distinctly from a call it got wrong. `Client` reverses this on the way back in, which is why
# these two dicts have to stay inverses of each other.
#
# RESOURCE_EXHAUSTED is also what gRPC itself returns for an oversized message. That is a byte budget
# by another name, so the caller gets the same exception for it, which is what it should mean.
_REFUSAL_STATUS: dict[type[Exception], grpc.StatusCode] = {
    SchemaViolation: grpc.StatusCode.INVALID_ARGUMENT,
    BudgetExceeded: grpc.StatusCode.RESOURCE_EXHAUSTED,
    # DATA_LOSS rather than a second INVALID_ARGUMENT, both because the inverse mapping needs
    # distinct codes and because the two say different things: a schema violation is a well-formed
    # request the contract rejects, while this is an argument that never decoded into what the
    # handler declared for it.
    DeserializationError: grpc.StatusCode.DATA_LOSS,
}
_REFUSAL_FOR_STATUS = {status: refusal for refusal, status in _REFUSAL_STATUS.items()}

_MAX_ABORT_DETAIL_CHARS = 2_000


def _bounded(text: str) -> str:
    """Cap caller-controlled text on its way out of this process, to the wire or to telemetry.

    A caller decides how long that text is -- it names the endpoint, and it gets one line of
    validation error per bad argument -- while a refusal's message travels home in gRPC trailing
    metadata, which is hard-limited to 16KB. Past that the RPC fails as RESOURCE_EXHAUSTED and the
    caller is told it ran out of budget when it actually sent something malformed: the confusion the
    status codes exist to prevent. Applied here rather than where the refusal is raised, so that the
    copy the host reads out of `refusals` is whole.
    """
    return text if len(text) <= _MAX_ABORT_DETAIL_CHARS else f'{text[:_MAX_ABORT_DETAIL_CHARS]}... [truncated]'


_SERVICE_CONFIG = {
    # Service config proto: https://github.com/grpc/grpc-proto/blob/ec886024c2f7b7f597ba89d5b7d60c3f94627b17/grpc/service_config/service_config.proto#L377
    'methodConfig': [
        {
            'name': [{}],  # Applies to all methods
            # See retry policy docs: https://grpc.io/docs/guides/retry/
            'retryPolicy': {
                'maxAttempts': 5,
                'initialBackoff': '0.1s',
                'maxBackoff': '1s',
                'backoffMultiplier': 1,  # Ensure relatively rapid feedback in the event of a crash
                'retryableStatusCodes': ['UNAVAILABLE'],
            },
        }
    ]
}

NUM_FALLBACK_PORTS = 5
MAX_NUM_SERVERS = 10
PORT_SPACING = NUM_FALLBACK_PORTS + 5

# Include potential fallback ports
GRPC_PORTS = [50051] + [60053 + i * PORT_SPACING for i in range(MAX_NUM_SERVERS)]
# Ports a gateway's tool server may bind. Disjoint from GRPC_PORTS, which inference servers bind: in
# single-container local testing both live in one process, so an overlap would be a collision that
# only ever appears locally.
TOOL_SERVER_PORTS = [60200 + i * PORT_SPACING for i in range(NUM_FALLBACK_PORTS)]

# Endpoints Hearth reserves on each side of a tool connection. Prefixed so that a host's own tool
# names and a participant's own endpoint names cannot collide with them by accident. A tool server
# refuses host tools under the prefix outright, so the prefix alone marks what is plumbing.
RESERVED_ENDPOINT_PREFIX = 'kaggle_evaluation_'
TOOL_ADVERT_ENDPOINT = RESERVED_ENDPOINT_PREFIX + 'connect_tools'
TOOL_CATALOG_ENDPOINT = RESERVED_ENDPOINT_PREFIX + 'list_tools'

# Serialized request size a tool server accepts from participant code. Tool call arguments are
# ordinarily text-sized, so this is generous; a host whose tool legitimately takes bulk data should
# raise it deliberately rather than leaving the tool server uncapped.
DEFAULT_MAX_REQUEST_BYTES = 10 * 1024 * 1024
# Refusals and handler failures a tool server keeps for its host to read. Bounded because participant
# code can provoke either indefinitely, and a list that grows once per attempt is a way to exhaust the
# gateway's memory that costs the caller nothing.
_MAX_RECORDED_EVENTS = 1_000

_BASE_GRPC_CHANNEL_OPTIONS = [
    # -1 for unlimited message send size
    # https://github.com/grpc/grpc/blob/v1.64.x/include/grpc/impl/channel_arg_names.h#L39
    ('grpc.max_send_message_length', -1),
    # https://github.com/grpc/grpc/blob/master/doc/keepalive.md
    ('grpc.keepalive_time_ms', 60_000),  # Time between heartbeat pings
    ('grpc.keepalive_timeout_ms', 5_000),  # Time allowed to respond to pings
    ('grpc.http2.max_pings_without_data', 0),  # Remove another cap on pings
    ('grpc.keepalive_permit_without_calls', 1),  # Allow heartbeat pings at any time
    ('grpc.http2.min_ping_interval_without_data_ms', 1_000),
    ('grpc.service_config', json.dumps(_SERVICE_CONFIG)),
]


def _grpc_channel_options(max_receive_bytes: int | None) -> list[tuple[str, Any]]:
    """Channel options carrying a receive cap, for a server reading bytes from participant code.

    gRPC applies this cap while reading the message, so an oversized one never lands in memory. A
    Python-side byte check cannot do that: by the time it runs, the whole message is already
    buffered, and the gateway has whatever memory its accelerator tier gives it. The gateway <->
    inference server path keeps the historical unlimited setting, since competitions legitimately
    move large frames there and a guessed ceiling would break them.
    """
    return _BASE_GRPC_CHANNEL_OPTIONS + [('grpc.max_receive_message_length', -1 if max_receive_bytes is None else max_receive_bytes)]


_GRPC_CHANNEL_OPTIONS = _grpc_channel_options(None)


DEFAULT_DEADLINE_SECONDS = 60 * 60
_RETRY_SLEEP_SECONDS = 1 / len(GRPC_PORTS)
# Enforce a relatively strict server startup time so users can get feedback quickly if they're not
# configuring KaggleEvaluation correctly. We really don't want notebooks timing out after nine hours
# somebody forgot to start their inference_server. Slow steps like loading models
# can happen during the first inference call if necessary.
STARTUP_LIMIT_SECONDS = 60 * 15
# Bounds that first inference call, which the comment above invites users to load models during, and
# which endpoint_deadline_seconds is routinely far too tight for (StandardGateway defaults to five
# minutes). Unbounded, it burns the whole notebook budget without ever blaming the submission.
FIRST_CALL_LIMIT_SECONDS = 60 * 60


def _get_available_port(ports: list[int] | None = None) -> int:
    """Identify the first available port out of all GRPC_PORTS"""
    ports_to_check = ports if ports is not None else GRPC_PORTS
    for port in ports_to_check:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(('localhost', port))
            except OSError:
                continue
        return port

    raise ValueError(f'None of the expected ports {ports_to_check} are available.')


def _get_ports_to_try(port: int | None, ports: list[int] | None) -> list[int]:
    """Which ports to bind or dial, in order.

    An explicit `ports` list is exhaustive, while a lone `port` is a preference that falls back to
    the range inference servers use. A tool server binds a list of its own to stay clear of the ports
    inference servers take, and falling out of that list would produce exactly the collision the
    separate range exists to prevent.
    """
    if ports is not None:
        return ports if port is None else [port] + [p for p in ports if p != port]
    if port is None:
        return GRPC_PORTS
    preferred = [port] + [port + i for i in range(1, NUM_FALLBACK_PORTS + 1)]
    return preferred + [p for p in GRPC_PORTS if p not in set(preferred)]


### Client code


class Client:
    """
    Class which allows callers to make KaggleEvaluation requests.
    """

    def __init__(self, channel_address: str = 'localhost', port: int | None = None, ports: list[int] | None = None) -> None:
        self.channel_address = channel_address
        self.port = port
        self.ports = ports
        self.channel: grpc.Channel | None = None
        self._made_first_connection = False
        # Whether a call other than the tool advert has been answered. The first such call gets
        # FIRST_CALL_LIMIT_SECONDS because it is where models load, and the advert, which also goes
        # first, must not use that allowance up on a submission's behalf.
        self._answered_first_call = False
        self.endpoint_deadline_seconds: float = DEFAULT_DEADLINE_SECONDS
        self.stub: kaggle_evaluation_grpc.KaggleEvaluationServiceStub | None = None
        self._hostname_was_valid = False
        # Where this client's own side is serving tools, if it is, until the peer has been told. See
        # `_advertise_tools`.
        self.pending_tool_advert: tuple[str, int] | None = None

    def _send_to_stub(
        self, request: kaggle_evaluation_proto.KaggleEvaluationRequest, timeout: float
    ) -> kaggle_evaluation_proto.KaggleEvaluationResponse:
        """Send one request, reporting a timeout as GRPCDeadlineError rather than a raw gRPC error.

        Both send paths go through here: left as an _InactiveRpcError, a first call deadline would
        reach handle_server_error looking like a connection failure.
        """
        if self.stub is None:
            raise RuntimeError('Stub is not initialized')
        try:
            return self.stub.Send(request, wait_for_ready=False, timeout=timeout)
        except grpc._channel._InactiveRpcError as err:  # ty: ignore
            if 'StatusCode.DEADLINE_EXCEEDED' in str(err):
                # Both deadlines share an error type, so the message is all that distinguishes a
                # submission that blew its model loading budget from one that is merely slow.
                message = f'The inference server did not answer `{request.name}` within {timeout:g} seconds.'
                if not self._answered_first_call:
                    message += ' This was the first call, which is when models are expected to load.'
                raise GRPCDeadlineError(message)
            raise

    def _send_with_deadline(self, request: kaggle_evaluation_proto.KaggleEvaluationRequest) -> kaggle_evaluation_proto.KaggleEvaluationResponse:
        """Sends a message to the server while also:
        - Throwing an error as soon as the inference_server container has been shut down.
        - Allowing up to STARTUP_LIMIT_SECONDS for the inference_server to start listening, and
          FIRST_CALL_LIMIT_SECONDS for it to answer once it has.
        """
        # max() so a competition that deliberately set a long endpoint deadline doesn't get a shorter first call.
        timeout = self.endpoint_deadline_seconds if self._answered_first_call else max(FIRST_CALL_LIMIT_SECONDS, self.endpoint_deadline_seconds)
        if self._made_first_connection:
            return self._send_to_stub(request, timeout)

        first_call_time = time.time()
        ports_to_try = _get_ports_to_try(port=self.port, ports=self.ports)
        telemetry.detailed_event('startup_wait_begin', {'ports_to_try': len(ports_to_try)})

        # Allow time for the server to start as long as its container is running
        while time.time() - first_call_time < STARTUP_LIMIT_SECONDS:
            for port in ports_to_try:
                self.channel = grpc.insecure_channel(f'{self.channel_address}:{port}', options=_GRPC_CHANNEL_OPTIONS)
                self.stub = kaggle_evaluation_grpc.KaggleEvaluationServiceStub(self.channel)
                try:
                    # A deadline here ends the call rather than moving on to the next port: the server
                    # accepted the request, so retrying it elsewhere would run it twice.
                    response = self._send_to_stub(request, timeout)
                    self._made_first_connection = True
                    telemetry.detailed_event('connection_established', {'port': port, 'wait_seconds': time.time() - first_call_time})
                    self._hostname_was_valid = True
                    return response
                except grpc._channel._InactiveRpcError as err:  # ty: ignore
                    telemetry.detailed_event('connection_attempt_failed', {'port': port})
                    if 'StatusCode.UNAVAILABLE' not in str(err):
                        # The server answered, if only to refuse or to raise, so the connection is made.
                        # Left unset, every later call would rerun this loop and open another channel.
                        self._made_first_connection = True
                        raise
                # Confirm the inference_server container is still alive & it's worth waiting on the server.
                # If the inference_server container is no longer running or the channel address is invalid this will throw a socket.gaierror.
                try:
                    socket.gethostbyname(self.channel_address)
                    self._hostname_was_valid = True
                except socket.gaierror as err:
                    if self._hostname_was_valid:
                        raise ServerDiedError(f'The inference_server container has died after startup, causing: {err}')
                    else:
                        raise
                time.sleep(_RETRY_SLEEP_SECONDS)

        # Every path that makes the connection returns or raises from inside the loop, so reaching here means it never was.
        raise RuntimeError(f'Failed to connect to server after waiting {STARTUP_LIMIT_SECONDS} seconds')

    def serialize_request(self, name: str, /, *args, **kwargs) -> kaggle_evaluation_proto.KaggleEvaluationRequest:
        """Serialize a single request. Exists as a separate function from `send`
        to enable gateway concurrency for some competitions.
        """
        already_serialized = (len(args) == 1) and isinstance(args[0], kaggle_evaluation_proto.KaggleEvaluationRequest)
        if already_serialized:
            return args[0]  # args is a tuple of length 1 containing the request
        return kaggle_evaluation_proto.KaggleEvaluationRequest(
            name=name, args=map(serialize, args), kwargs={key: serialize(value) for key, value in kwargs.items()}
        )

    def send(self, name: str, /, *args, response_type: Any = Any, **kwargs) -> Any:
        """Sends a single KaggleEvaluation request.

        Args:
            name: The endpoint name for the request.
            *args: Variable-length/type arguments to be supplied on the request.
            response_type: The type this caller expects back. The response is validated against it,
                which is what rebuilds a data model the far side sent. Nothing the responder says
                influences the choice; see serialization.deserialize.
            **kwargs: Key-value arguments to be supplied on the request.

        Returns:
            The response, of `response_type` if one was given, otherwise of one of several
            allow-listed data types.
        """
        if self.pending_tool_advert is not None:
            self._advertise_tools()
        with telemetry.sampled_span('Client.send', {'rpc.method': name, 'rpc.system': 'grpc'}) as s:
            request = self.serialize_request(name, *args, **kwargs)
            if s is not None:
                s.set_attribute('request.size_bytes', request.ByteSize())
            telemetry.log_payload('relay.request', {'method': name, 'args': args, 'kwargs': kwargs}, category=telemetry.PayloadLogging.ALL)
            response = self._send_with_deadline(request)
            self._answered_first_call = True
            if s is not None:
                s.set_attribute('response.size_bytes', response.payload.ByteSize())
            result = deserialize(response.payload, response_type)
            telemetry.log_payload('relay.response', {'method': name, 'result': result}, category=telemetry.PayloadLogging.RESPONSES)
            return result

    def _advertise_tools(self) -> None:
        """Tell the peer where the host's tool server is, ahead of the first request it could need it for.

        The submission container has a DNS alias in a rerun and the gateway container has one too, but
        Hearth cannot depend on either being resolvable in every environment it runs in -- local
        single-container testing has neither. So the gateway hands out its own address over the
        connection it already owns rather than the peer having to know it in advance. This rides on
        the first outbound call because that call is also what waits out the peer's startup, and
        container startup order is not something a rerun guarantees. It bypasses `send` so that the
        call it rides along with still counts as the first, with the first call's deadline.
        """
        address, port = self.pending_tool_advert  # ty: ignore[not-iterable]
        self.pending_tool_advert = None  # Cleared first: a retry loop here would never terminate.
        try:
            self._send_with_deadline(self.serialize_request(TOOL_ADVERT_ENDPOINT, address, port))
        except Exception as err:
            # Matched on the wording `_serve` gives an unregistered endpoint, which is therefore frozen:
            # the peer that writes this message runs the participant's own copy of this package, which
            # may be months older than the gateway's, so a status code added here would not reach back
            # in time and a rewording there would strand every submission built before it.
            if f'No listener for {TOOL_ADVERT_ENDPOINT}' not in str(err):
                raise
            # A peer built from something other than the Hearth templates, such as a bare opponent
            # agent in a local game, simply has no tools handle. Nothing here can use one either way,
            # and a peer that does reach for `self.kaggle_tools` will find it None and say so.

    def close(self) -> None:
        if self.channel is not None:
            self.channel.close()


class ToolClient:
    """The handle participant code calls a host's tools through.

    Attribute access becomes a relay call, so agent code reads as ordinary Python and never has to
    know that a container boundary or a serialization format exists:

        hits = self.kaggle_tools.search_corpus('bird flu', limit=5)

    A tool's return value arrives as whatever the wire carries unless the caller says what it expects,
    exactly as elsewhere in the relay: pass `response_type=SearchHit` to get the host's own class back
    rather than the fields it was sent as.

    A call the host refuses raises `SchemaViolation` if the arguments were outside the tool's
    signature, `BudgetExceeded` if the host's own handler rationed it or the request was too large,
    and `DeserializationError` if an argument was not what the tool declared. All three are ordinary exceptions an agent may catch
    and work around; none ends the run by itself.

    A tool sharing a name with a method defined here would be shadowed by it, so `list_tools`,
    `mcp_stdio_config` and `close` are reserved, and `response_type` is taken as a keyword by the
    handle itself, so no tool may have a parameter of that name. Serving either is refused when the
    server is built.
    """

    def __init__(self, channel_address: str, port: int) -> None:
        # Its own channel rather than a Client, whose startup wait and first-call allowance exist for an
        # inference server that may still be booting and loading models. The tool server was listening
        # before the advert went out, so a call that cannot connect means the gateway is gone, and
        # waiting on it would only delay saying so. Pinned to the one port the gateway advertised: probing
        # onward would find the submission's *own* server, which answers, and then hold the call open
        # against a worker already busy serving the gateway.
        self._address = (channel_address, port)
        self._channel = grpc.insecure_channel(f'{channel_address}:{port}', options=_GRPC_CHANNEL_OPTIONS)
        self._stub = kaggle_evaluation_grpc.KaggleEvaluationServiceStub(self._channel)

    def list_tools(self) -> list[dict[str, Any]]:
        """Describe every tool the host serves, in MCP's `tools/list` shape."""
        return self._call(TOOL_CATALOG_ENDPOINT)

    def mcp_stdio_config(self) -> dict[str, Any]:
        """How an agent framework should launch these tools as an MCP server over stdio.

        The keys are the ones every MCP client takes for a stdio server, so an agent hands this
        straight to whichever framework it uses rather than learning a second API:

            server = StdioServerParameters(**self.kaggle_tools.mcp_stdio_config())

        The child opens its own connection to the same tool server, where the contract is enforced,
        so reaching a tool this way costs what calling it directly does.

        The environment is the agent's own, plus a PYTHONPATH entry if `kaggle_evaluation` came from
        somewhere the subprocess would not look: a submission may be importing it from a directory
        Kaggle placed on its `sys.path`, and a subprocess inherits the interpreter but not that. Only
        then, because a PYTHONPATH entry lands ahead of the stdlib, and site-packages there -- the
        user's included, after a `pip install --user` -- would let any installed backport shadow the
        real module.
        """
        package_parent = str(pathlib.Path(__file__).resolve().parents[2])
        env = dict(os.environ)
        inherited = os.environ.get('PYTHONPATH')
        # Filtered, since realpath would read an empty entry as the working directory.
        already_searched = filter(None, [*site.getsitepackages(), site.getusersitepackages(), *(inherited or '').split(os.pathsep)])
        if package_parent not in map(os.path.realpath, already_searched):
            env['PYTHONPATH'] = os.pathsep.join([package_parent, inherited]) if inherited else package_parent
        return {
            'command': sys.executable,
            'args': ['-m', 'kaggle_evaluation.core.mcp_shim', self._address[0], str(self._address[1])],
            'env': env,
        }

    def __getattr__(self, name: str) -> Any:
        if name.startswith('_'):
            # Dunder and private lookups are Python's, not the host's, and forwarding them would turn
            # every failed attribute probe into a round trip.
            raise AttributeError(name)
        return functools.partial(self._call, name)

    def _call(self, tool_name: str, /, *args: Any, response_type: Any = Any, **kwargs: Any) -> Any:
        # Positional-only, as is `Client.send`'s, so that a tool with a parameter called `name` can be called by keyword.
        request = kaggle_evaluation_proto.KaggleEvaluationRequest(
            name=tool_name, args=map(serialize, args), kwargs={key: serialize(value) for key, value in kwargs.items()}
        )
        try:
            # No deadline of its own: the gateway already times the `predict` an agent's tool calls serve,
            # and a second clock here could only report the same overrun less accurately.
            response = self._stub.Send(request, wait_for_ready=False)
        except grpc._channel._InactiveRpcError as err:  # ty: ignore
            # A refusal the host issued deliberately arrives as a status code standing in for an
            # exception type. Anything else is a real gRPC failure -- the connection dropped, the
            # server died -- for which the gRPC error is already the honest description. Translated
            # here rather than in Client, which the gateway also uses: an inference server never
            # issues a refusal, and a status code that merely looks like one is not the submission
            # turning down a tool call.
            refusal = _REFUSAL_FOR_STATUS.get(err.code())
            if refusal is None:
                raise
            raise refusal(err.details()) from err
        return deserialize(response.payload, response_type)

    def close(self) -> None:
        self._channel.close()


### Server code


def _get_endpoint_name(func: FunctionType | MethodType) -> str:
    """Get the endpoint name for a function or method.

    For functions, returns the function name.
    For bound methods, returns 'ClassName.method_name' to ensure uniqueness.
    """
    if isinstance(func, MethodType):
        class_name = type(func.__self__).__name__
        return f'{class_name}.{func.__name__}'
    return func.__name__


def _declared_parameter_types(func: FunctionType | MethodType) -> dict[str | int, Any]:
    """The types an endpoint declares for its parameters, keyed by name and, where one can arrive
    positionally, by position too: a request carries `args` unnamed and `kwargs` named, so the same
    parameter has to be findable either way.

    This is the receiving side of the relay's type contract: an argument is validated against
    whatever the handler's annotation says it should be, and an unannotated parameter takes whatever
    arrives, so long as it isn't a model or an enum -- those only arrive if something declared them.
    *args and **kwargs parameters are unannotatable in this sense and so are absent from the mapping.

    An annotation that doesn't resolve leaves its own parameter untyped rather than failing the
    endpoint: `if TYPE_CHECKING: import polars as pl` with `batch: pl.DataFrame` is ordinary Python.
    Resolved one at a time because `typing.get_type_hints` is all or nothing, and an unresolvable
    *return* type -- which never crosses the wire -- would otherwise cost every parameter its type,
    leaving rebuildable objects nowhere to land and refused as though the sender were at fault.
    """
    hints = {}
    for name, annotation in getattr(func, '__annotations__', {}).items():
        # get_type_hints needs something to read a namespace from; a stub in the handler's module
        # resolves the annotation exactly as the handler's own module would.
        stub = type('_Stub', (), {'__annotations__': {name: annotation}, '__module__': func.__module__})
        try:
            # include_extras because `Annotated[int, Field(ge=1, le=8)]` is how a handler states a bound
            # on a value rather than just its type, and get_type_hints drops that metadata by default --
            # leaving `deserialize` a bare `int` to enforce, which is to say no bound at all.
            hints |= typing.get_type_hints(stub, include_extras=True)
        # Skipped rather than raised on: a TYPE_CHECKING-guarded annotation is unresolvable at runtime
        # by design, and this runs at registration, so raising would cost the whole endpoint over one
        # parameter. Safe because untyped fails closed -- such a position refuses a model or an enum
        # rather than rebuilding one, so this can deny a legitimate payload but never admit a class
        # the receiver never declared.
        except Exception:  # noqa: BLE001, S112
            continue

    declared: dict[str | int, Any] = {}
    # `enumerate`'s index is the position an argument arrives at, since every kind that can be passed
    # positionally comes before the ones that can't. Counting only the positional parameters would
    # drift at `*args`, giving the keyword-only parameters after it positions its own arguments hold.
    for position, (name, parameter) in enumerate(inspect.signature(func).parameters.items()):
        if name not in hints or parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        declared[name] = hints[name]
        if parameter.kind is not parameter.KEYWORD_ONLY:
            declared[position] = hints[name]
    return declared


class KaggleEvaluationServiceServicer(kaggle_evaluation_grpc.KaggleEvaluationServiceServicer):
    """
    Class which allows serving responses to KaggleEvaluation requests. The inference_server will run this service to listen for and respond
    to requests from the Gateway. The Gateway may also listen for requests from the inference_server in some cases.
    """

    def __init__(self, listeners: tuple[FunctionType | MethodType, ...], serves_participant_code: bool = False) -> None:
        self.serves_participant_code = serves_participant_code
        self.listeners_map = {}
        # Resolved once here rather than per request: typing.get_type_hints re-evaluates every
        # annotation, which is far more expensive than the validation it feeds.
        self.declared_types: dict[str, dict[str | int, Any]] = {}
        for func in listeners:
            qualified_name = _get_endpoint_name(func)
            simple_name = func.__name__
            declared = _declared_parameter_types(func)
            if serves_participant_code:
                if hasattr(ToolClient, simple_name):
                    # An agent reaches a tool as `kaggle_tools.<name>`, which finds ToolClient's own method
                    # first and never dials the host at all. Nothing fails: the agent gets the handle's
                    # `close` in place of the host's tool, while the catalog still advertises the tool.
                    # Refused here, where the host can rename it, rather than at whatever the agent
                    # does with the wrong return value.
                    raise ValueError(
                        f'Endpoint {simple_name} cannot be served to participant code: ToolClient defines a method of that name, which '
                        f'would shadow the tool. Rename it.'
                    )
                if simple_name.startswith('_'):
                    # ToolClient answers every underscored lookup itself rather than forwarding it, so the
                    # catalog would list a tool no agent could call.
                    raise ValueError(
                        f'Endpoint {simple_name} cannot be served to participant code: ToolClient does not forward names starting '
                        f'with an underscore. Rename it.'
                    )
                if simple_name.startswith(RESERVED_ENDPOINT_PREFIX):
                    # Overwritten by the catalog endpoint below, or by whatever Hearth reserves next, while
                    # the catalog went on advertising it.
                    raise ValueError(
                        f'Endpoint {simple_name} cannot be served to participant code: the {RESERVED_ENDPOINT_PREFIX!r} prefix is '
                        f'reserved for Hearth. Rename it.'
                    )
                if 'response_type' in inspect.signature(func).parameters:
                    # `kaggle_tools.<name>(response_type=...)` is how an agent says what it expects back, so the
                    # argument never reaches the host, which would then refuse the call as missing it and
                    # blame the agent for the collision.
                    raise ValueError(
                        f'Endpoint {simple_name} cannot be served to participant code: ToolClient takes `response_type` for '
                        f'itself, so that parameter would never arrive. Rename it.'
                    )
                # Wrapped once, before either name is registered, so both reach the same wrapper. This
                # is what holds a caller to the handler's signature and tells its refusals apart from
                # its bugs; it also derives the tool schema the catalog below serves.
                func = enforce_signature(func)
            # Register under the qualified name (ClassName.method_name for methods)
            self.listeners_map[qualified_name] = func
            # Also register under the simple name so gateways can call without knowing the class or whether the callable is a method or function.
            if simple_name != qualified_name:
                if simple_name in self.listeners_map:
                    raise ValueError(f"Endpoint '{simple_name}' is already registered. Cannot register {qualified_name} under the same simple name.")
                self.listeners_map[simple_name] = func
            self.declared_types[qualified_name] = self.declared_types[simple_name] = declared

        if serves_participant_code:
            # An agent's framework expects to be able to ask what it may call. The answer is derived
            # from the same annotations that enforce the contract, so it cannot drift from what this
            # server actually accepts. Wrapped like any tool, since participant code calls it too: unwrapped,
            # a call with a stray argument would raise a TypeError outside the handler and be blamed on
            # the host, ending the run.
            self.listeners_map[TOOL_CATALOG_ENDPOINT] = enforce_signature(self.kaggle_evaluation_list_tools)
            self.declared_types[TOOL_CATALOG_ENDPOINT] = {}

        # The first _MAX_RECORDED_EVENTS requests this server turned away, in order. The caller learns
        # of a refusal by having its call fail, but the host running the server would otherwise never
        # hear about it, and "the agent burned its whole budget on malformed calls" is a fact about
        # the run worth scoring on.
        self.refusals: list[SchemaViolation | BudgetExceeded | DeserializationError] = []
        # Calls that satisfied the contract and broke the host's own handler. Recorded separately
        # because they are the host's bug rather than the caller's, and a run that hit one was scored
        # without a tool it promised. Nothing else would surface them: the handler runs on this
        # server's thread, and the only party that sees the failed call is the participant code.
        self.failures: list[HandlerFailed] = []

    def kaggle_evaluation_list_tools(self) -> list[dict[str, Any]]:
        """Describe every tool this server serves, in MCP's `tools/list` shape."""
        described = {}
        for handler in self.listeners_map.values():
            schema = handler.tool_schema
            # Hearth's own plumbing is not one of the host's tools, and an agent offered it would try to use it.
            if not schema['name'].startswith(RESERVED_ENDPOINT_PREFIX):
                described[schema['name']] = schema  # A bound method is registered twice; describe it once.
        return list(described.values())

    def Send(
        self, request: kaggle_evaluation_proto.KaggleEvaluationRequest, context: grpc.ServicerContext
    ) -> kaggle_evaluation_proto.KaggleEvaluationResponse:
        """Handler for gRPC requests that deserializes arguments, calls a user-registered function for handling the
        requested endpoint, then serializes and returns the response.

        Each argument is deserialized against the type the handler declares for that parameter, so
        a handler annotated `predict(self, batch: Batch)` receives a Batch rather than the dict it
        arrived as. The annotation is the only thing that decides; the request has no say.

        Args:
            request: The KaggleEvaluationRequest protobuf message.
            context: gRPC context, used to give a refusal a status code the caller can match on.

        Returns:
            The KaggleEvaluationResponse protobuf message.

        Raises:
            NotImplementedError if the caller has not registered a handler for the requested endpoint.
            SchemaViolation if participant code's request names no tool or does not fit the endpoint's signature.
            BudgetExceeded if the handler rationed participant code and it asked anyway.
            DeserializationError if an argument did not decode into what its parameter declared.
            HandlerFailed if the request satisfied the contract and the handler serving it, or host code
                rebuilding its arguments or serializing its result, raised.
        """
        try:
            return self._serve(request)
        except (SchemaViolation, BudgetExceeded, DeserializationError) as err:
            if not self.serves_participant_code:
                # A DeserializationError is the only one of the three the gateway <-> inference server
                # path can raise, and there it means a bug on our side or a version skew between the
                # containers. Reporting that as the caller's refusal would have a gateway blame the
                # submission for Kaggle's problem, so it is left to propagate as itself.
                raise
            if len(self.refusals) < _MAX_RECORDED_EVENTS:
                self.refusals.append(err)
            telemetry.detailed_event('relay.request_refused', {'endpoint': _bounded(request.name), 'reason': _bounded(str(err))})
            # abort() ends the RPC by raising, so the re-raise below is unreachable over the wire. It
            # is what a caller holding the servicer directly gets instead of a status code, which is
            # every caller that hasn't got a real gRPC context to abort with.
            context.abort(_REFUSAL_STATUS[type(err)], _bounded(str(err)))
            raise
        except HandlerFailed as err:
            if len(self.failures) < _MAX_RECORDED_EVENTS:
                self.failures.append(err)
            telemetry.detailed_event('relay.handler_failed', {'endpoint': _bounded(request.name), 'reason': _bounded(str(err))})
            # The caller is told only that the host broke, never how: a handler's exception message is
            # written against private data and can quote it. The host has the whole exception above.
            context.abort(grpc.StatusCode.INTERNAL, f"{_bounded(request.name)} failed inside the server. This is not the caller's fault.")
            raise

    def _serve(self, request: kaggle_evaluation_proto.KaggleEvaluationRequest) -> kaggle_evaluation_proto.KaggleEvaluationResponse:
        """Deserialize one request against its handler's annotations, run it, and serialize the result."""
        if request.name not in self.listeners_map:
            if self.serves_participant_code:
                # Probably the commonest mistake an agent makes, so it gets a refusal it can catch and the
                # names it could have used. Unbounded so the host's copy is whole; `Send` bounds the wire's.
                tool_names = sorted(name for name in self.listeners_map if '.' not in name and not name.startswith(RESERVED_ENDPOINT_PREFIX))
                raise SchemaViolation(f'No tool named {request.name}. Tools: {tool_names}')
            # Wording matched by `Client._advertise_tools` across package versions; see the comment there.
            raise NotImplementedError(f'No listener for {_bounded(request.name)} was registered.')

        declared = self.declared_types[request.name]
        response_function = self.listeners_map[request.name]
        try:
            args = [deserialize(payload, declared.get(i, Any)) for i, payload in enumerate(request.args)]
            kwargs = {key: deserialize(value, declared.get(key, Any)) for key, value in request.kwargs.items()}
            response_payload = serialize(response_function(*args, **kwargs))
        except (SchemaViolation, BudgetExceeded, DeserializationError, HandlerFailed):
            raise
        except Exception as err:
            if not self.serves_participant_code:
                raise
            # Host code runs on either side of the handler too: a dataclass's __post_init__ or a model's
            # validator while arguments are rebuilt, and serialize on a result the wire cannot carry.
            # Whatever those raise is the host's bug just as the handler's own would be, and its
            # message can quote private data, so it is blamed and kept from the agent the same way.
            raise HandlerFailed(f'Serving {_bounded(request.name)} raised {type(err).__name__} outside the handler: {err}') from err
        return kaggle_evaluation_proto.KaggleEvaluationResponse(payload=response_payload)


class _Server:
    """Thin wrapper around grpc.Server that fixes a port-leak bug.

    grpc.Server.add_insecure_port() binds the port at the OS level immediately,
    but stop() only releases it if start() was called first. A server that is
    bound but never started will hold the port for the lifetime of the process,
    and worse, the port will accept TCP connections but never complete the gRPC
    handshake, causing clients to hang for ~20 s per attempt instead of failing
    fast. This wrapper ensures stop() always releases the port.
    """

    def __init__(self, server: grpc.Server, servicer: KaggleEvaluationServiceServicer) -> None:
        self._server = server
        # Kept so whoever started the server can read what it refused; grpc.Server itself offers no
        # way back to the servicer it was handed.
        self.servicer = servicer
        self._started = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._server, name)

    def start(self) -> None:
        self._started = True
        self._server.start()

    def stop(self, grace: float | None) -> threading.Event:
        if not self._started:
            self._server.start()
        return self._server.stop(grace)


def define_server(
    *endpoint_listeners: FunctionType | MethodType,
    port: int | None = None,
    ports: list[int] | None = None,
    serves_participant_code: bool = False,
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
) -> tuple[_Server, int]:
    """Registers the endpoints that the container is able to respond to, then starts a server which listens for
    those endpoints. The endpoints that need to be implemented will depend on the specific competition.

    Args:
        endpoint_listeners: Tuple of functions or bound methods that define how requests to the endpoint of the
            function/method name should be handled.
        port: Optional specific port to bind to. If None, finds an available port.
        ports: Optional list of ports to try binding to. Used if port is None.
        serves_participant_code: Pass True when the caller is an agent rather than the gateway. Every
            endpoint is then held to its own signature, a catalog endpoint describing them is added,
            and a refusal reaches the caller as the exception type it was rather than a generic gRPC
            error. Leaving it False leaves the signatures unenforced.
        max_request_bytes: Largest request accepted from participant code, refused by gRPC while the
            message is being read rather than after it is buffered. Ignored unless
            `serves_participant_code`: the gateway <-> inference server path is deliberately uncapped.

    Returns:
        A tuple of (gRPC server object, port number). Server should be stopped at exit time.

    Raises:
        ValueError if parameter values are invalid.
    """
    if not endpoint_listeners:
        raise ValueError('Must pass at least one endpoint listener, e.g. `predict`')
    for func in endpoint_listeners:
        if not isinstance(func, (FunctionType, MethodType)):
            # ValueError is the documented, user-facing contract for every bad argument to define_server.
            raise ValueError(f'Endpoint listeners must be functions or bound methods, got {type(func)}')  # noqa: TRY004
        if func.__name__ == '<lambda>':
            raise ValueError('Endpoint listeners must be named (lambdas are not allowed)')

    servicer = KaggleEvaluationServiceServicer(endpoint_listeners, serves_participant_code=serves_participant_code)
    options = _grpc_channel_options(max_request_bytes if serves_participant_code else None)
    server = _Server(grpc.server(futures.ThreadPoolExecutor(max_workers=1), options=options), servicer)
    kaggle_evaluation_grpc.add_KaggleEvaluationServiceServicer_to_server(servicer, server._server)
    ports_to_try = _get_ports_to_try(port=port, ports=ports)
    grpc_port = _get_available_port(ports_to_try)
    server.add_insecure_port(f'[::]:{grpc_port}')
    return server, grpc_port
