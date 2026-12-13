"""JSON subprocess client. No NumPy, Torch, SurgVLP or Qwen imports in parent."""
import json
import os
import selectors
import subprocess
import time
from dataclasses import asdict

from .agent_tools import SCHEMA, keys, number, retrieval_args, validate_result

MAX_MESSAGE = 1024 * 1024


def strict_json(line):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON field')
            result[key] = value
        return result
    def invalid(value):
        raise ValueError(f'Nonfinite JSON constant: {value}')
    return json.loads(line, object_pairs_hook=unique, parse_constant=invalid)


class WorkerError(RuntimeError):
    pass


class RetrievalWorker:
    """Explicit argv/env, finite timeouts, no shell or automatic retry/restart.

    Use as a context manager. stderr is a caller-owned file for retained logs.
    A transport failure closes the child; a valid tool error leaves it available.
    """

    schema = SCHEMA
    check_arguments = staticmethod(retrieval_args)
    check_result = staticmethod(validate_result)

    def __init__(self, argv, env, stderr, timeout=60, startup_timeout=180):
        if number(timeout) == 0 or number(startup_timeout) == 0:
            raise ValueError('Timeout must be positive')
        self.timeout, self.sequence, self.buffer = timeout, 0, b''
        self.process = subprocess.Popen(argv, env=env, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=stderr, bufsize=0)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)
        os.set_blocking(self.process.stdin.fileno(), False)
        try:
            ready = self.read(startup_timeout)
            keys(ready, 'schema ready')
            if type(ready['schema']) is not int or ready['schema'] != self.schema or ready['ready'] is not True:
                raise ValueError('Invalid worker handshake')
        except Exception:
            self.close()
            raise

    def read(self, timeout):
        deadline = time.monotonic() + timeout
        while b'\n' not in self.buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self.selector.select(remaining):
                raise TimeoutError('Retrieval worker timed out')
            chunk = os.read(self.process.stdout.fileno(), 65536)
            if not chunk:
                raise WorkerError('Retrieval worker exited or truncated its response')
            self.buffer += chunk
            if len(self.buffer) > MAX_MESSAGE:
                raise WorkerError('Worker response exceeds protocol limit')
        line, self.buffer = self.buffer.split(b'\n', 1)
        return strict_json(line)

    def write(self, payload):
        deadline = time.monotonic() + self.timeout
        with selectors.DefaultSelector() as writable:
            writable.register(self.process.stdin, selectors.EVENT_WRITE)
            while payload:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not writable.select(remaining):
                    raise TimeoutError('Retrieval worker write timed out')
                try:
                    size = os.write(self.process.stdin.fileno(), payload)
                except BlockingIOError:
                    continue
                payload = payload[size:]

    def retrieve(self, request, arguments):
        self.check_arguments(arguments, request)
        message = dict(schema=self.schema, id=self.sequence, request=asdict(request), arguments=arguments)
        payload = (json.dumps(message, allow_nan=False) + '\n').encode()
        if len(payload) > MAX_MESSAGE:
            raise ValueError('Request exceeds protocol limit')
        try:
            self.write(payload)
            response = self.read(self.timeout)
            keys(response, 'schema id result error')
            if (type(response['schema']) is not int or response['schema'] != self.schema
                    or type(response['id']) is not int or response['id'] != self.sequence):
                raise WorkerError('Worker response schema/id mismatch')
            self.sequence += 1
            if response['error'] is not None:
                keys(response['error'], 'type message')
                if response['result'] is not None or not all(isinstance(v, str) for v in response['error'].values()):
                    raise WorkerError('Invalid worker error envelope')
            else:
                self.check_result(response['result'], request, arguments)
        except Exception:
            self.close()
            raise
        if response['error']:
            raise WorkerError(f"{response['error']['type']}: {response['error']['message']}")
        return response['result']

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.selector.close()
        self.process.stdin.close()
        self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
