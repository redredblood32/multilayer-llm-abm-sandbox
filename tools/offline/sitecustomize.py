"""Disable external connections in pytest workers, including Python children."""
import sys


def deny_provider_connections(event, args):
    if event == "socket.connect" and isinstance(args[1], tuple):
        if args[1][0] not in {"127.0.0.1", "localhost", "::1"}:
            raise RuntimeError("Offline tests cannot connect to an external provider.")


sys.addaudithook(deny_provider_connections)
