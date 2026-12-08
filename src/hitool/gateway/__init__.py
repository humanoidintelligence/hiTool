"""Gateway: the one MCP server agents connect to. It routes calls to the tool workers.

Only :mod:`hitool.gateway.server` imports ``mcp`` (the ``gateway`` extra); the worker
client in :mod:`hitool.gateway.client` needs only the standard library and msgpack.
"""
