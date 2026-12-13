"""The internal HTTP channel between the gateway and the tool workers.

:mod:`hitool.worker.server` is the worker side (one HTTP server per tool, ``/health``,
``/metadata``, ``/run``), :mod:`hitool.worker.client` is what the gateway uses to call a
worker, and :mod:`hitool.worker.protocol` is the msgpack wire format both share. None of
it imports ``mcp``, so it runs in every model environment. Agents never see this channel.
"""
