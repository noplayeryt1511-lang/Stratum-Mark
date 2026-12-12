#!/bin/sh
# "stratum-mark ..." runs the CLI; anything else is passed to llama-server.
if [ "$1" = "stratum-mark" ]; then
  shift
  exec stratum-mark "$@"
fi
exec llama-server "$@"
