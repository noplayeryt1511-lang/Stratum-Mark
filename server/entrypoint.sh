#!/bin/sh
# "stratum-mark ..." / "stratum-mark-evidence ..." run the CLIs; anything else is passed to llama-server.
case "$1" in
  stratum-mark|stratum-mark-evidence) exec "$@" ;;
esac
exec llama-server "$@"
