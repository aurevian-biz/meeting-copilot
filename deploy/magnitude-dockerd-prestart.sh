#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 meeting-copilot contributors

# ExecStartPre for magnitude-dockerd: clear the leftovers of an unclean shutdown.
#
# Why this exists: dockerd refuses to start when the PID in its pidfile is still alive
# ("process with PID N is still running"). After a reboot that PID is routinely reused by
# something else -- systemd --user, in the case that cost us a day -- so the daemon never
# comes up, magnitude.service fails with it, and the 35B sits unavailable while captions
# quietly stop translating. Both files here are pure bookkeeping; removing them is safe as
# long as no dockerd actually holds them.
set -u

# __DATA__ is substituted by deploy/install-units.sh
R=__DATA__/magnitude-data
PIDF="$R/dockerd.pid"
SOCK="$R/docker.sock"

if [ -f "$PIDF" ]; then
    pid=$(tr -dc '0-9' < "$PIDF" 2>/dev/null)
    if [ -n "$pid" ] && [ -r "/proc/$pid/comm" ]; then
        comm=$(cat "/proc/$pid/comm" 2>/dev/null)
        case "$comm" in
            dockerd*) echo "pid $pid is dockerd, leaving the pidfile alone" ;;
            *) rm -f "$PIDF"; echo "removed stale pidfile: pid $pid is $comm" ;;
        esac
    else
        rm -f "$PIDF"; echo "removed stale pidfile: pid ${pid:-?} is gone"
    fi
fi

# A dead socket makes clients connect to a fd nobody is listening on
if [ -S "$SOCK" ] && ! curl -s --max-time 2 --unix-socket "$SOCK" http://localhost/_ping >/dev/null 2>&1; then
    rm -f "$SOCK"
    echo "removed stale socket"
fi

exit 0
