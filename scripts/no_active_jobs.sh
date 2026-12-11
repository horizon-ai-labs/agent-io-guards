#!/bin/bash
# exit 0 when no job is reserved/running (for `wakeup when`)
compute status 2>/dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); sys.exit(1 if any(j['state'] in ('reserved','running') for j in d['jobs']) else 0)"
