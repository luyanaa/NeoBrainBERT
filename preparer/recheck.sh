#!/bin/bash
check() { code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 25 "$@" 2>/dev/null); echo -e "$1\t$code" >&2; }
# OpenNeuro path-style list check for all ds IDs
for ds in ds005505 ds000221 ds005385 ds007358 ds007221 ds003751 ds004621 ds007096 ds003061 ds008768 ds008875 ds009198 ds004718 ds004952 ds005170 ds003626 ds008809 ds003825 ds007012 ds003774 ds002721 ds006465 ds002778 ds006036 ds004504 ds006923 ds007020 ds008896 ds005280 ds007526 ds008115; do
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 20 "https://s3.amazonaws.com/openneuro.org?list-type=2&prefix=${ds}/&max-keys=1")
  echo -e "openneuro\t${ds}\t${code}"
done
