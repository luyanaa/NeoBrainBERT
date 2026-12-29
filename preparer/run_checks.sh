#!/bin/bash
while IFS=$'\t' read -r row name cmd; do
  (
    code=$(eval "$cmd" 2>/dev/null)
    echo -e "${row}\t${name}\t${code}"
  ) &
  while [ $(jobs -r | wc -l) -ge 8 ]; do wait -n; done
done < checks.txt
wait
