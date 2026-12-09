#!/bin/bash

script=$1
shift
accs=""
for s in 1 2 3 4 5 6 7 8 9 10; do
    out=$(python3 $script "$@" -seed $s -quiet 2>&1)
    acc=$(echo "$out" | grep test_acc | sed 's/.*"|| test_acc": \([0-9.]*\)%.*/\1/')
    if [ -z "$acc" ]; then
        echo "seed $s failed:"
        echo "$out" | tail -n 15
        exit 1
    fi
    echo "seed $s: test_acc $acc%"
    accs="$accs $acc"
done
python3 -c "
import numpy as np
a = np.array('$accs'.split(), dtype=float)
print(f'{len(a)} runs, test_acc: {a.mean():.2f} +- {a.std(ddof=1):.2f}% (min {a.min():.2f}, max {a.max():.2f})')
"
