#!/bin/bash

dataset=$1
shift
echo "lr_c hidden dropout | last_val best_val test"
for lr in 0.01 0.005 0.001; do
    for hid in 16 64; do
        for dp in 0.0 0.5; do
            full=$(python3 HyLa_GCN.py -manifold poincare -model hyla -he_dim 16 -dataset $dataset -tuned \
                  -lr_c $lr -hidden $hid -dropout $dp -epochs 200 "$@" -quiet 2>&1)
            out=$(echo "$full" | grep test_acc)
            if [ -z "$out" ]; then
                echo "$lr $hid $dp failed:"
                echo "$full" | tail -n 15
                exit 1
            fi
            lv=$(echo "$out" | sed 's/.*"|| last val_acc": \([0-9.]*\)%.*/\1/')
            bv=$(echo "$out" | sed 's/.*"|| best val_acc": \([0-9.]*\)%.*/\1/')
            te=$(echo "$out" | sed 's/.*"|| test_acc": \([0-9.]*\)%.*/\1/')
            echo "$lr $hid $dp | $lv $bv $te"
        done
    done
done
