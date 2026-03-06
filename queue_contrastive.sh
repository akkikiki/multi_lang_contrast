#!/bin/bash
# Wait for baseline eval to complete, then run contrastive

echo "Waiting for baseline evaluation to complete..."
tail -f eval_baseline.log | while read line; do
    if echo "$line" | grep -q "=== Results ==="; then
        pkill -f "tail -f eval_baseline.log"
        echo "Baseline complete! Starting contrastive evaluation..."
        nohup python eval_jamcqa.py contrastive 2309 > eval_contrastive.log 2>&1 &
        echo "Contrastive evaluation started in background"
        exit 0
    fi
done
