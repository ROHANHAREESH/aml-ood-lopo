#!/bin/bash
# Waits for the C2 runs to finish, then runs the GNN experiments (keeps the Mac awake).
cd "$(dirname "$0")"
while pgrep -f "baselines.py --models lgbm_c2" >/dev/null; do sleep 30; done
A="--steps 400 --eval_every 20 --patience 5 --lr 0.01"
caffeinate -i python3 -u gnn.py --models gnn_c3 --settings id,lopo --seeds 0 $A
caffeinate -i python3 -u gnn.py --models gnn_c4 --settings id,lopo --seeds 0 $A
caffeinate -i python3 -u gnn.py --models gnn_c3,gnn_c4 --settings id --seeds 1,2 $A
echo QUEUE_DONE
