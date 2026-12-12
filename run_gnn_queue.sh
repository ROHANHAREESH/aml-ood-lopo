#!/bin/bash
# Runs all GNN experiments in sequence (caffeinate keeps the Mac awake).
cd "$(dirname "$0")"
A="--steps 400 --eval_every 20 --patience 5 --lr 0.01"
caffeinate -i python3 -u gnn.py --models gnn_c3 --settings id,lopo --seeds 0 $A
caffeinate -i python3 -u gnn.py --models gnn_c4 --settings id,lopo --seeds 0 $A
caffeinate -i python3 -u gnn.py --models gnn_c3,gnn_c4 --settings id --seeds 1,2 $A
echo QUEUE_DONE
