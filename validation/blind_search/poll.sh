#!/bin/bash
# one poll: filter, auto-vet new leads, report counts
cd /home/user/disc
python3 filter.py > /dev/null 2>&1
timeout ${1:-200} python3 autovet.py 2>&1 | grep -E "PASS|fail"
echo "stars $(ls results/stars | wc -l) | runs $(ps aux | grep 'transitvet run' | grep -v grep | wc -l) | failed $(grep -c FAILED chunk*.log 2>/dev/null | tr '\n' ' ')"
