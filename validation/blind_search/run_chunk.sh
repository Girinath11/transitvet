#!/bin/bash
cd /home/user/disc
export SSL_CERT_FILE=/root/.ccr/ca-bundle.crt REQUESTS_CA_BUNDLE=/root/.ccr/ca-bundle.crt
cd /home/user/transitvet && python3 -m transitvet run --file /home/user/disc/$1 --mission tess --out /home/user/disc/results --workers 4 --timeout 1500 --no-pixel > /home/user/disc/$1.log 2>&1
