#!/usr/bin/env bash
# TransitVet dashboard on your own free server (Oracle Cloud "Always Free", Ubuntu 22.04/24.04, ARM or x86).
# Run once on the server, as the default 'ubuntu' user:
#   curl -fsSL https://raw.githubusercontent.com/Girinath11/transitvet/main/deploy/oracle/setup.sh | sudo bash
# Optional: your own domain (its DNS 'A' record must already point at this server):
#   curl -fsSL .../setup.sh | sudo DOMAIN=transitvet.example.com bash
# What it does: swap space, Python + the app in /opt/transitvet, a service that restarts the app if it stops
# and starts it after a reboot, a web server (Caddy) with free HTTPS, firewall ports 80/443, and an hourly
# update from GitHub (so a push to main goes live by itself, like Streamlit Cloud). Safe to run again.
set -euo pipefail
REPO=${REPO:-https://github.com/Girinath11/transitvet.git}
BRANCH=${BRANCH:-main}
APP=/opt/transitvet
RUNUSER=${SUDO_USER:-ubuntu}
[ "$(id -u)" = 0 ] || { echo "Run with sudo."; exit 1; }
say() { echo; echo "=== $* ==="; }

say "1/7 System packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y git python3 python3-venv python3-dev build-essential curl iptables-persistent debian-keyring debian-archive-keyring apt-transport-https gnupg

say "2/7 Swap space (4 GB, a safety net for memory peaks)"
if ! swapon --show | grep -q /swapfile; then
  fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  grep -q /swapfile /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

say "3/7 Get the app"
if [ -d "$APP/.git" ]; then git -C "$APP" fetch -q origin "$BRANCH" && git -C "$APP" reset -q --hard "origin/$BRANCH"
else git clone -q --branch "$BRANCH" "$REPO" "$APP"; fi
chown -R "$RUNUSER":"$RUNUSER" "$APP"

say "4/7 Python packages (10-20 minutes the first time)"
sudo -u "$RUNUSER" bash -c "cd $APP && python3 -m venv .venv && . .venv/bin/activate && \
  pip install -q --upgrade pip setuptools wheel && \
  pip install -q --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt && \
  python -c 'import torch, streamlit, lightkurve; print(\"packages OK\")'"

say "5/7 App service (starts now and after every reboot, restarts if it stops)"
cat > /etc/systemd/system/transitvet.service <<UNIT
[Unit]
Description=TransitVet dashboard
After=network-online.target
Wants=network-online.target
[Service]
User=$RUNUSER
WorkingDirectory=$APP
Environment=PYTHONUNBUFFERED=1
ExecStart=$APP/.venv/bin/streamlit run app.py --server.address=127.0.0.1 --server.port=8501 --server.headless=true
Restart=always
RestartSec=5
[Install]
WantedBy=multi-user.target
UNIT
cat > /usr/local/bin/transitvet-update <<UPD
#!/usr/bin/env bash
# pull the latest main from GitHub; reinstall packages if requirements changed; restart only if something changed
set -e
cd $APP
old=\$(git rev-parse HEAD)
sudo -u $RUNUSER git fetch -q origin $BRANCH
new=\$(git rev-parse origin/$BRANCH)
[ "\$old" = "\$new" ] && [ "\${1:-}" != "--force" ] && exit 0
sudo -u $RUNUSER git reset -q --hard origin/$BRANCH
if ! git diff --quiet "\$old" "\$new" -- requirements.txt; then
  sudo -u $RUNUSER bash -c ". .venv/bin/activate && pip install -q --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt"
fi
systemctl restart transitvet
echo "updated \$old -> \$new"
UPD
chmod +x /usr/local/bin/transitvet-update
cat > /etc/systemd/system/transitvet-update.service <<UNIT
[Unit]
Description=Update TransitVet from GitHub
[Service]
Type=oneshot
ExecStart=/usr/local/bin/transitvet-update
UNIT
cat > /etc/systemd/system/transitvet-update.timer <<UNIT
[Unit]
Description=Update TransitVet from GitHub every hour
[Timer]
OnBootSec=10min
OnUnitActiveSec=1h
[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
systemctl enable --now transitvet.service transitvet-update.timer
systemctl restart transitvet.service

say "6/7 Firewall: open ports 80 and 443 on the server"
# Oracle's Ubuntu images end the INPUT chain with a REJECT rule; the new rules must come before it
for p in 80 443; do
  if ! iptables -C INPUT -p tcp --dport $p -j ACCEPT 2>/dev/null; then
    n=$(iptables -L INPUT --line-numbers -n | awk '$2=="REJECT"{print $1; exit}')
    if [ -n "$n" ]; then iptables -I INPUT "$n" -p tcp --dport $p -j ACCEPT; else iptables -A INPUT -p tcp --dport $p -j ACCEPT; fi
  fi
done
netfilter-persistent save >/dev/null 2>&1 || true

say "7/7 Web address with free HTTPS (Caddy)"
if ! command -v caddy >/dev/null; then
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg --yes
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' > /etc/apt/sources.list.d/caddy-stable.list
  apt-get update -y && apt-get install -y caddy
fi
IP=$(curl -4 -fsS https://ifconfig.me || curl -4 -fsS https://api.ipify.org)
HOST=${DOMAIN:-$(echo "$IP" | tr . -).sslip.io}
cat > /etc/caddy/Caddyfile <<CADDY
$HOST {
    reverse_proxy 127.0.0.1:8501
}
http://$IP {
    reverse_proxy 127.0.0.1:8501
}
CADDY
systemctl enable caddy >/dev/null 2>&1 || true
systemctl restart caddy

sleep 20
if curl -fsS http://127.0.0.1:8501/_stcore/health >/dev/null; then ok="the app is running"; else ok="the app is still starting (check: sudo journalctl -u transitvet -n 50)"; fi
echo
echo "============================================================"
echo " Done: $ok."
echo " Open:  https://$HOST"
echo "   (or http://$IP ; HTTPS can take a minute the first time)"
echo " Update now:   sudo transitvet-update --force"
echo " App log:      sudo journalctl -u transitvet -f"
echo " Restart app:  sudo systemctl restart transitvet"
echo "============================================================"
