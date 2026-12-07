# Run the TransitVet dashboard on a free Oracle Cloud server

Oracle's "Always Free" plan gives one ARM server that runs all the time: as of mid-2026, up to 2 CPU cores and
12 GB of memory (Streamlit Community Cloud: up to 2 shared cores, about 2.7 GB). It costs nothing as long as you stay
inside the Always Free limits below. Oracle asks for a debit/credit card only to check who you are.

## 1. Make the account (15 min)
1. Go to <https://www.oracle.com/cloud/free/> → **Start for free**.
2. **Home region**: pick **India South (Hyderabad)** or **India West (Mumbai)**. It cannot be changed later.
3. Fill in the details and the card check. Keep the account on the free plan (do not "upgrade").

## 2. Make the server (10 min)
1. In the console: **☰ → Compute → Instances → Create instance**.
2. **Name**: `transitvet`.
3. **Image and shape → Edit**:
   - Image: **Canonical Ubuntu 24.04** (or 22.04).
   - Shape: **Ampere → VM.Standard.A1.Flex**, **2 OCPUs**, **12 GB memory** (the "Always Free-eligible" label must show).
4. **Networking**: keep "Create new virtual cloud network" and "Assign a public IPv4 address".
5. **Add SSH keys**: **Generate a key pair for me** → **Save private key** (a `.key` file; keep it safe).
6. **Boot volume**: keep the default (about 47 GB; free up to 200 GB).
7. **Create**. If it says *Out of capacity*, pick another **Availability domain** (AD-1/2/3) on the same page, or try
   again a few hours later; this is common for the free ARM servers.
8. When it is **Running**, copy its **Public IP address** (e.g. `141.148.12.34`).

## 3. Open the web ports (3 min)
On the instance page: **Primary VNIC → Subnet → Security → Default Security List → Add Ingress Rules**, twice:
- Source CIDR `0.0.0.0/0`, IP protocol TCP, Destination port `80`
- Source CIDR `0.0.0.0/0`, IP protocol TCP, Destination port `443`

## 4. Connect and run the setup (one command, 15–25 min)
On Windows, open **PowerShell** in the folder with the `.key` file:
```powershell
icacls .\ssh-key.key /inheritance:r /grant:r "$($env:USERNAME):(R)"
ssh -i .\ssh-key.key ubuntu@YOUR_PUBLIC_IP
```
(type `yes` the first time). Then, on the server:
```bash
curl -fsSL https://raw.githubusercontent.com/Girinath11/transitvet/main/deploy/oracle/setup.sh | sudo bash
```
At the end it prints the address, e.g. **https://141-148-12-34.sslip.io** (a free name that points at your IP, with
HTTPS). `http://YOUR_PUBLIC_IP` works too.

With your own domain later (its DNS **A record** pointing at the public IP):
```bash
curl -fsSL https://raw.githubusercontent.com/Girinath11/transitvet/main/deploy/oracle/setup.sh | sudo DOMAIN=transitvet.com bash
```

## Afterwards
- **Updates are automatic**: every hour the server pulls `main` from GitHub and restarts the app if anything changed
  (no "Reboot" button any more). Right away: `sudo transitvet-update --force`.
- App log: `sudo journalctl -u transitvet -f` · restart: `sudo systemctl restart transitvet` · status: `systemctl status transitvet`.
- The server restarts the app by itself if it stops, and starts it again after a server reboot.

## Staying free
- Use only the **A1.Flex** shape within 2 OCPU / 12 GB in total, and at most 200 GB of disk.
- Oracle may reclaim an Always Free server that stays almost idle for 7 days (CPU, network and memory all very low).
  A dashboard that people use is normally fine; if it gets reclaimed, make a new one and run step 4 again.
