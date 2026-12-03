# AurumDesk — Windows Setup (PowerShell)

## IMPORTANT: Python version
The `MetaTrader5` package publishes wheels only for **Python 3.8–3.13**.
If your venv was created with Python 3.14/3.15, pip cannot find it
(`ERROR: No matching distribution found for MetaTrader5`) and other
packages may also fail to install correctly. **Use Python 3.12.**

## One-time setup
Run from the `aurumdesk` folder:

```powershell
# 1. Delete the broken venv (it is built on Python 3.15)
Remove-Item -Recurse -Force .venv

# 2. Recreate it explicitly with Python 3.12
py -3.12 -m venv .venv

# 3. Activate
.\.venv\Scripts\Activate.ps1

# 4. Verify you are now on 3.12
python --version        # must say "Python 3.12.x"

# 5. Install everything (now includes MetaTrader5)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install pytest MetaTrader5

# 6. Sanity check
python -c "import numpy, pandas, sklearn, yaml, MetaTrader5; print('OK')"
```

## Verify the desk
```powershell
python -m pytest tests -q          # expect all pass
python scripts\tune.py --days 60 --seeds 8 --grid
python run_desk.py --cycles 3      # synthetic feed if MT5 not running
```

## Paper trading on your MT5 terminal
1. Open MetaTrader 5, log into a **DEMO** account, keep it running.
2. Edit `config\settings.yaml` → `mt5.symbol_map` to match YOUR broker's
   symbols (e.g. `XAUUSD: GOLD`, `XAGUSD: SILVER`).
3. Ensure `mode: paper`.
4. Start:
   ```powershell
   python run_desk.py
   ```
5. Reports: `python run_desk.py --status` / `--report`

## Troubleshooting
- **"No module named numpy"** → venv not activated or wrong interpreter.
  Check `python -c "import sys; print(sys.executable)"` — it must point
  inside `.venv\Scripts\python.exe`.
- **Activation blocked** → `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
- **MetaTrader5 import fails** → confirm `python --version` is 3.12.x and the
  MT5 terminal is installed & has been launched at least once.
