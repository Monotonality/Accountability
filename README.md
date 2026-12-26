# Accountability

Local, privacy-first webcam tracker that logs whether you're **active** (desk), **idle** (bed/rest), or **away** using a fixed camera (no cloud API, no stored video frames).

## How It Works

1. **Calibrate once (`scripts/calibrate.py`)**: Freeze a snapshot from your Logitech webcam and click polygons around your `active` and `idle` areas. Coordinates are saved normalized (`0.0–1.0`) to `data/zones.json` (gitignored).
2. **Track locally (`scripts/track.py`)**: Every few seconds, runs a lightweight local person detector (`yolo11n.pt`) on the live frame, checks where your torso anchor lands, debounces transient blips, and stores rolled-up sessions in `data/accountability.db`.

## Setup (Windows / PowerShell)

```powershell
# Optional: create a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies (ultralytics downloads yolo11n.pt ~6MB on first run)
pip install -r requirements.txt
```

## Usage

### Quick start (headless tracker + dashboard in one command)
```powershell
python scripts/run.py
```
Starts the headless webcam tracker and serves/opens the local dashboard at `http://127.0.0.1:8765`. Press `Ctrl+C` once to stop both cleanly and save the active session.

### 1. Find your Logitech webcam index
```powershell
python scripts/list_cameras.py
```

### 2. Draw your `active` and `idle` zones
```powershell
python scripts/calibrate.py --camera 0
```
- Press `Space` to freeze the frame (retake with `R`).
- **Left-click** to add points, **Right-click** or `U` to undo, `C` to clear active zone.
- `Tab` / `N` / `1` / `2` to switch between `active` and `idle`.
- `S` or `Enter` to save `data/zones.json` (`Q`/`Esc` cancels).

### 3. Run the zone tracker
With a live debug window (recommended first run to tune angles/thresholds):
```powershell
python scripts/track.py --preview
```

Headless (prints state transitions to terminal):
```powershell
python scripts/track.py --interval 3 --confirm-count 3
```

Optional: distinguish standing/walking in the room outside both polygons:
```powershell
python scripts/track.py --preview --outside-state room_other
```

### 4. View today's totals or open the local dashboard
```powershell
python scripts/track.py --summary

# Minimal local web dashboard (shadcn/ui: 7-day stacked column chart, active/idle pie chart, 2x2 BANs)
cd dashboard; npm install; npm run build; cd ..
python scripts/dashboard.py
```

## Tuning Tips (Windows + Logitech)

- **Camera backend:** Defaults to DirectShow (`dshow`) on Windows with automatic fallback to `msmf`. Pass `--backend msmf` if your Logitech cam behaves oddly.
- **Idle / blanket / dim lighting:** `data/zones.json` supports per-zone confidence thresholds (defaults: `active` `0.40`, `idle` `0.18`). In `--preview`, press `E` while the `idle` zone is empty to capture an occupancy reference fallback, and tune with `--idle-conf` / `--idle-occ-threshold` or `--model yolo11s.pt`.
- **Privacy:** `data/`, `*.db`, `zones.json`, reference images, and model weights are all gitignored. Raw frames are processed in memory and discarded unless you explicitly pass `--save-reference` during calibration.

## Tests

```powershell
python -m unittest discover -s tests -v
```
