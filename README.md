# KYC Identity Verification & 12-Zone Forensic Zoom Workbench

A local, privacy-first biometric KYC verification stack for Windows combining **InsightFace (`buffalo_l`)**, **AdaFace IR50**, **MiniFASNet v2** anti-spoofing, **CompreFace** verification, **Real-ESRGAN 4x / GFPGAN v1.4** restoration, **GrabCut Dossier Background Removal**, and an interactive **Web UI** with a **512×512 Side-by-Side Zoom Comparator**.

---

## Table of Contents
1. [Architecture & Repository Layout](#architecture--repository-layout)
2. [Prerequisites (Windows)](#prerequisites-windows)
3. [Quick Start (Windows PowerShell & CMD)](#quick-start-windows-powershell--cmd)
4. [Configuration (`.env`)](#configuration-env)
5. [How to Use the Web UI](#how-to-use-the-web-ui)
6. [Resolution & Enhancement Modes](#resolution--enhancement-modes)
7. [API Endpoints Reference](#api-endpoints-reference)
8. [Windows Operations, Port Checks & Troubleshooting](#windows-operations-port-checks--troubleshooting)

---

## Architecture & Repository Layout

```text
c:\kyc-stack\
├── adaface-windows\
│   ├── .env                     # Service host, port, HTTPS, and CompreFace API key
│   ├── kyc_service.py           # FastAPI + Uvicorn backend & forensic pipeline
│   ├── certs\                   # Auto-generated local TLS cert.pem / key.pem
│   ├── models\
│   │   ├── adaface_ir50_webface4m.onnx
│   │   ├── GFPGANv1.4.onnx
│   │   ├── minifasnet_v2_80x80.onnx
│   │   └── real_esrgan_x4.onnx
│   └── venv\                    # Python 3.12 virtual environment
├── compreface\
│   ├── .env                     # CompreFace Docker environment variables
│   └── docker-compose.yml       # CompreFace stack (UI/API on port 8000)
├── export_tools\
│   ├── export_to_onnx.py        # ONNX export utility
│   └── weights\                 # Source model weights
├── web-ui\
│   └── index.html               # Single-page KYC & 12-Zone Zoom Workbench
└── README.md
```

---

## Prerequisites (Windows)

- **Windows 10 / 11 (64-bit)**
- **Python 3.12** (installed and added to `PATH`)
- **Docker Desktop for Windows** (required if running local **CompreFace** on port `8000`)
- **NVIDIA GPU + CUDA Drivers** *(optional, recommended)* — `kyc_service.py` automatically uses `CUDAExecutionProvider` with full available GPU VRAM (`kSameAsRequested` arena strategy) and falls back to `CPUExecutionProvider`.

---

## Quick Start (Windows PowerShell & CMD)

### 1. Start CompreFace (Optional / Recommended for Dual-Engine Scoring)

**PowerShell:**
```powershell
cd C:\kyc-stack\compreface
docker compose up -d
docker compose ps
```

**Command Prompt (`cmd.exe`):**
```cmd
cd /d C:\kyc-stack\compreface
docker compose up -d
docker compose ps
```

1. Open **http://localhost:8000** in your browser.
2. Sign in / create an application and a **Verification** service.
3. Copy the **Verification Service API Key** and place it in `C:\kyc-stack\adaface-windows\.env` (`COMPREFACE_API_KEY=...`) or paste it directly into the Web UI.

---

### 2. Start the KYC Engine (`kyc_service.py`)

**PowerShell:**
```powershell
cd C:\kyc-stack\adaface-windows
.\venv\Scripts\Activate.ps1
python kyc_service.py
```

Or without activating the virtual environment:
```powershell
C:\kyc-stack\adaface-windows\venv\Scripts\python.exe C:\kyc-stack\adaface-windows\kyc_service.py
```

**Command Prompt (`cmd.exe`):**
```cmd
cd /d C:\kyc-stack\adaface-windows
venv\Scripts\activate.bat
python kyc_service.py
```

By default, the server starts with auto-generated self-signed HTTPS certificates (`C:\kyc-stack\adaface-windows\certs\cert.pem` and `key.pem`) on:
- **Local:** `https://localhost:8001`
- **LAN / Mobile Camera:** `https://<YOUR-PC-LAN-IP>:8001`

> **Note:** On first visit in Chrome/Edge/mobile browser, click **Advanced -> Proceed to localhost (unsafe)** to accept the local self-signed TLS certificate (HTTPS is required by browsers to access mobile/laptop cameras on LAN).

---

### 3. Clean Shutdown

Press **`Ctrl + C`** once in the terminal running `kyc_service.py`. `_FastExitServer` clears active job buffers and exits cleanly within ~1.5 seconds.

To stop CompreFace containers:
```powershell
cd C:\kyc-stack\compreface
docker compose down
```

---

## Configuration (`.env`)

Edit `C:\kyc-stack\adaface-windows\.env`:

```env
# Local CompreFace Verification Service Configuration
COMPREFACE_API_KEY=your-compreface-verification-api-key
COMPREFACE_VERIFY_URL=http://localhost:8000/api/v1/verification/verify

# Optional Server Overrides
KYC_HOST=0.0.0.0
KYC_PORT=8001
KYC_USE_HTTPS=true
KYC_SSL_CERT=certs/cert.pem
KYC_SSL_KEY=certs/key.pem
```

| Variable | Default | Description |
| :--- | :--- | :--- |
| `COMPREFACE_API_KEY` | `""` | Default CompreFace Verification API key used if left blank in UI |
| `COMPREFACE_VERIFY_URL` | `http://localhost:8000/api/v1/verification/verify` | CompreFace verification endpoint |
| `KYC_HOST` | `0.0.0.0` | Bind address (`0.0.0.0` allows LAN/mobile access) |
| `KYC_PORT` | `8001` | Service listening port |
| `KYC_USE_HTTPS` | `true` | Set `false` for plain HTTP (`http://localhost:8001`) |
| `KYC_SSL_CERT` | `certs/cert.pem` | Path to TLS certificate (auto-created if missing) |
| `KYC_SSL_KEY` | `certs/key.pem` | Path to TLS private key (auto-created if missing) |

---

## How to Use the Web UI

1. Open **https://localhost:8001** in your browser.
2. **Choose Comparison Mode** at the top:
   - **Single Combined Photo (`POST /single-image-audit`)**: Upload a single photo/screenshot containing 2 or more faces (e.g., an ID card held next to a person, or a split screenshot).
   - **Two Separate Photos (`POST /full-kyc-audit`)**: Upload **1. Reference ID / Document Photo** and **2. Live Selfie / Probe Photo** (or capture directly using the **Smart Burst Camera**).
3. **Select Crop & Enhancement Resolution** (`targetResolution`):
   - Choose `Auto — Smart Viewable (Recommended)`, `Skip Upscale`, or a fixed target (`240px`, `360px`, `460px`, `640px`).
4. **Step 1 — Identify Faces**:
   - Click **Step 1: Identify Faces** (`POST /detect-faces`).
   - Review the detected face thumbnails (each cleanly dossier-cut onto a neutral dark studio backdrop).
   - Select the **Master Reference Face** (can be changed at any time) and which faces to include in the comparison.
5. **Step 2 — Proceed with Comparison**:
   - Click **Proceed with Comparison ->**.
   - Review:
     - **Decision Banner**: `APPROVED`, `MANUAL_REVIEW`, or `REJECTED` with plain-English takeaways and discrepancy pointers.
     - **12-Zone / 28-Check Forensic Table**: Periocular, nasal, lip, ear, jaw, age-tolerance, and texture/LBP comparisons.
     - **Side-by-Side Zoom Comparator**: Pinned interactive inspector with synchronized pan/zoom (`Mouse Wheel` + `Drag`), zone switching (`Enhanced Full (512px)`, `Raw Full`, `Eyes`, `Nose`, `Lips`, `Ears`, `Landmark Mesh`).

---

## Resolution & Enhancement Pipeline

The service separates **biometric comparison processing** from **human inspection rendering**:

| Stage | Behavior |
| :--- | :--- |
| **1. Dossier Background Removal** | Landmark/bbox-seeded `cv2.grabCut` + connected-component cleanup + tight boundary feathering onto neutral studio slate `(34, 30, 26)` BGR removes white walls, dark clothing, and background clutter. |
| **2. Color, Glare & Exposure Grading** | Foreground-only (`fg_mask`) skin-safe white balance, wide adaptive gamma (`[0.72, 1.42]`) for dark/over-exposed faces, soft highlight shoulder roll-off (`V > 232` without inpaint smudges), and `LAB` contrast + chroma richness. |
| **3. Resolution Modes (`target_resolution`)** | - `auto`: Caps ultra-small faces (`< 56px`) to a crisp `180–260px` viewable size and uses `460px` when enough pixel data exists.<br>- `skip`: Keeps native pixel resolution without upscaling while still applying dossier cutout and color grading.<br>- `240` / `360` / `460` / `640`: Outputs exact target crop dimensions. |
| **4. Zoom Comparator (`512x512`)** | Generates a dedicated `viewer_enhanced_crop_base64` (`512x512`) with `Real-ESRGAN 4x` + conservative `GFPGAN` + foreground clarity for maximum human visibility without distorting biometric comparison scores. |
| **5. CompreFace Retry Resilience** | Automatically retries CompreFace HTTP `400` (`code: 28 — No face is found`) with `14%` padded `>= 380px` crops and `det_prob_threshold=0.3`. |
| **6. RAM & Working-Set Cleanup** | Every image endpoint runs `try ... finally` buffer deletion, `gc.collect(2)`, `_AUDIT_JOBS` pruning, and Windows `SetProcessWorkingSetSize(-1, -1, -1)` memory trimming. |

---

## API Endpoints Reference

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Serves `web-ui/index.html` |
| `POST` | `/detect-faces` | Step 1 face discovery & dossier-cut picker thumbnails (`mode`, `order_mode`, `target_resolution`) |
| `POST` | `/single-image-audit` | Full audit on one combined image (`combined_image`, `master_face_id`, `selected_face_ids`, `target_resolution`, `compreface_api_key`) |
| `POST` | `/full-kyc-audit` | Full audit on separate reference & probe images (`reference_image`, `probe_image`, `selected_ref_face_id`, `selected_probe_face_id`, `target_resolution`, `compreface_api_key`) |
| `POST` | `/burst-capture-select` | Scores up to 10 camera burst frames and picks the sharpest, glare-free frame |
| `GET` | `/audit-progress/{job_id}` | Polls live stage & server logs for an active job |
| `POST` | `/cancel-job/{job_id}` | Cancels an in-flight audit job and reclaims memory |
| `GET` | `/compreface-status` | Checks whether local CompreFace (`localhost:8000`) is reachable and configured |

---

## Windows Operations, Port Checks & Troubleshooting

### Check Which Process Is Using Port `8001` or `8000`
**PowerShell:**
```powershell
Get-NetTCPConnection -LocalPort 8001,8000 -ErrorAction SilentlyContinue | Format-Table LocalPort,State,OwningProcess
```

**Command Prompt (`cmd.exe`):**
```cmd
netstat -ano | findstr ":8001 :8000"
```

### Force-Stop a Stuck Python Process
```cmd
taskkill /PID <PID> /F
```
Or kill all Python processes in PowerShell:
```powershell
Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force
```

### Check GPU / CUDA Availability
```powershell
nvidia-smi
C:\kyc-stack\adaface-windows\venv\Scripts\python.exe -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

### Allow Port `8001` Through Windows Firewall (For Mobile / LAN Testing)
Run PowerShell **as Administrator**:
```powershell
New-NetFirewallRule -DisplayName "KYC Engine HTTPS 8001" -Direction Inbound -Protocol TCP -LocalPort 8001 -Action Allow
```

### Quick Health & API Check via `curl.exe`
```powershell
# Check CompreFace status (ignoring self-signed cert with -k)
curl.exe -k https://localhost:8001/compreface-status

# Run a single-image audit from CLI
curl.exe -k -X POST https://localhost:8001/single-image-audit ^
  -F "combined_image=@C:\path\to\photo.jpg" ^
  -F "target_resolution=auto"
```

### Common Issues
- **`CompreFace: Offline` in Web UI**: Start Docker Desktop, then run `docker compose up -d` inside `C:\kyc-stack\compreface`. Verify `http://localhost:8000` loads.
- **CompreFace `code: 28` (`No face is found in the given image`)**: Handled automatically by `query_compreface` retry with `380px` padded crops and `det_prob_threshold=0.3`. If an image has extreme occlusion or no detectable face, re-capture with clearer framing.
- **Camera blocked on Mobile / LAN**: Ensure `KYC_USE_HTTPS=true` in `.env` and access via `https://<LAN-IP>:8001` (browsers block `getUserMedia` camera access over non-localhost HTTP).
- **Syntax / Import Check**:
  ```powershell
  C:\kyc-stack\adaface-windows\venv\Scripts\python.exe -m py_compile C:\kyc-stack\adaface-windows\kyc_service.py
  ```
