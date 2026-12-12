<div align="center">

# 📷 Face Scanner

**Real-Time Python & OpenCV Webcam Face Detection using a 25-Stage Haar Cascade Classifier**

Built with **Python** and **OpenCV (`cv2`)** — captures live frames from the default webcam (`cv2.VideoCapture(0)`), converts each frame to grayscale, locates one or multiple frontal faces with `haarcascade_frontalface_default.xml`, draws `5px` red bounding boxes (`(0, 0, 255)` BGR), and renders the annotated feed in an interactive `"img"` desktop window.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x_(Haar_Cascade)-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Haar Cascade](https://img.shields.io/badge/Model-25_Stages_%C2%B7_2%2C913_Trees-10B981?style=for-the-badge&logo=python&logoColor=white)](./haarcascade_frontalface_default.xml)
[![Real-Time](https://img.shields.io/badge/Window-Live_Webcam_GUI-EF4444?style=for-the-badge&logo=windows&logoColor=white)](./face.py)

Developed by **[Sagar Sengupta](https://github.com/Sagarsen2003)**

</div>

---

## Demo

### Live Detection Walkthrough

> End-to-end execution walkthrough of [`face.py`](./face.py) verified against [`haarcascade_frontalface_default.xml`](./haarcascade_frontalface_default.xml) (`OpenCV 4.14.0`, `640×480` frames): loading the `25`-stage / `2,913`-tree Haar cascade (`24×24` base window), converting BGR frames to single-channel grayscale (`f`), running `detectMultiScale(f, 1.3, 6)` across standard framing (`30.98 ms`), close-up multi-scale framing (`23.60 ms`), and ornate wall backdrop (`0` false positives, `21.99 ms`) inside the Windows OpenCV `"img"` window, and releasing the camera cleanly when `h == 20` (`Ctrl+T` / `0x14`).

<div align="center">
  <img src="./docs/demo/face-scanner-demo.gif" alt="Face Scanner Real-Time OpenCV Haar Cascade Detection Walkthrough" width="100%" />
</div>

### Visual Showcase

<table>
  <tr>
    <td width="50%" align="center">
      <strong>Stage 1: Cascade Init &amp; Webcam Feed</strong><br />
      <img src="./docs/screenshots/01-cascade-init-and-webcam-setup.png" alt="Loading haarcascade_frontalface_default.xml and opening cv2.VideoCapture(0)" />
    </td>
    <td width="50%" align="center">
      <strong>Stage 2: Grayscale &amp; Haar Multi-Scale Scan</strong><br />
      <img src="./docs/screenshots/02-grayscale-and-haar-detection.png" alt="BGR2GRAY conversion and detectMultiScale(f, 1.3, 6) sliding-window detection" />
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <strong>Stage 3: Live OpenCV <code>img</code> Window Detections</strong><br />
      <img src="./docs/screenshots/03-live-opencv-window-detection.png" alt="Real captured Windows OpenCV img HighGUI windows showing standard and close-up red bounding boxes" />
    </td>
    <td width="50%" align="center">
      <strong>Stage 4: Backdrop Filtering &amp; Clean Exit</strong><br />
      <img src="./docs/screenshots/04-frontal-bounds-and-clean-exit.png" alt="Ornate wall backdrop returning 0 false positives under minNeighbors=6 and Ctrl+T (h == 20) teardown sequence" />
    </td>
  </tr>
</table>

<details>
<summary><strong>View Verified Cascade Specifications &amp; Frame Benchmark (OpenCV <code>4.14.0</code>)</strong></summary>
<br />

| Scenario | `BGR2GRAY` Time | `detectMultiScale(f, 1.3, 6)` Time | Faces Detected (`len(g)`) | Returned Coordinates `(x1, y1, w1, h1)` |
| :--- | :---: | :---: | :---: | :--- |
| **Full Native Portrait (`631×946`)** | `0.58 ms` | `52.28 ms` | `1` | `[(237, 359, 133, 133)]` |
| **Standard Webcam Framing (`640×480`)** | `0.35 ms` | `30.98 ms` | `1` | `[(241, 131, 136, 136)]` (`minNeighbors=6` drops `(40, 346, 31, 31)` noise seen at `1`) |
| **Close-Up Webcam Framing (`640×480`)** | `0.35 ms` | `23.60 ms` | `1` | `[(208, 104, 222, 222)]` |
| **Ornate Wall Backdrop Only (`640×480`)** | `0.31 ms` | `21.99 ms` | `0` | `[]` (no boxes drawn; clean feed rendered) |

| Bundled XML File | Base Window | Stages | Classifier Trees | Size | Usage in [`face.py`](./face.py) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| [`haarcascade_frontalface_default.xml`](./haarcascade_frontalface_default.xml) | `24 × 24 px` | `25` | `2,913` | `1,290,445 B` | Loaded on line 3 via `cv2.CascadeClassifier(...)` |
| [`haarcascade_smile.xml`](./haarcascade_smile.xml) | `36 × 18 px` | `20` | `569` | `281,945 B` | Included in repo; not currently referenced by [`face.py`](./face.py) |

</details>

---

## How It Works

[`face.py`](./face.py) implements a compact 18-line real-time computer vision loop built on OpenCV's Viola–Jones Haar feature cascade classifier (`cv2.CascadeClassifier`) and HighGUI webcam pipeline (`cv2.VideoCapture` + `cv2.imshow`).

### Step-by-Step Working

1. **Load the Pre-Trained Haar Cascade Model (`Line 3`)**
   - `a = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")` parses the `1.29 MB` XML classifier (`24×24` base detection window, `25` boosted rejection stages, `2,913` Haar decision trees) from the working directory.
2. **Open the Default Webcam Stream (`Line 4`)**
   - `b = cv2.VideoCapture(0)` initializes camera device index `0` and prepares continuous BGR frame capture.
3. **Read Live Frames in an Infinite Loop (`Lines 5–6`)**
   - Inside `while True:`, `c_break, d_image = b.read()` pulls the next color frame (`d_image`, 3-channel BGR `uint8`) along with its read status boolean (`c_break`).
   - *(Note: `face.py` passes `d_image` directly to `cv2.cvtColor` without checking `if not c_break:`, so an accessible camera at index `0` is required at launch.)*
4. **Convert BGR Frame to Grayscale (`Line 7`)**
   - `f = cv2.cvtColor(d_image, cv2.COLOR_BGR2GRAY)` collapses the 3 color channels into single-channel 8-bit luminance (`f`), reducing data per frame by `3×` because Haar features evaluate grayscale intensity differences across adjacent pixel rectangles.
5. **Run Multi-Scale Frontal Face Detection (`Line 8`)**
   - `g = a.detectMultiScale(f, 1.3, 6)` scans an image pyramid across `f`:
     - **`scaleFactor = 1.3`**: Shrinks the image by `30%` at each pyramid level so faces both close to and far from the webcam match the `24×24` classifier window.
     - **`minNeighbors = 6`**: Requires at least `6` overlapping candidate window hits before confirming a face, suppressing false-positive detections on background textures.
   - Returns a sequence of bounding rectangles `(x1, y1, w1, h1)` in pixel coordinates.
6. **Draw Bounding Boxes & Display Live Window (`Lines 10–13`)**
   - Iterates `for x1, y1, w1, h1 in g:` and draws `cv2.rectangle(d_image, (x1, y1), (x1 + w1, y1 + h1), (0, 0, 255), 5)` — a `5 px` solid red rectangle (OpenCV uses **BGR** order, so `(0, 0, 255)` is pure red) over every detected face on the color frame `d_image`.
   - `cv2.imshow("img", d_image)` renders the annotated live frame inside an OpenCV HighGUI window titled `"img"`.
7. **Key Polling (`waitKey(40)`) & Hardware Release (`Lines 14–18`)**
   - `h = cv2.waitKey(40) & 0xFF` pauses `40 ms` per loop iteration (`~25 FPS` ceiling minus detection time) to pump GUI events and masks the keycode with `0xFF` to isolate the low 8-bit ASCII byte.
   - `if h == 20: break` exits the loop when key code `20` (`0x14`, ASCII `DC4` / **`Ctrl+T`**) is received while the `"img"` window has focus. *(Note: pressing `Esc` yields `27` / `0x1B`, which does not equal `20` and keeps the scanner running.)*
   - Once exited, `b.release()` frees webcam device `0` and `cv2.destroyAllWindows()` closes the `"img"` window cleanly.

### Component & Parameter Breakdown

| Code in `face.py` | OpenCV API / Argument | Purpose &amp; Runtime Effect |
| :--- | :--- | :--- |
| `a = cv2.CascadeClassifier(...)` | `"haarcascade_frontalface_default.xml"` | Loads `25`-stage Haar frontal-face cascade (`24×24` base window, `2,913` trees) |
| `b = cv2.VideoCapture(0)` | Device index `0` | Opens the system's primary webcam feed in BGR color format |
| `f = cv2.cvtColor(..., ...)` | `cv2.COLOR_BGR2GRAY` | Converts BGR frame `d_image` to 8-bit grayscale `f` for Haar integral-image evaluation |
| `g = a.detectMultiScale(...)` | `f, 1.3, 6` | Multi-scale scan (`scaleFactor=1.3`, `minNeighbors=6`) returning `(x1, y1, w1, h1)` boxes |
| `cv2.rectangle(...)` | `(0, 0, 255), 5` | Draws a `5 px` solid red BGR rectangle around every face in `g` |
| `cv2.imshow("img", d_image)` | Window `"img"` | Renders the live annotated frame in a native OS window |
| `h = cv2.waitKey(40) & 0xFF` | `40 ms` wait, `h == 20` check | Polls keyboard at `40 ms` cadence; breaks on `20` (`Ctrl+T` / `0x14`), then runs `b.release()` &amp; `cv2.destroyAllWindows()` |

### Logic Flow

```mermaid
flowchart TD
    A["Run python face.py"] --> B["Load haarcascade_frontalface_default.xml via cv2.CascadeClassifier()"]
    B --> C["Open default webcam stream: b = cv2.VideoCapture(0)"]
    C --> D["Read frame: c_break, d_image = b.read()"]
    D --> E["Convert BGR -> Grayscale: f = cv2.cvtColor(d_image, cv2.COLOR_BGR2GRAY)"]
    E --> F["Scan pyramid: g = a.detectMultiScale(f, 1.3, 6)"]
    F --> G{"Faces detected in g?"}
    G -- "1 or more (x1, y1, w1, h1)" --> H["Loop over g & draw 5px red BGR (0,0,255) box on d_image"]
    G -- "Empty ()" --> I["Skip rectangle drawing"]
    H --> J["Display frame in OpenCV window: cv2.imshow('img', d_image)"]
    I --> J
    J --> K["Poll key for 40 ms: h = cv2.waitKey(40) & 0xFF"]
    K --> L{"h == 20 (Ctrl+T / 0x14)?"}
    L -- "No (e.g. -1 or Esc 27)" --> D
    L -- "Yes" --> M["break -> b.release() -> cv2.destroyAllWindows()"]
```

---

## Key Features

- **Real-Time Multi-Face Detection**: Iterates over all bounding rectangles returned by `detectMultiScale(f, 1.3, 6)` so multiple faces in the same webcam frame are framed simultaneously.
- **Tuned False-Positive Suppression**: Uses `minNeighbors=6` with a `25`-stage Haar cascade (`2,913` trees) to filter out background noise while retaining frontal faces across varying scales (`scaleFactor=1.3`).
- **Zero External Cloud Calls**: Executes 100% locally on CPU using OpenCV's built-in Viola–Jones integral-image detector and bundled XML cascades — no GPU, internet connection, or API keys required.
- **High-Visibility Overlay & Clean Teardown**: Draws crisp `5 px` red `(0, 0, 255)` boxes in real time inside the `"img"` window and properly releases `VideoCapture(0)` on exit.
- **Additional Smile Cascade Included**: Ships [`haarcascade_smile.xml`](./haarcascade_smile.xml) (`36×18`, `20` stages, `569` trees) right in the repository for easy extension to smile/expression detection.

---

## Project Structure

```text
face-scanner/
├── docs/
│   ├── demo/
│   │   └── face-scanner-demo.gif                        # Animated live walkthrough of face.py execution
│   └── screenshots/
│       ├── 01-cascade-init-and-webcam-setup.png         # Stage 1: Cascade XML specs & VideoCapture(0) init
│       ├── 02-grayscale-and-haar-detection.png          # Stage 2: BGR2GRAY conversion & detectMultiScale(f, 1.3, 6)
│       ├── 03-live-opencv-window-detection.png          # Stage 3: Real Windows OpenCV "img" standard & close-up captures
│       └── 04-frontal-bounds-and-clean-exit.png         # Stage 4: Backdrop filtering (minNeighbors=6) & Ctrl+T teardown
├── face.py                                              # 18-line real-time OpenCV webcam face scanner script
├── haarcascade_frontalface_default.xml                  # Pre-trained 25-stage frontal face Haar cascade (1.29 MB)
├── haarcascade_smile.xml                                # Pre-trained 20-stage smile Haar cascade (281.9 KB, optional)
└── README.md                                            # Project documentation, demo & working guide
```

---

## Getting Started

### Prerequisites

- **Python 3.10+** (verified on Python `3.13`)
- **OpenCV 4.x (`opencv-python<5`)**:
  > **Compatibility Note:** [`face.py`](./face.py) calls `cv2.CascadeClassifier(...)`, which is included in **OpenCV 4.x** (`opencv-python<5`, verified on `4.14.0`). OpenCV `5.x` (`5.1.0+`) removed `cv2.CascadeClassifier` from the `cv2` module, so pin `<5` when installing via `pip`.
- **Working Webcam** accessible as device index `0` (built-in laptop camera or USB webcam) and an active desktop GUI session for `cv2.imshow("img", ...)`.

### Run Locally

**Windows (PowerShell):**

```powershell
# 1. Clone the repository
git clone https://github.com/Sagarsen2003/face-scanner.git
cd face-scanner

# 2. Install OpenCV 4.x (required for cv2.CascadeClassifier)
pip install "opencv-python<5"

# 3. Run the scanner from the repo root so the XML relative path resolves
python face.py
```

**macOS / Linux (Bash):**

```bash
# 1. Clone the repository
git clone https://github.com/Sagarsen2003/face-scanner.git
cd face-scanner

# 2. Install OpenCV 4.x (required for cv2.CascadeClassifier)
pip install "opencv-python<5"

# 3. Run the scanner from the repo root
python3 face.py
```

### Controls & Usage Tips

- **Window Title**: Opens a live OpenCV desktop window titled **`img`** displaying your webcam feed with `5 px` red boxes around detected frontal faces.
- **Exit Key (`h == 20`)**: Click the `"img"` window to focus it and press **`Ctrl+T`** (ASCII `20` / `0x14`) to break out of the loop, release the webcam, and close the window cleanly. *(Pressing `Esc` sends `27`, so it will not stop the loop; if needed, press `Ctrl+C` in the terminal.)*
- **Camera Permissions**: On Windows/macOS, ensure camera privacy permissions allow Python/Terminal access to your webcam; otherwise `b.read()` returns `(False, None)` and `cv2.cvtColor` will raise an empty-frame assertion error.

---

## Author

**Sagar Sengupta**
- GitHub: [@Sagarsen2003](https://github.com/Sagarsen2003)

*Built with Python and OpenCV Haar Cascades.*
