

https://github.com/user-attachments/assets/bd76e15a-2fa7-43fd-a300-cb0ef1807be0




# Stereo Canthus-Cross Eye Tracker & Blink-Click Grid

A real-time, webcam-based eye-tracking and hands-free selection interface built in Python. Designed to overcome low-contrast tracking issues on dark irises using standard consumer webcams (with upcoming support for infrared Windows Hello cameras), this project replaces bounding-box pupil ratios with a canthus-anchored coordinate basis, sub-pixel intensity-weighted pupil centroids, stereo vergence decomposition, and timed Eye Aspect Ratio (EAR) blink clicking.

> **Demo Video:** *(Drag and drop your `.mp4` screen recording here in GitHub's README editor to embed a playable video)*


---

## Controls

| Key / Input | Action |
| :--- | :--- |
| **`C`** | Calibrate / lock neutral `(0, 0)` pupil origin (look at center green dot for 20 frames) |
| **`Left` / `Right` Arrows** | Shrink or widen horizontal grid sensitivity (`SPAN_X`) |
| **`Up` / `Down` Arrows** | Shrink or widen vertical grid sensitivity (`SPAN_Y`) |
| **`A`** | Replay the current target color audio prompt |
| **`R`** | Start a new randomized 8-target round |
| **`Space`** | Reset tracker and trigger recalibration |
| **`F11` / `Esc`** | Toggle fullscreen / Exit application |


---

## How It Works

### 1. Canthus-Anchored Rotated Coordinate Basis

Instead of measuring pupil position relative to fixed screen edges or shifting eyelid boxes, the tracker constructs a dynamic local coordinate plane on the user's face on every frame using `dlib` facial landmarks:

* **Scale Ruler ($D$):** The Euclidean distance between the left and right medial canthi (inner eye corners, `dlib` points `39` and `42`). Dividing all pupil offsets by $D$ automatically normalizes for distance from the camera.

* **Head-Tilt Invariant Axes ($\hat{u}_x, \hat{u}_y$):** A unit vector $\hat{u}_x$ connects the two inner canthi, while $\hat{u}_y$ sits perpendicular to it. Projecting pupil vectors onto $(\hat{u}_x, \hat{u}_y)$ via dot products keeps horizontal and vertical gaze decoupled even when the user tilts their head.

* **Per-User Origin Calibration:** Pressing `C` averages 15 resting frames while looking at the center target to lock `(0.0, 0.0)` onto the user's neutral pupil resting position.

### 2. Sub-Pixel Dark-Pixel Intensity Centroid
Within a tight region of interest bounded horizontally between each eye's medial and lateral canthi (`36`/`39` and `42`/`45`), the tracker applies a Gaussian blur and computes an inverted-intensity weighted center of mass over pixels within a dark threshold margin of $I_{\min}$. This provides smooth, sub-pixel tracking without binary threshold jitter.

### 3. Stereo Gaze & Vergence Decomposition

Individual normalized horizontal pupil deltas $(\Delta x_L, \Delta x_R)$ are decomposed into conjugate gaze (version) and depth focus (vergence):
* **Horizontal Gaze:** $\frac{\Delta x_L + \Delta x_R}{2}$
* **Vergence Angle:** $\Delta x_L - \Delta x_R$ (isolates near/far convergence from left/right panning)

### 4. Timed EAR Blink Clicking & Audio Prompts
* **0.05s Blink Debounce:** Uses the Eye Aspect Ratio (EAR) across eyelid landmarks (`36–47`) paired with a 50 ms duration timer (`time.perf_counter()`) to trigger clicks on deliberate blinks while freezing the pre-blink cursor position so eyelid motion never pulls the cursor off target.

* **Asynchronous Audio Prompts:** Uses `winsound` to read out each randomized target color so the user never has to look away from the target grid to check the prompt list.

---

## Setup & Installation

1. **Requirements:** Python 3.10+, `opencv-python`, `dlib`, `numpy`, and `Pillow`.
2. **Audio Prompts (Optional):** Place 16-bit PCM `.wav` files (`red.wav`, `orange.wav`, `yellow.wav`, `green.wav`, `blue.wav`, `black.wav`, `white.wav`, `grey.wav`) inside a `sounds/` directory in the project root.
3. **Run the Demo:**
   ```bash
   Eye_Click_2.py
   ```

---

## Roadmap
* [x] Canthus-anchored coordinate basis & sub-pixel dark-intensity centroid
* [x] Stereo version/vergence separation & `0.05s` EAR blink-clicking
* [x] Asynchronous audio target prompts for hands-free testing
* [ ] 8-point 2nd-order polynomial screen mapping (`np.linalg.lstsq`) to correct spherical corner curvature
* [ ] Infrared (IR) dual-lens camera mode (Lenovo 500 FHD Windows Hello) for dark-iris contrast optimization

---

## Acknowledgments & Attribution

* **Base Landmark Pipeline & Inspiration:** Inspired by [Antoine Lamé's GazeTracking](https://github.com/antoinelame/GazeTracking) (MIT License). This project uses the `dlib` 68-point facial landmark predictor setup from his repository structure while replacing the pupil-tracking and gaze-estimation pipeline with a custom canthus-anchored coordinate basis, intensity-weighted dark-pixel centroid calculation, stereo vergence decomposition, and timed EAR blink detection.

* **Development Assistance:** Built with pair-programming and debugging assistance from Google's AI assistant (Gemini) for structuring the Tkinter UI integration, linear algebra coordinate-basis math, and OpenCV optimization.
