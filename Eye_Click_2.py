from collections import deque
import os
import random
import statistics
import time
import tkinter as tk
import cv2
import dlib
import winsound
import numpy as np
from PIL import Image, ImageTk

# --- TUNABLE SPAN SENSITIVITY ---
# Half-width and half-height of your 3x3 grid in normalized canthus units.
# Smaller values = less eye movement needed to reach outer squares.
# You can adjust these live with Left/Right/Up/Down arrow keys!
SPAN_X = 0.055
SPAN_Y = 0.040

CELLS = [
    ("Red", "#e53935", "white"),
    ("Orange", "#fb8c00", "black"),
    ("Yellow", "#fdd835", "black"),
    ("Green", "#43a047", "black"),
    None,
    ("Blue", "#1e88e5", "white"),
    ("Black", "#000000", "white"),
    ("White", "#ffffff", "black"),
    ("Grey", "#808080", "white"),
]


class StereoGazeTracker:
    def __init__(self, arm_ratio=0.35, dark_margin=28, ear_thresh=0.21, min_blink_sec=0.05):
        predictor_path = os.path.join("gaze_tracking", "trained_models", "shape_predictor_68_face_landmarks.dat")
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(predictor_path)

        self.arm_ratio = arm_ratio
        self.dark_margin = dark_margin
        self.ear_thresh = ear_thresh
        self.min_blink_sec = min_blink_sec  # 1/20th second

        self.neutral_left = np.array([0.0, 0.0])
        self.neutral_right = np.array([0.0, 0.0])
        self.calibrated = False

        # Multi-frame calibration buffer
        self.calibrating = False
        self.calib_samples_l = []
        self.calib_samples_r = []

        # Blink state
        self.blink_start_time = None
        self.is_blinking = False

    def start_calibration(self):
        self.calibrating = True
        self.calib_samples_l.clear()
        self.calib_samples_r.clear()

    def get_basis(self, landmarks):
        c_left = np.array([landmarks.part(39).x, landmarks.part(39).y], dtype=float)
        c_right = np.array([landmarks.part(42).x, landmarks.part(42).y], dtype=float)
        lat_left = np.array([landmarks.part(36).x, landmarks.part(36).y], dtype=float)
        lat_right = np.array([landmarks.part(45).x, landmarks.part(45).y], dtype=float)

        vec = c_right - c_left
        scale_d = np.linalg.norm(vec)
        if scale_d < 1e-5:
            return None

        u_x = vec / scale_d
        u_y = np.array([-u_x[1], u_x[0]])
        return c_left, c_right, lat_left, lat_right, u_x, u_y, scale_d

    def compute_ear(self, landmarks, indices):
        pts = [np.array([landmarks.part(i).x, landmarks.part(i).y], dtype=float) for i in indices]
        vert_1 = np.linalg.norm(pts[1] - pts[5])
        vert_2 = np.linalg.norm(pts[2] - pts[4])
        horiz = np.linalg.norm(pts[0] - pts[3])
        if horiz < 1e-5:
            return 0.0
        return (vert_1 + vert_2) / (2.0 * horiz)

    def update_blink_state(self, landmarks):
        left_ear = self.compute_ear(landmarks, [36, 37, 38, 39, 40, 41])
        right_ear = self.compute_ear(landmarks, [42, 43, 44, 45, 46, 47])
        avg_ear = (left_ear + right_ear) * 0.5

        now = time.perf_counter()
        if avg_ear < self.ear_thresh:
            if self.blink_start_time is None:
                self.blink_start_time = now
            if (now - self.blink_start_time) >= self.min_blink_sec:
                self.is_blinking = True
        else:
            self.blink_start_time = None
            self.is_blinking = False

        return self.is_blinking

    def find_pupil_centroid(self, gray, medial_pt, lateral_pt, scale_d):
        h, w = gray.shape
        eye_width = np.linalg.norm(lateral_pt - medial_pt)
        pad_x = eye_width * 0.12
        pad_y = scale_d * 0.18

        x1 = max(0, int(min(medial_pt[0], lateral_pt[0]) + pad_x))
        x2 = min(w, int(max(medial_pt[0], lateral_pt[0]) - pad_x))
        mid_y = (medial_pt[1] + lateral_pt[1]) * 0.5
        y1 = max(0, int(mid_y - pad_y))
        y2 = min(h, int(mid_y + pad_y))

        if x2 <= x1 + 4 or y2 <= y1 + 4:
            return None, None

        roi = gray[y1:y2, x1:x2]
        roi_blur = cv2.GaussianBlur(roi, (5, 5), 0)

        min_val = float(np.min(roi_blur))
        thresh_val = min_val + self.dark_margin

        weights = np.clip(thresh_val - roi_blur.astype(float), 0, None)
        total_weight = np.sum(weights)
        if total_weight < 1e-3:
            return None, (x1, y1, x2, y2)

        yy, xx = np.indices(roi_blur.shape)
        cx = x1 + np.sum(xx * weights) / total_weight
        cy = y1 + np.sum(yy * weights) / total_weight

        return np.array([cx, cy]), (x1, y1, x2, y2)

    def project_point(self, canthus, pt, u_x, u_y, scale_d):
        rel = np.array(pt, dtype=float) - canthus
        return np.array([np.dot(rel, u_x) / scale_d, np.dot(rel, u_y) / scale_d])

    def draw_cross(self, frame, origin_px, u_x, u_y, scale_d, color=(0, 255, 0)):
        arm_len = scale_d * self.arm_ratio
        x_start = tuple((origin_px - u_x * arm_len).astype(int))
        x_end = tuple((origin_px + u_x * arm_len).astype(int))
        y_start = tuple((origin_px - u_y * arm_len).astype(int))
        y_end = tuple((origin_px + u_y * arm_len).astype(int))

        cv2.line(frame, x_start, x_end, color, 1, cv2.LINE_AA)
        cv2.line(frame, y_start, y_end, color, 1, cv2.LINE_AA)
        cv2.circle(frame, tuple(origin_px.astype(int)), 2, color, -1, cv2.LINE_AA)

    def process_frame(self, frame):
        """Processes mirrored BGR frame; returns (annotated_frame, gaze_xy, vergence, is_blinking)."""
        annotated = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector(gray, 0)

        if len(faces) == 0:
            return annotated, None, None, False

        landmarks = self.predictor(gray, faces[0])
        basis = self.get_basis(landmarks)
        is_blinking = self.update_blink_state(landmarks)

        if basis is None:
            return annotated, None, None, is_blinking

        c_left, c_right, lat_left, lat_right, u_x, u_y, scale_d = basis

        # Draw lime green canthus-anchored crosshairs
        origin_l = c_left + (self.neutral_left[0] * u_x + self.neutral_left[1] * u_y) * scale_d
        origin_r = c_right + (self.neutral_right[0] * u_x + self.neutral_right[1] * u_y) * scale_d
        self.draw_cross(annotated, origin_l, u_x, u_y, scale_d)
        self.draw_cross(annotated, origin_r, u_x, u_y, scale_d)

        if is_blinking:
            return annotated, None, None, True

        pupil_l, roi_l = self.find_pupil_centroid(gray, c_left, lat_left, scale_d)
        pupil_r, roi_r = self.find_pupil_centroid(gray, c_right, lat_right, scale_d)

        if roi_l:
            cv2.rectangle(annotated, (roi_l[0], roi_l[1]), (roi_l[2], roi_l[3]), (255, 180, 0), 1)
        if roi_r:
            cv2.rectangle(annotated, (roi_r[0], roi_r[1]), (roi_r[2], roi_r[3]), (255, 180, 0), 1)

        if pupil_l is None or pupil_r is None:
            return annotated, None, None, False

        cv2.circle(annotated, tuple(pupil_l.astype(int)), 3, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(annotated, tuple(pupil_r.astype(int)), 3, (0, 0, 255), -1, cv2.LINE_AA)

        raw_l = self.project_point(c_left, pupil_l, u_x, u_y, scale_d)
        raw_r = self.project_point(c_right, pupil_r, u_x, u_y, scale_d)

        if self.calibrating:
            self.calib_samples_l.append(raw_l)
            self.calib_samples_r.append(raw_r)
            if len(self.calib_samples_l) >= 15:
                self.neutral_left = np.mean(self.calib_samples_l, axis=0)
                self.neutral_right = np.mean(self.calib_samples_r, axis=0)
                self.calibrated = True
                self.calibrating = False

        delta_l = raw_l - self.neutral_left
        delta_r = raw_r - self.neutral_right

        gaze_x = (delta_l[0] + delta_r[0]) * 0.5
        gaze_y = (delta_l[1] + delta_r[1]) * 0.5
        vergence = delta_l[0] - delta_r[0]

        return annotated, (gaze_x, gaze_y), vergence, False


class GridDemo:
    def __init__(self, root):
        self.root = root
        self.root.title("Stereo Canthus Gaze Grid")
        self.root.attributes("-fullscreen", True)

        self.gaze_history = deque(maxlen=15)
        self.span_x = SPAN_X
        self.span_y = SPAN_Y

        self.canvas = tk.Canvas(root, background="#202020", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        self.running = True
        self.selected = None
        self.hovered_cell = None
        self.targets = [cell for cell in CELLS if cell is not None]
        random.shuffle(self.targets)
        self.responses = []

        # Gaze & Blink tracking state
        self.gaze_position = None
        self.pre_blink_position = None
        self.previous_blink = False
        self.last_blink_click = 0.0
        self.blink_cooldown = 0.65

        self.photo = None
        self.tracker = StereoGazeTracker(dark_margin=28, ear_thresh=0.21, min_blink_sec=0.05)
        self.camera = cv2.VideoCapture(0)
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        # Key & mouse bindings
        self.root.bind("<c>", self.recenter_calibration)
        self.root.bind("<C>", self.recenter_calibration)
        self.root.bind("<space>", self.refresh_tracker)
        self.root.bind("<r>", self.restart_round)
        self.root.bind("<R>", self.restart_round)
        self.root.bind("<Escape>", self.close)
        self.root.bind("<F11>", self.toggle_fullscreen)

        # Live span sensitivity tuning with arrow keys
        self.root.bind("<Left>", lambda e: self.adjust_span(-0.005, 0))
        self.root.bind("<Right>", lambda e: self.adjust_span(0.005, 0))
        self.root.bind("<Up>", lambda e: self.adjust_span(0, -0.005))
        self.root.bind("<Down>", lambda e: self.adjust_span(0, 0.005))

        self.canvas.bind("<Button-1>", self.on_click)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        if not self.camera.isOpened():
            self.camera.release()
            self.root.destroy()
            raise RuntimeError("Could not open the webcam.")
        self.root.after(50, self.update)
        self.root.after(600, self.speak_current_target)
        self.root.bind("<a>", self.speak_current_target)
        self.root.bind("<A>", self.speak_current_target)


    def adjust_span(self, dx, dy):
        self.span_x = max(0.015, self.span_x + dx)
        self.span_y = max(0.015, self.span_y + dy)

        print(f"Updated Grid Span -> X: ±{self.span_x:.3f}, Y: ±{self.span_y:.3f}")

    def recenter_calibration(self, event=None):
        """Stare at the center webcam square and press C to zero out your crosshairs."""
        self.gaze_history.clear()
        self.tracker.start_calibration()
        print("Calibrating center origin (15 frames)...")

    def gaze_to_screen(self, gaze_x, gaze_y):
        """Map normalized stereo gaze deltas onto the centered 3x3 grid."""
        left, top, size = self.geometry()
        grid_side = size * 3

        # Map [-span_x, +span_x] -> [0.0, 1.0] (center = 0.5)
        norm_x = 0.5 + (gaze_x / (2.0 * self.span_x))
        norm_y = 0.5 + (gaze_y / (2.0 * self.span_y))
        norm_x = max(0.0, min(1.0, norm_x))
        norm_y = max(0.0, min(1.0, norm_y))
        target_x = left + norm_x * grid_side
        target_y = top + norm_y * grid_side
        return target_x, target_y

    def refresh_tracker(self, event=None):
        self.gaze_history.clear()
        self.gaze_position = None
        self.pre_blink_position = None
        self.hovered_cell = None
        self.tracker.start_calibration()

        print("Tracker reset & recalibrating...")

    def cell_at_position(self, x, y):
        left, top, size = self.geometry()
        grid_side = size * 3
        if not (left <= x <= left + grid_side and top <= y <= top + grid_side):
            return None
        col = min(2, max(0, int((x - left) // size)))
        row = min(2, max(0, int((y - top) // size)))
        return row * 3 + col
    
    def speak_current_target(self, event=None):
        """Play the WAV file for the next target color asynchronously."""
        next_idx = len(self.responses)
        if next_idx < len(self.targets):
            color_name = self.targets[next_idx][0].lower()
            wav_path = os.path.join("sounds", f"{color_name}.wav")
            if os.path.exists(wav_path):
                winsound.PlaySound(wav_path, winsound.SND_FILENAME | winsound.SND_ASYNC)


    def select_cell(self, index):
        if index is None or CELLS[index] is None:
            return
        self.selected = index
        if len(self.responses) < len(self.targets):
            self.responses.append(CELLS[index])
            self.speak_current_target()

    def on_click(self, event):
        self.select_cell(self.cell_at_position(event.x, event.y))

    def draw_side_lists(self):
        left, top, size = self.geometry()
        grid_side = size * 3
        width = self.canvas.winfo_width()
        left_margin = left
        right_margin = width - (left + grid_side)
        available_width = min(left_margin, right_margin)
        if available_width < 70:
            return
        left_x = left_margin / 2
        right_x = left + grid_side + right_margin / 2
        text_width = max(40, int(available_width - 20))
        font_size = max(12, min(30, int(available_width / 7)))
        title_size = max(12, min(22, int(available_width / 10)))
        row_height = grid_side / 10
        for x, heading in ((left_x, "LOOK / BLINK"), (right_x, "YOUR CLICKS")):
            self.canvas.create_text(
                x, top + row_height * 0.5, text=heading, fill="white",
                font=("Arial", title_size, "bold"), width=text_width, justify="center"
            )

        for index, target in enumerate(self.targets):
            y = top + row_height * (index + 1.5)
            name, background, _ = target
            instruction_color = "white" if name == "Black" else background
            self.canvas.create_text(
                left_x, y, text=f"{index + 1}. {name}", fill=instruction_color,
                font=("Arial", font_size, "bold"), width=text_width, justify="center"
            )
            if index == len(self.responses):
                self.canvas.create_rectangle(
                    5, y - row_height * 0.42, left_margin - 5, y + row_height * 0.42,
                    outline="white", width=2
                )

            if index < len(self.responses):
                response = self.responses[index]
                response_name, response_background, _ = response
                response_color = "white" if response_name == "Black" else response_background
                response_text = f"{index + 1}. {response_name}"
            else:
                response_color = "#aaaaaa"
                response_text = f"{index + 1}. —"
            self.canvas.create_text(
                right_x, y, text=response_text, fill=response_color,
                font=("Arial", font_size, "bold"), width=text_width, justify="center"
            )

        footer = "Round complete | R: new" if len(self.responses) == len(self.targets) else "C: calibrate | Arrows: span | R: reset"
        self.canvas.create_text(
            right_x, top + row_height * 9.5, text=footer, fill="white",
            font=("Arial", max(10, title_size - 4)), width=text_width, justify="center"
        )

    def restart_round(self, event=None):
        random.shuffle(self.targets)
        self.responses.clear()
        self.selected = None
        self.previous_blink = False
        self.pre_blink_position = None
        self.last_blink_click = time.monotonic()
        self.speak_current_target()

    def geometry(self):
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        side = min(width, height)
        left = (width - side) / 2
        top = (height - side) / 2
        return left, top, side / 3

    def draw_grid(self):
        self.canvas.delete("all")
        left, top, size = self.geometry()
        for index, cell in enumerate(CELLS):
            row, column = divmod(index, 3)
            x1 = left + column * size
            y1 = top + row * size
            x2 = x1 + size
            y2 = y1 + size
            background = "#101010" if cell is None else cell[1]
            self.canvas.create_rectangle(x1, y1, x2, y2, fill=background, outline="#404040", width=2)
            if cell is not None:
                name, _, text_color = cell
                label = name
                if self.hovered_cell == index and self.selected != index:
                    self.canvas.create_rectangle(x1 + 6, y1 + 6, x2 - 6, y2 - 6, outline="#00ffff", width=4)
                if self.selected == index:
                    label += "\nSELECTED"
                    self.canvas.create_rectangle(x1 + 8, y1 + 8, x2 - 8, y2 - 8, outline=text_color, width=5)
                self.canvas.create_text(
                    (x1 + x2) / 2, (y1 + y2) / 2, text=label, fill=text_color,
                    font=("Arial", max(12, int(size / 10)), "bold"), justify="center"
                )

    def show_video(self, frame, status):
        left, top, size = self.geometry()
        available = max(1, int(size - 12))
        height, width = frame.shape[:2]
        scale = min(available / width, available / height)
        new_w = max(1, int(width * scale))
        new_h = max(1, int(height * scale))
        resized = cv2.resize(frame, (new_w, new_h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        center_x = left + size * 1.5
        center_y = top + size * 1.5
        self.canvas.create_image(center_x, center_y, image=self.photo)
        # Draw a small target dot at the exact center of the webcam square for easy 'C' calibration
        self.canvas.create_oval(center_x - 4, center_y - 4, center_x + 4, center_y + 4, fill="#00ff00", outline="")
        self.canvas.create_text(
            center_x, top + size * 2 - 16, text=status, fill="#00ff00", font=("Arial", 10, "bold")
        )

    def draw_gaze_cursor(self):
        if self.gaze_position is None:
            return
        gx, gy = self.gaze_position
        r = 12
        self.canvas.create_oval(gx - r, gy - r, gx + r, gy + r, outline="#00ffff", width=3)
        self.canvas.create_oval(gx - (r - 3), gy - (r - 3), gx + (r - 3), gy + (r - 3), outline="#000000", width=2)

    def update(self):
        if not self.running:
            return
        try:
            ret, frame = self.camera.read()
            if ret:
                # Mirror horizontally BEFORE tracking so looking right = +gaze_x
                frame = cv2.flip(frame, 1)
                annotated, gaze_xy, vergence, is_blinking = self.tracker.process_frame(frame)
                now = time.monotonic()

                if self.tracker.calibrating:
                    status = f"CALIBRATING ({len(self.tracker.calib_samples_l)}/15)..."
                elif is_blinking:
                    status = "BLINK CLICK!"
                    if not self.previous_blink and (now - self.last_blink_click) > self.blink_cooldown:
                        click_pos = self.pre_blink_position or self.gaze_position
                        if click_pos is not None:
                            self.select_cell(self.cell_at_position(*click_pos))
                            self.last_blink_click = now
                elif gaze_xy is not None:
                    raw_x, raw_y = self.gaze_to_screen(*gaze_xy)
                    self.gaze_history.append((raw_x, raw_y))
                    median_x = statistics.median(pt[0] for pt in self.gaze_history)
                    median_y = statistics.median(pt[1] for pt in self.gaze_history)
                    self.gaze_position = (median_x, median_y)
                    self.pre_blink_position = self.gaze_position
                    self.hovered_cell = self.cell_at_position(*self.gaze_position)
                    prefix = "" if self.tracker.calibrated else "[Press C] "
                    status = f"{prefix}({gaze_xy[0]:+.3f}, {gaze_xy[1]:+.3f}) | V:{vergence:+.3f}"
                else:
                    status = "Searching for eyes..."

                self.previous_blink = bool(is_blinking)
                self.draw_grid()
                self.draw_side_lists()
                self.show_video(annotated, status)
                self.draw_gaze_cursor()
        except Exception as e:
            print(f"Frame glitch skipped: {e}")
        finally:
            if self.running:
                self.root.after(15, self.update)

    def toggle_fullscreen(self, event=None):
        self.root.attributes("-fullscreen", not self.root.attributes("-fullscreen"))

    def close(self, event=None):
        self.running = False
        if self.camera.isOpened():
            self.camera.release()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = GridDemo(root)
    root.mainloop()