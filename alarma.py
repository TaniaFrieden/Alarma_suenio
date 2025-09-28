import cv2
import mediapipe as mp
import pygame
import numpy as np
from collections import deque
from time import perf_counter

# =========================
# Parámetros
# =========================
EAR_THRESHOLD    = 0.20     # Umbral EAR para ojo cerrado
CONSEC_FRAMES    = 50       # Frames consecutivos para activar alarma
CAM_INDEX        = 0        
RES_W, RES_H     = 640, 480 
PROCESS_EVERY    = 1        
REFINE_LANDMARKS = False   
DRAW_LANDMARKS   = True    # Dibujar puntos de los ojos
WINDOW_NAME      = "Detector de Somnolencia"

LEFT_EYE_IDX  = np.array([33, 160, 158, 133, 153, 144], dtype=np.int32)
RIGHT_EYE_IDX = np.array([362, 385, 387, 263, 373, 380], dtype=np.int32)

# =========================
# Utiles
# =========================
def eye_aspect_ratio_np(landmarks, idxs, frame_w, frame_h):
    """
    EAR vectorizado: (||p2-p6|| + ||p3-p5||) / (2*||p1-p4||)
    """
    sel = np.array([[landmarks[i].x, landmarks[i].y] for i in idxs], dtype=np.float32)
    sel[:, 0] *= frame_w
    sel[:, 1] *= frame_h
    A = np.linalg.norm(sel[1] - sel[5])
    B = np.linalg.norm(sel[2] - sel[4])
    C = np.linalg.norm(sel[0] - sel[3])
    return (A + B) / (2.0 * C + 1e-9)  # evita division por cero

def draw_eye_points(frame, landmarks, idxs, frame_w, frame_h, color=(0, 255, 0)):
    if not DRAW_LANDMARKS:
        return
    for i in idxs:
        x = int(landmarks[i].x * frame_w)
        y = int(landmarks[i].y * frame_h)
        cv2.circle(frame, (x, y), 1, color, -1, lineType=cv2.LINE_AA)

def put_text(frame, s, org, scale=0.7, color=(255,255,255), thick=2):
    cv2.putText(frame, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

# =========================
# Inicializacion
# =========================
pygame.mixer.init()
pygame.mixer.music.load("alarma.mp3")

cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  RES_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RES_H)
cap.set(cv2.CAP_PROP_FPS, 30)

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

mp_face = mp.solutions.face_mesh

closed_frames = 0
frame_count   = 0
fps_hist      = deque(maxlen=30)
t_last        = perf_counter()

try:
    with mp_face.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=REFINE_LANDMARKS,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_count += 1
            h, w = frame.shape[:2]

            results = None
            if frame_count % PROCESS_EVERY == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(rgb)

            ear = None
            if results and results.multi_face_landmarks:
                lm = results.multi_face_landmarks[0].landmark
                ear_left  = eye_aspect_ratio_np(lm, LEFT_EYE_IDX,  w, h)
                ear_right = eye_aspect_ratio_np(lm, RIGHT_EYE_IDX, w, h)
                ear = (ear_left + ear_right) / 2.0

                draw_eye_points(frame, lm, LEFT_EYE_IDX,  w, h)
                draw_eye_points(frame, lm, RIGHT_EYE_IDX, w, h)

                if ear < EAR_THRESHOLD:
                    closed_frames += PROCESS_EVERY
                    put_text(frame, f"Ojos cerrados: {closed_frames}", (20, 30), 0.8, (0, 0, 255), 2)
                    if closed_frames >= CONSEC_FRAMES:
                        put_text(frame, "ALERTA: Despertateeeee!", (20, 70), 1.0, (0, 0, 255), 3)
                        if not pygame.mixer.music.get_busy():
                            pygame.mixer.music.play(-1)
                else:
                    closed_frames = 0
                    if pygame.mixer.music.get_busy():
                        pygame.mixer.music.stop()

                put_text(frame, f"EAR: {ear:.3f}", (20, h - 20))

            t_now = perf_counter()
            fps_hist.append(1.0 / max(t_now - t_last, 1e-6))
            t_last = t_now
            fps = np.mean(fps_hist) if fps_hist else 0.0
            put_text(frame, f"FPS: {fps:.1f}", (w - 140, 30))

            cv2.imshow(WINDOW_NAME, frame)

            # Salida 
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()
    if pygame.mixer.get_init():
        try:
            pygame.mixer.music.stop()
        finally:
            pygame.mixer.quit()
