EAR_THRESHOLD = 0.22
BLINK_MAX_FRAMES = 6
DROWSY_MIN_FRAMES = 15

EYE_STATUS_OPEN = "OPEN"
EYE_STATUS_BLINKING = "BLINKING"
EYE_STATUS_CLOSED = "CLOSED"
EYE_STATUS_DROWSY = "DROWSY_CLOSURE"

# MediaPipe Face Mesh eye landmark indices for EAR (6 points per eye)
# p1 = outer corner, p2 = upper-outer, p3 = upper-inner,
# p4 = inner corner, p5 = lower-inner, p6 = lower-outer
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
