import zipfile

with zipfile.ZipFile("hand_landmarker.task", "r") as z:
    z.extract("hand_landmarks_detector.tflite", ".")

print("Extracted landmark model!")