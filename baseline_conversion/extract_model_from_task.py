import zipfile

task_path = "hand_landmarker.task"
output_path = "hand_landmarks_detector.tflite"

with zipfile.ZipFile(task_path, "r") as task:
    print("Files in task:")
    for name in task.namelist():
        print(name)

    model = task.read("hand_landmarks_detector.tflite")

    with open(output_path, "wb") as f:
        f.write(model)

print(f"Extracted {output_path}")