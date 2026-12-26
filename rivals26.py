from bench26 import record

for k in ["HOG", "MobileNetV2", "people"]:
    record(k, range(9, 13), 1)
