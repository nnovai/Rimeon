# Benchmark protocol

Intel Xeon Platinum 8573C, Linux, one CPU thread pinned to core 0. Each checkpoint ran in two processes, each with 20 warm-up predictions and five shuffled passes over 194 images. Pool timings for median and P95. Average the two peak process RSS readings, including PyTorch and data. Decoding and resizing are excluded.

Web search queries supplied approximate labels with manual filtering. Similar images were screened using grayscale differences, but camera and source overlap remain possible. The old 60-photo pilot is excluded.

The report is reproducible from bundled raw measurements (a,d for 22 and b,c for 23). Rows in data.json contain filename relative to parent, SHA256, class (background, person, car, bike) and split (0 training, 1 validation, 2 legacy test, 3 new test). Test predictions follow split 3 in list order. Times in ms. Memory in MiB. Run logs list epoch, validation log loss and accuracy.

Photos are web thumbnails, not redistributed. Original URLs were not retained. Without the original images, independent retraining and timing on the identical set are not possible. To repeat using the original data, restore paths per manifest. prep.py documents selection from raw candidates (extra then hold). Training and benchmarks overwrite outputs, so run on a copy.

    python fit.py
    taskset -c 0 python bench.py 22 a
    taskset -c 0 python bench.py 23 b
    taskset -c 0 python bench.py 23 c
    taskset -c 0 python bench.py 22 d
    python report.py

A photo-level classifier, not a detector. No frame caching, no mobile measurements. Class 0 was expanded from forest to include empty streets. Never use as a safety system.
queries.json uses [directory][class ID][second filename number minus 20].
