# IRIS 0.23 | CPU photo classification
 
IRIS classifies a photo as background, person, car or bicycle. Version 0.23 fine-tunes our 117,300-parameter CNN on 855 photos.

## Held-out web photos (194)

| Version | Accuracy | Median CPU latency | Peak process RSS |
|---|---:|---:|---:|
| 0.22 | 78.35% | 2.218 ms | 293.25 MiB |
| 0.23 | 88.14% | 2.171 ms | 293.26 MiB |

Single Xeon core, preprocessed inputs. Timing differences are small. Bicycle recall improved from 36/52 to 49/52, background from 33/51 to 40/51. Person recall fell from 32/40 to 31/40. Web labels are approximate and camera independence is unverified. See [Turkish report](IRIS-0.23.html).

## Quick start
Run inside this directory with Linux Python 3.12. Only use trusted weights.

    python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
    python infer.py photo.jpg
    python report.py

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
