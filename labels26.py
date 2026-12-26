from review25 import truth as old

names = [
    "Otopark",
    "Koridor",
    "Açık alan",
    "Yaya yolu",
    "Masa",
    "Market",
    "İş sahası",
    "Yürü ve dur",
    "Araç yolu",
]


names.extend(
    ["Masa · devam", "Market · devam", "İş sahası · devam", "Yürü ve dur · devam"]
)


def label(i, j):
    if i == 9:
        return -1 if j == 128 else int(j < 128)
    if i == 10:
        return -1 if 40 <= j < 64 else int(j >= 64)
    if i == 11:
        return 1
    if i == 12:
        return -1 if j == 8 else int(j >= 16)
    if i < 4:
        return old(i, j)
    if (i, j) in [(6, 144), (6, 152), (7, 40), (7, 232)]:
        return -1
    return int(
        (i == 4 and (64 <= j <= 192 or j >= 232))
        or (i == 6 and j >= 160)
        or (i == 7 and 48 <= j <= 224)
    )
