import unittest, subprocess
from review25 import *


class Test25(unittest.TestCase):
    def test_inputs(self):
        def run(b):
            return subprocess.run(["./retina", "24.bin"], input=b, capture_output=True)

        self.assertEqual(run(b"X").returncode, 3)
        p = run(bytes(256 * 144 * 3 * 10))
        self.assertEqual(p.returncode, 0)
        self.assertEqual([r.split()[0] for r in p.stdout.splitlines()], [b"0"] * 10)

    def test_data(self):
        for k in methods:
            for d in json.loads(Path(k + "25.json").read_text()):
                self.assertEqual(len(d["pred"]), 368)
                self.assertEqual(len(d["us"]), 368)
                self.assertTrue(all(x >= 0 for x in d["us"]))
            self.assertEqual(sum(metrics(k)[:4]), 178)
            self.assertEqual(sum(metrics(k, 288)[:4]), 39)
