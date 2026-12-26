import subprocess
import unittest


class StreamTest(unittest.TestCase):
    def run_engine(self, data, *args):
        return subprocess.run(
            ["./rimeon", "24.bin", *args], input=data, capture_output=True
        )

    def test_stream(self):
        x = bytes(27648)
        for value in [0, 64, 128, 192, 255]:
            x = bytes([value]) * 27648
            result = self.run_engine(x * 7, "--memory")
            self.assertEqual(result.returncode, 0)
            rows = [r.split() for r in result.stdout.splitlines()]
            self.assertEqual(len(rows), 7)
            if float(rows[0][3 + int(rows[0][0])]) > 0.81:
                self.assertEqual([int(r[1]) for r in rows], [0, 1, 1, 1, 1, 1, 0])
                self.assertEqual(
                    self.run_engine(
                        x + bytes([255 - value if value != 128 else 0]) * 27648,
                        "--memory",
                    )
                    .stdout.splitlines()[1]
                    .split()[1],
                    b"0",
                )
                break
        else:
            self.fail("No high-confidence fixture")
        self.assertEqual(self.run_engine(b"x").returncode, 3)


if __name__ == "__main__":
    unittest.main()
