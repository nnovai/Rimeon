"""Offline browser regression. Usage: python test_detail.py lab.html [chromium]"""
import base64
import hashlib
import json
import statistics
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

EVALUATE = """async url=>{
 const first = $('mode').value;
 await loadImage(url, 'test');
 await new Promise(resolve=>requestAnimationFrame(resolve));
 if(first!=='detail'||!scores||$('error').textContent)throw Error('Detail mode failed');
 const detailed = scores, ms = parseFloat($('ms').textContent);
 $('mode').value='fast';
 calculate();
 await new Promise(resolve=>requestAnimationFrame(resolve));
 if(!scores||$('error').textContent)throw Error('Fast mode failed');
 $('mode').value='detail';
 return [[scores,parseFloat($('ms').textContent)], [detailed,ms]];
}"""


def test(html, chromium=None):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=chromium)
        page = browser.new_page()
        page.set_default_timeout(15000)
        page.context.set_offline(True)
        page.goto(Path(html).resolve().as_uri())
        page.wait_for_selector(".best")
        print(browser.version, flush=True)
        assert page.inner_text("#trace")
        before = page.inner_text("#bars")
        page.fill("#query", "İnsan var mı?")
        page.press("#query", "Enter")
        assert page.inner_text("#answer").startswith("İnsan")
        assert page.inner_text("#bars") == before
        page.select_option("#mode", "fast")
        page.wait_for_selector(".best")
        assert page.inner_text("#trace") == ""
        page.select_option("#mode", "detail")
        page.wait_for_selector(".best")
        assert before == page.inner_text("#bars")
        trials = []
        for name, digest, y, split in json.loads(Path("data.json").read_text()):
            if split != 3:
                continue
            raw = (Path("..") / name).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == digest
            url = "data:image/jpeg;base64," + base64.b64encode(raw).decode()
            out = page.evaluate(EVALUATE, url)
            assert all(abs(sum(s) - 1) < 1e-6 and min(s) >= 0 for s, ms in out)
            trials.append((y, out))
        assert len(trials) == 194
        for i, mode in enumerate(["fast", "detail"]):
            counts = [[0] * 4 for _ in range(4)]
            times = []
            for y, result in trials:
                scores, ms = result[i]
                counts[y][scores.index(max(scores))] += 1
                times.append(ms)
            print(mode, counts, 'correct',sum(row[k] for k,row in enumerate(counts)),
                  'median ms', statistics.median(times))
        browser.close()


if __name__ == "__main__":
    test(*sys.argv[1:])
