"""Test both photo checkpoints offline. Optional image is never included in the build."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import sys


def smoke(html, executable=None, image=None):
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=executable)
        t = b.new_page(viewport={'width':1230,'height':900})
        t.context.set_offline(True)
        t.set_default_timeout(15000)
        errors = []
        t.on('pageerror',lambda e: errors.append(str(e)))
        t.goto(Path(html).resolve().as_uri())
        t.wait_for_selector('.best')
        if image:
            t.set_input_files('#file',image)
            t.locator('#filename',has_text=Path(image).name).wait_for()
            t.wait_for_selector('.best')
        for mode in ['fast','detail']:
            t.select_option('#mode',mode)
            t.wait_for_selector('.best')
            first = t.inner_text('#bars')
            for revision in ['26','27']:
                t.select_option('#revision',revision)
                t.wait_for_selector('.best')
                assert not t.inner_text('#error')
                print(mode,revision,t.inner_text('#bars').splitlines(),flush=True)
            assert first==t.inner_text('#bars')
        t.fill('#query','İnsan var mı?')
        t.press('#query','Enter')
        assert t.inner_text('#answer').startswith('İnsan') and t.inner_text('#bars')==first
        r = t.locator('#photo').bounding_box()
        t.mouse.move(r['x']+10,r['y']+10)
        t.mouse.down()
        t.mouse.move(r['x']+130,r['y']+130,steps=3)
        t.mouse.up()
        t.wait_for_selector('.best')
        assert t.inner_text('#filename').startswith('Seçim')
        t.click('#reset')
        t.wait_for_selector('.best')
        assert first == t.inner_text('#bars')
        t.set_viewport_size({'width':390,'height':844})
        assert t.evaluate('document.documentElement.scrollWidth')<=390
        assert not errors, errors
        b.close()


if __name__=='__main__':
    smoke(*sys.argv[1:])
