from pathlib import Path
from playwright.sync_api import sync_playwright
import sys

def smoke(html,exe=None,image=None):
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=exe)
        t=browser.new_page(viewport={'width':1240,'height':920})
        t.context.set_offline(True)
        t.set_default_timeout(12000)
        errors=[]
        t.on('pageerror',lambda err:errors.append(str(err)))
        t.goto(Path(html).resolve().as_uri())
        t.wait_for_selector('#results h2')
        for i in range(4):
            t.locator('#samples button').nth(i).click()
            title=t.locator('#samples img').nth(i).get_attribute('alt')
            t.locator('#name',has_text=title+' örneği').wait_for()
            print(title,t.locator('h2').all_inner_texts())
            assert t.evaluate('gains.length===36 && peak>=0 && peak<36 && Math.abs(gains.reduce((a,b)=>a+b)-36)<.001')
        t.check('#map')
        t.uncheck('#mark')
        t.check('#mark')
        if image:
            t.set_input_files('#file',image)
            t.locator('#name',has_text=Path(image).name).wait_for()
            print(t.inner_text('#results'),t.inner_text('#focus'))
        assert t.inner_text('#error')==''
        t.set_viewport_size({'width':390,'height':844})
        assert t.evaluate('document.documentElement.scrollWidth<=390')
        assert not errors,errors
        browser.close()

if __name__=='__main__':smoke(*sys.argv[1:])
