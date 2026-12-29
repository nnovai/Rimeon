"""Offline Chromium UI checks and optional C++ to WebAssembly parity."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import sys

def smoke(html,exe=None,image=None,parity=False):
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=exe)
        t=b.new_page(viewport={'width':1220,'height':930})
        t.set_default_timeout(15000)
        t.context.set_offline(True)
        errors=[]
        t.on('pageerror',lambda e:errors.append(str(e)))
        t.goto(Path(html).resolve().as_uri())
        t.wait_for_selector('.best')
        for i in range(4):
            t.locator('#samples button').nth(i).click()
            title=t.locator('#samples img').nth(i).get_attribute('alt')
            t.locator('#name',has_text=title+' örneği').wait_for()
            print(title,t.inner_text('#answer'),t.inner_text('#focus'),flush=True)
            for v in ('off','map','old','on'):
                t.click('[data-v="'+v+'"]')
                assert t.evaluate('mode')==v
                assert t.evaluate('Math.abs(result[mode].p.reduce((a,b)=>a+b)-1)<.00001')
            assert t.evaluate('result.on.peak>=0&&result.on.peak<36&&Math.abs(result.on.heat.reduce((a,b)=>a+b)-36)<.001')
        t.locator('#samples button').last.click()
        t.locator('#cache',has_text='aynı').wait_for()
        t.click('#again')
        t.locator('#cache',has_text='Yeni hesaplama').wait_for()
        t.click('#force')
        assert t.evaluate('forced&&result.on.reads===2&&result.on.peak!==result.on.second')
        t.click('#force')
        assert t.evaluate('!forced')
        t.uncheck('#memo');assert t.evaluate('last===null')
        t.check('#map');t.uncheck('#mark');t.check('#mark')
        if image:
            t.set_input_files('#file',image)
            t.locator('#name',has_text=Path(image).name).wait_for()
            print(t.inner_text('#compare'), t.inner_text('#focus'),flush=True)
        assert t.inner_text('#error')=='' and not errors,errors
        t.set_viewport_size({'width':390,'height':844})
        assert t.evaluate('document.documentElement.scrollWidth<=390')
        if parity:verify_numeric(t)
        b.close()

def verify_numeric(t):
    import base64,numpy as np
    from bench29 import run,frames
    x=frames('whole')[:80]
    ref,_=run('on',x)
    seen=set()
    worst=0.
    for raw,r in zip(x,ref):
        pred=t.evaluate('''v=>{
         const put=(addr,x)=>new Uint8Array(net.memory.buffer,addr,x.length).set(x);
         const u=bytes(v);
         put(net.weights(),v29.subarray(0,467920));put(net.head(),v29.subarray(467920,468700));
         put(net.options(),v29.subarray(468700));put(net.pixels(),u.subarray(0,27648));put(net.hiRes(),u.subarray(27648));
         return evalNet(()=>net.scan29(2),'on')
        }''',base64.b64encode(raw).decode())
        assert pred['order'][0]==r[0] and pred['peak']==r[1] and pred['reads']==r[7] and pred['second']==r[8]
        seen.add(pred['reads'])
        worst=max(worst,float(abs(np.array(pred['p'])-r[3:7]).max()))
    print('Parity',len(ref),'max absolute error',worst,'local reads',seen)
    assert worst<1.e-4 and seen=={0,1,2}

if __name__=='__main__':
    args=[s for s in sys.argv[1:] if s!='--parity']
    smoke(*args,parity='--parity' in sys.argv)
