"""Build the offline image tester from this checkout. See LAB.md for dependencies and model sources."""
from pathlib import Path
import ziglang,base64, tempfile,sys,subprocess
def b64(b):return base64.b64encode(b).decode()
def build(d, focus=False):
    engine=Path("rimeon.cpp").read_text()
    core=engine[engine.index("alignas(64)"):engine.index("  float m = *max_element")]
    src="""
using Frame=unsigned char[96*96*3];
struct Scores{float data[4];float& operator[](int x){return data[x];}};
inline int min(int x,int y){return x<y?x:y;}
inline int max(int x,int y){return x>y?x:y;}
inline float max(float x,float y){return x>y?x:y;}
inline void copy_n(const float*a,int n,float*b){while(n--)*b++=*a++;}
inline void fill_n(float*a,int n,float v){while(n--)*a++=v;}
int flips[2]={0,1};
""" +core.replace("flip : {0, 1}", "flip : flips")+"""
return z;
}
static Frame input;static Scores result;
extern "C" float* weights(){return model;}
extern "C" unsigned char* pixels(){return input;}
extern "C" float* infer(){result=predict(input);return result.data;}
"""
    exports=[]
    if focus:
        src+=Path("focus28.h").read_text()+"""
extern "C" float* retina(){return eye;}
extern "C" float* gains(){return intensity;}
extern "C" int point(){return peak;}
extern "C" float* scan(){result=focus28(input);return result.data;}
"""
        exports=['-Wl,--export='+n for n in ('retina','gains','point','scan')]
    if focus=='v2':
        src+=Path('focus29.h').read_text()+"""
static Field29 field;
extern "C" unsigned char* hiRes(){return field;}
extern "C" float* head(){return spatial29;}
extern "C" float* options(){return settings29;}
extern "C" float* heat(){return gains29;}
extern "C" int* info(){return info29;}
extern "C" float* scan29(int mode){
  result=retina29(input,field,mode);
  return result.data;
}
"""
        exports+=['-Wl,--export='+n for n in ('hiRes','head','options','heat','info','scan29')]
    (d/'infer.cpp').write_text(src)
    subprocess.run([str(Path(ziglang.__file__).with_name('zig')),'cc','-target','wasm32-freestanding','-O3','-std=c++17','-nostdlib','-ffast-math','-Wl,--no-entry','-Wl,--export=weights','-Wl,--export=pixels','-Wl,--export=infer',*exports,'-Wl,--export-memory','-Wl,--strip-all','-o',str(d/'infer.wasm'),str(d/'infer.cpp')],check=True)
    return b64((d/'infer.wasm').read_bytes())
if __name__=='__main__':
    from pack_detail import build_detail
    from weights27 import decode
    html=Path('lab.template.html').read_text()
    html=html.replace('@@apache@@',Path('Apache-2.0.txt').read_text())
    with tempfile.TemporaryDirectory() as d:
        html=html.replace('@@wasm@@',build(Path(d)))
        module,data=build_detail(Path(d))
        html=html.replace('@@detailModule@@',b64(module)).replace('@@detailData@@',b64(data))
    for n in ('bike','park','walker','car'):
        html=html.replace('@@'+n+'@@',b64(subprocess.check_output(['convert',n+'.png','-quality','90','webp:-'])))
    html=html.replace('@@model@@',b64(Path('24.bin').read_bytes()[8:])).replace('@@license@@',Path('LICENSE').read_text())
    html=html.replace('@@model27@@',b64(decode()[8:]))
    assert '@@' not in html
    Path(sys.argv[1]).write_text(html)
