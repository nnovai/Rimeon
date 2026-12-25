from core import *
import sys
model=load('23')
for f in sys.argv[1:]:
 im=cv2.imread(f)
 if im is None:raise ValueError(f)
 p=predict(model,tensor([cv2.resize(im,(96,96),interpolation=cv2.INTER_AREA)]))[0]
 print(f,['arka plan','insan','araba','bisiklet'][p.argmax()],p.round(4))
