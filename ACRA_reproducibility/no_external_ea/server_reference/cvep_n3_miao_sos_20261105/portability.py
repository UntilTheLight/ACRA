"""Same author filter designs; SOS arithmetic only. Upstream file unchanged."""
import importlib.util,sys
from pathlib import Path
import numpy as np
from scipy import signal

ROOT=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('miao_sos_upstream',ROOT/'upstream/fewshotWN.py')
UP=importlib.util.module_from_spec(s);sys.modules[s.name]=UP;s.loader.exec_module(UP)

def sos_filter(clf,x,band):
    if clf.bandmethod==0:
        lo=[6,14,22,30,38,46,54,62,70,78];sl=[4,10,16,24,32,40,48,56,64,72];hi=[90]*10;sh=[100]*10
    elif clf.bandmethod==1:
        lo=[6]*5;sl=[4]*5;hi=[18,26,34,42,50];sh=[24,32,40,48,56]
    elif clf.bandmethod==2:
        lo=[6,14,22,30,38];sl=[4,10,16,24,32];hi=[18,26,34,42,50];sh=[24,32,40,48,56]
    elif clf.bandmethod==3:
        lo=[6,14,22,30,38];sl=[4,10,16,24,32];hi=[18,34,50,50,50];sh=[24,40,56,56,56]
    elif clf.bandmethod==4:
        lo=[6,14,22,30,38];sl=[4,10,16,24,32];hi=[50]*5;sh=[56]*5
    else:raise ValueError(clf.bandmethod)
    wp=np.array([lo[band],hi[band]])/(clf.srate/2)
    ws=np.array([sl[band],sh[band]])/(clf.srate/2)
    order,wn=signal.cheb1ord(wp,ws,3,40)
    sos=signal.cheby1(order,.5,wn,'bandpass',output='sos')
    # scipy filtfilt default padding is3*max(len(a),len(b)); bandpass length2N+1.
    # Explicitly identical padding, not sosfiltfilt-dependent default semantics.
    out=signal.sosfiltfilt(sos,np.asarray(x),axis=-1,padtype='odd',padlen=3*(2*order+1))
    assert np.isfinite(out).all()
    return out

class TTCA(UP.TTCA):
    def filterbank(self,x,freqInx):return sos_filter(self,x,freqInx)
class TTstCCA(UP.TTstCCA):
    def filterbank(self,x,freqInx):return sos_filter(self,x,freqInx)
