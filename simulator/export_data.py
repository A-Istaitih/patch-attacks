"""Export mnist_6_100 weights and the first 20 ERAN MNIST images to simulator/data.json (no torch needed)."""
import zipfile, pickle, numpy as np, json, sys
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P=os.path.join(ROOT,'alpha-beta-CROWN','complete_verifier')+'/'
z=zipfile.ZipFile(P+'models/eran/mnist_6_100_nat.pth')
pre=z.namelist()[0].split('/')[0]
def rebuild(storage, offset, size, stride, *a):
    arr=storage[offset:offset+int(np.prod(size))] if size else storage[offset:offset+1]
    return np.lib.stride_tricks.as_strided(storage[offset:], shape=size, strides=[s*4 for s in stride]).copy() if size else arr
class U(pickle.Unpickler):
    def find_class(self, mod, name):
        if name=='_rebuild_tensor_v2': return rebuild
        if mod=='collections' and name=='OrderedDict':
            import collections; return collections.OrderedDict
        if name.endswith('Storage'): return name
        return super().find_class(mod,name)
    def persistent_load(self, pid):
        _, typ, key, loc, n = pid
        dt={'FloatStorage':np.float32,'LongStorage':np.int64}[typ if isinstance(typ,str) else typ]
        return np.frombuffer(z.read(f'{pre}/data/{key}'), dtype=dt)
sd=U(z.open(f'{pre}/data.pkl')).load()
sd=sd['state_dict'][0]
for k,v in sd.items(): print(k, getattr(v,'shape',v))
X=np.load(P+'datasets/eran/mnist_eran/X_eran.npy'); y=np.load(P+'datasets/eran/mnist_eran/y_eran.npy')
print(X.shape, X.dtype, X.min(), X.max(), y[:20])
layers=[]
keys=[k for k in sd if k.endswith('weight')]
for k in keys:
    W=sd[k]; b=sd[k.replace('weight','bias')]
    layers.append({'W':np.round(W,6).tolist(),'b':np.round(b,6).tolist()})
# forward check
def fwd(x):
    h=x.reshape(-1)
    for i,L in enumerate(layers):
        h=np.array(L['W'])@h+np.array(L['b'])
        if i<len(layers)-1: h=np.maximum(h,0)
    return h
imgs=X[:20].reshape(20,-1)
acc=[int(np.argmax(fwd(imgs[i]))==y[i]) for i in range(20)]
print('pred ok', acc)
json.dump({'layers':layers,'images':np.round(imgs,4).tolist(),'labels':y[:20].tolist()}, open(os.path.join(ROOT,'simulator','data.json'),'w'), separators=(',',':'))
