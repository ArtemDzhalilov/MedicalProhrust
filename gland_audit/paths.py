from pathlib import Path
import json,numpy as np
from audit import features
series=['t2w','adc','hbv']
index={}
for f in Path('data/picai_metadata').glob('fold*_index.json'):
 d=json.loads(f.read_text())
 for e in d['entries']:index[Path(e['name']).name]=d,e
locations={}
for dr in [Path('data/processed/article_adc'),Path('outputs/picai_combined/base_adc'),Path('outputs/picai_combined/volumes'),*Path('/tmp').glob('picai*volumes')]:
 for f in dr.rglob('*.mha'):
  n=f.name if f.stem.count('_')==2 else f.stem+'_adc.mha'
  locations[n]=f
def paths(k):
 return [locations.get(k+'_'+s+'.mha') for s in series]
if __name__=='__main__':
 keys=np.load('outputs/single_center_comparison/pred.npz')['case']
 hit=np.array([[p is not None for p in paths(k)] for k in keys])
 print(hit.sum(0),hit.all(1).sum())
 print('GB missing',sum(index[k+'_'+s+'.mha'][1]['compressed_size'] for k in keys for s,p in zip(series,paths(k)) if p is None)/1e9)
