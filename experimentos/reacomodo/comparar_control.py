import json,glob,statistics as st
def lee(run,s):
    try: e=json.load(open(f'resultados/{run}/t{s:04d}/resumen.json'))['utilizacion_media']*100
    except FileNotFoundError: return None
    R=json.load(open(glob.glob(f'resultados/{run}/t{s:04d}/reacomodos_*.json')[0]))
    return e,(R[0]['util_antes']*100 if R else e),[p.get('falla','OK') for r in R for p in r['pruebas']]
g=[];a=[];d=[]
for s in range(61,101):
    r,c=lee('reac_dev_cierre',s),lee('reac_control_asentar',s)
    if not c or not r: print(s,'falta');continue
    assert abs(r[1]-c[1])<1e-6
    g.append(r[0]-r[1]);a.append(c[0]-c[1]);d.append(r[0]-c[0])
    print(s,'reacomodo %+.2f  asentar %+.2f  dif %+.2f'%(g[-1],a[-1],d[-1]),c[2])
for n,x in (('reacomodo',g),('asentar',a),('dif',d)): print(n,len(x),'%.2f ± %.2f'%(st.mean(x),st.stdev(x)/len(x)**.5))
