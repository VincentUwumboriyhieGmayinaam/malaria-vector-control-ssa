"""Build the harmonized spatial (cluster) dataset from all DHS GPS (GE) files."""
from paths import ROOT, ML, RAW  # noqa: E402
import os, zipfile, tempfile, csv
import pandas as pd, geopandas as gpd, numpy as np
SRC=RAW
surv={}
for t in open(f'{ROOT}/surveys.txt').read().strip().split(';'):
    n,i,y,ty,c,lab=t.split('|'); surv[n]=dict(survey_num=n,survey_id=i,survey_year=int(y),survey_type=ty,country=c,survey_year_label=lab)
api={a.split('|')[0]:a.split('|')[1] for a in open(f'{ROOT}/ge_api.txt').read().strip().split(';')}
# survey keys (from the recode files) by survey number
key_by_num={v:k for k,v in (t.split(':') for t in open(f'{ROOT}/key_surv.txt').read().split())}
rows=[];log=[]
for f in sorted(x for x in os.listdir(SRC) if x[2:4]=='GE' and x.endswith('.zip') and 'SR' not in x[6:]):
    name=f[:-4]; cc=name[:2]
    with tempfile.TemporaryDirectory() as td:
        zipfile.ZipFile(os.path.join(SRC,f)).extractall(td)
        for r,_,fs in list(os.walk(td)):
            for x in fs:
                if x.lower().endswith('.zip'):
                    zipfile.ZipFile(os.path.join(r,x)).extractall(r)
        shp=[os.path.join(r,x) for r,_,fs in os.walk(td) for x in fs if x.lower().endswith('.shp')]
        if not shp: log.append((name,'no shapefile')); continue
        shp=sorted(shp,key=lambda p: os.path.basename(p).upper().startswith(name.upper()),reverse=True)
        g=gpd.read_file(shp[0])
    g.columns=[c.upper() if c!='geometry' else c for c in g.columns]
    yr=int(pd.to_numeric(g['DHSYEAR'],errors='coerce').mode().iloc[0]) if 'DHSYEAR' in g else None
    num=api.get(name) or {'UGGE61FL':'399','UGGE6AFL':'373','ZAGE71FL':'390'}.get(name)
    how='DHS API'
    if not num:
        cand=[n for n,s in surv.items() if s['survey_id'][:2]==cc and s['survey_type'] in('DHS','MIS','AIS')
              and (s['survey_year']==yr or str(yr) in s['survey_year_label'])]
        if len(cand)>1:  # prefer the survey whose recode version shares the GE phase digit
            ph=name[4]
            c2=[n for n in cand if key_by_num.get(n,'  ')[2]==ph]
            cand=c2 or cand
        num=cand[0] if len(cand)==1 else None
        how='matched on country+year' if num else 'UNMATCHED'
    s=surv.get(num,{})
    d=pd.DataFrame({
        'gps_file':name,'survey_key':key_by_num.get(num),'survey_id':s.get('survey_id'),'country':s.get('country'),
        'country_code':cc,'survey_type':s.get('survey_type'),'survey_year':s.get('survey_year'),
        'survey_year_label':s.get('survey_year_label'),
        'cluster':pd.to_numeric(g['DHSCLUST'],errors='coerce'),'dhsid':g.get('DHSID'),
        'urban_rural':g.get('URBAN_RURA'),'region_gps':g.get('DHSREGNA'),
        'latitude':pd.to_numeric(g['LATNUM'],errors='coerce'),'longitude':pd.to_numeric(g['LONGNUM'],errors='coerce'),
        'alt_gps_m':pd.to_numeric(g.get('ALT_GPS'),errors='coerce'),'alt_dem_m':pd.to_numeric(g.get('ALT_DEM'),errors='coerce'),
        'gps_source':g.get('SOURCE'),'datum':g.get('DATUM')})
    for c in ('alt_gps_m','alt_dem_m'):
        d[c]=d[c].where(d[c]!=9999)
    d['coords_missing']=((d.latitude.abs()<1e-6)&(d.longitude.abs()<1e-6))|(d.gps_source.astype(str).str.upper()=='MIS')
    d.loc[d.coords_missing,['latitude','longitude']]=np.nan
    rows.append(d); log.append((name,how,s.get('survey_id'),yr,len(d),int(d.coords_missing.sum())))
allc=pd.concat(rows,ignore_index=True)
os.makedirs(f'{ROOT}/out/spatial',exist_ok=True)
allc.to_parquet(f'{ROOT}/out/spatial/clusters.parquet',index=False)
pd.DataFrame(log,columns=['gps_file','match','survey_id','dhs_year','n_clusters','n_missing_coords']).to_csv(f'{ROOT}/out/spatial/gps_file_log.csv',index=False)
print(allc.shape, allc.survey_id.nunique(),'surveys'); print(pd.DataFrame(log)[1].value_counts())
print([l for l in log if l[1]!='DHS API'])
