"""Check the actual download endpoint without training or changing decisions."""
import base64
from io import BytesIO
import json
from pathlib import Path
import sys
from threading import Thread
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.webapp import LocalServer, Handler
from app.export_analysis import analysis_archive

png = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l9sAAAAASUVORK5CYII=')
report = dict(filename='échantillon.txt',exported_at='2026-11-18T12:00:00Z',
    source='Mo',environment='air',calibration=dict(mode='manual',gain=.005,offset=0,references=[]),
    settings=dict(method='snip',snip_half_window=.25,minimum=1,maximum=16),model=None,
    peaks=[dict(id='P01',origin='automatic',energy_keV=6.4,display_quality='99.0%',
                display_status='User: Fe Kα',candidates=[dict(label='Fe Kα')]),
           dict(id='S01',origin='shoulder',energy_keV=3.7,display_status='Shoulder — attribution needs review',
                candidates=[dict(label='Sn Lβ')])],
    spectrum=dict(channels=[200],energies=[1.],counts=[5],background=[7.],corrected=[-2.]))
payload=dict(report=report,image_png='data:image/png;base64,'+base64.b64encode(png).decode())
server=LocalServer(('127.0.0.1',0),Handler)
thread=Thread(target=server.serve_forever,daemon=True); thread.start()
try:
    request=Request(f'http://127.0.0.1:{server.server_port}/api/export',
                    data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urlopen(request) as response:
        assert response.headers['Content-Type']=='application/zip'
        archive=response.read()
    with ZipFile(BytesIO(archive)) as saved:
        assert set(saved.namelist())=={'analysis.txt','spectrum.png'}
        assert saved.read('spectrum.png')==png
        text=saved.read('analysis.txt').decode('utf-8-sig')
        for expected in ['échantillon.txt','Mode: manual','User: Fe Kα','attribution needs review',
                         'Sn Lβ','-2.000000','Not run. Physical peak review only.']:
            assert expected in text,expected
    report['model']=dict(name='cnn',threshold=.5,scores=[dict(element='Fe',score=.9)])
    assert analysis_archive(payload)
    for invalid in ['not an image','data:image/png;base64,###']:
        try: analysis_archive(dict(report=report,image_png=invalid))
        except ValueError: pass
        else: raise AssertionError('Invalid image accepted')
finally:
    server.shutdown();server.server_close();thread.join()
print('Export endpoint, ZIP contents, UTF-8, manual/uncertain statuses, negative counts and image checks PASS')
