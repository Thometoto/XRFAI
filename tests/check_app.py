"""Exercise the app end to end with a generated Ar/Mo/Fe spectrum."""

import json
from pathlib import Path
import sys
from threading import Thread
from urllib.request import Request, urlopen

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.calibration import REFERENCE_ENERGIES, TUBE_BETA_ENERGIES
from app.webapp import DEFAULT_MODEL, Handler, LocalServer


def main():
    torch.set_num_threads(4)
    energy = -.035 + .00505 * np.arange(4096)
    spectrum = np.full(4096, 18.)
    peaks = [(REFERENCE_ENERGIES['Ar'], 900), (REFERENCE_ENERGIES['Mo'], 1300),
             (TUBE_BETA_ENERGIES['Mo'], 220), (6.404, 14000), (7.058, 1800)]
    for center, height in peaks:
        spectrum += height * np.exp(-0.5 * ((energy - center) / .055) ** 2)
    counts = np.random.default_rng(42).poisson(spectrum).tolist()
    raw = '\n'.join(map(str, counts)).encode()

    with LocalServer(('127.0.0.1', 0), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        url = f'http://127.0.0.1:{server.server_port}'

        def post(route, payload):
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            with urlopen(Request(url + route, data=body), timeout=30) as response:
                return json.load(response)

        try:
            with urlopen(url, timeout=10) as response:
                page = response.read().decode()
                assert 'value="vit" data-threshold="0.9" selected' in page
                assert 'value="cnn_experimental" data-threshold="0.8"' in page
                assert 'value="cnn_vit" data-threshold="0.8"' in page
                assert 'value="logistic" data-threshold="0.9"' in page
            assert post('/api/spectrum', raw)['counts'] == counts
            calibration = post('/api/calibrate', {'counts': counts})
            assert abs(calibration['gain'] - .00505) < .00002
            payload = {'counts': counts, 'energies': calibration['energies']}
            default = post('/api/identify', payload)
            assert default['model'] == DEFAULT_MODEL == 'vit'
            assert default['checkpoint'] == 'app/assets/vit.pt'
            for model, threshold in [('vit', .9), ('cnn_experimental', .8), ('cnn_vit', .8), ('logistic', .9)]:
                result = post('/api/identify', {**payload, 'model': model})
                assert result['model'] == model
                assert result['threshold'] == threshold
                assert len(result['results']) == 87
                assert all(0 <= row['score'] <= 1 for row in result['results'])
                if model == "cnn_vit":
                    assert result["checkpoint"] == "app/assets/cnn_vit.pt"
                if model == DEFAULT_MODEL:
                    expected = {row['element']: row['score'] for row in default['results']}
                    np.testing.assert_allclose(
                        [row['score'] for row in result['results']],
                        [expected[row['element']] for row in result['results']],
                        atol=1e-6, rtol=1e-5)
            result = post('/api/peaks', payload)
            assert any('line:Fe:Kalpha' in peak['automatic_choices'] for peak in result['peaks'])
        finally:
            server.shutdown()
            worker.join()
    print('Application checks passed: import, calibration, all four classifiers and physical fits.')


if __name__ == '__main__':
    main()
