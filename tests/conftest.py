import urllib.request

import pytest

from app.basketball import FIXED_MODEL_URL


@pytest.fixture(autouse=True)
def no_fixed_detector_download(monkeypatch):
    """A courtside or elevated game job fetches the fixed-camera detector when models/ has none
    (app/analyzer.py, _job_detector_path). No test may: a test of the download replaces urlopen."""
    real = urllib.request.urlopen

    def urlopen(url, *args, **kwargs):
        if url == FIXED_MODEL_URL:
            raise OSError("tests do not download the fixed-camera detector")
        return real(url, *args, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
