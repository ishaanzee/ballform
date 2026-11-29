import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
CLICKS = [["lane_base_right", 358, 565], ["lane_base_left", 173, 722], ["ft_right", 939, 600],
          ["ft_left", 834, 762], ["baseline_right", 507, 431], ["three_base_right", 486, 450],
          ["half_right", 1885, 506]]


PROPOSAL = {"ok": True, "reason": None, "confidence": .64, "standard": "nba",
            "points": [{"id": key, "image": [x / 1920, y / 1080]} for key, x, y in CLICKS]}


def harness(clicks, proposal=None, court_auto=False):
    command = ["node", str(ROOT / "tests" / "court_js_harness.js"), str(ROOT), json.dumps(clicks)]
    if proposal is not None:
        command += ["1920", "1080", json.dumps(proposal)]
    env = {**os.environ, "BALLFORM_COURT_AUTO": "1" if court_auto else "0"}
    output = subprocess.run(command, capture_output=True, text=True, check=True, env=env).stdout
    return json.loads(output)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_browser_fit_matches_the_server_fit_and_sends_the_landmarks():
    from app.court import fit, parse_landmarks
    result = harness(CLICKS)
    assert "3.5 px RMS" in result["status"]
    parsed = parse_landmarks(result["field"])  # the analyzer accepts what the page sends
    assert [key for key, _ in parsed["points"]] == [c[0] for c in CLICKS]
    assert fit(parsed["points"], 1920, 1080).summary()["clicked_error_px"]["rms"] == pytest.approx(3.5, abs=.05)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_browser_warns_that_four_clicks_cannot_be_checked():
    result = harness(CLICKS[:4])
    assert "cannot be checked" in result["status"] and "extrapolated" in result["status"]
    assert result["field"] is not None
    assert harness(CLICKS[:3])["field"] is None


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_swapped_left_right_marks_are_flagged_not_shown_as_infinity():
    swapped = CLICKS[:2] + [["ft_right", 834, 762], ["ft_left", 939, 600]]
    result = harness(swapped)
    assert "consistent view of the floor" in result["status"] and "Infinity" not in result["status"]
    assert result["field"] is not None  # still sent; the server makes the final call


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_an_accepted_proposal_is_sent_as_auto():
    from app.court import parse_landmarks
    result = harness([], PROPOSAL)
    assert result["source"] == "auto"
    assert "proposed 7 landmarks" in result["status"] and "no click error" in result["status"]
    parsed = parse_landmarks(result["field"])
    assert parsed["source"] == "auto" and [key for key, _ in parsed["points"]] == [c[0] for c in CLICKS]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_dragging_or_removing_a_proposed_point_marks_it_adjusted():
    dragged = harness([["drag", 358, 565, 362, 569]], PROPOSAL)
    assert dragged["source"] == "auto, adjusted"
    point = next(p for p in dragged["field"]["points"] if p["id"] == "lane_base_right")
    assert point["image"] == pytest.approx([362 / 1920, 569 / 1080])
    assert "Error on the marked points" in dragged["status"]
    removed = harness([["remove", "half_right"]], PROPOSAL)
    assert removed["source"] == "auto, adjusted"
    assert "half_right" not in [p["id"] for p in removed["field"]["points"]]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_a_failed_proposal_leaves_manual_marks_alone():
    result = harness(CLICKS[:5], {"ok": False, "reason": "No lines.", "confidence": 0, "points": []})
    # The failed proposal is applied first, then the manual clicks go ahead as before.
    assert result["source"] == "manual" and len(result["field"]["points"]) == 5
    assert "No lines." in result["status"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_without_marks_the_page_asks_for_the_whole_clip_calibration():
    result = harness([], court_auto=True)
    assert result["field"] is None and result["court_auto"] == "1" and result["court_standard"] == "nba"
    assert "calibrates the court automatically" in result["status"]
    assert harness([])["court_auto"] == "0"  # unticked
    # Marks that define the floor are sent instead, and the page says so.
    marked = harness(CLICKS, court_auto=True)
    assert marked["court_auto"] is None and marked["field"]["source"] == "manual"
    assert "used instead of the automatic whole-clip calibration" in marked["status"]
    # Too few marks to use: the whole clip is calibrated.
    few = harness(CLICKS[:2], court_auto=True)
    assert few["court_auto"] == "1" and "Fewer than 4 marks are not used" in few["status"]


def poll_harness(replies):
    command = ["node", str(ROOT / "tests" / "app_js_poll_harness.js"), str(ROOT), json.dumps(replies)]
    return json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_status_poll_reconnects_with_backoff_and_resumes_after_a_reload():
    interrupted = {"status": "failed", "progress": 0, "message": "The server restarted.", "error": "Interrupted"}
    queued = {"status": "queued", "progress": 0, "message": "Queued: 1 analysis ahead of this one"}
    # The page was reloaded with a job in progress: it polls that job again, through network
    # errors and a non-JSON 503, then carries on from the server's answer.
    page = poll_harness(["drop", "drop", 503, "drop", queued, interrupted])
    assert page["waits"] == [1000, 2000, 4000, 8000, 250]  # backoff, then the usual quarter second
    assert page["shown"][1].startswith("Reconnecting to the Mac") and "next in 1s" in page["shown"][1]
    assert page["shown"][5:] == [queued["message"], "The server restarted.", "The server restarted."]
    assert page["error"] and not page["retryHidden"] and page["stored"] == {}
    # It never gives up while the Mac is unreachable; the wait is capped and a way out appears.
    down = poll_harness(["drop"] * 9)
    assert down["waits"] == [1000, 2000, 4000, 8000, 16000, 30000, 30000, 30000, 30000]
    assert not down["error"] and not down["retryHidden"] and down["stored"] == {"ballform-job:local": "reloadedjob1"}
    assert {"online", "visibilitychange"} <= set(down["listeners"])
    # A job the server does not know is an error, not something to retry.
    gone = poll_harness([{"http": 404, "detail": "Job not found"}])
    assert gone["shown"][-1] == "Job not found" and gone["waits"] == [] and gone["stored"] == {}
