from email.message import Message
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts" / "deployment"))
from t2_motion_token_web import HandOverride, T2MotionTokenWebServer  # noqa: E402


LEFT = "0.1,0.2,0.3,0.4,0.5,0.6"
RIGHT = "0.6,0.5,0.4,0.3,0.2,0.1"


def test_override_is_opt_in_independent_and_does_not_modify_vla_arrays():
    control = HandOverride("secret", LEFT, RIGHT)
    left = np.zeros((1, 40, 6), dtype=np.float32)
    right = np.ones((1, 40, 6), dtype=np.float32)
    assert control.apply(left, right) == (left, right)
    control.request("secret", "left", "close")
    actual_left, actual_right = control.apply(left, right)
    np.testing.assert_allclose(actual_left[0], np.tile(np.arange(1, 7) / 10, (40, 1)))
    np.testing.assert_array_equal(actual_right, right)
    np.testing.assert_array_equal(left, 0)
    control.request("secret", "both", "vla")
    assert control.snapshot() == {"left": "vla", "right": "vla"}


@pytest.mark.parametrize("pose", ["", "0,0,0,0,0,nan", "0,0,0,0,0,2", "1,2"])
def test_closed_pose_requires_valid_calibration(pose):
    with pytest.raises(ValueError):
        HandOverride("secret", pose, RIGHT)


def test_auth_and_pause_clear_override_without_automatic_resume():
    control = HandOverride("secret", LEFT, RIGHT)
    with pytest.raises(PermissionError):
        control.request("wrong", "both", "close")
    control.request("secret", "both", "close")
    control.set_paused(True)
    assert control.snapshot() == {"left": "vla", "right": "vla"}
    with pytest.raises(ValueError, match="paused"):
        control.request("secret", "both", "close")
    control.set_paused(False)
    assert control.snapshot() == {"left": "vla", "right": "vla"}


class FakeHandler:
    def __init__(self, body, origin="http://localhost"):
        self.path = "/api/hand"
        self.headers = Message()
        data = json.dumps(body).encode()
        self.headers["Content-Type"] = "application/json"
        self.headers["Content-Length"] = str(len(data))
        self.headers["Host"] = "localhost"
        self.headers["Origin"] = origin
        self.rfile = io.BytesIO(data)
        self.wfile = io.BytesIO()
        self.connection = SimpleNamespace(settimeout=lambda value: None)
        self.status = None

    def send_response(self, status):
        self.status = status

    def send_header(self, *_args):
        pass

    def end_headers(self):
        pass


def test_http_hand_requires_token_and_rejects_cross_origin():
    server = object.__new__(T2MotionTokenWebServer)
    server.hand_override = HandOverride("secret", LEFT, RIGHT)
    wrong = FakeHandler({"token": "bad", "side": "both", "mode": "close"})
    server._handle_post(wrong)
    assert wrong.status == 403
    cross_origin = FakeHandler(
        {"token": "secret", "side": "both", "mode": "close"}, "http://attacker"
    )
    server._handle_post(cross_origin)
    assert cross_origin.status == 403
    valid = FakeHandler({"token": "secret", "side": "right", "mode": "close"})
    server._handle_post(valid)
    assert valid.status == 202
    assert server.hand_override.snapshot() == {"left": "vla", "right": "close"}
