from collections import deque
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np


class TokenAdapterRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script_dir = Path(__file__).resolve().parents[3] / "scripts" / "deployment"
        spec = importlib.util.spec_from_file_location(
            "_token_recovery_adapter", script_dir / "t2_gr00t_token_adapter.py"
        )
        cls.module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.module
        with (
            patch.dict(
                sys.modules,
                {
                    "gr00t.policy.server_client": SimpleNamespace(PolicyClient=MagicMock()),
                    "cv2": MagicMock(),
                },
            ),
            patch.object(sys, "path", [str(script_dir), *sys.path]),
        ):
            spec.loader.exec_module(cls.module)

    def setUp(self):
        module = self.module
        self.now = 10_000_000_000
        self.clock = SimpleNamespace(
            monotonic_ns=MagicMock(side_effect=lambda: self.now),
            time_ns=MagicMock(side_effect=lambda: self.now),
            monotonic=MagicMock(side_effect=lambda: self.now / 1e9),
        )
        clock_patch = patch.object(module, "time", self.clock)
        clock_patch.start()
        self.addCleanup(clock_patch.stop)
        adapter = module.Adapter.__new__(module.Adapter)
        adapter.args = SimpleNamespace(
            prompt="test",
            rtc_mode="off",
            timing_log_interval_s=0.0,
            require_hand_feedback=False,
        )
        adapter.states = deque(maxlen=1024)
        adapter.cameras = {key: deque(maxlen=128) for key in module.T2_VIDEO_KEYS}
        adapter.hand_states = {side: deque(maxlen=1024) for side in ("left", "right")}
        adapter.initial_yaw_inverse = None
        adapter._retired_observation_sessions = deque(maxlen=16)
        adapter.rtc_previous_normalized_action = None
        adapter.rtc_previous_source_ns = None
        adapter.rtc_delays_ns = deque()
        adapter.hand_override = adapter.robot_control = None
        adapter.observation_contract = module.T2Gr00tObservationContract(
            (-1, 0),
            ("joint_pos",),
            (0,),
            ("ego_view",),
            (0,),
            ("annotation.human.action.task_description",),
        )
        self.adapter = adapter

    def state(self, seq, session="", **fields):
        return {
            "seq": seq,
            "observation_session_id": session,
            "received_monotonic_ns": self.now,
            "received_wall_ns": self.now,
            "source_wall_ns": self.now,
            "joint_pos_control": np.zeros(31),
            "joint_vel_control": np.zeros(31),
            "rpy": np.zeros(3),
            "gyro": np.zeros(3),
            **fields,
        }

    def camera(self):
        return self.module.CameraFrame(
            np.zeros((2, 2, 3), dtype=np.uint8),
            self.now,
            self.now,
            received_monotonic_ns=self.now,
        )

    def test_session_restart_accepts_zero_sequence_and_clears_old_inputs(self):
        adapter = self.adapter
        adapter._accept_state(self.state(100, "first"))
        adapter.cameras["ego_view"].append(self.camera())
        adapter.hand_states["left"].append(object())
        self.now += 20_000_000
        adapter._accept_state(self.state(0, "second"))
        self.assertEqual([state.seq for state in adapter.states], [0])
        self.assertFalse(adapter.cameras["ego_view"])
        self.assertFalse(adapter.hand_states["left"])
        adapter._accept_state(self.state(101, "first"))
        self.assertEqual(adapter.states[-1].observation_session_id, "second")

    def test_legacy_restart_without_session_or_monotonic_field_recovers(self):
        adapter = self.adapter
        adapter._accept_state(self.state(100, received_monotonic_ns=0))
        self.now += 20_000_000
        adapter._accept_state(self.state(0, received_monotonic_ns=0))
        adapter.cameras["ego_view"].append(self.camera())
        observation, seq, _ = adapter._observation()
        self.assertEqual(seq, 0)
        self.assertEqual(observation["state"]["joint_pos"].shape, (1, 2, 31))

    def test_duplicate_or_old_state_is_ignored_without_resetting_history(self):
        adapter = self.adapter
        old = self.state(7, "current")
        adapter._accept_state(old)
        self.now += 20_000_000
        adapter._accept_state(self.state(8, "current"))
        adapter._accept_state(old)
        self.assertEqual([state.seq for state in adapter.states], [7, 8])

    def test_stale_camera_and_state_recover_automatically(self):
        adapter = self.adapter
        adapter._accept_state(self.state(1))
        adapter.cameras["ego_view"].append(self.camera())
        self.assertIsNotNone(adapter._observation())
        self.now += 3_000_000_000
        self.assertIsNone(adapter._observation())
        adapter._accept_state(self.state(2))
        self.assertIsNone(adapter._observation())
        adapter.cameras["ego_view"].append(self.camera())
        self.assertIsNotNone(adapter._observation())

    def test_optional_camera_absence_never_blocks_the_checkpoint(self):
        self.adapter._accept_state(self.state(1))
        self.adapter.cameras["ego_view"].append(self.camera())
        self.assertIsNotNone(self.adapter._observation())

    def test_camera_header_clock_does_not_pin_base_state_to_an_old_sequence(self):
        adapter = self.adapter
        adapter._accept_state(self.state(1, source_wall_ns=100))
        self.now += 20_000_000
        adapter._accept_state(self.state(2, source_wall_ns=200))
        adapter.cameras["ego_view"].append(
            self.module.CameraFrame(
                np.zeros((2, 2, 3), dtype=np.uint8),
                self.now,
                100,
                received_monotonic_ns=self.now,
            )
        )
        self.assertEqual(adapter._observation()[1], 2)

    def test_token_identity_matches_the_exact_observation_snapshot(self):
        adapter = self.adapter
        adapter._accept_state(self.state(7, "current"))
        adapter.cameras["ego_view"].append(self.camera())
        _, seq, source_ns = adapter._observation()
        base = adapter.states[-1]
        self.assertEqual((seq, source_ns), (base.seq, base.source_wall_ns))
        packet = self.module.encode_token(
            revision=1,
            base_state_seq=base.seq,
            created_ns=self.now,
            prompt="test",
            motion_token=np.zeros((40, 64)),
            hand_left=np.zeros((40, 6)),
            hand_right=np.zeros((40, 6)),
            observation_session_id=base.observation_session_id,
            base_state_monotonic_ns=base.source_monotonic_ns,
        )
        value = json.loads(packet)
        self.assertEqual(value["observation_session_id"], "current")
        self.assertEqual(value["base_state_monotonic_ns"], self.now)

    def test_wall_clock_rollback_does_not_make_fresh_inputs_stale(self):
        self.adapter._accept_state(self.state(1))
        self.adapter.cameras["ego_view"].append(self.camera())
        self.clock.time_ns.side_effect = lambda: -1
        self.assertIsNotNone(self.adapter._observation())

    def test_duplicate_absolute_pause_messages_are_idempotent(self):
        adapter = self.adapter
        adapter.paused = False
        adapter.control = MagicMock()
        packet = json.dumps(
            {"kind": "policy_control", "event": "pause_toggle", "paused": True}
        ).encode()
        adapter.control.recv_multipart.side_effect = [[b"policy_control", packet]] * 3 + [
            self.module.zmq.Again()
        ]
        with patch("builtins.print") as output:
            adapter._receive_control()
        self.assertTrue(adapter.paused)
        output.assert_called_once()

    def test_malformed_control_messages_do_not_block_a_later_resume(self):
        adapter = self.adapter
        adapter.paused = True
        adapter.control = MagicMock()
        adapter.control.recv_multipart.side_effect = [
            [],
            [b"policy_control", b"null"],
            [b"policy_control", b"[]"],
            [b"policy_control", b"{"],
            [
                b"policy_control",
                b'{"kind":"policy_control","event":"pause_toggle","paused":"false"}',
            ],
            [b"policy_control", b'{"kind":"policy_control","event":"pause_toggle","paused":false}'],
            self.module.zmq.Again(),
        ]
        adapter._receive_control()
        self.assertFalse(adapter.paused)

    def test_run_publishes_observation_identity_without_opening_any_sockets(self):
        adapter = self.adapter
        adapter._accept_state(self.state(7, "current"))
        adapter.cameras["ego_view"].append(self.camera())
        adapter.args.inference_hz = 3
        adapter.args.token_topic = "t2.motion_token"
        adapter.web_server = adapter.web_state = adapter.prompt_control = None
        adapter.stop = adapter.paused = False
        adapter.revision = 0
        adapter.policy = MagicMock()
        adapter._receive = MagicMock(return_value=self.module.ReceiveStats())
        adapter._receive_control = MagicMock()
        adapter.pub = MagicMock()
        adapter.sub = MagicMock()
        adapter.control = MagicMock()
        adapter.context = MagicMock()

        def infer(observation, *, options):
            adapter.stop = True
            return {
                "motion_token": np.zeros((1, 40, 64)),
                "hand_left": np.zeros((1, 40, 6)),
                "hand_right": np.zeros((1, 40, 6)),
            }, {}

        adapter.policy.get_action.side_effect = infer
        with patch.object(self.module.zmq, "Poller"):
            adapter.run()
        value = json.loads(adapter.pub.send_multipart.call_args.args[0][-1])
        self.assertEqual(value["observation_session_id"], "current")
        self.assertEqual(value["base_state_monotonic_ns"], self.now)


if __name__ == "__main__":
    unittest.main()
