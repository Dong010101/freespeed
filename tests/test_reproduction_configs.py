import json
from pathlib import Path

import pytest
from pts.model_contract import TASKS

from freespeed.model import check_model, task_spec

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("task", ("flip", "polish"))
def test_frozen_policy_profile_pins_checkpoint_and_original_decoder(task):
    document = task_spec(task)
    assert document["train_config"] == TASKS[task][0]
    assert document["model"]["decoder"] == "stochastic_10_step"
    assert Path(document["model"]["checkpoint"]).is_absolute()
    assert document["rate"] == 1
    assert document["algorithm"] == {"execution_horizon": 8, "decay": 50.0, "epsilon": 1e-9}


def test_every_task_config_declares_its_identity():
    for path in (ROOT / "configs").glob("*.json"):
        document = json.loads(path.read_text())
        assert document["task"] == path.stem
        assert document["train_config"]


def test_service_identity_is_checked_before_a_trial():
    spec = task_spec("flip")
    metadata = {"task": "flip", "action": "absolute_tcp_pose_and_gripper[7]",
                "control_frequency_hz": 15, "pts": {"num_steps": 10, "config": spec["train_config"]}}
    check_model(metadata, "flip", 15, spec["train_config"])
    metadata["pts"]["config"] = "pi05_flexiv_1arm_2cam_flip_fp2_v3_selected_fixed_15hz_rtc"
    with pytest.raises(ValueError, match="training config"):
        check_model(metadata, "flip", 15, spec["train_config"])
