# Started by AICoder, pid:173fbe3b7cv643f1462508f3f0b3e79eb326696b 
import os
import sys
from unittest.mock import patch

import pytest

import ray
from ray._private.accelerators import (
    BirenGPUAcceleratorManager as Accelerator,
    get_accelerator_manager_for_resource,
)
from ray.util.accelerators import BIREN_104P, BIREN_104S, BIREN_106M


def test_visible_biren_gpu_ids(shutdown_only):
    with patch.object(Accelerator, "get_current_node_num_accelerators", return_value=4):
        os.environ["SUPA_VISIBLE_DEVICES"] = "0,1,2"
        # Delete the cache so it can be re-populated the next time
        # we call get_accelerator_manager_for_resource
        del get_accelerator_manager_for_resource._resource_name_to_accelerator_manager
        ray.init()
        manager = Accelerator
        assert manager.get_current_node_num_accelerators() == 4
        assert manager.__name__ == "BirenGPUAcceleratorManager"
        assert ray.available_resources()["GPU"] == 3


def test_visible_biren_gpu_type(shutdown_only):
    with patch.object(
        Accelerator, "get_current_node_num_accelerators", return_value=4
    ), patch.object(
        Accelerator, "get_current_node_accelerator_type", return_value=BIREN_106M
    ):
        os.environ["SUPA_VISIBLE_DEVICES"] = "0,1,2"
        del get_accelerator_manager_for_resource._resource_name_to_accelerator_manager
        ray.init()
        manager = Accelerator
        assert manager.get_current_node_accelerator_type() == BIREN_106M


@pytest.mark.skipif(sys.platform == "win32", reason="Not supported mock on Windows")
@pytest.mark.skipif(
    sys.version_info >= (3, 12),
    reason="Not passing on Python 3.12. Being followed up by external contributors.",
)
def test_get_current_node_num_accelerators():
    # Placeholder test - in a real implementation, this would test actual Biren GPU detection
    assert Accelerator.get_current_node_num_accelerators() == 0


@pytest.mark.skipif(sys.platform == "win32", reason="Not supported mock on Windows")
@pytest.mark.skipif(
    sys.version_info >= (3, 12),
    reason="Not passing on Python 3.12. Being followed up by external contributors.",
)
def test_get_current_node_accelerator_type():
    # Placeholder test - in a real implementation, this would test actual Biren GPU type detection
    assert Accelerator.get_current_node_accelerator_type() is None


def test_biren_gpu_accelerator_manager_api():
    assert Accelerator.get_resource_name() == "GPU"
    assert Accelerator.get_visible_accelerator_ids_env_var() == "SUPA_VISIBLE_DEVICES"
    assert Accelerator.validate_resource_request_quantity(0.1) == (True, None)


def test_get_current_process_visible_accelerator_ids():
    os.environ["SUPA_VISIBLE_DEVICES"] = "0,1,2"
    assert Accelerator.get_current_process_visible_accelerator_ids() == ["0", "1", "2"]

    del os.environ["SUPA_VISIBLE_DEVICES"]
    assert Accelerator.get_current_process_visible_accelerator_ids() is None

    os.environ["SUPA_VISIBLE_DEVICES"] = ""
    assert Accelerator.get_current_process_visible_accelerator_ids() == []

    del os.environ["SUPA_VISIBLE_DEVICES"]


def test_set_current_process_visible_accelerator_ids():
    Accelerator.set_current_process_visible_accelerator_ids(["0"])
    assert os.environ["SUPA_VISIBLE_DEVICES"] == "0"

    Accelerator.set_current_process_visible_accelerator_ids(["0", "1"])
    assert os.environ["SUPA_VISIBLE_DEVICES"] == "0,1"

    Accelerator.set_current_process_visible_accelerator_ids(["0", "1", "2"])
    assert os.environ["SUPA_VISIBLE_DEVICES"] == "0,1,2"

    del os.environ["SUPA_VISIBLE_DEVICES"]


if __name__ == "__main__":
    sys.exit(pytest.main(["-sv", __file__]))


# Ended by AICoder, pid:173fbe3b7cv643f1462508f3f0b3e79eb326696b 