# Started by AICoder, pid:4bee2vad217b6dd14ff30979b1aa0e1dd7739ea0 
import logging
import os
from typing import List, Optional, Tuple

from ray._private.accelerators.accelerator import AcceleratorManager

logger = logging.getLogger(__name__)

SUPA_VISIBLE_DEVICES_ENV_VAR = "SUPA_VISIBLE_DEVICES"
NOSET_SUPA_VISIBLE_DEVICES_ENV_VAR = "RAY_EXPERIMENTAL_NOSET_SUPA_VISIBLE_DEVICES"


class BirenGPUAcceleratorManager(AcceleratorManager):
    """Biren GPU accelerators."""

    @staticmethod
    def get_resource_name() -> str:
        return "GPU"

    @staticmethod
    def get_visible_accelerator_ids_env_var() -> str:
        return SUPA_VISIBLE_DEVICES_ENV_VAR

    # kp 启动Ray集群前，需要export SUPA_VISIBLE_DEVICES=0,1,2来指定使用的Biren卡
    @staticmethod
    def get_current_process_visible_accelerator_ids() -> Optional[List[str]]:
        biren_visible_devices = os.environ.get(
            BirenGPUAcceleratorManager.get_visible_accelerator_ids_env_var(), None
        )
        logger.info(f"Biren visible devices: {biren_visible_devices}")

        if biren_visible_devices is None:
            return None

        if biren_visible_devices == "":
            return []

        return list(biren_visible_devices.split(","))

    @staticmethod
    def get_current_node_num_accelerators() -> int:
        try:
            import subprocess
            result = subprocess.run(['brsmi', 'gpu', 'list'], 
                                  stdout=subprocess.PIPE, 
                                  stderr=subprocess.PIPE, 
                                  text=True)
            if result.returncode == 0:
                # Count the number of lines in the output which corresponds to GPU count
                num_gpus = len([line for line in result.stdout.strip().split('\n') if line])
                logger.info(f"Number of Biren GPUs: {num_gpus}")
            else:
                num_gpus = 0
        except Exception:
            num_gpus = 0
            logger.error(f"Error getting Biren GPU count: {result.stderr}")
        return num_gpus

    @staticmethod
    def get_current_node_accelerator_type() -> Optional[str]:
        """Get the name of first Biren GPU. (supposed only one GPU type on a node)
        Example:
            name: 'Biren104P' or 'Biren104S' or 'Biren106M'
            return name: 'Biren104P' or 'Biren104S' or 'Biren106M'
        Returns:
            A string representing the name of Biren GPU type.
        """
        try:
            import subprocess
            import re
            
            # Run brsmi command to get GPU list
            result = subprocess.run(['brsmi', 'gpu', 'list'], 
                                  stdout=subprocess.PIPE, 
                                  stderr=subprocess.PIPE, 
                                  text=True)
            
            if result.returncode == 0 and result.stdout.strip():
                # Extract the GPU type from the first line
                # Example line: GPU 0, Bus Id: 00000000:9B:00.0 - GPUHW[4] Biren106M  (UUID: GPU - NB4B42LU059), Physical Slot: 204
                first_line = result.stdout.strip().split('\n')[0]
                # Use regex to extract the GPU model (e.g., Biren106M)
                match = re.search(r'(Biren\d+[A-Z]*)', first_line)
                if match:
                    gpu_model = match.group(1)
                    # Return in the format "<model>"
                    accelerator_type = f"{gpu_model}"
                else:
                    accelerator_type = None
            else:
                accelerator_type = None
        except Exception:
            accelerator_type = None
        return accelerator_type

    @staticmethod
    def validate_resource_request_quantity(
        quantity: float,
    ) -> Tuple[bool, Optional[str]]:
        return (True, None)

    @staticmethod
    def set_current_process_visible_accelerator_ids(
        visible_biren_devices: List[str],
    ) -> None:
        if os.environ.get(NOSET_SUPA_VISIBLE_DEVICES_ENV_VAR):
            return

        os.environ[
            BirenGPUAcceleratorManager.get_visible_accelerator_ids_env_var()
        ] = ",".join([str(i) for i in visible_biren_devices])


# Ended by AICoder, pid:4bee2vad217b6dd14ff30979b1aa0e1dd7739ea0 