
import os
import psutil


def get_resource_usage():
    process = psutil.Process(os.getpid())

    memory = process.memory_info()

    result = {
        "ram_used_mb": round(
            memory.rss / (1024 * 1024), 2
        ),
        "system_ram_percent": psutil.virtual_memory().percent,
        "cpu_percent": process.cpu_percent()
    }

    try:
        import torch

        if torch.cuda.is_available():
            result["gpu_name"] = torch.cuda.get_device_name(0)

            result["gpu_allocated_mb"] = round(
                torch.cuda.memory_allocated(0)
                / (1024 * 1024), 2
            )

            result["gpu_reserved_mb"] = round(
                torch.cuda.memory_reserved(0)
                / (1024 * 1024), 2
            )

    except ImportError:
        pass

    return result
