"""Mock base classes for testing without Triton installation"""

from typing import Any, Dict, List, Tuple, Optional
from dataclasses import dataclass


class GPUTarget:
    """Mock GPUTarget base class"""
    def __init__(self, backend: str, arch: str, num_warps: int) -> None:
        self.backend: str = backend
        self.arch: str = arch
        self.num_warps: int = num_warps


class BaseBackend:
    """Mock BaseBackend base class"""
    def __init__(self, target: GPUTarget) -> None:
        self.target: GPUTarget = target
    
    @staticmethod
    def supports_target(target: GPUTarget) -> bool:
        raise NotImplementedError
    
    def parse_options(self, opts: Dict[str, Any]) -> Any:
        raise NotImplementedError
    
    def add_stages(self, stages: Dict[str, Any], options: Any) -> None:
        raise NotImplementedError
    
    def compile_module(self, module: Any, metadata: Dict[str, Any], options: Any) -> Tuple[str, str]:
        raise NotImplementedError


class GPUDriver:
    """Mock GPUDriver base class"""
    def __init__(self) -> None:
        pass
    
    @staticmethod
    def is_active() -> bool:
        raise NotImplementedError
    
    def get_current_device(self) -> int:
        raise NotImplementedError
    
    def set_current_device(self, device_id: int) -> None:
        raise NotImplementedError