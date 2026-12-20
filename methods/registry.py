from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path
from typing import Dict, List, Type

from methods.base import VisualAnomalyDetectorBase

_EXCLUDED = {"base", "registry", "run_method", "compare", "gui_server", "check_env", "self_test", "preprocess", "refine", "__init__"}


def discover_methods() -> Dict[str, Type[VisualAnomalyDetectorBase]]:
    methods: Dict[str, Type[VisualAnomalyDetectorBase]] = {}
    pkg_dir = Path(__file__).parent
    for mod in pkgutil.iter_modules([str(pkg_dir)]):
        if mod.name in _EXCLUDED or mod.name.startswith("_"):
            continue
        module = importlib.import_module(f"methods.{mod.name}")
        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if (
                isinstance(attr, type)
                and issubclass(attr, VisualAnomalyDetectorBase)
                and attr is not VisualAnomalyDetectorBase
                and hasattr(attr, "METADATA")
            ):
                methods[attr.METADATA.id] = attr
    return dict(sorted(methods.items()))


def list_method_metadata() -> List[dict]:
    return [cls.METADATA.to_dict() for cls in discover_methods().values()]
