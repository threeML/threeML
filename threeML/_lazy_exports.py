import importlib
import importlib.util
import os
import sys
from types import ModuleType
from typing import Dict, List, Tuple


def setup_lazy_exports(
    namespace: dict,
    exports: Dict[str, Tuple[str, List[str]]],
    protect_submodules: bool = False,
):
    def missing_deps(deps: List[str]) -> List[str]:
        return [d for d in deps if importlib.util.find_spec(d) is None]

    available = {name: not missing_deps(deps) for name, (_, deps) in exports.items()}

    namespace["__all__"] = sorted([name for name, ok in available.items() if ok])

    def __getattr__(name: str):
        if name not in namespace["__all__"]:
            if name in exports:
                _, deps = exports[name]
                missing = missing_deps(deps)
                if missing:
                    raise AttributeError(
                        f"{name} unavailable; missing deps: " f"{', '.join(missing)}"
                    )
            raise AttributeError(name)

        mod_path, _ = exports[name]
        mod = importlib.import_module(mod_path, namespace["__name__"])
        obj = getattr(mod, name)
        if os.environ.get("IMPORT_DEBUG", False):
            print(f"{name} imported\n")
        namespace[name] = obj
        return obj

    def __dir__():
        return sorted(list(namespace.keys()) + namespace["__all__"])

    namespace["__getattr__"] = __getattr__
    namespace["__dir__"] = __dir__

    if protect_submodules:

        class ExportPackage(ModuleType):
            def __setattr__(self, name, value):
                # Legacy submodules have the same names as the exported classes.
                # Do not let importlib overwrite a class with its shim module.
                if (
                    name in exports
                    and isinstance(value, ModuleType)
                    and value.__name__ == f"{self.__name__}.{name}"
                ):
                    # Keep other legacy module attributes importable as well.
                    implementation = importlib.import_module(
                        exports[name][0], self.__name__
                    )
                    value.__getattr__ = lambda attr: getattr(implementation, attr)
                    value.__all__ = getattr(
                        implementation,
                        "__all__",
                        [
                            attr
                            for attr in vars(implementation)
                            if not attr.startswith("_")
                        ],
                    )
                    value = getattr(value, name)
                super().__setattr__(name, value)

        sys.modules[namespace["__name__"]].__class__ = ExportPackage
