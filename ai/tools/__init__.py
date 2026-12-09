"""Tools available to the WorkTrack agent."""

import sys
from importlib import import_module
from types import ModuleType

__all__ = ["assess_work_item"]


class _ToolsModule(ModuleType):
    """Keep the existing tool export lazy even after its submodule is imported.

    Python assigns a loaded submodule to the parent under the same name as our
    historical tool export. Resolve that name to the tool in either import order.
    Other tools can then be imported without importing CrewAI.
    """

    def __getattribute__(self, name: str):
        if name == "assess_work_item":
            try:
                value = super().__getattribute__(name)
            except AttributeError:
                value = import_module("ai.tools.assess_work_item")
            if (
                isinstance(value, ModuleType)
                and value.__name__ == "ai.tools.assess_work_item"
            ):
                return value.assess_work_item
            return value
        return super().__getattribute__(name)

    def __dir__(self):
        return sorted(set(super().__dir__()) | {"assess_work_item"})


sys.modules[__name__].__class__ = _ToolsModule
