"""Load and validate the public red strategy entry points."""

from hashlib import sha256
from importlib import import_module, util
import inspect
from pathlib import Path
import sys

from .base import BaseAgent, BaseDeployment


_RED_ROOT = Path(__file__).resolve().parent


def _load_module(path: Path):
    if path.is_relative_to(_RED_ROOT):
        parts = path.relative_to(_RED_ROOT).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        name = ".".join(("user_agents", *parts))
        module = import_module(name)
        if Path(module.__file__).resolve() != path:
            raise ValueError(f"模块 {name} 与指定路径不一致")
        return module

    name = "_competition_red_" + sha256(str(path).encode()).hexdigest()
    if name in sys.modules:
        return sys.modules[name]
    spec = util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"无法加载策略文件：{path}")
    module = util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _check(path, name, base, constructor_args, methods):
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() != ".py" or not path.is_file():
        raise ValueError(f"红方策略路径必须是现有 Python 文件：{path}")
    try:
        implementation = getattr(_load_module(path), name, None)
        if (not inspect.isclass(implementation) or not issubclass(implementation, base)
                or implementation is base or inspect.isabstract(implementation)):
            raise ValueError(f"需要导出继承 {base.__name__} 的具体类 {name}")
        inspect.signature(implementation).bind(*constructor_args)
        for method, args in methods:
            descriptor = inspect.getattr_static(implementation, method)
            function = getattr(implementation, method)
            if (isinstance(descriptor, (staticmethod, classmethod, property))
                    or not callable(function) or inspect.iscoroutinefunction(function)
                    or inspect.isasyncgenfunction(function) or inspect.isgeneratorfunction(function)):
                raise ValueError(f"{method} 必须是同步实例方法")
            inspect.signature(function).bind(None, *args)
        return implementation
    except Exception as error:
        raise ValueError(f"红方 {name} 检查失败：{path}：{error}") from error


def check_deployment(path: str | Path) -> type[BaseDeployment]:
    return _check(path, "Deployment", BaseDeployment, (), (("deploy", ({},)), ("close", ())))


def check_red_agent(path: str | Path) -> type[BaseAgent]:
    return _check(path, "RedAttack", BaseAgent, (0, {}), (
        ("get_obs", ({},)), ("get_action", ()), ("on_reset", ()),
        ("on_feedback", ({}, None, 0.0, {})), ("close", ()),
    ))
