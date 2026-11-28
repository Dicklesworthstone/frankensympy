"""Live ownership checks avoid repeated unavailable interpreter-module probes."""

import builtins
import sys
from types import ModuleType

import pytest

from sympy.core import SupervisedCallbackSession, check_interpreter_support


API_NAMES = ("_interpreters", "_xxsubinterpreters")


def loaded_api():
    check_interpreter_support()
    return next((name, sys.modules[name]) for name in API_NAMES
                if type(sys.modules.get(name)) is ModuleType)


def test_loaded_api_does_not_probe_the_other_module_spelling(monkeypatch):
    selected, _ = loaded_api()
    other = next(name for name in API_NAMES if name != selected)
    session = SupervisedCallbackSession(max_nested_steps=4)
    original_import = builtins.__import__
    probes = []

    def checked_import(name, *args, **kwargs):
        if name == other:
            probes.append(name)
            raise AssertionError("loaded ownership API triggered an unnecessary import probe")
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.delitem(sys.modules, other, raising=False)
        scoped.setattr(builtins, "__import__", checked_import)
        for expected in (1, 2, 3):
            assert session.charge_nested_steps_atomic(1) == expected
        session.verify_ownership()
    assert probes == []
    assert session.consumed_nested_steps == 3


@pytest.mark.parametrize("method", ("get_current", "get_main"))
def test_loaded_api_identity_methods_are_read_live_before_charging(method, monkeypatch):
    _, api = loaded_api()
    session = SupervisedCallbackSession()
    foreign = session.owner_interpreter_id + 1
    with monkeypatch.context() as scoped:
        scoped.setattr(api, method, lambda: foreign)
        with pytest.raises(RuntimeError, match="subinterpreter"):
            session.charge_nested_steps_atomic(1)
        assert session.consumed_nested_steps == 0
    assert session.charge_nested_steps_atomic(1) == 1


def test_noncanonical_module_registry_is_refused_without_mapping_hooks(monkeypatch):
    session = SupervisedCallbackSession()
    calls = []

    class ForeignRegistry(dict):
        def __getitem__(self, name):
            calls.append(name)
            raise AssertionError("foreign registry read")

        def get(self, name, default=None):
            calls.append(name)
            raise AssertionError("foreign registry read")

    with monkeypatch.context() as scoped:
        scoped.setattr(sys, "modules", ForeignRegistry(sys.modules))
        with pytest.raises(RuntimeError, match="exact module registry"):
            session.charge_nested_steps_atomic(1)
    assert calls == []
    assert session.consumed_nested_steps == 0


def test_nonmodule_api_entry_is_refused_without_attribute_hooks(monkeypatch):
    session = SupervisedCallbackSession()
    calls = []

    class ForeignAPI:
        def __getattr__(self, name):
            calls.append(name)
            raise AssertionError("foreign API lookup")

    with monkeypatch.context() as scoped:
        scoped.setitem(sys.modules, API_NAMES[0], ForeignAPI())
        with pytest.raises(RuntimeError, match="exact API module"):
            session.charge_nested_steps_atomic(1)
    assert calls == []
    assert session.consumed_nested_steps == 0


def test_missing_interpreter_apis_still_refuse_without_spending_steps(monkeypatch):
    session = SupervisedCallbackSession()
    with monkeypatch.context() as scoped:
        for name in API_NAMES:
            scoped.setitem(sys.modules, name, None)
        with pytest.raises(RuntimeError, match="cannot verify interpreter ownership"):
            session.charge_nested_steps_atomic(1)
    assert session.consumed_nested_steps == 0
    assert session.charge_nested_steps_atomic(1) == 1


@pytest.mark.parametrize("setting,value,reason", (
    ("FSYM_FORCE_FREE_THREADED_REFUSAL", "1", "free-threaded"),
    ("FSYM_SIMULATE_SUBINTERPRETER_ID", "999999", "subinterpreter"),
))
def test_cached_module_lookup_keeps_live_configuration_refusals(setting, value, reason, monkeypatch):
    session = SupervisedCallbackSession()
    with monkeypatch.context() as scoped:
        scoped.setenv(setting, value)
        with pytest.raises(RuntimeError, match=reason):
            session.charge_nested_steps_atomic(1)
    assert session.consumed_nested_steps == 0
    assert session.charge_nested_steps_atomic(1) == 1
