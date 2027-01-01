"""
Threads which read one `Config` at the same time.

The loads are held at chosen points with events, so that each test meets the same order of steps every time.
"""

import copy
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from autonerves import conf
from autonerves.directory_config import RecursiveConfig

TIMEOUT = 10


def _write(directory, value):
    (directory / "priors").mkdir(parents=True)
    (directory / "general.yaml").write_text(f"section:\n  key: {value}\n")
    (directory / "priors" / "module.yaml").write_text(f"Class:\n  argument: {value}\n")
    return directory


@pytest.fixture(name="user_path")
def make_user_path(tmp_path):
    return _write(tmp_path / "user", "user")


@pytest.fixture(name="library_path")
def make_library_path(tmp_path):
    return _write(tmp_path / "library", "library")


@pytest.fixture(name="threaded_config")
def make_threaded_config(user_path, library_path):
    return conf.Config(user_path, library_path)


class _HeldLoad:
    """The first thread to load from ``path`` stops there until it is released."""

    def __init__(self, monkeypatch, path):
        self.reached = threading.Event()
        self.release = threading.Event()
        items = RecursiveConfig.items

        def held_items(config):
            if config.path == path and not self.reached.is_set():
                self.reached.set()
                assert self.release.wait(TIMEOUT)
            return items(config)

        monkeypatch.setattr(RecursiveConfig, "items", held_items)


def _value(config):
    return config["general"]["section"]["key"]


@pytest.mark.parametrize("held", ["library", "user"])
def test__read_during_the_load_of_another_thread__gives_the_user_value(
    threaded_config, tmp_path, monkeypatch, held
):
    """
    Held before the library's files nothing is loaded yet, which gave a `KeyError`. Held before the user's files only
    the library's are loaded, which gave the library's value.
    """
    load = _HeldLoad(monkeypatch, tmp_path / held)

    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(_value, threaded_config)
        try:
            assert load.reached.wait(TIMEOUT)
            assert _value(threaded_config) == "user"
            dictionary = threaded_config.dict
        finally:
            load.release.set()

        assert first.result(TIMEOUT) == "user"

    # The slower load does not replace the dictionary which is already in use.
    assert threaded_config.dict is dictionary


def test__push_during_a_load__the_old_load_is_not_kept(
    threaded_config, tmp_path, user_path, monkeypatch
):
    new_path = _write(tmp_path / "new", "new")
    load = _HeldLoad(monkeypatch, user_path)

    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(_value, threaded_config)
        try:
            assert load.reached.wait(TIMEOUT)
            threaded_config.push(new_path)
        finally:
            load.release.set()

        assert first.result(TIMEOUT) == "user"

    assert _value(threaded_config) == "new"


def test__threads_share_one_dict_and_one_prior_config(user_path, library_path):
    for _ in range(20):
        config = conf.Config(user_path, library_path)
        barrier = threading.Barrier(4)

        def read(_):
            barrier.wait(TIMEOUT)
            return _value(config), config.dict, config.prior_config

        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(read, range(4)))

        assert [value for value, _, _ in results] == ["user"] * 4
        assert len({id(dictionary) for _, dictionary, _ in results}) == 1
        assert len({id(prior_config) for _, _, prior_config in results}) == 1


@pytest.mark.parametrize(
    "copy_from", [copy.deepcopy, lambda config: pickle.loads(pickle.dumps(config))]
)
def test__config_can_be_copied_and_pickled(threaded_config, copy_from):
    assert _value(threaded_config) == "user"
    assert _value(copy_from(threaded_config)) == "user"
