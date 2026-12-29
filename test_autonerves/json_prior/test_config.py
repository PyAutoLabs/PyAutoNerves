import pytest

import autonerves




def test_lookup_cache_repeats_and_misses():
    """
    Lookups are memoised per instance — including misses, which the class-family
    probe in for_class_and_suffix_path performs repeatedly by design.
    """
    from autonerves.json_prior.config import JSONPriorConfig

    config = JSONPriorConfig({"module.Class": {"value": 1}})

    assert config(["pkg", "module", "Class"]) == {"value": 1}
    assert config(["pkg", "module", "Class"]) == {"value": 1}

    with pytest.raises(KeyError):
        config(["pkg", "module", "Missing"])
    with pytest.raises(KeyError):
        config(["pkg", "module", "Missing"])


def test_make_config_for_class_works_and_warns():
    class Shape:
        def __init__(self, centre=(0.0, 0.0), radius=1.0):
            pass

    with pytest.warns(FutureWarning, match="make_config_for_class and default_prior"):
        path, config = autonerves.make_config_for_class(Shape)

    assert path == autonerves.path_for_class(Shape)
    assert config == {
        name: autonerves.default_prior for name in ("centre_0", "centre_1", "radius")
    }
