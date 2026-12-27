import torch

from src import config
from src.features import fit_preprocessing, to_tensor
from src.model import FullModel, build_network, count_parameters, describe_architecture
from tests.helpers import FAST_PARAMS, make_synthetic_dataset


def test_network_maps_four_features_to_one_number_per_row():
    network = build_network({**FAST_PARAMS, "n_layers": 2})
    assert network(torch.zeros(7, 4)).shape == (7,)


def test_number_of_layers_follows_the_settings():
    one = describe_architecture({**FAST_PARAMS, "n_layers": 1})
    three = describe_architecture({**FAST_PARAMS, "n_layers": 3})
    assert len(three["layers"]) == len(one["layers"]) + 2
    assert three["parameters"] > one["parameters"]


def test_architecture_description_matches_real_parameter_count():
    params = {**FAST_PARAMS, "n_layers": 2, "hidden_units": 8}
    assert describe_architecture(params)["parameters"] == count_parameters(build_network(params))
    # 4*8+8  +  8*8+8  +  8*1+1
    assert describe_architecture(params)["parameters"] == 121


def test_full_model_undoes_the_target_scaling():
    X = make_synthetic_dataset()[config.FEATURES]
    pre = fit_preprocessing(X)
    network = build_network(FAST_PARAMS)
    model = FullModel(pre, network, y_mean=50.0, y_std=10.0).eval()
    raw = model(to_tensor(X))
    manual = network.eval()(pre(to_tensor(X))) * 10.0 + 50.0
    assert torch.allclose(raw, manual)
