from src.vision.training.configuration import load_classification_config


def test_v2_configuration_enables_regularized_two_phase_training() -> None:
    config = load_classification_config("configs/classification_v2.yaml")
    assert config.model["dropout"] == 0.4
    assert config.model["freeze_backbone"] is True
    assert config.training["freeze_backbone_epochs"] == 3
    assert config.training["scheduler"]["name"] == "reduce_on_plateau"
    assert config.outputs["checkpoint"] != config.outputs["checkpoint_loss"]
