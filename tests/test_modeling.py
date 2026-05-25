from object_detection.modeling import train_model


def test_train_model_is_callable():
    assert callable(train_model)
