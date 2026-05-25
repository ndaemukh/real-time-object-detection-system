from object_detection.experiments import run_experiment


def test_run_experiment_is_callable():
    assert callable(run_experiment)
