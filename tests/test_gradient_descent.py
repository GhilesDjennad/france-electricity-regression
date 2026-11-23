import numpy as np
import pytest

from gradient_descent_numpy import predict, compute_errors, mse, train

temperatures = np.array([-2, 2, 6, 10, 14])
consumptions = np.array([88, 80, 71, 62, 55])


def test_predict():
    predictions = predict(temperatures, -2, 84)
    assert np.array_equal(predictions, np.array([88, 80, 72, 64, 56]))


def test_compute_errors():
    predictions = np.array([88, 80, 72, 64, 56])
    errors = compute_errors(consumptions, predictions)
    assert np.array_equal(errors, np.array([0, 0, -1, -2, -1]))


def test_mse():
    errors = np.array([0, 0, -1, -2, -1])
    assert mse(errors) == pytest.approx(1.2)


def test_train_finds_best_line():
    a, b = train(temperatures, consumptions, a=0, b=0,
                 lr_a=0.01, lr_b=0.5, n_steps=1000)
    assert a == pytest.approx(-2.1, abs=0.001)
    assert b == pytest.approx(83.8, abs=0.001)