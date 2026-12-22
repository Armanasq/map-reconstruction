"""recon3d.lidar, written in Chapter 6."""
import numpy as np
from recon3d.lidar import C, edge, first_last, fit, peaks, pulse


def test_fit_is_exact_without_noise_and_reaches_the_bound_with_it():
    t = np.arange(0.0, 60.0)
    assert np.isclose(fit(t, pulse(t, 25.3, 2.0)), 25.3, atol=1e-6)
    g = np.random.default_rng(0); truth = g.uniform(20, 40, 3000)
    err = [fit(t, pulse(t, d) + g.normal(0, 0.05, len(t))) - d for d in truth]
    assert np.isclose(np.std(err), 0.05 * np.sqrt(2 / np.sqrt(np.pi)), rtol=0.05)          # hand derivation, Section 6.1


def test_a_start_on_a_noise_spike_does_not_run_away():
    t = np.arange(0.0, 60.0); s = pulse(t, 30.0, 0.5); s[5] = 1.0
    assert abs(fit(t, s) - 5) <= 5                                                         # wrong, but near its start


def test_peaks_by_hand():
    assert peaks(np.arange(7.0), np.array([0, 1, 3, 1, 0, 2, 0.0])).tolist() == [2.0, 5.0]


def test_equal_echoes_split_beyond_two_widths():
    t = np.arange(0.0, 60.0, 0.01); two = 2 * C / 2                                        # two widths of 1 ns, as range
    assert len(peaks(t, edge(t, 6.0, 0.97 * two))) == 1 and len(peaks(t, edge(t, 6.0, 1.03 * two))) == 2
    assert np.allclose(first_last(t, edge(t, 6.0, 0.2)), 6.1, atol=0.005)
    assert np.allclose(first_last(t, edge(t, 6.0, 1.0) + pulse(t, 13 / C)), (6, 7), atol=0.01)
    assert first_last(t, 0 * t) is None
