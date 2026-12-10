import itertools

import pytest
import torch

from cirkit.backend.torch.circuits import TorchCircuit
from cirkit.backend.torch.compiler import TorchCompiler
from cirkit.backend.torch.queries import ForwardSamplingQuery, BackwardSamplingQuery
from tests.floats import allclose
from tests.symbolic.test_utils import (
    build_bivariate_monotonic_structured_cpt_pc,
    build_multivariate_monotonic_structured_cpt_pc,
)


@pytest.mark.parametrize(
    "fold,optimize",
    itertools.product([False, True], [False, True]),
)
def test_query_unconditional_forward_sampling(fold: bool, optimize: bool):
    compiler = TorchCompiler(semiring="lse-sum", fold=fold, optimize=optimize)
    sc = build_multivariate_monotonic_structured_cpt_pc(
        num_units=2, input_layer="bernoulli", parameterize=True, normalized=True
    )
    tc: TorchCircuit = compiler.compile(sc)

    # Compute the probabilities
    worlds = torch.tensor(list(itertools.product([0, 1], repeat=tc.num_variables)))
    assert worlds.shape == (2**tc.num_variables, tc.num_variables)
    tc_outputs = tc(worlds)
    assert tc_outputs.shape == (2**tc.num_variables, 1, 1)
    assert torch.all(torch.isfinite(tc_outputs))
    probs = torch.exp(tc_outputs)
    probs = probs.squeeze(dim=2).squeeze(dim=1)

    # Sample data points unconditionally
    num_samples = 1_000_000
    query = ForwardSamplingQuery(tc)
    # samples: (num_samples, D)
    samples, _ = query(num_samples=num_samples)
    assert samples.shape == (num_samples, tc.num_variables)
    samples = samples.squeeze(dim=1)

    # Map samples to indices of the probabilities computed above
    samples_idx = samples * torch.tensor(list(reversed([2**i for i in range(tc.num_variables)])))
    samples_idx = torch.sum(samples_idx, dim=-1)

    # Compute ratios and compare with the probabilities
    _, counts = torch.unique(samples_idx, return_counts=True)
    ratios = counts / num_samples
    assert allclose(ratios, probs, rtol=3e-2)

@pytest.mark.parametrize(
    "fold,optimize",
    itertools.product([False, True], [False, True]),
)
def test_query_unconditional_backward_sampling(fold: bool, optimize: bool):
    compiler = TorchCompiler(semiring="lse-sum", fold=fold, optimize=optimize)
    sc = build_multivariate_monotonic_structured_cpt_pc(
        num_units=2, input_layer="bernoulli", parameterize=True, normalized=True
    )
    tc: TorchCircuit = compiler.compile(sc)

    # Compute the probabilities
    worlds = torch.tensor(list(itertools.product([0, 1], repeat=tc.num_variables)))
    assert worlds.shape == (2**tc.num_variables, tc.num_variables)
    tc_outputs = tc(worlds)
    assert tc_outputs.shape == (2**tc.num_variables, 1, 1)
    assert torch.all(torch.isfinite(tc_outputs))
    probs = torch.exp(tc_outputs)
    probs = probs.squeeze(dim=2).squeeze(dim=1)

    # Sample data points unconditionally
    num_samples = 1_000_000
    query = BackwardSamplingQuery(tc)
    # samples: (num_samples, D)
    samples = query(num_samples=num_samples)
    assert samples.shape == (num_samples, tc.num_variables)
    samples = samples.squeeze(dim=1)

    # Map samples to indices of the probabilities computed above
    samples_idx = samples * torch.tensor(list(reversed([2**i for i in range(tc.num_variables)])))
    samples_idx = torch.sum(samples_idx, dim=-1)

    # Compute ratios and compare with the probabilities
    _, counts = torch.unique(samples_idx, return_counts=True)
    ratios = counts / num_samples
    assert allclose(ratios, probs, rtol=3e-2)

@pytest.mark.parametrize(
    "fold,optimize",
    itertools.product([False, True], [False, True]),
)
def test_query_conditional_backward_sampling(fold: bool, optimize: bool):
    compiler = TorchCompiler(semiring="lse-sum", fold=fold, optimize=optimize)
    sc = build_multivariate_monotonic_structured_cpt_pc(
        num_units=2, input_layer="bernoulli", parameterize=True, normalized=True
    )
    tc: TorchCircuit = compiler.compile(sc)
    num_vars = tc.num_variables

    # Exact joint over all worlds (itertools.product puts x0 as the most significant bit)
    worlds = torch.tensor(list(itertools.product([0, 1], repeat=num_vars)))
    assert worlds.shape == (2 ** num_vars, num_vars)
    log_probs = tc(worlds)
    assert log_probs.shape == (2 ** num_vars, 1, 1)
    assert torch.all(torch.isfinite(log_probs))
    joint = torch.exp(log_probs).squeeze(dim=2).squeeze(dim=1)
    assert torch.isclose(joint.sum(), torch.tensor(1.0, dtype=joint.dtype))

    # p(x1, ..., x_{n-1} | x0 = 1): worlds with x0 = 1 are the second half
    half = 2 ** (num_vars - 1)
    cond = joint[half:] / joint[half:].sum()
    assert torch.isclose(cond.sum(), torch.tensor(1.0, dtype=cond.dtype))

    def empirical(samples: torch.Tensor, n_bits: int) -> torch.Tensor:
        samples = samples.long()
        weights = 2 ** torch.arange(n_bits - 1, -1, -1, device=samples.device)
        idx = (samples * weights).sum(dim=-1)
        # bincount keeps one slot per world, even for worlds that were never sampled
        counts = torch.bincount(idx, minlength=2 ** n_bits)
        return counts.to(joint.dtype) / samples.shape[0]

    num_samples = 1_000_000
    query = BackwardSamplingQuery(tc)

    x = torch.zeros(1, num_vars, dtype=torch.long)
    x[0, 0] = 1
    is_evidence = torch.zeros(1, num_vars, dtype=torch.bool)
    is_evidence[0, 0] = True

    samples = query(num_samples=num_samples, x=x, is_evidence=is_evidence)
    assert samples.shape == (num_samples, num_vars)
    assert torch.all(samples[:, 0] == 1)  # evidence must be respected

    ratios = empirical(samples[:, 1:], num_vars - 1)
    assert torch.allclose(ratios, cond, rtol=3e-2, atol=1e-3)

    x = torch.randint(0, 2, size=(10, num_vars))
    is_evidence = (torch.rand(x.shape) > 0.5).bool()

    samples = query(x=x, is_evidence=is_evidence)
    assert samples.shape == (10, num_vars)

    samples = query(num_samples=10, x=x, is_evidence=is_evidence)
    assert samples.shape == (10, 10, num_vars)