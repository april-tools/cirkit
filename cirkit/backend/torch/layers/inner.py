from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import einops as E
import torch
from torch import Tensor

from cirkit.backend.torch.layers.base import TorchLayer
from cirkit.backend.torch.parameters.parameter import TorchParameter
from cirkit.backend.torch.semiring import Semiring, SumProductSemiring, LSESumSemiring

# (sample_ids, folds, units) — three parallel 1-D tensors of length P, where P is the number
# of active paths at a layer during top-down (backward) sampling.
BackwardSelection = tuple[Tensor, Tensor, Tensor]


@dataclass
class ArityBranch:
    """The local result of `backward_sample` for one arity slot of an inner layer.

    `sample_ids` and `folds` are subsets of the parent's selection (subset = identity
    when all paths are active at this slot, e.g. Hadamard/CPT). `units` is the unit
    each path selects in the child at this slot.

    The driver translates `folds` (parent fold) through `entry.in_fold_idx[0]` to find
    the child concat-fold, then dispatches across children via `entry.in_module_ids[0]`.
    """

    sample_ids: Tensor
    folds: Tensor
    units: Tensor


class TorchInnerLayer(TorchLayer, ABC):
    """The abstract base class for inner layers, i.e., either sum or product layers."""

    def __init__(
        self,
        num_input_units: int,
        num_output_units: int,
        arity: int = 2,
        *,
        semiring: Semiring | None = None,
        num_folds: int = 1,
    ):
        """Initialize an inner layer.

        Args:
            num_input_units: The number of input units.
            num_output_units: The number of output units.
            arity: The arity of the layer.
            semiring: The evaluation semiring.
                Defaults to [SumProductSemiring][cirkit.backend.torch.semiring.SumProductSemiring].
            num_folds: The number of channels.
        """
        super().__init__(
            num_input_units=num_input_units,
            num_output_units=num_output_units,
            arity=arity,
            semiring=semiring,
            num_folds=num_folds,
        )

    @property
    def fold_settings(self) -> tuple[Any, ...]:
        pshapes = [(n, p.shape) for n, p in self.params.items()]
        return *self.config.items(), *pshapes

    def __call__(self, x: Tensor) -> Tensor:
        return super().__call__(x)

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        """Invoke the forward function.

        Args:
            x: The tensor input to this layer, having shape $(F, H, B, K_i)$, where $F$
                is the number of folds, $H$ is the arity, $B$ is the batch size, and
                $K_i$ is the number of input units.

        Returns:
            Tensor: The tensor output of this layer, having shape $(F, B, K_o)$, where $K_o$
                is the number of output units.
        """

    def sample(self, x: Tensor) -> tuple[Tensor, Tensor | None]:
        """Perform a forward sampling step.

        Args:
            x: A tensor representing the input variable assignments, having shape
                $(F, H, C, K, N, D)$, where $F$ is the number of folds, $H$ is the arity,
                $C$ is the number of channels, $K$ is the numbe rof input units, $N$ is the number
                of samples, $D$ is the number of variables.

        Returns:
            Tensor: A new tensor representing the new variable assignements the layers gives
                as output.

        Raises:
            TypeError: If sampling is not supported by the layer.
        """
        raise TypeError(f"Sampling not implemented for {type(self)}")

    def backward_sample(self, selection: BackwardSelection, forward_input: torch.Tensor | None = None) -> list[ArityBranch]:
        """Perform a single top-down (backward) sampling step at this layer.

        Args:
            selection: `(sample_ids, folds, units)` — the active paths reaching this layer
                from above. All three are 1-D tensors of the same length P.
            forward_input: The input to the layer during forward evaluation. If not None, it can be used
                to do conditional sampling.

        Returns:
            A list of length `arity`; entry `h` describes what to propagate to arity slot `h`.
            Sum layers return a non-trivial subset per slot (paths whose sampled input falls
            in slot `h`); Hadamard/CPT broadcast the full selection to every slot.

        Raises:
            TypeError: If backward sampling is not supported by the layer.
        """
        raise TypeError(f"Backward sampling not implemented for {type(self).__name__}")


class TorchHadamardLayer(TorchInnerLayer):
    """The Hadamard product layer, which computes an element-wise (or Hadamard) product of
    the input vectors it receives as inputs.
    See the symbolic [HadamardLayer][cirkit.symbolic.layers.HadamardLayer] for more details.
    """

    def __init__(
        self,
        num_input_units: int,
        arity: int = 2,
        *,
        semiring: Semiring | None = None,
        num_folds: int = 1,
    ):
        """Initialize a Hadamard product layer.

        Args:
            num_input_units: The number of input units, which is equal to the number of
                output units.
            arity: The arity of the layer.
            semiring: The evaluation semiring.
                Defaults to [SumProductSemiring][cirkit.backend.torch.semiring.SumProductSemiring].
            num_folds: The number of channels.

        Raises:
            ValueError: If the arity is not at least 2.
            ValueError: If the number of input units is not the same as the number of output units.
        """
        if arity < 2:
            raise ValueError("The arity should be at least 2")
        super().__init__(
            num_input_units,
            num_input_units,
            arity=arity,
            semiring=semiring,
            num_folds=num_folds,
        )

    @property
    def config(self) -> Mapping[str, Any]:
        return {
            "num_input_units": self.num_input_units,
            "arity": self.arity,
        }

    def forward(self, x: Tensor) -> Tensor:
        return self.semiring.prod(x, dim=1, keepdim=False)  # shape (F, H, B, K) -> (F, B, K).

    def sample(self, x: Tensor) -> tuple[Tensor, None]:
        # Concatenate samples over disjoint variables through a sum
        # x: (F, H, C, K, num_samples, D)
        x = torch.sum(x, dim=1)  # (F, C, K, num_samples, D)
        return x, None

    def backward_sample(self, selection: BackwardSelection, forward_input: torch.Tensor | None = None) -> list[ArityBranch]:
        # Independence across children: broadcast the selection unchanged to every arity slot.
        sample_ids, folds, units = selection
        return [ArityBranch(sample_ids, folds, units) for _ in range(self.arity)]


class TorchKroneckerLayer(TorchInnerLayer):
    """The Kronecker product layer, which computes the Kronecker product of the input vectors
    it receives as input.
    See the symbolic [KroneckerLayer][cirkit.symbolic.layers.KroneckerLayer] for more details.
    """

    def __init__(
        self,
        num_input_units: int,
        arity: int = 2,
        *,
        semiring: Semiring | None = None,
        num_folds: int = 1,
    ):
        """Initialize a Kronecker product layer.

        Args:
            num_input_units: The number of input units. The number of output units is the power of
                the number of input units to the arity.
            arity: The arity of the layer. Defaults to 2 (which is the only supported arity).
            semiring: The evaluation semiring.
                Defaults to [SumProductSemiring][cirkit.backend.torch.semiring.SumProductSemiring].
            num_folds: The number of channels.

        Raises:
            ValueError: If the number of input units is not the same as the number of output units.
        """
        super().__init__(
            num_input_units,
            num_input_units**arity,
            arity=arity,
            semiring=semiring,
            num_folds=num_folds,
        )

    @property
    def config(self) -> Mapping[str, Any]:
        return {
            "num_input_units": self.num_input_units,
            "arity": self.arity,
        }

    def forward(self, x: Tensor) -> Tensor:
        # x: (F, H, B, Ki)
        y0 = x[:, 0]
        for i in range(1, x.shape[1]):
            y0 = y0.unsqueeze(dim=-1)  # (F, B, K, 1).
            y1 = x[:, i].unsqueeze(dim=-2)  # (F, B, 1, Ki).
            # y0: (F, B, K=K * Ki).
            y0 = torch.flatten(self.semiring.mul(y0, y1), start_dim=-2)
        # y0: (F, B, Ko=Ki ** arity)
        return y0

    def sample(self, x: Tensor) -> tuple[Tensor, Tensor | None]:
        # x: (F, H, C, K, num_samples, D)
        y0 = x[:, 0]
        for i in range(1, x.shape[1]):
            y0 = y0.unsqueeze(dim=3)  # (F, C, K, 1, num_samples, D)
            y1 = x[:, i].unsqueeze(dim=2)  # (F, C, 1, Ki, num_samples, D)
            y0 = torch.flatten(y0 + y1, start_dim=2, end_dim=3)
        # y0: (F, C, Ko=Ki ** arity, num_samples, D)
        return y0, None


class TorchSumLayer(TorchInnerLayer):
    """The sum layer torch implementation.
    See the symbolic [SumLayer][cirkit.symbolic.layers.SumLayer] for more details."""

    def __init__(
        self,
        num_input_units: int,
        num_output_units: int,
        arity: int = 1,
        *,
        weight: TorchParameter,
        semiring: Semiring | None = None,
        num_folds: int = 1,
    ):
        r"""Initialize a sum layer.

        Args:
            num_input_units: The number of input units.
            num_output_units: The number of output units.
            arity: The arity of the layer.
            weight: The weight parameter, which must have shape $(F, K_o, K_i\cdot H)$,
                where $F$ is the number of folds, $K_o$ is the number of output units,
                   $K_i$ is the number of input units, and $H$ is the arity.
            semiring: The evaluation semiring.
                Defaults to [SumProductSemiring][cirkit.backend.torch.semiring.SumProductSemiring].
            num_folds: The number of channels.

        Raises:
            ValueError: If the arity is not a positive integer.
            ValueError: If the arity, the number of input and output units are incompatible with the
                shape of the weight parameter.
        """
        if arity < 1:
            raise ValueError("The arity must be a positive integer")
        super().__init__(
            num_input_units,
            num_output_units,
            arity=arity,
            semiring=semiring,
            num_folds=num_folds,
        )
        if not self._valid_weight_shape(weight):
            raise ValueError(
                f"Expected number of folds {self.num_folds} "
                f"and shape {self._weight_shape} for 'weight', found"
                f"{weight.num_folds} and {weight.shape}, respectively"
            )
        self.weight = weight

    def _valid_weight_shape(self, w: TorchParameter) -> bool:
        if w.num_folds != self.num_folds:
            return False
        return w.shape == self._weight_shape

    @property
    def _weight_shape(self) -> tuple[int, ...]:
        return self.num_output_units, self.num_input_units * self.arity

    @property
    def config(self) -> Mapping[str, Any]:
        return {
            "num_input_units": self.num_input_units,
            "num_output_units": self.num_output_units,
            "arity": self.arity,
        }

    @property
    def params(self) -> Mapping[str, TorchParameter]:
        return {"weight": self.weight}

    def forward(self, x: Tensor) -> Tensor:
        # x: (F, H, B, Ki) -> (F, B, H * Ki)
        # weight: (F, Ko, H * Ki)
        x = x.permute(0, 2, 1, 3).flatten(start_dim=2)
        weight = self.weight()
        return self.semiring.einsum(
            "fbi,foi->fbo", inputs=(x,), operands=(weight,), dim=-1, keepdim=True
        )  # shape (F, B, K_o).

    def sample(self, x: Tensor) -> tuple[Tensor, Tensor]:
        weight = self.weight()
        negative = torch.any(weight < 0.0)
        normalized = torch.allclose(torch.sum(weight, dim=-1), torch.ones(1, device=weight.device))
        if negative or not normalized:
            raise TypeError("Sampling in sum layers only works with positive weights summing to 1")

        # x: (F, H, Ki, num_samples, D) -> (F, H * Ki, num_samples, D)
        x = x.flatten(1, 2)

        num_samples = x.shape[2]
        d = x.shape[3]

        # mixing_distribution: (F, Ko, H * Ki)
        mixing_distribution = torch.distributions.Categorical(probs=weight)

        # mixing_samples: (num_samples, F, Ko) -> (F, Ko, num_samples)
        mixing_samples = mixing_distribution.sample((num_samples,))
        mixing_samples = E.rearrange(mixing_samples, "n f k -> f k n")

        # mixing_indices: (F, Ko, num_samples, D)
        mixing_indices = E.repeat(mixing_samples, "f k n -> f k n d", d=d)

        # x: (F, Ko, num_samples, D)
        x = torch.gather(x, dim=1, index=mixing_indices)
        return x, mixing_samples

    def em_accumulate(self):
        # The gradient automatically accumulate for sum weights
        pass

    def em_step(self, step_size: float, pseudocount: float, alpha: float):
        weight = list(self.parameters())[0]
        if not weight.requires_grad:
            return
        weight_grad = weight.grad.clamp(0.0)
        unn_exp_weight = weight * weight_grad
        exp_weight = (unn_exp_weight + pseudocount / self.weight.shape[-1]) / (
            unn_exp_weight.sum(dim=-1, keepdim=True) + pseudocount
        )

        weight.data.lerp_(exp_weight, weight=step_size)

    def backward_sample(
            self,
            selection: BackwardSelection,
            forward_input: torch.Tensor | None = None,
    ) -> list[ArityBranch]:
        # Sample which of (Ki * arity) inputs each path follows, then split by arity slot.
        sample_ids, folds, units = selection

        weight = self.weight()
        # Shared-parameter layers replicate `weight` across folds — collapse fold index.
        param_folds = folds % weight.shape[0]
        selected_weights = weight[param_folds, units]  # (P, Ki*H)

        if forward_input is None:
            dist = torch.distributions.Categorical(probs=selected_weights)
        else:
            if forward_input.shape[2] != 1:
                raise NotImplementedError(
                    "Conditional backward sampling supports a single evidence assignment"
                )
            # forward_input: (F, H, 1, Ki) -> (F, H * Ki), same input order as the weight
            child_values = forward_input.permute(0, 2, 1, 3).flatten(start_dim=2)[:, 0]
            # Posterior over inputs: w[f, o, i] * c_i(evidence), up to normalization
            if self.semiring is LSESumSemiring:
                logits = torch.log(selected_weights) + child_values[folds]
                dist = torch.distributions.Categorical(logits=logits)
            elif self.semiring is SumProductSemiring:
                dist = torch.distributions.Categorical(probs=selected_weights * child_values[folds])
            else:
                raise NotImplementedError(
                    f"Conditional sampling is not supported for semiring {self.semiring}"
                )
        input_idx = dist.sample()  # (P,)

        arity_branch = input_idx // self.num_input_units
        unit_within = input_idx % self.num_input_units

        branches: list[ArityBranch] = []
        for h in range(self.arity):
            mask = arity_branch == h
            if mask.any():
                idx = mask.nonzero(as_tuple=True)[0]
                branches.append(ArityBranch(sample_ids[idx], folds[idx], unit_within[idx]))
            else:
                empty = torch.empty(0, dtype=torch.long, device=sample_ids.device)
                branches.append(ArityBranch(empty, empty, empty))
        return branches

    def em_accumulate(self):
        # The gradient automatically accumulate for sum weights
        pass

    def em_step(self, step_size: float, pseudocount: float, alpha: float):
        weight = list(self.parameters())[0]
        if not weight.requires_grad:
            return
        weight_grad = weight.grad.clamp(0.0)
        unn_exp_weight = weight * weight_grad
        exp_weight = (unn_exp_weight + pseudocount / self.weight.shape[-1]) / (
            unn_exp_weight.sum(dim=-1, keepdim=True) + pseudocount
        )
