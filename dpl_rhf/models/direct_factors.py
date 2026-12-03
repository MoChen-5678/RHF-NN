from __future__ import annotations

import torch
from torch import nn

from dpl_rhf.models.density_matrix_net import DensityBlockSpec, _DensityBlock


class DirectFactorModel(nn.Module):
    """Non-neural control: the radial factors themselves are the variables.

    Each block carries a free correction matrix of the full interior Dirac
    grid (G and F components, one column per occupied state), starting at
    zero, so the initial state is exactly the analytic start of the network
    model.  The correction passes through the same positive-energy projection
    and thin-QR retraction as the network output; only the parametrization of
    the correction differs.  The interface matches ``DensityMatrixNet``.
    """

    parametrization = "direct"

    def __init__(self, r_grid: torch.Tensor, block_specs: list[DensityBlockSpec]):
        super().__init__()
        if not block_specs:
            raise ValueError("at least one occupied density block is required")
        self.blocks = nn.ModuleList([_DensityBlock(spec) for spec in block_specs])
        for block in self.blocks:
            # The free correction already spans the dilation direction.
            block.raw_dilation.requires_grad_(False)
        self.corrections = nn.ParameterList(
            nn.Parameter(torch.zeros_like(spec.initial_factors)) for spec in block_specs
        )
        self.positive_projectors: dict[str, torch.Tensor] | None = None

    def forward(self) -> list[dict[str, torch.Tensor]]:
        results = []
        for block, correction in zip(self.blocks, self.corrections):
            projector = (
                None if self.positive_projectors is None
                else self.positive_projectors[block.name]
            )
            results.append(block.project(correction, projector))
        return results

    def set_positive_projectors(self, projectors: dict[str, torch.Tensor] | None) -> None:
        if projectors is None:
            self.positive_projectors = None
            return
        missing = {block.name for block in self.blocks}.difference(projectors)
        if missing:
            raise ValueError(f"missing no-sea projectors for {sorted(missing)}")
        self.positive_projectors = {name: value.detach() for name, value in projectors.items()}

    def density_blocks(self) -> list[dict[str, torch.Tensor]]:
        return self.forward()
