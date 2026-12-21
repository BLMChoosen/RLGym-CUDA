"""Black-box acceptance tests for GPU action parsers."""

from __future__ import annotations

from typing import List, Tuple

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU required for rlgym-cuda action parser tests",
)

CUDA_DEVICE = torch.device("cuda:0")


def _reference_rlgym_lookup_table() -> List[List[float]]:
    """Exact pure-Python reference for RLGym-Original LookupTableAction.make_lookup_table()."""
    actions: List[List[float]] = []
    # Ground (24 actions)
    for throttle in (-1, 0, 1):
        for steer in (-1, 0, 1):
            for boost in (0, 1):
                for handbrake in (0, 1):
                    if boost == 1 and throttle != 1:
                        continue
                    actions.append(
                        [float(throttle or boost), float(steer), 0.0, float(steer), 0.0, 0.0, float(boost), float(handbrake)]
                    )
    # Aerial (66 actions)
    for pitch in (-1, 0, 1):
        for yaw in (-1, 0, 1):
            for roll in (-1, 0, 1):
                for jump in (0, 1):
                    for boost in (0, 1):
                        if jump == 1 and yaw != 0:
                            continue
                        if pitch == roll == jump == 0:
                            continue
                        handbrake = float(jump == 1 and (pitch != 0 or yaw != 0 or roll != 0))
                        actions.append(
                            [float(boost), float(yaw), float(pitch), float(yaw), float(roll), float(jump), float(boost), handbrake]
                        )
    return actions


@pytest.fixture()
def gpu_state():
    """Provide a lightweight BatchedTransitionEngine state for parser tests."""
    from rlgym_cuda.api import BatchedTransitionEngine

    engine = BatchedTransitionEngine(num_envs=4, cars_per_env=2, tick_skip=8, device=CUDA_DEVICE)
    try:
        yield engine.state
    finally:
        engine.close()


class TestContinuousAction:
    def test_action_space_and_reset(self, gpu_state) -> None:
        from rlgym_cuda.action_parsers import ContinuousAction

        parser = ContinuousAction(device=CUDA_DEVICE)
        assert parser.get_action_space(0) == ("continuous", 8)
        parser.reset(gpu_state, {})

    @pytest.mark.parametrize("shape", [(4, 2, 8), (8, 8)])
    def test_parse_shapes_clamping_and_binarization(self, gpu_state, shape: Tuple[int, ...]) -> None:
        from rlgym_cuda.action_parsers import ContinuousAction

        parser = ContinuousAction(binary_threshold=0.0, device=CUDA_DEVICE)
        raw = torch.empty(shape, dtype=torch.float32, device=CUDA_DEVICE)
        raw[..., 0] = 2.5
        raw[..., 1] = -3.0
        raw[..., 2] = 0.25
        raw[..., 3] = -0.5
        raw[..., 4] = 1.0
        raw[..., 5] = 0.0   # <= 0.0 -> 0.0
        raw[..., 6] = 0.01  # > 0.0 -> 1.0
        raw[..., 7] = -0.5  # <= 0.0 -> 0.0

        parsed = parser.parse_actions(raw, gpu_state, {})
        assert parsed.shape == (8, 8)
        assert parsed.dtype == torch.float32
        assert parsed.device == CUDA_DEVICE
        assert parsed.is_contiguous()

        expected_row = torch.tensor(
            [1.0, -1.0, 0.25, -0.5, 1.0, 0.0, 1.0, 0.0],
            dtype=torch.float32,
            device=CUDA_DEVICE,
        )
        assert torch.allclose(parsed, expected_row.unsqueeze(0).expand_as(parsed))

    def test_custom_binary_threshold(self, gpu_state) -> None:
        from rlgym_cuda.action_parsers import ContinuousAction

        parser = ContinuousAction(binary_threshold=0.5, device=CUDA_DEVICE)
        raw = torch.zeros((4, 2, 8), dtype=torch.float32, device=CUDA_DEVICE)
        raw[..., 5] = 0.5
        raw[..., 6] = 0.51
        raw[..., 7] = 0.25

        parsed = parser.parse_actions(raw, gpu_state, {})
        assert torch.equal(parsed[:, 5], torch.zeros(8, dtype=torch.float32, device=CUDA_DEVICE))
        assert torch.equal(parsed[:, 6], torch.ones(8, dtype=torch.float32, device=CUDA_DEVICE))
        assert torch.equal(parsed[:, 7], torch.zeros(8, dtype=torch.float32, device=CUDA_DEVICE))

    @pytest.mark.parametrize(
        "bad_actions,exc_type",
        [
            ([[0.0] * 8] * 8, (TypeError, ValueError)),
            (torch.zeros((8, 8), dtype=torch.float32, device="cpu"), (ValueError, RuntimeError)),
            (torch.zeros((4, 2, 7), dtype=torch.float32, device=CUDA_DEVICE), ValueError),
            (torch.zeros((7, 8), dtype=torch.float32, device=CUDA_DEVICE), ValueError),
            (torch.zeros((2, 2, 2, 8), dtype=torch.float32, device=CUDA_DEVICE), ValueError),
        ],
    )
    def test_rejects_invalid_inputs(self, gpu_state, bad_actions, exc_type) -> None:
        from rlgym_cuda.action_parsers import ContinuousAction

        parser = ContinuousAction(device=CUDA_DEVICE)
        with pytest.raises(exc_type):
            parser.parse_actions(bad_actions, gpu_state, {})


class TestLookupTableAction:
    def test_action_space_and_exact_90x8_table(self) -> None:
        from rlgym_cuda.action_parsers import LookupTableAction

        parser = LookupTableAction(device=CUDA_DEVICE)
        assert parser.get_action_space(0) == ("discrete", 90)

        table = LookupTableAction.make_lookup_table()
        assert isinstance(table, torch.Tensor)
        assert table.shape == (90, 8)
        assert table.dtype == torch.float32

        ref = torch.tensor(_reference_rlgym_lookup_table(), dtype=torch.float32)
        assert ref.shape == (90, 8)
        assert torch.equal(table.cpu(), ref)

        # Canonical row checks:
        # Ground row 0: throttle=-1, steer=-1, boost=0, handbrake=0
        assert torch.equal(table[0].cpu(), torch.tensor([-1.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0]))
        # Last ground row (index 23): throttle=1, steer=1, boost=1, handbrake=1
        assert torch.equal(table[23].cpu(), torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0]))
        # Aerial row with jump=1 and pitch=-1 sets handbrake=1 (wavedash)
        aerial_jump_rows = table[24:][table[24:, 5] == 1.0]
        assert aerial_jump_rows.shape[0] > 0
        # All aerial jump rows have yaw == 0
        assert torch.all(aerial_jump_rows[:, 3] == 0.0)

    @pytest.mark.parametrize("shape", [(4, 2), (4, 2, 1), (8,), (8, 1)])
    @pytest.mark.parametrize("dtype", [torch.int64, torch.int32, torch.uint8])
    def test_parse_shapes_and_dtypes(self, gpu_state, shape: Tuple[int, ...], dtype: torch.dtype) -> None:
        from rlgym_cuda.action_parsers import LookupTableAction

        parser = LookupTableAction(device=CUDA_DEVICE)
        ref = torch.tensor(_reference_rlgym_lookup_table(), dtype=torch.float32, device=CUDA_DEVICE)

        idx_flat = torch.tensor([0, 5, 17, 23, 24, 45, 72, 89], dtype=dtype, device=CUDA_DEVICE)
        actions = idx_flat.reshape(shape)

        parsed = parser.parse_actions(actions, gpu_state, {})
        assert parsed.shape == (8, 8)
        assert parsed.dtype == torch.float32
        assert parsed.device == CUDA_DEVICE
        assert parsed.is_contiguous()
        assert torch.equal(parsed, ref[idx_flat.long()])

    @pytest.mark.parametrize(
        "bad_actions,exc_type",
        [
            ([0, 1, 2, 3, 4, 5, 6, 7], (TypeError, ValueError)),
            (torch.zeros((8,), dtype=torch.int64, device="cpu"), (ValueError, RuntimeError)),
            (torch.zeros((4, 3), dtype=torch.int64, device=CUDA_DEVICE), ValueError),
            (torch.zeros((4, 2, 2), dtype=torch.int64, device=CUDA_DEVICE), ValueError),
            (torch.zeros((7,), dtype=torch.int64, device=CUDA_DEVICE), ValueError),
        ],
    )
    def test_rejects_invalid_inputs(self, gpu_state, bad_actions, exc_type) -> None:
        from rlgym_cuda.action_parsers import LookupTableAction

        parser = LookupTableAction(device=CUDA_DEVICE)
        with pytest.raises(exc_type):
            parser.parse_actions(bad_actions, gpu_state, {})
