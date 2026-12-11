import pytest
import torch

from echoedit import EchoEdit, EchoEditPlus, EditConfig, EditStats


@pytest.mark.parametrize("method", [EchoEdit, EchoEditPlus])
def test_velocity_pairs_follow_method_coupling(method) -> None:
    source = torch.tensor([[[2.0]]])
    sigmas = torch.tensor([1.0, 0.8, 0.3, 0.0])
    source_states, target_states = [], []

    def source_velocity(state, sigma):
        source_states.append((state.clone(), sigma.item()))
        return torch.zeros_like(state)

    def target_velocity(state, sigma):
        target_states.append((state.clone(), sigma.item()))
        return torch.ones_like(state)

    stats = EditStats()
    final, middle = method(
        source,
        sigmas,
        source_velocity,
        target_velocity,
        config=EditConfig(steps=3, n_max=2, eta=2),
        generator=torch.Generator().manual_seed(7),
        return_middle=True,
        stats=stats,
    )

    assert [sigma for _, sigma in source_states] == pytest.approx([0.8, 0.3])
    assert [sigma for _, sigma in target_states] == pytest.approx([0.8, 0.3])
    torch.testing.assert_close(target_states[0][0], source_states[0][0])
    displacement = target_states[1][0] - source_states[1][0]
    expected = -1.0 if method is EchoEdit else -0.7
    torch.testing.assert_close(displacement, torch.full_like(source, expected))
    torch.testing.assert_close(middle, torch.ones_like(source))
    torch.testing.assert_close(final, torch.full_like(source, 0.4))
    assert stats == EditStats(source_evaluations=2, target_evaluations=2)


@pytest.mark.parametrize("method", [EchoEdit, EchoEditPlus])
def test_noise_average_and_target_only_refinement(method) -> None:
    source = torch.tensor([[[2.0, -1.0]]])
    sigmas = torch.tensor([1.0, 0.5, 0.25, 0.0])
    seed = 41
    reference_rng = torch.Generator().manual_seed(seed)
    first, second, third = (
        torch.randn(source.shape, generator=reference_rng) for _ in range(3)
    )
    expected_middle = source - 0.5 * (first + second) / 2
    if method is EchoEdit:
        expected_refinement_start = (
            expected_middle + (0.5 * source + 0.5 * third) - source
        )
    else:
        expected_refinement_start = 0.5 * expected_middle + 0.5 * third

    def source_velocity(state, sigma):
        assert sigma == 1
        return torch.zeros_like(state)

    def target_velocity(state, sigma):
        if sigma == 0.5:
            torch.testing.assert_close(state, expected_refinement_start)
        elif sigma == 0.25:
            torch.testing.assert_close(state, 0.75 * expected_refinement_start)
        return state

    stats = EditStats()
    result = method(
        source,
        sigmas,
        source_velocity,
        target_velocity,
        config=EditConfig(steps=3, n_max=3, n_min=2, n_avg=2),
        generator=torch.Generator().manual_seed(seed),
        stats=stats,
    )
    torch.testing.assert_close(result, 0.75**2 * expected_refinement_start)
    assert stats == EditStats(source_evaluations=2, target_evaluations=4)


@pytest.mark.parametrize("method", [EchoEdit, EchoEditPlus])
def test_zero_active_steps_is_identity(method) -> None:
    source = torch.tensor([[[1.0]]])

    def unused(*args):
        pytest.fail("Velocity must not be evaluated when n_max is zero")

    final, middle = method(
        source,
        torch.tensor([1.0, 0.0]),
        unused,
        unused,
        config=EditConfig(steps=1, n_max=0),
        return_middle=True,
    )
    torch.testing.assert_close(final, source)
    torch.testing.assert_close(middle, source)
    assert final is not source


@pytest.mark.parametrize(
    "kwargs",
    [
        {"steps": 0},
        {"n_max": 29},
        {"n_min": 3, "n_max": 2},
        {"n_avg": 0},
        {"eta": float("nan")},
    ],
)
def test_invalid_config(kwargs) -> None:
    with pytest.raises(ValueError):
        EditConfig(**kwargs)
