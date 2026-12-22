import dataclasses

import numpy as np
import pytest
import synthetic
import torch

from cr_generalist.config import SMALL
from cr_generalist.model import Model

TINY = dataclasses.replace(
    SMALL, card_width=24, unit_width=32, unit_heads=4, unit_layers=2, map_channels=16,
    map_blocks=1, slot_width=16, state_width=32, memory_width=24, head_width=16, value_width=16,
)  # fmt: skip


def build(**changes) -> Model:
    torch.manual_seed(0)
    model = Model(dataclasses.replace(TINY, **changes), synthetic.layout(), synthetic.table())
    # Away from the start, where some parts are zero or nearly so and would hide a mistake.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.05)
        model.cards.learned.weight[0] = 0
        model.cards.correction.weight[0] = 0
        model.units.buffs.weight[0] = 0
    return model.eval()


@pytest.fixture(scope="module")
def model():
    return build()


@pytest.fixture(scope="module")
def batch(model):
    """obs, masks, starts for 3 battles of 7 decisions, and the other seat's observations."""
    obs, masks = synthetic.observations(model.layout, 21)
    other, _ = synthetic.observations(model.layout, 21, seed=1)
    start = torch.zeros(3, 7, dtype=torch.bool)
    start[0, 0] = start[1, 3] = start[2, 3] = start[2, 6] = True
    shape = (3, 7, -1)
    return (
        torch.from_numpy(obs).view(shape),
        torch.from_numpy(masks).view(shape),
        start,
        torch.from_numpy(other).view(shape),
    )


def any_actions(masks: torch.Tensor, seed=0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    flat = masks.flatten(0, -2).float()
    flat[:, 0] = 0.1 * flat.sum(-1).clamp(min=1)
    return torch.multinomial(flat, 1, generator=generator).view(masks.shape[:-1])


def test_step_and_sequence_agree(model, batch):
    obs, masks, start, other = batch
    actions = any_actions(masks)
    state = tuple(torch.randn(1, 3, TINY.memory_width) for _ in range(2))
    with torch.no_grad():
        whole = model.sequence(obs, masks, state, start, other)
        log_p = whole.policy.log_prob(actions)
        for t in range(obs.shape[1]):
            one = model.step(obs[:, t], masks[:, t], state, start[:, t], other[:, t])
            state = one.state
            torch.testing.assert_close(
                one.policy.log_prob(actions[:, t]), log_p[:, t], atol=1e-5, rtol=1e-4
            )
            torch.testing.assert_close(one.value, whole.value[:, t], atol=1e-5, rtol=1e-4)
    for a, b in zip(state, whole.state, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)


def test_a_decision_does_not_depend_on_its_batch(model):
    """Battles with few units are padded to the fullest of the batch."""
    obs, masks = (torch.from_numpy(a) for a in synthetic.observations(model.layout, 16))
    waits = torch.zeros(16, dtype=torch.long)
    with torch.no_grad():
        together = model.step(obs, masks, model.initial_state(16), enemy_obs=obs)
        log_p = together.policy.log_prob(waits)
        for b in range(16):
            part = slice(b, b + 1)
            alone = model.step(obs[part], masks[part], model.initial_state(1), None, obs[part])
            torch.testing.assert_close(alone.policy.log_prob(waits[part]), log_p[part],
                                       atol=1e-5, rtol=1e-4)  # fmt: skip
            torch.testing.assert_close(alone.value, together.value[part], atol=1e-5, rtol=1e-4)


def test_state_is_forgotten_at_an_episode_start(model, batch):
    obs, masks, _, _ = batch
    start = torch.zeros(3, 7, dtype=torch.bool)
    start[:, 4] = True
    with torch.no_grad():
        after = model.sequence(obs, masks, None, start).policy.log_prob(masks[..., 0] * 0)[:, 4:]
        fresh = model.sequence(obs[:, 4:], masks[:, 4:]).policy.log_prob(masks[:, 4:, 0] * 0)
        kept = model.sequence(obs, masks).policy.log_prob(masks[..., 0] * 0)[:, 4:]
    torch.testing.assert_close(after, fresh, atol=1e-5, rtol=1e-4)
    can_act = masks[:, 4:, 1:].bool().any(-1)
    assert not torch.allclose(kept[can_act], fresh[can_act])


def test_probabilities_cover_exactly_the_open_actions(model):
    obs, masks = synthetic.observations(model.layout, 6, seed=3)
    obs, masks = torch.from_numpy(obs), torch.from_numpy(masks)
    every = torch.arange(model.layout.actions)
    with torch.no_grad():
        for b in range(len(obs)):
            count = len(every)
            policy = model.step(
                obs[b].expand(count, -1), masks[b].expand(count, -1), model.initial_state(count)
            ).policy
            log_p = policy.log_prob(every)
            assert torch.equal(torch.isfinite(log_p), masks[b].bool())
            assert log_p.exp().sum().item() == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize("greedy", [True, False])
def test_chosen_actions_are_open_and_their_chance_is_the_one_reported(model, batch, greedy):
    obs, masks, start, _ = batch
    with torch.no_grad():
        policy = model.sequence(obs, masks, None, start).policy
        for _ in range(10):
            actions, log_p = policy.choose(greedy)
            assert masks.gather(-1, actions[..., None]).all()
            torch.testing.assert_close(policy.log_prob(actions), log_p, atol=1e-5, rtol=1e-4)


def test_policy_never_reads_the_enemys_hidden_side(model, batch):
    obs, masks, start, other = batch
    actions = any_actions(masks)
    changed = other.flip(0, 1)
    with torch.no_grad():
        outs = [model.sequence(obs, masks, None, start, seen) for seen in (None, other, changed)]
    reference = outs[0]
    assert reference.value is None
    for out in outs[1:]:
        assert torch.equal(out.policy.log_prob(actions), reference.policy.log_prob(actions))
        assert all(torch.equal(a, b) for a, b in zip(out.state, reference.state, strict=True))
    assert not torch.allclose(outs[1].value, outs[2].value)


def test_an_untouched_card_is_exactly_its_stats():
    model = Model(TINY, synthetic.layout(), synthetic.table())
    learned, stats = model.cards()
    assert not learned.any()
    # Touch one card by training, and leave the rest.
    row = model.encoder.table.row_of
    touched, other = row["card", "Runner"], row["card", "Shooter"]
    optimizer = torch.optim.SGD(model.cards.parameters(), lr=0.1)
    sum(model.cards())[touched].square().sum().backward()
    optimizer.step()
    learned, stats = model.cards()
    assert learned[touched].any()
    assert torch.equal(sum(model.cards())[other], stats[other])
    direct = model.cards.stats(torch.from_numpy(model.encoder.table.features()[other]))
    torch.testing.assert_close(stats[other], direct)
    # A form is its base card's learned vector and its own correction: untouched, not its own.
    form = row["card", "Runner_EV"]
    assert torch.equal(learned[form], learned[touched])
    assert torch.equal(learned[form], learned[row["unit", "RunnerEvolved"]])


def test_hidden_stats_leave_the_learned_vector():
    model = build(stat_hide_probability=1.0)
    rows = torch.arange(len(model.encoder.table))[None]
    learned, stats = model.cards()
    assert stats[1:].any()
    torch.testing.assert_close(model.train()._vectors(1, 1)(rows)[0], learned[rows[0]])
    torch.testing.assert_close(model.eval()._vectors(1, 1)(rows)[0], (learned + stats)[rows[0]])


def test_stats_are_hidden_for_a_name_throughout_a_sequence():
    model = build(stat_hide_probability=0.5).train()
    vectors = model._vectors(4, 5)
    hidden = vectors.hidden.view(4, 5, -1)
    assert torch.equal(hidden, hidden[:, :1].expand_as(hidden))
    assert 0.2 < hidden.float().mean() < 0.8


@pytest.mark.parametrize("summary", [True, False])
def test_map_summary_switch(summary):
    model = build(map_summary=summary)
    obs, masks = (torch.from_numpy(a) for a in synthetic.observations(model.layout, 4))
    policy = model.step(obs, masks, model.initial_state(4)).policy
    policy.step_log_probabilities()[0][1:, 0].sum().backward()  # act or wait alone
    reached = model.map.place.weight.grad is not None and model.map.place.weight.grad.any()
    assert bool(reached) == summary


def test_training_step_reaches_every_part():
    model = build(stat_hide_probability=0.2).train()
    obs, masks = (
        torch.from_numpy(a).view(4, 6, -1) for a in synthetic.observations(model.layout, 24)
    )
    out = model.sequence(obs, masks, enemy_obs=obs.flip(0))
    log_p = out.policy.log_prob(any_actions(masks))
    (out.value.square().mean() - log_p.mean()).backward()
    missing = {n for n, p in model.named_parameters() if p.grad is None or not p.grad.any()}
    # The same number added to every option changes no chance: its gradient is 0 but for rounding.
    assert missing <= {"option.2.bias"}
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_weights_follow_their_names(tmp_path):
    """Another data version puts names in another order, drops some and adds others."""
    model = build()
    model.save(tmp_path / "weights.pt")
    names = list(reversed(model.layout.vocabulary))
    layout = synthetic.layout(names=names, buffs=["Stun", "New", "Slow"])
    table = synthetic.table(["Newcomer", *reversed(synthetic.CARDS)])
    loaded = Model.load(tmp_path / "weights.pt", layout, table)
    old, new = model.cards.learned.weight, loaded.cards.learned.weight
    for name in model.cards.names[1:]:
        assert torch.equal(new[loaded.cards.names.index(name)], old[model.cards.names.index(name)])
    assert not new[loaded.cards.names.index("Newcomer")].any()
    assert torch.equal(new[-1], old[-1])
    buffs = loaded.units.buffs.weight
    assert torch.equal(buffs[1], model.units.buffs.weight[2]) and not buffs[2].any()


def test_unknown_values_are_flags_not_amounts(model):
    la, e = model.layout, model.layout.entity
    obs, _ = synthetic.observations(la, 8, seed=5)
    rows = obs[:, la.header_ints :].reshape(8, la.max_entities, -1)
    seen = model.encoder(torch.from_numpy(obs))
    used = seen.units.used.numpy()
    count = used.shape[1]
    trail = (rows[:, :count, e["row"]] == -1) & used
    assert (seen.units.rows.numpy()[trail] == model.encoder.unknown).all() and trail.any()
    assert not seen.units.numbers[~seen.units.used].any()
    changed = obs.copy()  # what stands beside a -1 is not read
    aim = rows[:, :, e["aim_y"]] == -1
    assert aim.any()
    for x in la.header["pending_x"]:
        changed[:, x] += 0
    empty = obs[:, list(la.header["hand_card"])] == -1
    changed[:, list(la.header["hand_cost"])] += 3 * empty
    again = model.encoder(torch.from_numpy(changed))
    assert torch.equal(seen.hand.numbers, again.hand.numbers)
    assert np.isfinite(seen.units.numbers.numpy()).all()


def test_a_little_elixir_shows_where_it_completes_one(model):
    """Between two decisions elixir moves by about 0.09. Read only as a share of the bar, that is
    too faint to learn from at which amount a teacher acts."""
    la = model.layout
    obs = torch.from_numpy(synthetic.observations(la, 1)[0]).repeat(3, 1)
    obs[:, la.one("elixir_reserved")] = 0
    obs[:, la.one("elixir")] = torch.tensor([88_500, 89_400, 90_300], dtype=obs.dtype)
    seen = model.encoder(obs).situation
    assert (seen[1] - seen[0]).abs().max() > 0.05
    assert (seen[2] - seen[1]).abs().max() == 1
