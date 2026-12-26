"""Checks on the parts where a silent mistake would teach the policy nonsense."""

import numpy as np
import pytest
import torch

from data import InventoryData, estimate_demand
from policies import LOOKBACK, NeuralPolicy, OrderUpToPolicy
from simulator import MAX_LEAD_TIME, State, simulate, to_valid_order

WEEKS = 20


def make_data(**overrides) -> InventoryData:
    """One series selling 10 units a week, with no rounding or spoilage."""
    values = {
        "demand": torch.full((1, WEEKS), 10.0),
        "promo": torch.zeros(1, WEEKS),
        "margin": torch.full((1, WEEKS), 2.0),
        "unit_cost": torch.tensor([3.0]),
        "holding_cost": torch.tensor([0.5]),
        "spoilage_rate": torch.tensor([0.0]),
        "lead_time": torch.tensor([1]),
        "case_pack": torch.tensor([1.0]),
        "min_order": torch.tensor([1.0]),
        "initial_stock": torch.tensor([0.0]),
        "typical_demand": torch.tensor([10.0]),
        "sku": torch.tensor([0]),
    }
    return InventoryData(**(values | overrides))


def always_order(units: float):
    return lambda state, data, week: torch.tensor([units])


@pytest.mark.parametrize("lead_time", [1, 2, 3])
def test_orders_arrive_after_the_lead_time(lead_time):
    data = make_data(lead_time=torch.tensor([lead_time]))
    result = simulate(always_order(10.0), data, start=0, end=5, warm_up=0)
    # The shelf stays empty until the first order lands.
    assert result.sales.item() == 10 * (5 - lead_time)


def test_costs_match_a_hand_calculation():
    data = make_data(
        initial_stock=torch.tensor([30.0]), spoilage_rate=torch.tensor([0.5])
    )
    result = simulate(always_order(0.0), data, start=0, end=2, warm_up=0)
    # Week 0: sell 10, 20 left, 10 spoil. Week 1: sell the last 10.
    assert result.spoilage.item() == 10 * 3.0
    assert result.holding.item() == 20 * 0.5
    assert result.lost_margin.item() == 0


def test_minimising_cost_is_maximising_profit():
    data = make_data(spoilage_rate=torch.tensor([0.2]))
    orders, weeks = 12.0, 10
    result = simulate(always_order(orders), data, start=0, end=weeks, warm_up=0)

    # Follow the stock by hand to value what is left at the end.
    stock = 0.0
    for _ in range(weeks):
        stock = max(stock - 10, 0) * 0.8 + orders
    price, unit_cost = 5.0, 3.0  # margin of 2
    # The final week's order has just arrived, so all ten orders are in `stock`.
    cash = price * result.sales - unit_cost * orders * weeks - result.holding
    profit = cash + unit_cost * stock
    ideal = 2.0 * result.demand
    assert profit.item() == pytest.approx((ideal - result.cost).item(), rel=1e-5)


def test_valid_orders_respect_packs_and_minimum_but_keep_the_gradient():
    data = make_data(case_pack=torch.tensor([6.0]), min_order=torch.tensor([12.0]))
    wanted = torch.tensor([2.0, 7.0, 14.0, 16.0], requires_grad=True)
    order = to_valid_order(wanted, data)
    assert order.tolist() == [0.0, 12.0, 12.0, 18.0]
    order.sum().backward()
    assert wanted.grad.tolist() == [1.0, 1.0, 1.0, 1.0]


def test_gradient_through_the_simulator_matches_a_finite_difference():
    # Nudge an order and re-run: the cost must move as backward() predicts.
    # Orders of 12 use no rounding here, so the gradient should be exact.
    data = make_data(case_pack=torch.tensor([0.01]), min_order=torch.tensor([0.01]))
    units = torch.tensor([12.0], requires_grad=True)

    def cost(order):
        return simulate(lambda s, d, w: order, data, 0, 8, warm_up=0).cost.sum()

    cost(units).backward()
    with torch.no_grad():
        slope = (cost(units + 0.1) - cost(units - 0.1)) / 0.2
    assert units.grad.item() == pytest.approx(slope.item(), rel=1e-2)


@pytest.mark.parametrize("policy", [NeuralPolicy(), OrderUpToPolicy(torch.ones(1))])
def test_policies_cannot_see_current_or_future_demand(policy):
    state = State(torch.tensor([5.0]), torch.zeros(1, MAX_LEAD_TIME))
    week = LOOKBACK
    data = make_data()
    before = policy(state, data, week)
    data.demand[:, week:] = 999.0
    assert torch.equal(before, policy(state, data, week))


def test_demand_estimate_only_raises_stockout_weeks():
    sales = np.array([[4, 9, 0, 7, 12]])
    stockout = np.array([[True, False, True, False, True]])
    demand = estimate_demand(sales, stockout, np.random.default_rng(0))[0]
    assert demand[[1, 3]].tolist() == [9, 7]  # in stock: sales are demand
    assert demand[0] in {7, 9, 12}  # sold out at 4: a higher week
    assert demand[2] in {4, 7, 9, 12}  # sold out at 0: any other week
    assert demand[4] == 12  # nothing is higher, so it stays
