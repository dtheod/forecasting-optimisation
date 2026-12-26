# Learning inventory optimisation with HDPO

Every week, 30 stores must decide how much to order of each of 80 products. Order too little and you lose sales. Order too much and food spoils and storage costs add up.

This project trains a small neural network to make that decision. It uses **HDPO** (Hindsight Differentiable Policy Optimization) from [Alvo, Russo, Kanoria & Lee, *Deep Reinforcement Learning for Inventory Networks*](https://arxiv.org/abs/2306.11246). The code is short and commented so you can learn the ideas by reading it.

## Run it

```bash
uv sync --extra dev
uv run python src/main.py     # train and compare, under a minute on a laptop CPU
uv run pytest
```

The CSV files are expected in `data/raw/` (they are not in git).

## The problem in RL words

| RL term | Here | Code |
|---|---|---|
| **State** | Stock on the shelf and orders on their way | `State` in `simulator.py` |
| **Action** | How many units to order this week | the output of a policy |
| **Policy** | The rule that turns a state into an action | `policies.py` |
| **Transition** | Sell, spoil, receive deliveries | the loop in `simulate` |
| **Reward** | Minus the week's cost | `Result.cost` |
| **Episode** | Replaying a stretch of past weeks | one call to `simulate` |

What makes it hard is **delay**. An order arrives 1 to 3 weeks later, so today's action affects costs weeks from now. Working out which action caused which cost is the central problem of RL.

### What does a week cost?

A perfect week sells every unit customers want and wastes nothing. We count what falls short of that:

```
cost = lost sales × margin  +  spoiled units × unit cost  +  leftover units × holding cost
```

Minimising this is the same as maximising profit. A test in `tests/` checks it.

## The key idea: HDPO

**Most RL methods, such as PPO, treat the world as a black box.** They try random actions, see which gave more reward, and make those more likely. This works almost anywhere, but it is noisy and needs many tries.

**Inventory is not a black box.** We can write its rules down: `leftover = stock - sales`. The one thing we can't write down is customer demand, and demand does not depend on what we order. So we can replay past demand and ask, *in hindsight*, "what if we had ordered differently?"

If the simulator is made of PyTorch operations, calculus answers that question:

```
weights → order → stock → sales → cost
   ↑________________________________|
         loss.backward()
```

`backward()` follows the cost back through every simulated week to every weight in the network. One replay gives a direct improvement direction, with no random exploration.

You would need PPO-style methods when you can't write the rules down, or when actions change the unknown part, for example if empty shelves drove customers away for good.

## Read the code in this order

1. **`src/simulator.py`**: the world. Follow one week through the loop in `simulate`.
2. **`src/policies.py`**: the textbook "order-up-to" rule, then the neural network.
3. **`src/train.py`**: the training loop. HDPO is the few lines around `loss.backward()`.
4. **`src/data.py`**: loading, and why sales are not the same as demand.
5. **`src/main.py`**: puts it together and scores both policies on unseen weeks.

Two details worth understanding:

- **Straight-through rounding** (`to_valid_order`). Suppliers only sell whole case packs. Rounding has no useful gradient, so we round going forward and ignore the rounding going backward.
- **Estimating demand** (`estimate_demand`). In 40% of weeks the shelf ran empty, so we only know demand was *at least* what was sold. Training on raw sales would teach the network that empty shelves mean no demand.

## Results

Weeks 0-51 are for training, 52-64 for choosing when to stop, and 65-77 for this final test. The baseline is an order-up-to rule with a safety multiplier tuned for each product.

| Policy | Lost margin | Spoilage | Holding | Total cost | Demand served |
|---|---:|---:|---:|---:|---:|
| Order-up-to | 37,764 | 36,143 | 13,746 | 87,652 | 83.6% |
| Neural (HDPO) | 36,764 | 31,211 | 11,343 | **79,318** | 85.2% |

The neural policy costs **9.5% less** (9.5% to 10.6% over three random seeds). Without promotion information, which the baseline does not use, it still costs 7.6% less.

### What to be careful about

- **Demand in stockout weeks is an estimate.** If raw sales are used as demand instead, the saving drops to about 5% and is no longer clearly different from zero.
- **Past demand is an input.** In a real store you would only see sales, so you would have to estimate demand there too.
- **Store capacity is ignored.** The neural policy's stock is over a store's capacity in about 5% of store-weeks (17% for the baseline).
- **The history is short**: 78 weeks, with 13 for the test.

## Experiments to try

1. Remove the rounding in `to_valid_order` and see how much minimum orders cost.
2. Replace the straight-through line with plain `return valid`. Predict what happens to training first.
3. Set `LOOKBACK` to 2 or 16. How much history helps?
4. Add a cost for stock above store capacity.
5. Implement REINFORCE or PPO on the same simulator, and compare how many simulated weeks each needs.
