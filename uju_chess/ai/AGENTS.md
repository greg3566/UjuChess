# uju_chess/ai

AI for Uju Chess. The game runs on the standard library alone; `model.py`, `agent.py` and `apps/rl.py` use torch.

## Files
- `heuristic.py`: `Heuristic` policy.
- `encode.py`: board -> network input, action -> output index. `agent.py`: `Agent`, the policy of a checkpoint.
- `model.py`: the network.
- `apps/rl.py`: training.

## Environments
- Build: Python 3.8, torch 2.4.1 CPU. Code must run here.
- Training: Python 3.9, torch 2.7.1+cu128.

## Units of play
- Rulebook action: activating one piece. Ending the turn is not an action.
- Program command: act, end turn, undo and redo are separate.
- Step: a piece action, or ending the turn while another action is possible. If nothing else is possible after a
  piece action, ending the turn is part of that step (for `Heuristic`, its weight is the result if the game ends, else
  the score with no AP left).
- Options: the legal steps of a state.

## Encoding
- Turn player's view: black's board is rotated by 180 degrees, flipping the file direction of actions (`MIRROR`).
- Input: 19 planes per square, 7 scalars bounded by tanh(2x). The state is Markov but for repetitions, which are
  not encoded.
- Map supplies are not encoded: only maps without supplies are supported.
- Output index: `action_id * 49 + square`, then `END`.

## Model
Chessformer GAB-4M (arXiv 2605.19091, github.com/CSSLab/maia3), adapted:
- Tokens: 49 squares, then Promote, Harvest and End. Scalars are concatenated to each square.
- Attention policy: q(from) . k(to) for moves, q_product(from) . k(to) for Produce, q(from) . k(token) for Promote
  and Harvest; ending the turn from the End token.
- Outputs: policy logits per output index, and the value logit x, V = tanh(x / 2).

## Training
`apps/rl.py`. Each iteration collects games into a buffer of the last `--window` iterations and trains on
`--reuse` samples per new row. Reward 1, -1 or 0 at the end; games are truncated at 300 turns and bootstrapped (the
input has no turn count).
- Warmup: `Heuristic` self-play. V learns z (on every `--critic-every`-th step only, as z is shared by a
  game's rows), the policy the Heuristic probabilities.
- Self-play by the EMA net: Q = r, or gamma * sigma * V(state after the option) (sigma = -1 if the turn passes),
  pi' = softmax(lam * policy logits + beta * Q), lam < 1 decaying the beta * Q of earlier iterations. Moves are
  sampled from pi', with Dirichlet noise in the first turns; pi' is stored as the policy target.
- Value target (self-play), computed at training time: the rest of the turn as played, then -V_EMA of the next
  turn's first state, discounted per step; the reward if the game ends in the turn.
- Losses, summed: value BCE to (y + 1) / 2, policy cross-entropy over the options.
- Eval every `--eval-every` iterations: latest vs best and vs the previous best (first `Heuristic`); best vs
  previous best is reused. The best is replaced if the Elo gain of latest over it, direct and through the previous
  best, exceeds `--z` standard errors; the old best then becomes the previous best if at least `--window` iterations
  (Heuristic: 0) newer than it.

## Style
Brief code, no excess comments or helpers. Ask before deciding anything unclear.
