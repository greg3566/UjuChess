import argparse
import copy
import math
import os
import random
import shutil
import time
from multiprocessing import Pool
import torch
import torch.nn.functional as F
from uju_chess.ai.agent import after, result, sigma
from uju_chess.ai.encode import OUTPUTS, encode, index, options
from uju_chess.ai.heuristic import Heuristic
from uju_chess.ai.model import Net
from uju_chess.config import load
from uju_chess.rules import Board

H = Heuristic()


def pack(board):
    planes, scalars = encode(board)
    return bytes(round(3 * x) for x in planes), scalars


def softmax(x):
    top = max(x)
    e = [math.exp(v - top) for v in x]
    total = sum(e)
    return [v / total for v in e]


def noisy(p, args, rng):
    """(1 - eps) * p + eps * Dirichlet(alpha)."""
    g = [rng.gammavariate(args.alpha, 1) for _ in p]
    return [(1 - args.eps) * x + args.eps * y / sum(g) for x, y in zip(p, g)]


def prepare(job):
    """For a board: its options, their output indices and its packed input; for the Heuristic, its probabilities of
    the options, else per option (reward, 0) if the game ends after it, or (0, sigma), and the packed inputs after the
    options that do not end it."""
    board, heuristic = job
    opts = options(board)
    kids = [] if heuristic else [after(board, a) for a in opts]
    return (opts, [index(board, a) for a in opts], pack(board),
            softmax([H.beta * H.weight(board, a) for a in opts]) if heuristic else None,
            [(result(c, board.turn_player), 0) if c.winner is not None else (0.0, sigma(c, board.turn_player))
             for c in kids], [pack(c) for c in kids if c.winner is None])


def heuristic_game(job):
    """A Heuristic self-play game, noisy in the first --explore turns, as for chunk(); None if truncated."""
    seed, args, cfg = job
    rng, b, steps = random.Random(seed), Board(cfg), []
    while b.winner is None and b.turn < args.max_turns:
        opts, ks, packed, p, _, _ = prepare((b, True))
        c = after(b, opts[rng.choices(range(len(opts)), noisy(p, args, rng) if b.turn < args.explore else p)[0]])
        steps.append((*packed, ks, p, sigma(c, b.turn_player)))
        b, mover = c, b.turn_player
    return None if b.winner is None else (steps, result(b, mover), None)


def tensors(packed, dev):
    """Planes * 3 as uint8 and scalars."""
    return (torch.frombuffer(bytearray(b"".join(p for p, _ in packed)), dtype=torch.uint8).view(len(packed), -1)
            .to(dev), torch.tensor([s for _, s in packed], device=dev))


@torch.no_grad()
def forward(net, packed, value_only, dev, chunk=4096):
    """Policy logits, or values in [-1, 1] if value_only, on the CPU."""
    out = []
    for k in range(0, len(packed), chunk):
        planes, scalars = tensors(packed[k:k + chunk], dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            o = net(planes.float() / 3, scalars, value_only)
        out.append(torch.tanh(o.float() / 2) if value_only else o[0].float())
    return torch.cat(out).cpu() if out else torch.zeros(0)


def play(players, games, args, cfg, pool, dev, record):
    """Games of players (white, black), colors alternating; a player is H or a net playing pi' = softmax(lam * logits
    + beta * Q) over the options, Q = r or gamma * sigma * V after the option. If record, all sample their policy with
    Dirichlet noise in the first --explore turns, and the games are returned as for chunk(); else nets play the argmax
    of pi' after --explore turns, and the score of players[0] is returned, draws and truncations counting 0.5."""
    pairs = [players if g % 2 == 0 else players[::-1] for g in range(games)]
    boards, steps = [Board(cfg) for _ in pairs], [[] for _ in pairs]
    while True:
        live = [g for g, b in enumerate(boards) if b.winner is None and b.turn < args.max_turns]
        if not live:
            break
        who = [pairs[g][boards[g].turn_player] for g in live]
        res = pool.map(prepare, [(boards[g], a is H) for g, a in zip(live, who)],
                       chunksize=max(1, len(live) // (4 * args.workers)))
        out = {}
        for net in {id(a): a for a in who if a is not H}.values():
            mine = [r for a, r in zip(who, res) if a is net]
            out[id(net)] = (iter(forward(net, [r[2] for r in mine], False, dev)),
                            iter(forward(net, [k for r in mine for k in r[5]], True, dev).tolist()))
        for g, a, (opts, ks, packed, p, kids, _) in zip(live, who, res):
            b, player = boards[g], boards[g].turn_player
            if a is not H:
                logits, kv = next(out[id(a)][0])[ks], out[id(a)][1]
                q = torch.tensor([r if s == 0 else args.gamma * s * next(kv) for r, s in kids])
                p = torch.softmax(args.lam * logits + args.beta * q, 0).tolist()
            mu = noisy(p, args, random) if record and b.turn < args.explore else p
            if a is H or record or b.turn < args.explore:
                k = random.choices(range(len(opts)), mu)[0]
            else:
                k = max(range(len(opts)), key=p.__getitem__)
            if opts[k] is None:
                b.end_turn()
            else:
                b.act(*opts[k])
                if not any(b.legal()):
                    b.end_turn()
            if record:
                steps[g].append((*packed, ks, p, sigma(b, player)))
    if record:
        return [(s, result(b, 1 - b.turn_player), None) if b.winner is not None else (s, None, pack(b))
                for s, b in zip(steps, boards)]
    return sum(1.0 if b.winner == g % 2 else 0.0 if b.winner == 1 - g % 2 else 0.5
               for g, b in enumerate(boards)) / len(boards)


def chunk(games, gamma, dev):
    """Rows of games given as (steps (planes, scalars, option indices, target probabilities, sigma), result for the
    last mover or None if truncated, packed state at the truncation or None). Per row the target probabilities, z, and
    for the turn-TD target y = disc * (reward if the game ends in the turn, else -V(row nxt)), nxt the first state of
    the next turn or of the truncation. Truncation states are rows that are not trained on."""
    rows, nxt, disc, reward, z, train = [], [], [], [], [], []
    for steps, r, last in games:
        base, n = len(rows), len(steps)
        nx, ds, rw, zs = [-1] * n, [0.0] * n, [0.0] * n, [0.0] * n
        for t in reversed(range(n)):
            s = steps[t][4]
            if s == 0:
                ds[t], rw[t], zs[t] = 1.0, r, r
            elif s == -1:
                nx[t], ds[t], zs[t] = base + t + 1, gamma, -gamma * zs[t + 1] if t + 1 < n else 0.0
            else:
                nx[t], ds[t], rw[t], zs[t] = nx[t + 1], gamma * ds[t + 1], rw[t + 1], gamma * zs[t + 1]
        extra = [] if last is None else [-1]
        rows += steps + ([(*last, [], [], 0)] if last else [])
        nxt += nx + extra
        disc += ds + [0.0] * len(extra)
        reward += rw + [0.0] * len(extra)
        z += zs + [0.0] * len(extra)
        train += [True] * n + [False] * len(extra)
    planes, scalars = tensors([r[:2] for r in rows], dev)
    return dict(planes=planes, scalars=scalars, count=torch.tensor([len(r[2]) for r in rows], device=dev),
                idx=torch.tensor([i for r in rows for i in r[2]], dtype=torch.long, device=dev),
                pi=torch.tensor([x for r in rows for x in r[3]], device=dev), nxt=torch.tensor(nxt, device=dev),
                disc=torch.tensor(disc, device=dev), reward=torch.tensor(reward, device=dev),
                z=torch.tensor(z, device=dev), train=torch.tensor(train, device=dev))


def merge(buffer):
    """The chunks as one, with nxt offset, option starts and the rows to train on."""
    data, base = {k: torch.cat([c[k] for c in buffer]) for k in buffer[0]}, 0
    for part in torch.split(data["nxt"], [len(c["nxt"]) for c in buffer]):
        part[part >= 0] += base
        base += len(part)
    data["start"] = data["count"].cumsum(0) - data["count"]
    data["rows"] = data["train"].nonzero().squeeze(1)
    return data


def losses(model, ema, data, ids, warm):
    """(value, policy) losses of rows ids; the value target is z in warmup, else the turn-TD target."""
    count = data["count"][ids]
    row = torch.repeat_interleave(torch.arange(len(ids), device=ids.device), count)
    j = data["start"][ids][row] + torch.arange(len(row), device=ids.device) - (count.cumsum(0) - count)[row]
    flat = row * OUTPUTS + data["idx"][j]
    x = lambda i: (data["planes"][i].float() / 3, data["scalars"][i])
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=ids.device.type == "cuda"):
        policy, value = model(*x(ids))
        if not warm:
            with torch.no_grad():
                boot = torch.tanh(ema(*x(data["nxt"][ids].clamp(min=0)), True).float() / 2)
    y = data["z"][ids] if warm else data["disc"][ids] * torch.where(data["nxt"][ids] >= 0, -boot, data["reward"][ids])
    option = torch.zeros(policy.shape, device=ids.device)
    option.view(-1)[flat] = 1
    logp = policy.float().masked_fill(option == 0, float("-inf")).log_softmax(1).view(-1)[flat]
    return F.binary_cross_entropy_with_logits(value.float(), (y + 1) / 2), -(data["pi"][j] * logp).sum() / len(ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Warmup on Heuristic games (V to z, the policy to the Heuristic), "
                                                 "then self-play by pi' (V by turn-TD, the policy to pi'); one buffer")
    parser.add_argument("--warmup", type=int, default=5, help="iterations of Heuristic games")
    parser.add_argument("--iters", type=int, default=50, help="self-play iterations")
    parser.add_argument("--games", type=int, default=2560, help="per iteration")
    parser.add_argument("--window", type=int, default=5, help="iterations kept in the buffer")
    parser.add_argument("--reuse", type=float, nargs=2, default=[1, 4], metavar=("WARMUP", "SELF"),
                        help="samples per new row")
    parser.add_argument("--critic-every", type=int, default=5, help="warmup steps per value-loss step")
    parser.add_argument("--beta", type=float, default=8, help="of Q in pi'")
    parser.add_argument("--lam", type=float, default=0.9, help="of the policy logits in pi'")
    parser.add_argument("--gamma", type=float, default=0.998)
    parser.add_argument("--explore", type=int, default=20, help="turns with Dirichlet noise")
    parser.add_argument("--eps", type=float, default=0.25)
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--max-turns", type=int, default=300, help="truncation, bootstrapped")
    parser.add_argument("--ema", type=float, default=0.995, help="of the net that plays and bootstraps")
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=5, help="self-play iterations")
    parser.add_argument("--eval-games", type=int, default=100,
                        help="each of latest vs best and latest vs previous best (first Heuristic())")
    parser.add_argument("--z", type=float, default=1.645,
                        help="the best is replaced if the Elo gain of latest over it exceeds z standard errors")
    parser.add_argument("-o", "--out", default="runs/rl")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    pool = Pool(args.workers)  # before CUDA starts
    random.seed(0)
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    dev, cfg = torch.device(args.device), load()
    net = Net().to(dev)
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    model, emodel = torch.compile(net, dynamic=True), torch.compile(ema, dynamic=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    jobs = lambda it: [(it * args.games + g, args, cfg) for g in range(args.games)]
    pending = pool.map_async(heuristic_game, jobs(0), chunksize=8) if args.warmup else None
    buffer, best, prev, bp, t0 = [], None, (H, 0), None, time.time()
    for it in range(1, args.warmup + args.iters + 1):
        warm, tc = it <= args.warmup, time.time()
        if warm:
            games = [g for g in pending.get() if g]
            if it < args.warmup:
                pending = pool.map_async(heuristic_game, jobs(it), chunksize=8)  # while training
        else:
            games = play((emodel, emodel), args.games, args, cfg, pool, dev, True)
        tc = time.time() - tc
        buffer = (buffer + [chunk(games, args.gamma, dev)])[-args.window:]
        data = merge(buffer)
        new = int(buffer[-1]["train"].sum())
        net.train()
        total, n = torch.zeros(2, device=dev), max(1, round(new * args.reuse[not warm] / args.batch))
        for step in range(n):
            ids = data["rows"][torch.randint(len(data["rows"]), (args.batch,), device=dev)]
            out = losses(model, emodel, data, ids, warm)
            opt.zero_grad(set_to_none=True)
            critic = not warm or step % args.critic_every == 0
            (out[0] * critic + out[1]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - args.ema)
            total += torch.stack(out).detach()
        del data
        turns = [sum(s[4] == -1 for s in g[0]) + 1 for g in games]
        print(f"iter {it} {'warmup' if warm else 'self'} {time.time() - t0:.0f}s (collect {tc:.0f}s) | {len(games)} "
              f"games, {new} steps, {sum(turns) / len(turns):.0f} turns, truncated {sum(g[1] is None for g in games)}"
              " | value, policy loss " + " ".join(f"{x:.4f}" for x in (total / n).tolist()), flush=True)
        ema.save(f"{args.out}/latest.pt", iter=it)
        if it == args.warmup:
            shutil.copy(f"{args.out}/latest.pt", f"{args.out}/warmup.pt")
        if it >= args.warmup and (it - args.warmup) % args.eval_every == 0:
            lp = play((emodel, prev[0]), args.eval_games, args, cfg, pool, dev, False)
            line = f"eval: latest vs previous best ({'Heuristic' if prev[0] is H else f'iter {prev[1]}'}) {lp:.1%}"
            better, lb = best is None, None
            if best is not None:
                lb = play((emodel, best[0]), args.eval_games, args, cfg, pool, dev, False)
                n = args.eval_games + 1
                p = [(s * args.eval_games + 0.5) / n for s in (lb, lp, bp)]  # a draw added
                d, v = [math.log(x / (1 - x)) for x in p], [1 / (n * x * (1 - x)) for x in p]
                w1, w2 = 1 / v[0], 1 / (v[1] + v[2])
                gain, se = (w1 * d[0] + w2 * (d[1] - d[2])) / (w1 + w2), (w1 + w2) ** -0.5
                better = gain > args.z * se
                line += (f", vs best (iter {best[1]}) {lb:.1%}; best vs previous best {bp:.1%} | latest - best Elo "
                         f"{gain * 400 / math.log(10):+.0f} ± {se * 400 / math.log(10):.0f}")
            far = better and best is not None and best[1] - prev[1] >= args.window
            print(line + (" -> best" if better else "") + (", best -> previous best" if far else ""), flush=True)
            if better:
                if far:
                    shutil.copy(f"{args.out}/best.pt", f"{args.out}/previous_best.pt")
                    prev = best
                shutil.copy(f"{args.out}/latest.pt", f"{args.out}/best.pt")
                best, bp = (torch.compile(Net.load(f"{args.out}/best.pt", dev), dynamic=True), it), lb if far else lp
