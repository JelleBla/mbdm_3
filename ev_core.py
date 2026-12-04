"""
Core EV Stag Hunt model (Mesa + NetworkX).

Agents sit on a network graph and choose between EV ("C", cooperate) and
ICE ("D", defect) each step. Payoffs are normalised by node degree so dense
and sparse networks (and hubs vs low-degree nodes) stay comparable.

Global charging infrastructure I(t) in [0, 1] adjusts toward current EV
adoption X(t) each step:
    I(t+1) = clip(I(t) + g_I * (X(t) - I(t)), 0, 1)

Note: the bottom half of this file also has some older ratio-sweep helpers
from an earlier version of the course - kept here for compatibility, you
dont need them for the main Assignment 3 tasks.
"""

import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Dict, Iterable, List

import networkx as nx
import numpy as np
from mesa import Agent, Model
from mesa.datacollection import DataCollector
from mesa.space import NetworkGrid
from mesa.time import SimultaneousActivation


# -- strategy choice rules --

def choose_strategy_imitate(agent, neighbors):
    # look at all neighbours plus self and copy whoever got the highest payoff
    best = max(neighbors + [agent], key=lambda a: a.payoff)
    return best.strategy


def choose_strategy_logit(agent, neighbors, a_I, b, tau):
    # probabilistic softmax choice rule (not required for the main assignment,
    # kept here in case you want to explore noisy decision making)
    if not neighbors:
        return agent.strategy

    k = len(neighbors)
    pi_C = sum(a_I if other.strategy == "C" else 0.0 for other in neighbors) / k
    pi_D = b

    # shift by max before exp so small tau values dont overflow
    m = max(pi_C, pi_D)
    w_c = np.exp((pi_C - m) / tau)
    w_d = np.exp((pi_D - m) / tau)
    p_c = w_c / (w_c + w_d)
    # use the model's rng so random seeds actually reproduce the same run
    return "C" if agent.model.random.random() < p_c else "D"


# -- Mesa agent and model --

class EVAgent(Agent):
    """Single driver sitting at one graph node (strategy 'C' = EV, 'D' = ICE)."""

    def __init__(self, unique_id, model, init_strategy="D"):
        super().__init__(unique_id, model)
        self.strategy = init_strategy
        self.payoff = 0.0
        self.next_strategy = init_strategy
        self._neighbors = None  # cached once the model finishes placing agents

    def _get_neighbors(self):
        if self._neighbors is not None:
            return self._neighbors
        neighbor_agents = []
        for nbr in self.model.G.neighbors(self.pos):
            neighbor_agents.extend(self.model.grid.get_cell_list_contents([nbr]))
        return neighbor_agents

    def step(self):
        # compute degree-normalised stag hunt payoff (average payoff per neighbour)
        # C vs C -> a_I, C vs D -> 0, D vs anything -> b
        a_I = self.model.a0 + self.model.beta_I * self.model.infrastructure
        b = self.model.b

        neighbor_agents = self._get_neighbors()
        if not neighbor_agents:
            self.payoff = 0.0
            return

        if self.strategy == "C":
            payoff = sum(a_I if other.strategy == "C" else 0.0 for other in neighbor_agents)
        else:
            payoff = b * len(neighbor_agents)

        # divide by degree so hubs on BA dont get huge payoffs just from having more edges
        self.payoff = payoff / len(neighbor_agents)

    def _decide_next_strategy(self, rule):
        # pick next strategy without overwriting self.strategy yet
        neighbor_agents = self._get_neighbors()
        if rule == "imitate":
            self.next_strategy = choose_strategy_imitate(self, neighbor_agents)
        elif rule == "logit":
            a_I = self.model.a0 + self.model.beta_I * self.model.infrastructure
            self.next_strategy = choose_strategy_logit(
                self, neighbor_agents, a_I, self.model.b, getattr(self.model, "tau", 1.0)
            )
        else:
            raise ValueError(f"Unknown strategy choice function: {rule}")

    def advance(self, strategy_choice_func="imitate"):
        # kept for direct calls / mesa compatibility
        func = strategy_choice_func if strategy_choice_func is not None else getattr(self.model, "strategy_choice_func", "imitate")
        self._decide_next_strategy(func)
        self.strategy = self.next_strategy


class EVStagHuntModel(Model):
    """Mesa model for the networked EV Stag Hunt with global infrastructure feedback."""

    def __init__(
        self,
        initial_ev=10,
        a0=2.0,
        beta_I=3.0,
        b=1.0,
        g_I=0.1,
        I0=0.05,
        seed=None,
        network_type="random",
        n_nodes=100,
        p=0.05,
        m=2,
        collect=True,
        strategy_choice_func: str = "imitate",
        tau: float = 1.0,
    ):
        super().__init__(seed=seed)

        # build the interaction graph
        if network_type == "BA":
            G = nx.barabasi_albert_graph(n_nodes, m, seed=seed)
        elif network_type in ["complete", "fully_connected"]:
            G = nx.complete_graph(n_nodes)
        else:
            G = nx.erdos_renyi_graph(n_nodes, p, seed=seed)

        self.G = G
        self.grid = NetworkGrid(G)
        self.schedule = SimultaneousActivation(self)

        self.a0 = a0
        self.beta_I = beta_I
        self.b = b
        self.g_I = g_I
        self.infrastructure = I0
        self.step_count = 0
        self.strategy_choice_func = strategy_choice_func
        self.tau = tau

        # pick initial EV nodes
        total_nodes = self.G.number_of_nodes()
        k_ev = max(0, min(initial_ev, total_nodes))
        ev_nodes = set(self.random.sample(list(self.G.nodes), k_ev))

        # create one agent per node (mesa allows multiple per node, here its strictly 1-to-1)
        node_to_agent = {}
        for uid, node in enumerate(self.G.nodes):
            init_strategy = "C" if node in ev_nodes else "D"
            agent = EVAgent(uid, self, init_strategy)
            self.schedule.add(agent)
            self.grid.place_agent(agent, node)
            node_to_agent[node] = agent

        # cache neighbour lists upfront since the network is static (much faster on K_200)
        for agent in self.schedule.agents:
            agent._neighbors = [node_to_agent[nbr] for nbr in self.G.neighbors(agent.pos)]

        self.datacollector = None
        if collect:
            self.datacollector = DataCollector(
                model_reporters={
                    "X": self.get_adoption_fraction,
                    "I": lambda m: m.infrastructure,
                },
                agent_reporters={"strategy": "strategy", "payoff": "payoff"},
            )

    def get_adoption_fraction(self):
        agents = self.schedule.agents
        if not agents:
            return 0.0
        return sum(1 for a in agents if a.strategy == "C") / len(agents)

    def step(self):
        # 3-stage synchronous update so agent iteration order doesnt bias imitation:
        # 1) everyone computes payoffs, 2) everyone chooses next strategy, 3) everyone flips at once
        agents = self.schedule.agents
        for a in agents:
            a.step()
        for a in agents:
            a._decide_next_strategy(self.strategy_choice_func)
        for a in agents:
            a.strategy = a.next_strategy

        # update global infrastructure toward current EV adoption fraction X
        X = self.get_adoption_fraction()
        dI = self.g_I * (X - self.infrastructure)
        self.infrastructure = float(min(1.0, max(0.0, self.infrastructure + dI)))

        if self.datacollector is not None:
            self.datacollector.collect(self)
        self.step_count += 1


def set_initial_adopters(model, X0_frac, method="random", seed=None, high=True):
    # reset everyone to ICE ('D'), then flip a fraction X0_frac to EV ('C')
    rng = np.random.default_rng(seed)
    agents = model.schedule.agents
    n = len(agents)
    k = int(round(X0_frac * n))

    for a in agents:
        a.strategy = "D"
        a.next_strategy = "D"

    if k <= 0:
        return

    # seed either uniformly at random or by node degree (you can add other methods here)
    if method == "random":
        for i in rng.choice(n, size=k, replace=False):
            agents[i].strategy = "C"
            agents[i].next_strategy = "C"
        return

    if method == "degree":
        deg = dict(model.G.degree())
        ordered_nodes = sorted(deg.keys(), key=lambda u: deg[u], reverse=high)
        chosen = set(ordered_nodes[:k])
        for a in agents:
            if a.pos in chosen:
                a.strategy = "C"
                a.next_strategy = "C"
        return

    raise ValueError(f"Unknown method: {method}")


# -- Assignment 3 baseline trial and (X0, I0) phase sweep --

def run_simulation_trial(
    X0_frac: float = 0.1,
    *,
    a0: float = 1.0,
    beta_I: float = 2.5,
    b: float = 1.0,
    g_I: float = 0.1,
    I0: float = 0.1,
    T: int = 150,
    network_type: str = "random",
    n_nodes: int = 200,
    p: float = 0.03,
    m: int = 3,
    seed: int | None = None,
    init_method: str = "random",
    high: bool = True,
    strategy_choice_func: str = "imitate",
    tau: float = 1.0,
    policy=None,
) -> float:
    # fast single trial returning only final adoption X(T) (skips datacollector)
    model = EVStagHuntModel(
        initial_ev=0,
        a0=a0,
        beta_I=beta_I,
        b=b,
        g_I=g_I,
        I0=I0,
        seed=seed,
        network_type=network_type,
        n_nodes=n_nodes,
        p=p,
        m=m,
        collect=False,
        strategy_choice_func=strategy_choice_func,
        tau=tau,
    )
    set_initial_adopters(model, X0_frac, method=init_method, seed=seed, high=high)

    for step in range(T):
        if policy is not None:
            policy(model, step)
        model.step()
        # with deterministic imitation and no policy, 0 or 1 is absorbing so we can stop early
        if policy is None and strategy_choice_func == "imitate":
            x = model.get_adoption_fraction()
            if x == 0.0 or x == 1.0:
                return x

    return model.get_adoption_fraction()


def _row_for_I0_task(args: Dict) -> np.ndarray:
    # worker that computes one row of the (X0, I0) heatmap for a fixed I0
    I0 = args["I0"]
    X0_values = args["X0_values"]
    n_seeds = args["n_seeds"]

    row = np.empty(len(X0_values), dtype=float)
    for j, X0 in enumerate(X0_values):
        finals: List[float] = []
        for s in range(n_seeds):
            # deterministic seed from (X0, I0, s) so results reproduce across runs
            seed_s = (int(round(float(X0) * 1000)) * 100000 + int(round(float(I0) * 1000)) * 100 + s) % (2**31 - 1)
            x_star = run_simulation_trial(
                X0_frac=X0,
                a0=args["a0"],
                beta_I=args["beta_I"],
                b=args["b"],
                g_I=args["g_I"],
                I0=I0,
                T=args["T"],
                network_type=args["network_type"],
                n_nodes=args["n_nodes"],
                p=args["p"],
                m=args["m"],
                seed=seed_s,
                init_method=args.get("init_method", "random"),
                strategy_choice_func=args["strategy_choice_func"],
                tau=args["tau"],
            )
            finals.append(x_star)
        row[j] = float(np.mean(finals))
    return row


def phase_sweep_X0_vs_I0(
    X0_values: Iterable[float],
    I0_values: Iterable[float],
    *,
    a0: float = 1.0,
    beta_I: float = 2.5,
    b: float = 1.0,
    g_I: float = 0.1,
    T: int = 150,
    network_type: str = "random",
    n_nodes: int = 200,
    p: float = 0.03,
    m: int = 3,
    n_seeds: int = 10,
    strategy_choice_func: str = "imitate",
    tau: float = 1.0,
    init_method: str = "random",
    max_workers: int | None = None,
    backend: str = "process",
) -> np.ndarray:
    """Compute a 2D matrix of mean final adoption X* over (X0, I0).

    Shape is (len(I0_values), len(X0_values)): rows = I0, cols = X0.
    """
    X0_values = list(X0_values)
    I0_values = list(I0_values)
    X_final = np.zeros((len(I0_values), len(X0_values)), dtype=float)

    tasks = [
        {
            "I0": float(I0),
            "X0_values": X0_values,
            "a0": a0,
            "beta_I": beta_I,
            "b": b,
            "g_I": g_I,
            "T": T,
            "network_type": network_type,
            "n_nodes": n_nodes,
            "p": p,
            "m": m,
            "n_seeds": n_seeds,
            "strategy_choice_func": strategy_choice_func,
            "tau": tau,
            "init_method": init_method,
        }
        for I0 in I0_values
    ]

    if max_workers is None:
        max_workers = os.cpu_count() or 1

    if max_workers > 1:
        Executor = ProcessPoolExecutor if backend == "process" else ThreadPoolExecutor
        with Executor(max_workers=max_workers) as ex:
            futures = [ex.submit(_row_for_I0_task, args) for args in tasks]
            for i, fut in enumerate(futures):
                X_final[i, :] = fut.result()
    else:
        for i, args in enumerate(tasks):
            X_final[i, :] = _row_for_I0_task(args)

    return X_final


# -- older ratio-sweep helpers (kept for backwards compatibility, not needed for Assignment 3) --

def run_network_trial(
    X0_frac: float,
    ratio: float,
    *,
    I0: float = 0.05,
    beta_I: float = 2.0,
    b: float = 1.0,
    g_I: float = 0.05,
    T: int = 200,
    network_type: str = "random",
    n_nodes: int = 120,
    p: float = 0.05,
    m: int = 2,
    seed: int | None = None,
    tol: float = 1e-3,
    patience: int = 30,
    collect: bool = False,
    strategy_choice_func: str = "imitate",
    tau: float = 1.0,
) -> float:
    # single trial parameterised by initial payoff ratio a_I/b (sets a0 = ratio*b - beta_I*I0)
    initial_ev = int(round(X0_frac * n_nodes))
    a0 = ratio * b - beta_I * I0

    model = EVStagHuntModel(
        initial_ev=initial_ev,
        a0=a0,
        beta_I=beta_I,
        b=b,
        g_I=g_I,
        I0=I0,
        seed=seed,
        network_type=network_type,
        n_nodes=n_nodes,
        p=p,
        m=m,
        collect=collect,
        strategy_choice_func=strategy_choice_func,
        tau=tau,
    )

    stable_steps = 0
    prev_X = None
    prev_I = None
    for _ in range(T):
        model.step()
        X = model.get_adoption_fraction()
        I = model.infrastructure
        if prev_X is not None and prev_I is not None:
            if abs(X - prev_X) < tol and abs(I - prev_I) < tol:
                stable_steps += 1
            else:
                stable_steps = 0
        prev_X, prev_I = X, I
        if X in (0.0, 1.0) and stable_steps >= 10:
            break
        if stable_steps >= patience:
            break

    return model.get_adoption_fraction()


def final_mean_adoption_vs_ratio(
    X0_frac: float,
    ratio_values: Iterable[float],
    *,
    I0: float = 0.05,
    beta_I: float = 2.0,
    b: float = 1.0,
    g_I: float = 0.05,
    T: int = 200,
    network_type: str = "random",
    n_nodes: int = 120,
    p: float = 0.05,
    m: int = 2,
    batch_size: int = 16,
    init_noise_I: float = 0.04,
    strategy_choice_func: str = "imitate",
    tau: float = 1.0,
) -> np.ndarray:
    means: List[float] = []
    for ratio in list(ratio_values):
        finals: List[float] = []
        for _ in range(batch_size):
            I0_j = float(np.clip(np.random.normal(loc=I0, scale=init_noise_I), 0.0, 1.0))
            seed_j = np.random.randint(0, 2**31 - 1)
            finals.append(
                run_network_trial(
                    X0_frac,
                    ratio,
                    I0=I0_j,
                    beta_I=beta_I,
                    b=b,
                    g_I=g_I,
                    T=T,
                    network_type=network_type,
                    n_nodes=n_nodes,
                    p=p,
                    m=m,
                    seed=seed_j,
                    collect=False,
                    strategy_choice_func=strategy_choice_func,
                    tau=tau,
                )
            )
        means.append(float(np.mean(finals)))
    return np.asarray(means, dtype=float)


def _row_for_ratio_task(args: Dict) -> np.ndarray:
    X0_values = args["X0_values"]
    row = np.empty(len(X0_values), dtype=float)
    for j, X0 in enumerate(X0_values):
        finals: List[float] = []
        for _ in range(args["batch_size"]):
            I0_j = float(np.clip(np.random.normal(loc=args["I0"], scale=args["init_noise_I"]), 0.0, 1.0))
            seed_j = np.random.randint(0, 2**31 - 1)
            finals.append(
                run_network_trial(
                    X0_frac=X0,
                    ratio=args["ratio"],
                    I0=I0_j,
                    beta_I=args["beta_I"],
                    b=args["b"],
                    g_I=args["g_I"],
                    T=args["T"],
                    network_type=args["network_type"],
                    n_nodes=args["n_nodes"],
                    p=args["p"],
                    m=args["m"],
                    seed=seed_j,
                    collect=False,
                    strategy_choice_func=args["strategy_choice_func"],
                    tau=args["tau"],
                )
            )
        row[j] = float(np.mean(finals))
    return row


def phase_sweep_X0_vs_ratio(
    X0_values: Iterable[float],
    ratio_values: Iterable[float],
    *,
    I0: float = 0.05,
    beta_I: float = 2.0,
    b: float = 1.0,
    g_I: float = 0.05,
    T: int = 250,
    network_type: str = "BA",
    n_nodes: int = 120,
    p: float = 0.05,
    m: int = 2,
    batch_size: int = 16,
    init_noise_I: float = 0.04,
    strategy_choice_func: str = "logit",
    tau: float = 1.0,
    max_workers: int | None = None,
    backend: str = "process",
) -> np.ndarray:
    X0_values = list(X0_values)
    ratio_values = list(ratio_values)
    X_final = np.zeros((len(ratio_values), len(X0_values)), dtype=float)

    tasks = [
        {
            "ratio": ratio,
            "X0_values": X0_values,
            "I0": I0,
            "beta_I": beta_I,
            "b": b,
            "g_I": g_I,
            "T": T,
            "network_type": network_type,
            "n_nodes": n_nodes,
            "p": p,
            "m": m,
            "batch_size": batch_size,
            "init_noise_I": init_noise_I,
            "strategy_choice_func": strategy_choice_func,
            "tau": tau,
        }
        for ratio in ratio_values
    ]

    if max_workers is None:
        max_workers = os.cpu_count() or 1

    if max_workers > 1:
        Executor = ProcessPoolExecutor if backend == "process" else ThreadPoolExecutor
        with Executor(max_workers=max_workers) as ex:
            futures = [ex.submit(_row_for_ratio_task, args) for args in tasks]
            for i, fut in enumerate(futures):
                X_final[i, :] = fut.result()
    else:
        for i, args in enumerate(tasks):
            X_final[i, :] = _row_for_ratio_task(args)

    return X_final
