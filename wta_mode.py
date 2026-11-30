from dataclasses import dataclass
from statistics import mode
import numpy as np 
# The goal here with this project is to use functions and some math stuff with numpy to tell us whether a neural circuit is "winner-takes-all" or "loser-takes-all". 
# This is based on values, I'm sure you know more about this than I do but for the project's sake I'll walk through everything I'm doing and what all the values mean to show you that maybe this is not entirely all psych ward chicken scratch. 
# This project also shows usages of functions, conditionals, and lists and tuples. So hopefully I can satisfy the requirements of the project anyway. 
@dataclass
class CircuitResults:
    regime: str 
    active_indices: list[int]
    steady_rate: np.ndarray
    winner_index: int | None
    max_input_idx: int #idx is the rate of change in the input value of what the neuron is receiving, so we're trying to find the max and mins for WTA and LTA
    min_input_idx: int

def simulate_circuit(
    inputs: list[float] | np.ndarray,
    mode: str = "excitatory",
    baseline: float = 2.0,
    w_self: float = 1.2,
    w_inh: float = 0.8,
    tau: float = 0.02,
    tau_inh: float = 0.01,
    dt: float = 0.001,
    duration: float = 0.6,
) -> tuple[np.ndarray, np.ndarray]:
    """
    This simulates a competitive neural network. 
    All magnitudes should be assumed to be per neuron unless otherwise specified.
    All time constants should be assumed to be in seconds unless otherwise specified.

    Parameters:
    - inputs: Array of external input magnitudes
    - mode: Type of circuit ("excitatory" or "inhibitory")
    - baseline: background drive (used when inhibitory)
    - w_self: Self-excitation weight
    - w_inh: Global lateral inhibition weight
    - tau: Time constant for excitatory 
    - tau_inh: Time constant for inhibitory 
    - dt: integration time step
    - duration: Total simulation duration

    Returns:
    - time: 1D array of timestamps (no, not one direction. lol)
    - 2D array of shape with firing rates
    """

    inputs = np.asarray(inputs, dtype=float)
    n_neurons = len(inputs)
    n_steps = int(duration / dt)

    if mode == "excitatory":
     net_input = inputs
    elif mode == "inhibitory":
     net_input = baseline - inputs
    else: 
        raise ValueError("Mode must be 'excitatory' or 'inhibitory'")

    rates = np.zeros((n_steps, n_neurons))
    r_inh = 0.0 
    relu = lambda x: np.maximum(0.0, x)

    for t in range(n_steps - 1):
        dr = (-rates[t] + relu(net_input + w_self * rates[t] - w_inh * r_inh)) / tau
        dr_inh = (-r_inh + np.sum(rates[t])) / tau_inh
        rates[t + 1] = rates[t] + dt * dr
        r_inh = r_inh + dt * dr_inh

    time = np.arange(n_steps) * dt
    
    return time, rates

def classify_circuit(
      inputs: list[float] | np.ndarray,
      active_threshold: float = 0.1,
      **simulate_kwargs
) -> CircuitResults:
    """Runs the circuit and classifies whether the state is WTA, LTA, or another regime"""
    inputs = np.asarray(inputs, dtype=float)
    _, rates = simulate_circuit(inputs, **simulate_kwargs)

    tail = max(1, int(0.1 * len(rates)))
    steady_rate = np.mean(rates[-tail:], axis=0)
    
    active_indices = np.where(steady_rate > active_threshold)[0].tolist()
    max_idx = int(np.argmax(inputs))
    min_idx = int(np.argmin(inputs))
    
    if len(active_indices) == 0:
        regime = "inactive"
        winner_index = None
    elif len(active_indices) == 1:
        winner_index = active_indices[0]
        if winner_index == max_idx:
            regime = "winner-takes-all"
        elif winner_index == min_idx:
            regime = "loser-takes-all"
        else:
            regime = "single-active"
            winner_index = None
    elif len(active_indices) == len(inputs):
        regime = "all active"
        winner_index = None
    else:
       regime = "multi-active"
       winner_index = None

    max_input_idx = int(np.argmax(inputs))
    min_input_idx = int(np.argmin(inputs))

    return CircuitResults(
        regime=regime,
        active_indices=active_indices,
        steady_rate=steady_rate,
        winner_index=winner_index,
        max_input_idx=max_input_idx,
        min_input_idx=min_input_idx
    )

# Testing stuff

if __name__ == "__main__":
    test_inputs = [0.6, 1.1, 1.25, 0.85, 0.5]

    # Case 1: Excitatory WTA
    res_wta = classify_circuit(test_inputs, mode="excitatory", w_self=1.2, w_inh=0.8)
    print("Excitatory WTA:", res_wta)

    # Case 2: Inhibitory LTA
    res_lta = classify_circuit(test_inputs, mode="inhibitory", baseline=2.0, w_self=1.2, w_inh=0.8)
    print("Inhibitory LTA:", res_lta)

    # Case 3: Multi-active
    res_multi = classify_circuit(test_inputs, mode="excitatory", w_self=1.1, w_inh=0.2)
    print("Multi-active (aka Weak Inhibition):", res_multi)

   # Case 4: Inactive
    res_inactive = classify_circuit(test_inputs, mode="inhibitory", baseline=0.4, w_self=1.2, w_inh=0.8)
    print("Inactive (aka Low Baseline):", res_inactive)

for w_inh in [0.2, 0.5, 0.8, 1.5]:
   res = classify_circuit([0.7, 1.0, 1.2], mode="excitatory", w_inh=w_inh)
   print(f"w_inh={w_inh:<4} -> {res.regime} | Active: {res.active_indices}")
