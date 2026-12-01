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

def format_summary(label: str, results) -> str:
    # this will format the results in a more clean and concise summary so that you don't have a stroke seeing what it does
    reg_descriptions = {
        "winner-takes-all": "WTA: Strongest neuron dominates, others suppressed.",
        "loser-takes-all": "LTA: Weakest neuron dominates, others suppressed.",
        "single-active": "Single Active: One neuron active, others below threshold.",
        "all active": "All Active: All neurons above threshold.",
        "inactive": "Silent network: All neurons below threshold.",
        "multi-active": "Shared activity: Multiple neurons above threshold together."
    }
    outcome = reg_descriptions.get(results.regime, results.regime.title())
    # puts things in human numbers
    strongest_n = results.max_input_idx + 1
    weakest_n = results.min_input_idx + 1
    active_n = [i + 1 for i in results.active_indices]

    if not active_n:
        active_str = "0 active neurons"
    else:
        active_label = [f"Neuron {idx + 1}" for idx in results.active_indices]
        active_str = ", ".join(active_label) if active_label else "0 active neurons"

    # cleaning up floats
    rates_lines = []
    for i, rate in enumerate(results.steady_rate):
        status = "active" if i in results.active_indices else "inactive/silent"
        clean_rate = rate if status else 0.0
        rates_lines.append(f"Neuron {i + 1}: {clean_rate:6.2f} spikes/s ({status})")
        rates_block = "\n".join(rates_lines)

    return (
        f"Summary for {label}:\n"
        f"Regime (Network Behavior): {outcome}\n"
        f"Strongest Input Neuron: {strongest_n}\n"
        f"Weakest Input Neuron: {weakest_n}\n"
        f"Active Neurons: {active_str}\n"
        f"Final Firing Rates:\n{rates_block}\n"
    )

if __name__ == "__main__":
        test_inputs = np.array([0.8, 1.0, 1.2, 0.9, 0.5])
        low_inputs = np.array([0.1, 0.1, 0.11, 0.1, 0.1])

    # Case 1: Excitatory WTA
        res_wta = classify_circuit(test_inputs, mode="excitatory", w_self=1.2, w_inh=0.8)
        print(format_summary("Excitatory WTA", res_wta))
    
        # Case 2: Inhibitory LTA
        res_lta = classify_circuit(test_inputs, mode="inhibitory", baseline=2.0, w_self=1.2, w_inh=0.8)
        print(format_summary("Inhibitory LTA", res_lta))
    
        # Case 3: Multi-active
        res_multi = classify_circuit(test_inputs, mode="excitatory", w_self=0.8, w_inh=0.05)
        print(format_summary("Multi-active (aka Weak Inhibition)", res_multi))
    
       # Case 4: Inactive
        res_inactive = classify_circuit(low_inputs, mode="inhibitory", baseline=0.02, w_self=1.2, w_inh=0.8)
        print(format_summary("Inactive (aka Low Baseline)", res_inactive))
