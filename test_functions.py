from wta_mode import classify_circuit, simulate_circuit
from dataclasses import dataclass
from statistics import mode
import numpy as np 

# testing simulate_circuit()

def test_simulate_circuit():
    # verifying time and rates shapes
    time, rates = simulate_circuit([0.5, 1.0], dt=0.001, duration=0.6)
    assert time.shape == (600,), f"Expected time shape (600,), got {time.shape}"
    assert rates.shape == (600, 2), f"Expected rates shape (600, 2), got {rates.shape}"
    assert np.isclose(time[-1], 0.599), f"Expected last time ~0.599, got {time[-1]}"

    # running a wta scenario; neuron 0 has strongest input, should suppress others (1 and 2)
    _, rates_wta = simulate_circuit(
        inputs=[1.5, 1.0, 0.5], 
        mode="excitatory", 
        w_self=1.2, 
        w_inh=0.8,
        duration=1.0
    )
    final_wta = rates_wta[-1]
    assert np.argmax(final_wta) == 0, f"Expected neuron 0 to be the winner, got {np.argmax(final_wta)}"
    assert final_wta[0] > 0 and np.allclose(final_wta[1:], 0.0), f"Losing neurons not surpressed: {final_wta}"

    #running a lta scenario; neuron 2 with weakest input (0.2) gets highest drive (net=1.8)
    _, rates_lta = simulate_circuit(
        inputs=[1.5, 1.0, 0.2], 
        mode="inhibitory", 
        baseline=2.0, 
        w_self=1.2, 
        w_inh=0.8,
        duration=1.0
    )
    final_lta = rates_lta[-1]
    assert np.argmax(final_lta) == 2, f"Expected loser-winner 2, got {final_lta}"
    assert final_lta[2] > 0 and np.allclose(final_lta[:2], 0.0), f"Losing neurons not surpressed: {final_lta}"

    # inactive/below the threshold; all inputs <= 0
    _, rates_inactive = simulate_circuit(inputs=[0.0, -0.5], mode="excitatory")
    assert np.allclose(rates_inactive, 0.0), f"Expected all rates to be silent, got {rates_inactive}"

    # checking to see what happens when mode is invalid
    try:
        simulate_circuit(inputs=[1.0, 0.5], mode="invalid")
        assert False, "Expected ValueError for invalid mode"
    except ValueError:
        pass  # Expected

    print("All simulate_circuit tests passed.")

if  __name__ == "__main__":
    test_simulate_circuit()


# testing classify_circuit()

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
