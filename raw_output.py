from circuit_final_script import classify_circuit
from dataclasses import dataclass
from statistics import mode
import numpy as np 

if __name__ == "__main__":
    test_inputs = [0.6, 1.1, 1.25, 0.85, 0.5]

    # Case 1: Excitatory WTA
    res_wta = classify_circuit(test_inputs, mode="excitatory", w_self=1.2, w_inh=0.8)
    print("Excitatory WTA:", res_wta)

    # Case 2: Inhibitory LTA
    res_lta = classify_circuit(test_inputs, mode="inhibitory", baseline=2.0, w_self=1.2, w_inh=0.8)
    print("Inhibitory LTA:", res_lta)

    # Case 3: Multi-active
    res_multi = classify_circuit(test_inputs, mode="excitatory", w_self=0.8, w_inh=0.05)
    print("Multi-active (aka Weak Inhibition):", res_multi)

   # Case 4: Inactive
    res_inactive = classify_circuit(test_inputs, mode="inhibitory", baseline=0.4, w_self=1.2, w_inh=0.8)
    print("Inactive (aka Low Baseline):", res_inactive)

for w_inh in [0.2, 0.5, 0.8, 1.5]:
   res = classify_circuit([0.7, 1.0, 1.2], mode="excitatory", w_inh=w_inh)
   print(f"w_inh={w_inh:<4} -> {res.regime} | Active: {res.active_indices}")