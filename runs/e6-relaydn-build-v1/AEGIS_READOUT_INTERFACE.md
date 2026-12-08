# Proposed MaleCNS → AEGIS readout interface (draft, not validated)

Status: **proposal only.** Nothing here is trained, wired into AEGIS, or claimed to drive behaviour. P7.10 stays frozen. Whether RelayDN is adopted depends on `runs/e6-relaydn-transmission-v1` passing its preregistered gates.

## Two anatomically defined channels

| Channel | Source pathway | Readout neurons (by bodyId, stored in the graph cache) | Selection rule |
|---|---|---|---|
| `looming` | LC4 / LPLC2 → DN | readout DNs receiving ≥ 1 LC4/LPLC2 edge (≥ 5 synapses); includes DNp01, DNp02, DNp04, DNp11 | anatomical input only |
| `motion` | T4/T5 → lobula-plate relays (HS, VS, H2, LLPC, LPLC1/4, LPT, …) → DN | `group_relay_fed_dn` in `mode3_relaydn_v1.npz` (156 DNs) plus readout DNs with ≥ 1 relay edge | anatomical input only |

A DN can belong to both channels (DNp03, DNp05, DNp06 and DNp11 receive both). Overlap is reported, not resolved by hand.

## Rules for AEGIS integration

1. **Biological signals are inputs, not decisions.** AEGIS receives the two channel states (and the full 731 readout) as features. Threat prediction, escape direction, physical viability and action selection remain engineered and separately validated.
2. **Replaceable.** The same interface must accept a conventional predictive model (for example the matched MLP) so every biological result has a performance reference.
3. **Timestamped.** Each readout sample carries the capture index it reflects. The current graphs do not propagate the last two captures to the readout, so AEGIS's timestamp-aware tracker and independent fast protection stay in the loop regardless of transmission gains.
4. **Function labels are literature annotations.** DNp01/02/04/05/06/11 are labelled escape takeoff in `dnan_cluster_function_20260509.csv`; DNp03 is labelled **flight**, not escape. Most of the 156 relay-fed DNs have no published function label, and none is assigned here.
5. **No channel selection by outcome.** Channel membership is fixed by the anatomical rules above and must not be tuned on navigation or escape results.
