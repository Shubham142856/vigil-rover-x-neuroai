# Proposed controlled training specification: RelayDN (NOT APPROVED, NOT RUN)

Delivered because the frozen-weight test passed its experiment and progression gates. Nothing here starts until it is explicitly approved and its endpoints are frozen in a PREREGISTRATION.json.

## Question

Does a trained MaleCNS network actually **use** motion when relay-fed DNs are read out? In Stage 5, the trained Mode 3 network did not: ablating T4/T5 *raised* eval_all from 77.5% to 82.8%.

## Arms (identical Stage 5 protocol: `e5_stage5_experiment.py`, frozen crossing benchmark, 30 epochs, CPU)

| Arm | Graph | Purpose |
|---|---|---|
| MaleCNS_V2_Full on Mode 3 | `mode3_realtime_sub` | historical reference (re-run, same code) |
| Variant | `mode3_motion_relay_v1` | relay restoration only |
| **RelayDN** | `mode3_relaydn_v1` | relay restoration + readout placement |
| CtrlDN | `mode3_ctrldn_v1` | matched non-relay readout control |
| RelayDN T4/T5-ablated | `mode3_relaydn_v1`, T4/T5 removed | does performance depend on motion? |
| MLP_V2_Matched | — | non-biological performance reference |

Seeds: 71203–71207 (5, up from 3, given the seed spread in the frozen test).

## Proposed primary endpoints (to be frozen before training)

1. **Motion dependence:** eval_all CF rate of RelayDN minus RelayDN-T4/T5-ablated, paired bootstrap over histories; require the 95% CI to lie above 0. (For Mode 3 this difference was negative.)
2. **Specificity:** RelayDN minus CtrlDN eval_all CF rate, paired bootstrap; require the 95% CI to lie above 0.
3. **No looming regression:** acute LC4/LPLC2 lesion still lowers RelayDN eval_all (as it does for Mode 3).

Reported, not gating: eval_balanced, unfiltered panel (all arms were near 50% there in Stage 5), tick p50/p95/p99/max with page faults, post-training T4/T5 transmission.

## Guardrails

- No navigation promotion, no closed-loop deployment, P7.10 untouched.
- No graph or readout changes after seeing training results; a failure is reported as a negative result.
- Rewired and MLP arms reached about 100% on eval_all in Stage 5, so a high eval score alone is not evidence of biological benefit. The endpoints above are contrasts, not absolute scores.
- Compute estimate: Stage 5 trained 3 seeds × 7 arms on CPU. This is 5 seeds × 6 arms, and should be scheduled when Antigravity's simulator is not running heavy jobs.
