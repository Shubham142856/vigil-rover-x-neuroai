from pathlib import Path
import subprocess,json,hashlib
root=Path('runs/p712-phase-e2')
root.mkdir(exist_ok=True)
files=['VIGIL_NEURO_FINAL/'+n+'.py' for n in ('p712_phase_e1_eval','p712_phase_e1_arbitrator','p712_phase_e1_worlds','p712_phase_e1_report','rover_sim')]+[str(p) for p in Path('runs/p712-phase-e1').glob('*') if p.is_file()]
frozen={'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files}}
(root/'frozen_e1.json').write_text(json.dumps(frozen,indent=2))
p=Path(files[4]); s=p.read_text(); s=s.replace('    def render(self):','    def camera_image(self):',1).replace('        rgba=pb.getCameraImage(128,96,view,proj,renderer=pb.ER_TINY_RENDERER,physicsClientId=self.client)[2]','        return pb.getCameraImage(128,96,view,proj,renderer=pb.ER_TINY_RENDERER,physicsClientId=self.client)\n\n    def render(self):\n        rgba=self.camera_image()[2]'); p.write_text(s)
p=Path(files[0]);s=p.read_text().replace('"seed": s + 10','"seed": s').replace('    measure_timing: bool = False,','    measure_timing: bool = False,\n    experiment=None,')
s=s.replace('    with _spawn_sim(spec) as sim:', '''    from contextlib import nullcontext
    with (nullcontext(experiment.sim) if experiment is not None else _spawn_sim(spec)) as sim:''')
s=s.replace('        for t in range(horizon):','''        start_tick = 0
        if experiment is not None and experiment.checkpoint is not None:
            start_tick, state = experiment.restore()
            (base, ctx, p711, vis, sb1, sb2, mon, occ, tracker, buf, prev, last_cap, vo, lstate,
             emb_cache, seq_vec_cache, acts, abstained, outage_steps, w_events, prev_w, u0, u1,
             revealed, min_y, max_y, a_rec_ticks, rng) = state
        for t in range(start_tick, horizon):''',1)
s=s.replace('            irep = mon.step(obs, imu_enabled=imu_enabled)','''            trace = {} if experiment is not None else None
            if experiment is not None:
                if experiment.prepare(t, obs):
                    experiment.save(t, (base, ctx, p711, vis, sb1, sb2, mon, occ, tracker, buf, prev,
                        last_cap, vo, lstate, emb_cache, seq_vec_cache, acts, abstained, outage_steps,
                        w_events, prev_w, u0, u1, revealed, min_y, max_y, a_rec_ticks, rng))
                obs = experiment.deliver(t, obs)
                ctx.generic_recovery = experiment.generic
            irep = mon.step(obs, imu_enabled=imu_enabled)''')
s=s.replace('                        deadline_ms=deadline_ms,\n                    )','                        deadline_ms=deadline_ms, trace_out=trace,\n                    )')
s=s.replace('            mon.record_action(act, not irep.camera_healthy)','''            if experiment is not None:
                experiment.record(t, obs, act, reason, trace, vo, occ, s2, irep)
            mon.record_action(act, not irep.camera_healthy)''')
s=s.replace('"observed_reveal": bool(revealed or (x_m >= 0.78 and body_col == 0)),','"geometric_line_of_sight": bool(revealed),\n        "observed_reveal": experiment.acquired if experiment is not None else None,').replace('"decision_flipped": flipped_flank,','"flank_crossed": flipped_flank,')
s=s.replace('flip_count": sum(1 for r in sub if r["decision_flipped"])','flank_crossing_count": sum(1 for r in sub if r["flank_crossed"])').replace('decision_flip_count": sum(1 for r in rows if r["decision_flipped"])','flank_crossing_count": sum(1 for r in rows if r["flank_crossed"])')
for var in ['rows','sub']:
 s=s.replace(f'sum(1 for r in {var} if r["observed_reveal"])',f'sum(bool(r["observed_reveal"]) for r in {var}) if all(r["observed_reveal"] is not None for r in {var}) else None')
s=s.replace('out_dir = ROOT / "runs" / "p712-phase-e1"','out_dir = ROOT / "runs" / "p712-phase-e2" / "recomputed-e1"')
p.write_text(s)
p=Path(files[1]);s=p.read_text().replace('        self.gate_margin = gate_margin','        self.generic_recovery = False\n        self.gate_margin = gate_margin')
s=s.replace('        i_relevant = bool(','''        if self.generic_recovery:
            need_wide_or_switch = bool(roi["forward_blocked"] and roi["u_task_roi"] > 0)
        i_relevant = bool(''')
s=s.replace('            lat_ext = build_cross_aisle', '''            if self.generic_recovery:
                cornered = False
            lat_ext = build_cross_aisle''').replace('include_cross=cornered,','include_cross=cornered or self.generic_recovery,')
s=s.replace('            if ok:\n                scored_norm.append','''            if trace_out is not None:
                trace_out.setdefault("ordinary", []).append((nm, bool(ok), float(j_v), s_rsn,
                    (man_preds_norm or {}).get(nm, {})))
            if ok:
                scored_norm.append''')
s=s.replace('                    scored_rec.append((j_v, nm, sq, res, s_rsn))','''                    scored_rec.append((j_v, nm, sq, res, s_rsn))
                if trace_out is not None:
                    trace_out.setdefault("recovery", []).append((nm, bool(ok), float(j_v), s_rsn,
                        man_all.get(nm, {}), causal_map.get(nm, {})))''')
p.write_text(s)

