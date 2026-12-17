    # ------------------------------------------------------------ 5. data (ImageNet-1k prep runs since step 1)
    STATE["phase"] = "data"
    t_ = time.time(); PREP_MAX = float(os.environ.get("PREP_MAX_S", 2.5 * 3600)); last = 0
    while prep.poll() is None and time.time() - t_ < PREP_MAX:
        time.sleep(20)
        if time.time() - last > 300:
            last = time.time(); log("prep progress:", (open(f"{OUT}/prep.log", errors="replace").read().strip().splitlines() or ["-"])[-1][:200])
    if prep.poll() is None: kill(prep); log("prep TIMEOUT")
    log("prep rc", prep.returncode, "\n" + open(f"{OUT}/prep.log", errors="replace").read()[-2000:])
    if not os.path.exists(f"{DATA}/in1k_test_y.npy"): finish("ImageNet-1k preparation failed"); sys.exit(0)
    BASE["DATA"] = DATA
    # ------------------------------------------------------------ 6. science runs: one run per chip (or sequential on one chip)
    STATE["phase"] = "runs"
    def run_phase(phase, cfgs, wenv, timeout, extra=None):
        clean_tpu()
        pdir = f"{OUT}/{phase}"; os.makedirs(pdir, exist_ok=True); cpath = f"{pdir}/configs.json"
        if PIN is None:
            json.dump([dict(c, worker=0) for c in cfgs], open(cpath, "w"))
            env = {**BASE, **wenv, **(extra or {}), "OUT": pdir, "CONFIGS": cpath, "NWORKERS": "1", "WORKER": "0"}
            return wait_all([launch(f"{OUT}/worker.py", env, f"{pdir}/w0.log")], timeout, pdir, STALL_S)
        json.dump(cfgs, open(cpath, "w")); nw = max(c["worker"] for c in cfgs) + 1
        common = {**BASE, **wenv, **(extra or {}), "OUT": pdir, "CONFIGS": cpath, "NWORKERS": str(nw)}
        if PIN[0] == "torchrun":
            json.dump({str(w): {} for w in range(nw)}, open(f"{pdir}/rank_env.json", "w"))
            env = {**common, **TPU_DIST_ENV, "RANK_ENV_FILE": f"{pdir}/rank_env.json", **({"DIST_INIT": "1"} if PIN[1] else {})}
            env.pop("WORKER", None)
            return wait_all([launch_cmd(f"{PY} -m torch.distributed.run --nproc_per_node={nw} --master_port=29599 {OUT}/worker.py",
                                        env, f"{pdir}/torchrun.log")], timeout, pdir, STALL_S)
        procs = [launch(f"{OUT}/worker.py", {**common, **pin_env(PIN[0], w), "WORKER": str(w)}, f"{pdir}/w{w}.log") for w in range(nw)]
        return wait_all(procs, timeout, pdir, STALL_S)
    wenv = {"PREC": "medium", "TPU_MODE": "defer", "TORCH_TPU_DEFER_AND_FUSE": "1", "SYNC_EVERY": "1", "SYNC_MICRO": "1",
            "KNN_N": "50000", "LIN_SUB": "50000"}
    if BACKEND != "tpu": wenv = {"PREC": "medium", "SYNC_EVERY": "0", "SYNC_MICRO": "0", "KNN_N": "50000", "LIN_SUB": "50000"}
    extra = {"BS_OVERRIDE": "256", "EPOCHS": "1"} if LOCAL else None
    cfgs = CFGS[:NCHIP] if PIN is not None else [next(c for c in CFGS if c["name"] == n) for n in SEQ]
    STATE["runs"] = [c["name"] for c in cfgs]; save("state.json", STATE)
    log("RUNS launch", "pinned" if PIN else "sequential (no pinning)", [(c["name"], c["worker"]) for c in cfgs])
    rc = run_phase("runs", cfgs, wenv, timeout=max(600, left() - 600), extra=extra)
    log("RUNS rc", rc)
    # ------------------------------------------------------------ 7. summary (scoring against the pre-registration is done offline)
    R = []
    for f in glob.glob(f"{OUT}/runs/results_w*.jsonl"): R += [json.loads(l) for l in open(f) if l.strip()]
    rows = []
    for r in sorted(R, key=lambda r: r["cfg"]["name"]):
        h = r.get("hist", []); fi = r.get("final") or (h[-1] if h else None)
        rows.append(dict(name=r["cfg"]["name"], epochs=len(h), max_top_ep1_5=max([x["top"] for x in h[:5]] or [None]),
                         max_top=max([x["top"] for x in h] or [None]), nproto=fi and fi["nproto"], top=fi and round(fi["top"], 3),
                         Hind=fi and round(fi["Hind"], 3), knn=r.get("knn"), lin=r.get("lin"), rho_end_z=r.get("rho_end_z"),
                         rho_end_bb=r.get("rho_end_backbone"), ep_train_s=[round(x["ep_train_s"]) for x in h]))
    save("summary.json", dict(rows=rows, pin=PIN, backend=BACKEND, data=DATA, elapsed_s=round(time.time() - T0)))
    for x in rows: log("ROW", json.dumps(x))
    finish("ok")
