"""Run a full-horizon BESS optimization and replay its schedule in OpenDSS."""
from copy import deepcopy
import json
from pathlib import Path

from opendss_environment import EnvironmentConfig, MicrogridEnv
from opf_teacher.opf.single_phase import load_case
from opf_teacher.teacher import Teacher
from tools.dataset import configure_pv, select_period
from tools.export_results import save_timeseries
from tools.plot_results import create_plots


ROOT = Path(__file__).resolve().parent
CASE_PATH = ROOT / "data" / "switzerland" / "5bus"
START_DATE = "2024-01-01"
END_DATE = "2024-01-10"
DAY = "2024-01-01"
DEVICE = "b1"
SEED = 42
OUTPUT_DIR = ROOT / "results" / "test" / "other" / "optimization"


def single_phase_observation(observation):
    """Convert balanced OpenDSS phase values to the single-phase OPF base."""
    result = deepcopy(observation)
    for bus in result["buses"].values():
        for field in ("v_before_pu", "angle_before_deg"):
            phases = bus[field]
            phase = "a" if "a" in phases else next(iter(phases))
            bus[field] = {"a": phases[phase]}
        for field in ("p_load_pu", "q_load_pu"):
            bus[field] = {"a": sum(bus[field].values())}
    for device in result["bess"].values():
        for field in ("previous_p_pu", "previous_q_pu"):
            device[field] = {"a": sum(device[field].values())}
    for device in result["pv"].values():
        for field in ("available_pu", "previous_p_pu", "previous_q_pu"):
            device[field] = {"a": sum(device[field].values())}
    result["phase_order"] = ["a"]
    return result


def main(case_path=CASE_PATH, start_date=START_DATE, end_date=END_DATE,
         day=DAY, output=OUTPUT_DIR, device=DEVICE, seed=SEED):
    case_path = Path(case_path).resolve()
    loaded_case = load_case(case_path)
    case_path = loaded_case.config_path.parent
    config = {"case": str(case_path), "device": device,
              "start_date": start_date, "end_date": end_date}
    case, period = select_period(loaded_case, config, default_steps=None)
    if not case.bess:
        raise ValueError(f"Case {case_path} does not contain a BESS to optimize")
    if device not in {bess.id for bess in case.bess}:
        raise ValueError(f"BESS {device!r} is not present in case {case_path}")

    configure_pv(case, "fixed")
    teacher = Teacher(case, formulation="single_phase_socp")
    env = MicrogridEnv(EnvironmentConfig(
        case.config_path, episode_steps=period["steps"], start_step=period["start_step"]
    ))
    try:
        observation, _ = env.reset(seed=seed)
        solved = teacher.observe_dict(single_phase_observation(observation)).solve()
        base_kw = solved.base.s_base_kva
        records = []
        for step in range(period["steps"]):
            action = {
                "bess": {
                    bess.id: {
                        "p_net_pu": float(bess.result.p_net_kw.iloc[step]) / base_kw,
                        "q_injection_pu": float(bess.result.q_kvar.iloc[step]) / base_kw,
                    }
                    for bess in solved.bess
                },
                "pv": {
                    pv.id: {
                        "generation_pu": float(pv.result.gen_kw.iloc[step]) / base_kw,
                        "q_injection_pu": float(pv.result.q_kvar.iloc[step]) / base_kw,
                    }
                    for pv in solved.pv
                },
            }
            next_observation, _, terminated, truncated, info = env.step(action)
            records.append({
                "state": observation,
                "action": action,
                "info": info,
                "optimization": {
                    "cost_chf": float(solved.grid.result.cost.iloc[step]),
                    "grid_import_kw": float(solved.grid.result.import_kw.iloc[step]),
                    "grid_export_kw": float(solved.grid.result.export_kw.iloc[step]),
                    "soc_after_frac": {
                        bess.id: float(bess.result.soc_frac.iloc[step]) for bess in solved.bess
                    },
                },
            })
            observation = next_observation
            if terminated or truncated:
                break
    finally:
        env.close()

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    save_timeseries(records, output)
    plot_day = day or str(start_date)[:10]
    summary = {
        "config": config | period,
        "seed": seed,
        "controller": "single_full_horizon_optimization",
        "formulation": "single_phase_socp",
        "pv_policy": "fixed",
        "optimization": solved.summary.as_dict(),
        "optimization_energy_cost_chf": float(solved.grid.result.cost.sum()),
        "simulated_cost_chf": sum(record["info"]["cost"] for record in records),
        "bess_limits": {
            bess.id: {
                "soc_min_frac": bess.soc_min_frac,
                "soc_max_frac": bess.soc_max_frac,
                "p_charge_max_kw": bess.p_charge_max_kw,
                "p_discharge_max_kw": bess.p_discharge_max_kw,
            }
            for bess in solved.bess
        },
        "simulated_steps": len(records),
        "plot_day": plot_day,
    }
    (output / "records.json").write_text(
        json.dumps(records, indent=2, default=str), encoding="utf-8"
    )
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, default=str))
    create_plots(input_dir=output, day=plot_day)
    return records, summary


if __name__ == "__main__":
    main()
