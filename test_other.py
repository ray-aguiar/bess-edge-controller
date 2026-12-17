"""Run one selected non-neural-network BESS benchmark."""
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path

from opendss_environment import EnvironmentConfig, MicrogridEnv
from opf_teacher.opf.single_phase import load_case
from opf_teacher.teacher import Teacher
from tools.dataset import configure_pv, select_period
from tools.evaluation import PolicyEvaluator
from tools.export_results import save_timeseries
from tools.plot_results import create_plots


ROOT = Path(__file__).resolve().parent
CASE_PATH = ROOT / "data" / "switzerland" / "5bus"
DEVICE = "b1"
START_DATE = "2024-01-01"
END_DATE = "2024-01-10"
DAY = "2024-01-01"
SEED = 42

# Select "opt", "no_bess", or "rule_based".
TEST_MODE = "rule_based"
# Used when TEST_MODE is "rule_based": "voltage_proportional" or "price_moving_average".
RULE = "voltage_proportional"


def _output_directory(mode, rule=None):
    name = f"rule_based/{rule}" if mode == "rule_based" else mode
    return ROOT / "results" / "test" / "other" / name


def _save_results(records, report, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    save_timeseries(records, output)
    (output / "records.json").write_text(
        json.dumps(records, indent=2, default=str), encoding="utf-8"
    )
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    return output


def run_no_bess(output=None):
    output = output or _output_directory("no_bess")
    config = {
        "case": str(CASE_PATH),
        "device": DEVICE,
        "window": 1,
        "extra_features": {},
        "start_date": START_DATE,
        "end_date": END_DATE,
    }
    evaluator = PolicyEvaluator(config, seed=None)
    try:
        records, summary = evaluator.evaluate(
            model=None, record=True, disable_bess=True
        )
        report = {
            "config": evaluator.config,
            "pv_policy": "fixed",
            "bess_policy": "disabled",
            "summary": summary,
        }
        _save_results(records, report, output)
        print(json.dumps(summary, indent=2))
    finally:
        evaluator.env.close()
    create_plots(input_dir=output, day=DAY)
    return records, summary


def run_rule_based(rule=RULE, output=None):
    if rule not in {"voltage_proportional", "price_moving_average"}:
        raise ValueError(
            "RULE must be 'voltage_proportional' or 'price_moving_average'"
        )

    output = output or _output_directory("rule_based", rule)
    algorithm = import_module(f"learning.algorithms.rule_based.{rule}")
    config = {
        "case": str(CASE_PATH),
        "device": DEVICE,
        "window": getattr(algorithm, "WINDOW", 1),
        "extra_features": getattr(algorithm, "EXTRA_FEATURES", {}),
        "start_date": START_DATE,
        "end_date": END_DATE,
    }
    strategy, algorithm_config = algorithm.create_strategy(config)
    evaluator = PolicyEvaluator(config, seed=SEED)
    bess = next(device for device in evaluator.env.bess_list if device.id == DEVICE)
    try:
        records, summary = evaluator.evaluate(controller=strategy, record=True)
        base_kw = evaluator.env.normalizer.s_base_kva
        soc_values, requested_powers_kw, measured_powers_kw = [], [], []
        for record in records:
            info = record["info"]
            state = record["state"]
            soc_values.extend(
                (
                    state["device"]["soc_before_frac"],
                    info["executed_action"]["bess"][DEVICE]["soc_after_frac"],
                )
            )
            requested_powers_kw.append(
                record["action"]["bess"][DEVICE]["p_net_pu"] * base_kw
            )
            measured_powers_kw.append(
                info["device_measurements"]["bess"][DEVICE]["p_net_total_pu"]
                * base_kw
            )

        soc_tolerance, power_tolerance = 1e-8, 1e-6
        if (
            min(soc_values) < bess.soc_min_frac - soc_tolerance
            or max(soc_values) > bess.soc_max_frac + soc_tolerance
        ):
            raise AssertionError(
                "OpenDSS BESS state of charge exceeded its configured limits"
            )
        if max(map(abs, measured_powers_kw)) > max(
            bess.p_charge_max_kw, bess.p_discharge_max_kw
        ) + power_tolerance:
            raise AssertionError("OpenDSS BESS power exceeded its configured limit")

        report = {
            "config": evaluator.config,
            "seed": SEED,
            "controller": rule,
            **algorithm_config,
            "pv_policy": "fixed",
            "bess_limits": {
                "soc_min_frac": bess.soc_min_frac,
                "soc_max_frac": bess.soc_max_frac,
                "p_charge_max_kw": bess.p_charge_max_kw,
                "p_discharge_max_kw": bess.p_discharge_max_kw,
            },
            "requested_power_kw": {
                "min": min(requested_powers_kw),
                "max": max(requested_powers_kw),
            },
            "measured_power_kw": {
                "min": min(measured_powers_kw),
                "max": max(measured_powers_kw),
            },
            "soc_frac": {"min": min(soc_values), "max": max(soc_values)},
            "summary": summary,
        }
        _save_results(records, report, output)
        print(json.dumps(summary, indent=2))
    finally:
        evaluator.env.close()

    create_plots(input_dir=output, day=DAY)
    return records, summary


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


def run_optimization(output=None):
    output = output or _output_directory("opt")
    case_path = Path(CASE_PATH).resolve()
    loaded_case = load_case(case_path)
    case_path = loaded_case.config_path.parent
    config = {
        "case": str(case_path),
        "device": DEVICE,
        "start_date": START_DATE,
        "end_date": END_DATE,
    }
    case, period = select_period(loaded_case, config, default_steps=None)
    if not case.bess:
        raise ValueError(f"Case {case_path} does not contain a BESS to optimize")
    if DEVICE not in {bess.id for bess in case.bess}:
        raise ValueError(f"BESS {DEVICE!r} is not present in case {case_path}")

    configure_pv(case, "fixed")
    teacher = Teacher(case, formulation="single_phase_socp")
    env = MicrogridEnv(
        EnvironmentConfig(
            case.config_path,
            episode_steps=period["steps"],
            start_step=period["start_step"],
        )
    )
    try:
        observation, _ = env.reset(seed=SEED)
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
            records.append(
                {
                    "state": observation,
                    "action": action,
                    "info": info,
                    "optimization": {
                        "cost_chf": float(solved.grid.result.cost.iloc[step]),
                        "grid_import_kw": float(
                            solved.grid.result.import_kw.iloc[step]
                        ),
                        "grid_export_kw": float(
                            solved.grid.result.export_kw.iloc[step]
                        ),
                        "soc_after_frac": {
                            bess.id: float(bess.result.soc_frac.iloc[step])
                            for bess in solved.bess
                        },
                    },
                }
            )
            observation = next_observation
            if terminated or truncated:
                break
    finally:
        env.close()

    plot_day = DAY or START_DATE[:10]
    summary = {
        "config": config | period,
        "seed": SEED,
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
    output = _save_results(records, summary, output)
    print(json.dumps(summary, indent=2, default=str))
    create_plots(input_dir=output, day=plot_day)
    return records, summary


def main():
    if TEST_MODE == "opt":
        return run_optimization()
    if TEST_MODE == "no_bess":
        return run_no_bess()
    if TEST_MODE == "rule_based":
        return run_rule_based()
    raise ValueError("TEST_MODE must be 'opt', 'no_bess', or 'rule_based'")


if __name__ == "__main__":
    main()
