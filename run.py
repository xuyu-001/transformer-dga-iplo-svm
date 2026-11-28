import argparse
import json
from pathlib import Path

import pandas as pd
from method.data import build_fault_features
from method.objectives import SVMTuningObjective, fit_and_evaluate
from method.optimizers import AdaptiveStagnationPolarLightsOptimizer
from method.problem import OptimizationProblem

GASES = ["H2", "CH4", "C2H6", "C2H4", "C2H2"]


def features(path):
    frame = pd.read_csv(path)
    x, y = build_fault_features(frame, target_column="fault_class", gas_columns=GASES)
    groups = pd.util.hash_pandas_object(frame[GASES].apply(pd.to_numeric).fillna(0).round(12), index=False)
    return x.to_numpy(), y.to_numpy(), groups.to_numpy()


def main():
    parser = argparse.ArgumentParser(description="Tune one RBF-SVM with IPLO-ASR and evaluate the frozen parameters.")
    parser.add_argument("--train", type=Path, default="data/combined_6class/train_combined1019_6class.csv")
    parser.add_argument("--test", type=Path, default="data/combined_6class/test_ieee70_6class.csv")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--budget", type=int, default=600)
    args = parser.parse_args()
    x, y, groups = features(args.train)
    xt, yt, _ = features(args.test)
    objective = SVMTuningObjective("fault", x, y, n_splits=5, seed=args.seed, groups=groups)
    space = objective.parameter_space
    problem = OptimizationProblem(objective=objective, lower_bounds=space.lower_bounds,
                                  upper_bounds=space.upper_bounds, max_evaluations=args.budget, name="fault_svm_cv")
    search = AdaptiveStagnationPolarLightsOptimizer(population_size=24, seed=args.seed).optimize(problem)
    params = space.decode(search.best_position)
    scores, _ = fit_and_evaluate("fault", x, y, xt, yt, params, args.seed)
    print(json.dumps(dict(seed=args.seed, params=params, test=scores), indent=2))


if __name__ == "__main__":
    main()
