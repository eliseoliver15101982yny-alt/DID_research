import argparse
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf


def read_data(file_path):
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")

    if path.suffix.lower() in [".xlsx", ".xls"]:
        return pd.read_excel(path)

    raise ValueError("Only .csv, .xlsx and .xls files are supported.")


def main():
    parser = argparse.ArgumentParser(description="Run a simple DID OLS regression.")
    parser.add_argument("--file", required=True, help="Path to your CSV or Excel data file.")
    parser.add_argument("--y", required=True, help="Outcome variable, such as revenue.")
    parser.add_argument("--treat", default="treat", help="Treatment-group dummy column.")
    parser.add_argument("--post", default="post", help="Post-period dummy column.")
    parser.add_argument("--controls", nargs="*", default=[], help="Optional control variables.")
    parser.add_argument("--cluster", default=None, help="Optional cluster standard error column.")
    args = parser.parse_args()

    df = read_data(args.file)

    needed_cols = [args.y, args.treat, args.post] + args.controls
    if args.cluster:
        needed_cols.append(args.cluster)

    missing_cols = [col for col in needed_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in your data: {missing_cols}")

    df = df.dropna(subset=needed_cols).copy()

    df[args.treat] = pd.to_numeric(df[args.treat])
    df[args.post] = pd.to_numeric(df[args.post])
    df[args.y] = pd.to_numeric(df[args.y])

    interaction = f"{args.treat}:{args.post}"
    formula = f"{args.y} ~ {args.treat} + {args.post} + {interaction}"

    if args.controls:
        formula += " + " + " + ".join(args.controls)

    if args.cluster:
        model = smf.ols(formula, data=df).fit(
            cov_type="cluster",
            cov_kwds={"groups": df[args.cluster]},
        )
    else:
        model = smf.ols(formula, data=df).fit()

    did_effect = model.params[interaction]

    print("\nDID regression formula:")
    print(formula)

    print("\nRegression result:")
    print(model.summary())

    print("\n" + "=" * 60)
    print(f"DID net effect beta_3 ({interaction}) = {did_effect:.4f}")
    print("=" * 60)

    means = df.groupby([args.treat, args.post])[args.y].mean().unstack()
    print("\nGroup means:")
    print(means)

    if 0 in means.index and 1 in means.index and 0 in means.columns and 1 in means.columns:
        control_change = means.loc[0, 1] - means.loc[0, 0]
        treat_change = means.loc[1, 1] - means.loc[1, 0]
        manual_did = treat_change - control_change

        print("\nManual DID calculation:")
        print(f"Treated group change = {treat_change:.4f}")
        print(f"Control group change = {control_change:.4f}")
        print(f"DID = {manual_did:.4f}")


if __name__ == "__main__":
    main()