#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Análisis exploratorio del dataset de conocimiento, actitudes y prácticas
relacionadas con cáncer cervicouterino.

Uso:
    python analisis_cancer_cervicouterino.py conoc_actit_factor_cancer_cervical.csv

Requisitos:
    pandas, numpy, scipy, statsmodels, matplotlib, openpyxl
"""
import sys
from pathlib import Path
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, mannwhitneyu
import statsmodels.formula.api as smf

def main():
    if len(sys.argv) < 2:
        raise SystemExit("Uso: python analisis_cancer_cervicouterino.py archivo.csv")
    csv_path = Path(sys.argv[1])
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    out = Path("salidas_cancer_cervicouterino")
    out.mkdir(exist_ok=True)
    df = pd.read_csv(csv_path)
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip().str.lower()

    df["conocimiento_analisis"] = df["conocimiento"].replace({"no conoce": "bajo"})
    df["practica_correcta"] = (df["practica"] == "correcta").astype(int)

    print(f"Registros: {len(df)} | Variables: {len(df.columns)-2}")
    print("Faltantes por variable:")
    print(df.isna().sum())
    print("IDs duplicados:", df["paciente_num"].duplicated().sum())

    # Descriptivos
    print("\\nFrecuencias de conocimiento:")
    print(df["conocimiento"].value_counts())
    print("\\nFrecuencias de actitud:")
    print(df["actitud"].value_counts())
    print("\\nFrecuencias de práctica:")
    print(df["practica"].value_counts())
    print("\\nResumen numérico:")
    print(df[["edad", "edad_relacion_sexual", "parejas_sex", "num_hijos"]].describe())

    # Pruebas de asociación
    tests = []
    for var, outcome in [
        ("conocimiento_analisis", "practica"),
        ("actitud", "practica"),
        ("procedencia", "practica"),
        ("antec_fam", "practica"),
        ("conocimiento_analisis", "actitud"),
    ]:
        tab = pd.crosstab(df[var], df[outcome])
        chi2, p, dof, expected = chi2_contingency(tab)
        v = math.sqrt(chi2 / (tab.values.sum() * min(tab.shape[0]-1, tab.shape[1]-1)))
        tests.append({"variable": var, "resultado": outcome, "chi2": chi2,
                      "gl": dof, "p": p, "V_cramer": v,
                      "minimo_esperado": expected.min()})
        print(f"\\n{var} vs {outcome}\\n{tab}\\nchi2={chi2:.3f}, gl={dof}, p={p:.4f}, V={v:.3f}")

    correct = df.loc[df["practica"] == "correcta", "edad"]
    incorrect = df.loc[df["practica"] == "incorrecta", "edad"]
    mw = mannwhitneyu(correct, incorrect, alternative="two-sided")
    print(f"\\nMann-Whitney edad por práctica: U={mw.statistic:.1f}, p={mw.pvalue:.4f}")

    # Regresión logística exploratoria
    model = smf.logit(
        "practica_correcta ~ C(conocimiento_analisis, Treatment(reference='bajo')) + "
        "C(actitud, Treatment(reference='negativa')) + edad", data=df
    ).fit(disp=False)
    ci = model.conf_int()
    model_table = pd.DataFrame({
        "termino": model.params.index,
        "OR": np.exp(model.params.values),
        "IC95_inf": np.exp(ci[0].values),
        "IC95_sup": np.exp(ci[1].values),
        "p": model.pvalues.values
    })
    print("\\nModelo logístico (OR):")
    print(model_table.round(3))
    print(f"p global={model.llr_pvalue:.4f}; pseudo-R2={model.prsquared:.3f}")

    # Gráficos
    plt.figure()
    df["conocimiento"].value_counts().reindex(["alto", "medio", "bajo", "no conoce"]).plot(kind="bar")
    plt.title("Nivel de conocimiento")
    plt.xlabel("Nivel"); plt.ylabel("Frecuencia"); plt.tight_layout()
    plt.savefig(out / "conocimiento.png", dpi=160); plt.close()

    plt.figure()
    df["actitud"].value_counts().reindex(["positiva", "negativa"]).plot(kind="bar")
    plt.title("Actitud"); plt.xlabel("Actitud"); plt.ylabel("Frecuencia"); plt.tight_layout()
    plt.savefig(out / "actitud.png", dpi=160); plt.close()

    plt.figure()
    df["practica"].value_counts().reindex(["correcta", "incorrecta"]).plot(kind="bar")
    plt.title("Práctica"); plt.xlabel("Práctica"); plt.ylabel("Frecuencia"); plt.tight_layout()
    plt.savefig(out / "practica.png", dpi=160); plt.close()

    tab = pd.crosstab(df["conocimiento_analisis"], df["practica"])
    pct = tab.div(tab.sum(axis=1), axis=0) * 100
    ax = pct.reindex(["alto", "medio", "bajo"])[["correcta", "incorrecta"]].plot(kind="bar")
    ax.set_title("Práctica según nivel de conocimiento")
    ax.set_xlabel("Conocimiento (no conoce agrupado con bajo)")
    ax.set_ylabel("Porcentaje")
    plt.tight_layout()
    plt.savefig(out / "practica_por_conocimiento.png", dpi=160); plt.close()

    # Exportar resultados
    with pd.ExcelWriter(out / "resultados.xlsx", engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Base_limpia", index=False)
        pd.DataFrame(tests).to_excel(writer, sheet_name="Pruebas", index=False)
        model_table.to_excel(writer, sheet_name="Modelo_logistico", index=False)
        pd.crosstab(df["conocimiento_analisis"], df["practica"]).to_excel(writer, sheet_name="Cruce_conocimiento")
        df[["edad", "edad_relacion_sexual", "parejas_sex", "num_hijos"]].describe().to_excel(writer, sheet_name="Resumen_numerico")
    print(f"\\nResultados guardados en: {out.resolve()}")

if __name__ == "__main__":
    main()
