import pandas as pd

for sc in ["synth_constante", "synth_hetero", "synth_bornee"]:
    t = pd.read_csv(f"results/{sc}/tableau_conforme.csv")
    t = t[t.methode.isin(["brut", "split", "cqr"])]
    out = t.pivot_table(
        index=["niveau", "modele"],
        columns="methode",
        values=["couverture", "largeur", "winkler"],
    ).round(3)
    print(sc)
    print(out)
    out.to_csv(f"results/tableau_avant_apres_{sc}.csv")
    