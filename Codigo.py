import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_curve, auc, accuracy_score
from scipy import stats

col_names = [
    "status_cc","duracao","historico_credito","proposito","valor_credito",
    "poupanca","emprego","taxa_parcelamento","estado_civil_sexo","outros_devedores",
    "residencia_desde","propriedade","idade","outros_planos","moradia",
    "num_creditos","emprego_tipo","num_dependentes","telefone",
    "trabalhador_estrangeiro","classe"
]

df = pd.read_csv("german.data", sep=" ", header=None, names=col_names)
df["classe"] = df["classe"] - 1  # 0 = bom pagador, 1 = inadimplente

print(f"Dataset carregado: {df.shape[0]} linhas, {df.shape[1]-1} atributos")
print(df["classe"].value_counts().rename({0: "Bom pagador", 1: "Inadimplente"}))

num_cols = ["duracao","valor_credito","taxa_parcelamento","residencia_desde",
            "idade","num_creditos","num_dependentes"]
cat_cols = [c for c in col_names[:-1] if c not in num_cols]

df_enc = df.copy()
for col in cat_cols:
    df_enc[col] = LabelEncoder().fit_transform(df[col])

X = df_enc.drop("classe", axis=1).values
y = df_enc["classe"].values
X_scaled = MinMaxScaler().fit_transform(X)  # para o KNN

X_tr,  X_te,    y_tr, y_te = train_test_split(X,        y, test_size=0.3, random_state=42, stratify=y)
Xs_tr, Xs_te, _, _         = train_test_split(X_scaled, y, test_size=0.3, random_state=42, stratify=y)

dt  = DecisionTreeClassifier(criterion="gini", class_weight="balanced", max_depth=8, random_state=42)
knn = KNeighborsClassifier(n_neighbors=7, weights="distance")
nb  = GaussianNB()

dt.fit(X_tr, y_tr)
knn.fit(Xs_tr, y_tr)
nb.fit(X_tr, y_tr)

modelos = {
    "Árvore de Decisão": (dt,  X_te,  y_te),
    "KNN":               (knn, Xs_te, y_te),
    "Naive Bayes":       (nb,  X_te,  y_te),
}

print("\n{:<22} {:>9} {:>9} {:>9} {:>9} {:>9}".format(
      "Modelo","Acurácia","Precisão","Recall","F1","AUC"))
print("-" * 65)

resultados = {}
for nome, (modelo, Xte, yte) in modelos.items():
    yp    = modelo.predict(Xte)
    yprob = modelo.predict_proba(Xte)[:,1]
    fpr, tpr, _ = roc_curve(yte, yprob)
    resultados[nome] = {
        "acc":  accuracy_score(yte, yp),
        "prec": precision_score(yte, yp, zero_division=0),
        "rec":  recall_score(yte, yp, zero_division=0),
        "f1":   f1_score(yte, yp, zero_division=0),
        "auc":  auc(fpr, tpr),
        "cm":   confusion_matrix(yte, yp),
        "fpr":  fpr, "tpr": tpr,
    }
    r = resultados[nome]
    print(f"{nome:<22} {r['acc']:>9.4f} {r['prec']:>9.4f} {r['rec']:>9.4f} {r['f1']:>9.4f} {r['auc']:>9.4f}")

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
cv = {
    "Árvore de Decisão": cross_val_score(dt,  X,        y, cv=skf, scoring="f1"),
    "KNN":               cross_val_score(knn, X_scaled, y, cv=skf, scoring="f1"),
    "Naive Bayes":       cross_val_score(nb,  X,        y, cv=skf, scoring="f1"),
}

print("\nK-Fold CV (K=10) — F1 médio:")
for nome, scores in cv.items():
    print(f"  {nome:<22} média={scores.mean():.4f}  std={scores.std():.4f}")

melhor = max(cv, key=lambda n: cv[n].mean())
print(f"\nMelhor modelo: {melhor}")
print("\nTeste t de Student (melhor vs. demais):")
for nome, scores in cv.items():
    if nome == melhor: continue
    t, p = stats.ttest_rel(cv[melhor], scores)
    sig = "Significativo ✓" if p < 0.05 else "Não significativo ✗"
    print(f"  {melhor} vs {nome}: t={t:.4f}, p={p:.4f} → {sig}")

cores = {"Árvore de Decisão": "#F97316", "KNN": "#A78BFA", "Naive Bayes": "#2DD4BF"}
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("CrediTech – Análise de Risco de Crédito", fontsize=15, fontweight="bold")

for ax, (nome, r) in zip(axes[:3], resultados.items()):
    import seaborn as sns
    sns.heatmap(r["cm"], annot=True, fmt="d", ax=ax,
                cmap="YlOrRd", linewidths=2, linecolor="white",
                xticklabels=["Bom","Inad."], yticklabels=["Bom","Inad."])
    ax.set_title(nome, fontweight="bold", color=cores[nome])
    ax.set_xlabel("Predito"); ax.set_ylabel("Real")

plt.tight_layout()
plt.savefig("matrizes_confusao.png", dpi=150, bbox_inches="tight")
plt.show()

fig, ax = plt.subplots(figsize=(7, 6))
ax.plot([0,1],[0,1],"k--",lw=1,label="Aleatório (AUC=0.50)")
for nome, r in resultados.items():
    ax.plot(r["fpr"], r["tpr"], lw=2.5, color=cores[nome],
            label=f"{nome} (AUC={r['auc']:.3f})")
ax.set_xlabel("Taxa de Falsos Positivos"); ax.set_ylabel("Taxa de Verdadeiros Positivos")
ax.set_title("Curvas ROC", fontweight="bold"); ax.legend()
plt.tight_layout()
plt.savefig("curvas_roc.png", dpi=150, bbox_inches="tight")
plt.show()

fig, ax = plt.subplots(figsize=(7, 5))
nomes = list(cv.keys())
data  = [cv[n] for n in nomes]
parts = ax.violinplot(data, positions=[1,2,3], showmedians=True)
for pc, nome in zip(parts["bodies"], nomes):
    pc.set_facecolor(cores[nome]); pc.set_alpha(0.6)
ax.set_xticks([1,2,3]); ax.set_xticklabels(nomes)
ax.set_ylabel("F1-Score"); ax.set_title("K-Fold Cross Validation (K=10)", fontweight="bold")
for i, (d, nome) in enumerate(zip(data, nomes), 1):
    ax.text(i, max(d)+0.02, f"{np.mean(d):.3f}", ha="center", fontweight="bold", color=cores[nome])
plt.tight_layout()
plt.savefig("cv_f1.png", dpi=150, bbox_inches="tight")
plt.show()

print("\n✓ Figuras salvas: matrizes_confusao.png | curvas_roc.png | cv_f1.png")
