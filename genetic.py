# ---- Genetic Algorithm: feature selection for kNN (Python Script widget) ---
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from Orange.data import Domain
 
X = in_data.X                      # numbers only (Gender is already 0/1)
y = in_data.Y.astype(int)          # Result: 0 = Fail, 1 = Pass
names = [a.name for a in in_data.domain.attributes]
n_genes = X.shape[1]
 
POP, GENS, P_CROSS, P_MUT = 12, 10, 0.8, 0.1
rng = np.random.default_rng(1)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=1)
 
def fitness(chrom):                # chrom = list of 0/1 genes
    if chrom.sum() == 0:
        return 0.0
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(5))
    acc = cross_val_score(model, X[:, chrom == 1], y, cv=cv).mean()
    return acc - 0.005 * chrom.sum()      # small penalty for every extra feature
 
pop = rng.integers(0, 2, (POP, n_genes))          # initial population
for g in range(GENS):
    fit = np.array([fitness(c) for c in pop])
    print("Generation %2d  best = %.3f   average = %.3f" % (g + 1, fit.max(), fit.mean()))
    new = [pop[fit.argmax()].copy()]              # elitism: keep the best
    while len(new) < POP:
        i, j = rng.integers(0, POP, 2); p1 = pop[i] if fit[i] >= fit[j] else pop[j]   # selection
        i, j = rng.integers(0, POP, 2); p2 = pop[i] if fit[i] >= fit[j] else pop[j]
        if rng.random() < P_CROSS:                # one-point crossover
            cut = rng.integers(1, n_genes)
            c1 = np.r_[p1[:cut], p2[cut:]]
        else:
            c1 = p1.copy()
        flip = rng.random(n_genes) < P_MUT        # mutation
        c1 = np.where(flip, 1 - c1, c1)
        new.append(c1)
    pop = np.array(new)
fit = np.array([fitness(c) for c in pop]); best = pop[fit.argmax()]
chosen = [n for n, b in zip(names, best) if b == 1]
all_acc = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(5)), X, y, cv=cv).mean()
print("Best chromosome :", best.tolist())
print("Selected features:", chosen)
print("kNN accuracy, all features    : %.3f" % all_acc)
print("kNN accuracy, selected subset : %.3f" % (fit.max() + 0.005 * best.sum()))
keep = [a for a, b in zip(in_data.domain.attributes, best) if b == 1]
out_data = in_data.transform(Domain(keep, in_data.domain.class_vars, in_data.domain.metas))