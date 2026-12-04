# FineFake Multimodal Fake-News Detection: Technical Report

## Abstract

This project investigates whether population-based metaheuristic optimization can improve the hyperparameter selection of a multimodal fake-news classifier. The notebook combines text and image representations from the FineFake dataset, reduces their fused feature space with PCA, and trains LightGBM classifiers. It compares random search, Tower Defense Optimizer (TDO), Adversarial Game Optimization Algorithm (AGOA), and a two-stage TDO-to-AGOA hybrid under matched evaluation budgets and repeated random seeds.

The population-based search methods are discussed through a **multi-agent systems (MAS) perspective**: candidate solutions can be viewed as search agents that explore a shared objective landscape. This is a conceptual lens for the optimizers, not a claim that the notebook implements a full autonomous, distributed multi-agent system.

## 1. Background and motivation

Fake news can spread through text and images, and the two modalities may provide complementary or conflicting evidence. A text-only classifier can miss image context, while an image-only classifier can miss the claim made in a post. Multimodal classification therefore offers a useful research setting for evaluating feature fusion and model selection.

The project focuses on the **hyperparameter-search problem**: given fixed text and image features, which search strategy can find useful LightGBM configurations with a limited number of validation evaluations? The study compares the algorithms at an equal fitness-evaluation budget so that performance can be considered alongside search cost.

## 2. Dataset and preprocessing

The notebook downloads and extracts a FineFake archive, then reads its `FineFake.pkl` table and associated images. The table includes post text, image paths, a binary label, a fine-grained label, and platform information.

Preprocessing in the notebook:

- Maps `label == 0` to the positive class **fake** and removes empty text and posts whose image paths cannot be resolved.
- Removes duplicate text-image pairs and uses a stratified 80/20 train/test split with a fixed random seed.
- Inspects platform and fine-grained labels, but does not pass platform as a model feature; this avoids relying on platform as a potentially misleading shortcut.
- Fits dimensionality reduction using training data, and uses cross-validation on a fixed training subset for hyperparameter fitness. The held-out test split is used to report final model metrics, not to choose candidates.

The notebook asserts that more than 90% of image paths resolve before continuing. Review the dataset's access terms and provenance before reuse; dataset availability, class balance, and image-path conventions can affect results.

## 3. Feature and classifier pipeline

The notebook extracts fixed, pretrained embeddings:

| Modality | Encoder | Representation |
| --- | --- | --- |
| Text | Sentence Transformers `all-MiniLM-L6-v2` (maximum sequence length 256) | 384-dimensional normalized embeddings |
| Image | OpenAI CLIP ViT-B/32 | 512-dimensional normalized embeddings |

Text and image vectors are concatenated for the fused experiment, then PCA projects the fused representation to 64 dimensions. Separate text-only and image-only LightGBM baselines are also evaluated. The classifier is a LightGBM binary classifier; the optimizer searches eight parameters: number of estimators, learning rate, number of leaves, maximum depth, minimum child samples, row subsampling, column subsampling, and L2 regularization.

## 4. Metaheuristic optimization methods

A candidate is an eight-dimensional vector in the unit interval. The notebook decodes each coordinate into a LightGBM parameter using its configured linear, integer, or logarithmic range. Fitness is defined as:

```text
fitness = 1 - mean 3-fold cross-validation macro-F1
```

Thus, lower fitness is better. The cross-validation folds and 2,000-row training subset are fixed so methods are compared on the same validation objective.

### 4.1 Tower Defense Optimizer (TDO)

TDO is a population-based metaheuristic. In this notebook, a population of candidate configurations is treated as a collection of towers. Candidate updates use the best current solutions as guides, with different exploration and exploitation behaviours. The implementation also includes greedy replacement, local search around leading candidates, stagnation tracking, and a diversity-triggered rebuild of some candidates.

The notebook uses a deliberately small population and scaled evaluation budget for this machine-learning task. Its code labels several implementation details as assumptions or adaptations; therefore this experiment should be understood as the notebook's TDO-inspired implementation, not as a claim of exact reproduction of every original paper setting.

### 4.2 Adversarial Game Optimization Algorithm (AGOA)

AGOA is another population-based search method. It ranks candidate configurations into elite, ordinary, and worst groups, then uses their positions to generate new candidates. The implementation includes adaptive coefficients, a crossover step when a proposed candidate does not improve the current best, and restarts when diversity is low or progress stalls.

The notebook includes a paper-style equation option and applies bounded parameter values for stability. As with TDO, results describe this implementation and configuration, not a universal property of the algorithm.

### 4.3 Hybrid TDO-to-AGOA

The hybrid allocates half of its total evaluation budget to TDO. It passes TDO's final population and fitness values to AGOA, which uses the remaining budget to continue the search. This tests a sequential exploration-to-refinement strategy while keeping the total fitness-evaluation budget fixed.

### 4.4 Comparison protocol

The experiment compares `random`, `TDO`, `AGOA`, and `TDO->AGOA`, with a population size of eight, 120 fitness evaluations per run, and 30 seeds per method. Runs are executed using a four-worker thread pool. A toy sphere-function sanity check is also included to exercise the optimizer code independently of model training.

## 5. Multi-agent systems perspective

A multi-agent system is commonly understood as multiple entities with local state or objectives that interact, coordinate, or compete within a shared environment. The optimizers offer a limited agent-based analogy:

- Each candidate hyperparameter vector can be viewed as an **agent state**.
- Its cross-validation fitness is its local evaluation against a shared task objective.
- Population updates let candidates use information from better or worse peers; diversity and restart mechanisms help prevent the search from collapsing too early.
- The hybrid coordinates two search populations sequentially by handing the TDO population to AGOA.

This analogy is useful for describing cooperative or competitive search behaviour, but the notebook is **not a full MAS implementation**: it does not define autonomous software agents with independent goals, communication protocols, negotiation, or distributed execution across networked nodes. The thread pool parallelizes independent method/seed runs; it is an experiment-execution mechanism, not inter-agent communication. A future MAS extension could make each optimizer or modality-specific model an explicit agent and define message exchange, coordination policies, and shared stopping criteria.

## 6. Evaluation and generated outputs

For each completed run, the selected configuration is fitted on the training data and evaluated on the held-out test set. Reported measures include CV fitness, macro-F1, F1, accuracy, precision, recall, ROC-AUC, cross-entropy, prediction entropy, and training and inference time. The notebook summarizes runs by method using mean and standard deviation, applies Shapiro-Wilk and Friedman tests, and performs paired Wilcoxon comparisons with Holm-adjusted p-values and Cliff's delta effect sizes.

It also produces optimizer convergence plots with confidence intervals, a macro-F1 boxplot, and an error-analysis export for the best TDO run. Results are generated by running the notebook; this repository does not make a performance claim independent of those outputs. The notebook saves processed features and intermediate files under `/kaggle/working/processed`, results under `/kaggle/working/results`, and figures under `/kaggle/working/figures`.

## 7. Running the notebook

The notebook [`finefake(3).ipynb`](./finefake%283%29.ipynb) is written for Kaggle and uses Kaggle-specific paths. It downloads an approximately 5 GB dataset archive if it is not already present, and installs the required packages in notebook cells.

1. Open the notebook in Kaggle and enable Internet access so the archive and pretrained encoders can be fetched.
2. Select a GPU accelerator for practical feature-extraction and experiment times; CPU execution may be substantially slower.
3. Run all cells in order. The notebook caches processed embeddings and saves individual run files so an interrupted experiment can resume when its previous outputs are attached.
4. Review the generated summary tables, statistical comparisons, plots, and error-analysis files in `/kaggle/working`.

Compute requirements are significant: the notebook schedules four methods across 30 seeds, with 120 fitness evaluations per run, and each fitness evaluation performs three-fold model fitting. The actual runtime depends on the hardware and dataset size.

## 8. Limitations and interpretation

- Findings are tied to the FineFake archive version, its labels, the selected split, the frozen encoders, PCA dimension, LightGBM search space, and the chosen evaluation budget.
- A single stratified holdout and fixed training subset do not demonstrate generalization to new platforms, time periods, languages, or types of misinformation.
- Fine-grained labels are inspected, but the main target in this notebook is binary fake-versus-not-fake classification.
- The optimizer implementations include budget-scaled settings and explicitly marked assumptions; comparisons should not be generalized to all implementations of TDO or AGOA.
- Statistical significance does not establish practical value, causation, or robustness to data leakage, distribution shift, adversarial examples, or annotation errors. Manual review and external replication are important before drawing deployment conclusions.

## 9. Why use the FineFake dataset?

FineFake is suitable for this project because it provides paired text and image content, allowing the notebook to compare text-only, image-only, and fused representations within one fake-news classification task. Its binary labels support a clear supervised objective, while its fine-grained labels and platform metadata make it possible to inspect class composition and potential shortcuts—even though those extra fields are not used as classifier inputs here. This multimodal structure makes FineFake a relevant testbed for studying whether TDO, AGOA, or their hybrid can select useful model settings under a controlled validation budget. The dataset is a research benchmark, however, not a guarantee that results will transfer to real-time moderation or other misinformation domains.
