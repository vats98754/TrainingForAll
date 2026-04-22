# Training as a DAG: A (θ, D)-Pair Formalism for Parametric Model Training

## Problem Statement

> When you are training an LLM or any given parametric model, you already have an architecture in mind that does not change based on the input on which you 'train the model', that is the process that populates said parameters. Then you have the data that trains these parameters, that is, calculating the actual values of these parameters. Finally, you have the process that is training. This is a directed graph where a node represents the current state of the model architecture and a subset of the training data, and an edge represents a function whose arguments are optionally the contents of the node they come out of. After doing a topological sort, the initial node is the empty/default parameters in model architecture paired with the whole training dataset, and the final node indicates the training process is complete with the completely 'trained' model parameters.

---

## Design Document

### 1. Overview

This document formalizes a novel perspective on the machine learning training process: the entire training trajectory of a parametric model is a **directed acyclic graph (DAG)** whose nodes are pairs `(θ_t, D_t)` — a snapshot of the model's parameter state paired with a subset of the training data — and whose edges are deterministic or stochastic training operations. The formalism makes the **data scheduling strategy** a first-class citizen of the training process, elevates the full training trajectory to a first-class graph-shaped object, and provides a substrate for reasoning about parallelism, curricula, federated splits, and meta-learning within a single unified language.

The key objects are:

| Symbol | Meaning |
|--------|---------|
| `A` | Fixed model architecture (does not change during training) |
| `Θ` | Parameter space (the set of all possible parameter configurations for `A`) |
| `θ_0 ∈ Θ` | Initial (default/random) parameters |
| `D` | Full training dataset |
| `D_t ⊆ D` | Data subset associated with training node `t` |
| `(θ_t, D_t)` | A node in the training DAG |
| `f_e` | The edge function applied at edge `e`, with optional access to the source node's contents |
| `G = (V, E, f)` | The training DAG: vertices `V`, directed edges `E`, edge labels `f` |

The **initial node** is `(θ_0, D)` — default parameters, full dataset. The **terminal node** is `(θ_*, ∅)` or `(θ_*, D_*)` depending on whether data is "consumed" or "referenced", representing a fully trained model.

---

### 2. Motivation and Context

#### 2.1 What Existing Frameworks Get Right

The field already has mature machinery for pieces of this picture:

**Para construction (Fong, Spivak, Tuyéras, 2019; Gavranović, 2022–2024).** The Para construction in category theory cleanly separates the fixed computational structure (architecture) from the learned values (parameters). A morphism in `Para(C)` is a pair `(P, f)` where `P` is a parameter space and `f : P ⊗ A → B` is the parameterized map. This is the right language for describing a *single forward pass* of a parameterized model. The construction was introduced in "Backprop as Functor" (LICS 2019) and generalized in Gavranović's ICML 2024 position paper ("Categorical Deep Learning is an Algebraic Theory of All Architectures", arXiv:2402.15332), where monad algebras in a 2-category of Para-maps unify CNNs, RNNs, GCNNs, and transformers.

**Parametric lenses and reverse derivative categories (Cruttwell, Gavranović, Ghani, Wilson, Zanasi, 2021).** A *parametric lens* is a bidirectional morphism that simultaneously pushes data forward through the model (producing predictions) and pulls gradient information backward (producing parameter updates). This covers a single training step including the loss function and the optimizer (SGD, Adam, Nesterov, AdaGrad). Published at ESOP 2022 from arXiv:2103.01931.

**Meta-learning unrolled graphs (Finn et al., 2017).** MAML unrolls a sequence of gradient steps as a computation graph and differentiates through it to learn initializations that adapt quickly. This *uses* the training trajectory as an object to differentiate through, but the graph structure is implicit (a linear chain) and tied to automatic differentiation rather than being an abstract, inspectable object with semantic `(θ, D)` nodes.

**Curriculum learning (Bengio, Louradour, Collobert, Weston, 2009).** Structured ordering of data subsets during training demonstrably improves both convergence speed and final generalization. This is precisely the phenomenon that a data-scheduling-aware DAG formalism should be able to represent: different orderings or partitions of `D` correspond to different edge sequences in the DAG.

**Federated learning (McMahan et al., 2017).** FedAvg partitions `D` across clients, trains local models in parallel, and aggregates. This is structurally a *fork-join* DAG: the initial node `(θ_0, D)` fans out to `(θ_0, D_i)` for each client `i`, parallel edges apply local training steps, and a join edge applies aggregation to produce `(θ_1, D)`. The formalism subsumes federated learning as a special DAG topology.

**Pipeline parallelism (Huang et al., GPipe 2019).** Micro-batch pipeline parallelism partitions model *layers* across accelerators. This is orthogonal to our formalism (we partition data, not architecture), but illustrates that graph-structured training processes are already latently present in the literature.

**Implicit differentiation through bilevel optimization (Lorraine, Vicol, Duvenaud, 2020).** Hyperparameter optimization is cast as a bilevel problem where the inner level finds optimal parameters and the outer level optimizes hyperparameters by implicit differentiation. The inner optimization is our training DAG; the outer loop is a meta-operation over it.

**ML pipeline tools (Kubeflow Pipelines, Metaflow, DVC).** These represent ML *workflows* as DAGs of containerized pipeline stages. They track artifacts and data versions. However, their nodes are pipeline *stages* (preprocessing, training, evaluation), not individual `(θ_t, D_t)` snapshots. They do not model the semantic pairing of parameter state with data subset at each training step, and they do not expose graph structure as a mathematical object amenable to formal reasoning.

#### 2.2 The Gap

All existing categorical work treats training as a *morphism* (or a sequence of morphism compositions) in some category. The MLOps tools treat training as a coarse pipeline stage. Neither tradition **reifies the full training trajectory as a first-class graph object** in which:

1. **Nodes carry dual semantic content**: the current parameter state *and* the current data context.
2. **Graph topology encodes the training strategy**: sequential training, parallel data shards, curriculum ordering, federated partitions, and multi-task branching are all different DAG topologies over the same node type.
3. **Edges are explicitly typed training operations**: gradient steps, aggregation functions, data augmentation, distillation, etc.
4. **The initial and terminal conditions are fixed**: `(θ_0, D)` and `(θ_*, ·)` serve as source and sink.

The closest structural analogues are:
- **Structural Causal Models (SCMs)**: DAGs where nodes are random variables and edges are functional causal mechanisms. Our formalism applies the same DAG-with-semantics pattern to the optimization process rather than data generation.
- **Unrolled BPTT graphs**: implicit linear-chain instances of our DAG, used for differentiation rather than strategy description.

---

### 3. Formal Definition

#### 3.1 The Training DAG

**Definition (Parameter-Data Node).** Let `A` be a fixed model architecture with parameter space `Θ`. Let `D` be a training corpus with powerset `𝒫(D)`. A *parameter-data node* is an element of `Θ × 𝒫(D)`.

**Definition (Edge Function).** An *edge function* is a (possibly stochastic) map:

```
f : Θ × 𝒫(D) → Θ × 𝒫(D)
```

that takes the parameter-data state of a source node and produces the parameter-data state of a target node. The map `f` may:
- Update parameters via gradient descent on a loss computed over the data subset.
- Partition, filter, augment, or otherwise transform the data subset.
- Do both simultaneously.
- Aggregate multiple source nodes (in the multi-predecessor case).

**Definition (Training DAG).** A *training DAG* for architecture `A` on dataset `D` is a tuple:

```
G = (V, E, label, src, tgt)
```

where:
- `V ⊆ Θ × 𝒫(D)` is a finite set of parameter-data nodes.
- `E` is a finite set of directed edges.
- `src, tgt : E → V` assign source and target nodes to each edge.
- `label : E → EdgeFn(Θ, D)` assigns an edge function to each directed edge.
- The underlying graph `(V, E)` is acyclic.
- There exists a unique source node `v_0 = (θ_0, D) ∈ V` with no incoming edges.
- There exists a unique sink node `v_* = (θ_*, D_*) ∈ V` with no outgoing edges.

**Execution semantics.** Fix a topological ordering `σ` of `V`. Evaluate each node in order `σ`: for each node `v`, if `v` has predecessors `{u_1, …, u_k}` connected by edges `{e_1, …, e_k}`, compute the aggregate of `{label(e_i)(state(u_i))}` to obtain `state(v)`. (The aggregate may be a join, a weighted average, or a selection rule defined per node.) The state of the sink `v_*` is the trained model `θ_*`.

#### 3.2 Special Cases as DAG Topologies

| Training Strategy | DAG Topology |
|---|---|
| Standard SGD over batches | Linear chain: `(θ_0,D) → (θ_1,D\B_1) → … → (θ_*,∅)` |
| Curriculum learning | Linear chain with data-subset ordering induced by difficulty |
| Federated averaging (FedAvg) | Fan-out to `(θ_0, D_i)` per client, parallel edges, fan-in aggregation |
| Data-parallel (AllReduce) | Fan-out to `k` replicas on equal shards, AllReduce at each step |
| Multi-task learning | Branching from shared trunk; task-specific leaves |
| MAML inner loop | Linear chain; outer loop is a meta-edge from `v_*` back to optimizer |
| Continual learning | Sequential chain where `D_t` shifts; edges enforce no forgetting constraints |
| Progressive training (e.g., PaLM) | Chain with growing `θ` dimension at checkpoints |
| Mixture-of-Experts routing | Branching by data partition per expert at each layer |

#### 3.3 Relationship to the Para Construction

The Para construction gives us the right language for edge functions. An edge function `f_e` can be read as a morphism in `Para(Smooth)`:

```
f_e : (P_e, (A, D_t)) → (A, D_{t+1})
```

where `P_e` are the optimizer state variables (momentum, variance estimates, etc.) that are "private" to the edge. The parameter state `θ` is carried *inside* the first component of the node rather than as a separate parameter object. This conflation is intentional: in our formalism, the parameter state is part of the *semantic content* of the node (what we are tracking), whereas in Para it is a "private" input to morphisms.

Reconciling the two is a direction for future work: one approach is to define a fibration over the training DAG where each edge lifts to a Para-morphism, keeping the architecture fixed while the parameter component evolves.

---

### 4. The Data Scheduling Dimension

A central motivation for this formalism is making the *data scheduling strategy* a first-class citizen. In the training DAG:

- **Node `D_t`** encodes which portion of the training data is "active" or "relevant" at training step `t`.
- **Edge functions** may shrink `D_t` (consuming data), grow it (e.g., data augmentation or synthesis), or reshuffle it (curriculum reordering).
- **Fan-out edges** encode parallel data partitioning (federated, data-parallel, multi-task).
- **Fan-in edges** encode aggregation (averaging, distillation, ensemble combination).

This means the following questions, previously informal, become questions about graph structure:

1. *Does the training process visit every data point?* → Is every element of `D` present in some `D_t` for a node `v_t` on every path from `v_0` to `v_*`?
2. *Is the training process data-efficient?* → What is the total "data budget" summed over all nodes weighted by path multiplicity?
3. *Can two training runs be merged?* → Do two training DAGs admit a common extension with a compatible aggregation at the sink?
4. *Is a curriculum valid?* → Does the data-subset sequence along every path from `v_0` to `v_*` satisfy the curriculum's partial order constraints?

---

### 5. Research Gap Analysis

The following questions are open as of the literature surveyed:

#### Gap 1: No unified categorical formalism for the full training trajectory

**The question.** Can the training DAG be given a clean categorical semantics that unifies the Para construction (for single steps) with the graph structure (for the full trajectory)?

**Why it exists.** Categorical ML work (Fong et al., Cruttwell et al., Gavranović) formalizes *what a step does* and *how steps compose linearly*. It does not treat the DAG as a first-class diagram object in a 2-category.

**Closest approach.** Cruttwell et al. (2021) define stateful morphism sequences composing parametric lenses, which covers the linear-chain case. But branching (fork-join for federated learning, multi-task trees) is not addressed.

**Potential path.** Define a monoidal double category where horizontal morphisms are training DAGs, vertical morphisms are reparameterizations, and cells are training-strategy transformations. Composition of horizontal morphisms is DAG concatenation (gluing sink of one to source of another).

#### Gap 2: No formal treatment of data-subset semantics alongside parameter semantics

**The question.** What algebraic structure should govern the `D_t` component of a node? Is `D` a multiset, a measure, a sheaf over some index category?

**Why it exists.** The ML literature treats data as an opaque collection. The categorical ML literature focuses entirely on the parameter/function side. Their junction is unexplored.

**Potential path.** Model `D` as a measure space; edge functions that partition `D` are measurable surjections; fan-in edges correspond to mixture distributions. This would connect training DAGs to probabilistic programming and causal inference DAGs.

#### Gap 3: No formalism bridging SCMs and training trajectories

**The question.** Structural Causal Models use DAGs to represent data-generating processes. Training DAGs represent optimization processes. Is there a formal duality or functor between them?

**Why it exists.** SCM work (Pearl, Peters, Schölkopf) and optimization work live in separate communities with separate mathematical traditions.

**Potential path.** A trained model implicitly encodes assumptions about the data-generating SCM. Making the training DAG explicit may allow one to read off what causal assumptions are baked into the training strategy, analogously to reading off d-separation facts from a causal DAG.

#### Gap 4: No complexity theory for training DAG strategies

**The question.** Given two training DAGs `G_1` and `G_2` that produce the same terminal parameter state `θ_*`, what is the relationship between their total compute costs, data utilization, and generalization properties?

**Why it exists.** The ML theory of generalization (PAC learning, VC dimension, NTK) is agnostic to the training process structure. The training DAG formalism opens a new axis: *how* you schedule data affects generalization, not just *what* data you use.

**Potential path.** Define a preorder on training DAGs where `G_1 ≤ G_2` if `G_1` dominates `G_2` in compute-normalized generalization. Curriculum learning results (Bengio 2009) provide empirical evidence that such an order exists; formalizing it requires the DAG language.

#### Gap 5: No MLOps tooling that exposes `(θ_t, D_t)` node semantics

**The question.** Can existing pipeline orchestration tools (Kubeflow, Metaflow, DVC) be extended or wrapped to expose the training DAG at the `(θ_t, D_t)` granularity?

**Why it exists.** MLOps tools operate at pipeline-stage granularity, not training-step granularity. Bridging the gap requires either new abstractions or new instrumentation in training loops.

**Potential path.** A lightweight "training DAG logger" that intercepts gradient-step calls, records `(checkpoint_id, data_shard_id)` pairs as nodes, and emits edges as the optimizer transitions between them. This would make the abstract formalism operational.

---

### 6. Connections to Existing Literature (Detailed)

#### 6.1 "Backprop as Functor" (Fong, Spivak, Tuyéras, LICS 2019)
- **arXiv:** [1711.10455](https://arxiv.org/abs/1711.10455)
- **Contribution:** Shows that gradient descent defines a monoidal functor `Learn : Para(Euc) → Upd` from parameterized Euclidean maps to update rules. The Para construction cleanly separates architecture (the categorical structure) from parameters (the "private inputs").
- **Relation to this work:** Provides the language for edge functions in the training DAG. Each edge is a morphism in `Para(C)` for an appropriate category `C`.

#### 6.2 "Categorical Foundations of Gradient-Based Learning" (Cruttwell, Gavranović, Ghani, Wilson, Zanasi, ESOP 2022)
- **arXiv:** [2103.01931](https://arxiv.org/abs/2103.01931)
- **Contribution:** Proposes parametric lenses as the semantic object for a single gradient update step. A parametric lens has a forward map (prediction) and a backward map (parameter update). Unifies SGD, Adam, AdaGrad, Nesterov, MSE, cross-entropy.
- **Relation to this work:** Each edge in the training DAG is a parametric lens. The training DAG is a *diagram of parametric lenses* rather than a single lens or a linear composition of lenses.

#### 6.3 "Categorical Deep Learning is an Algebraic Theory of All Architectures" (Gavranović et al., ICML 2024)
- **arXiv:** [2402.15332](https://arxiv.org/abs/2402.15332)
- **Contribution:** Proposes monad algebras in a 2-category of Para-maps as a universal theory of neural network architectures. Recovers GDL symmetry constraints and RNN/GCNN implementations as algebraic instances.
- **Relation to this work:** Concerns the *architecture* (fixed) component. Complementary: their theory fixes the node type `A`; our formalism concerns what happens to `(θ, D)` across training.

#### 6.4 "Fundamental Components of Deep Learning: A Category-Theoretic Approach" (Gavranović, PhD thesis, 2024)
- **arXiv:** [2403.13001](https://arxiv.org/abs/2403.13001)
- **Contribution:** Comprehensive categorical treatment of parametricity and bidirectionality in deep learning. Introduces weighted optics and parametric weighted optics as models of neural networks.
- **Relation to this work:** Most complete categorical foundation for the edge function semantics.

#### 6.5 "Curriculum Learning" (Bengio, Louradour, Collobert, Weston, ICML 2009)
- **ACM DL:** [10.1145/1553374.1553380](https://dl.acm.org/doi/10.1145/1553374.1553380)
- **Contribution:** Demonstrates that training with data ordered by increasing difficulty improves both convergence speed and final generalization. Connects to continuation methods for non-convex optimization.
- **Relation to this work:** Curriculum learning is a *path constraint* on the training DAG: `D_0 ⊇ D_1 ⊇ …` ordered by difficulty. The DAG formalism makes this constraint explicit and composable.

#### 6.6 "Communication-Efficient Learning of Deep Networks from Decentralized Data" / FedAvg (McMahan et al., AISTATS 2017)
- **arXiv:** [1602.05629](https://arxiv.org/abs/1602.05629)
- **Contribution:** Introduces federated averaging: parallel local training on partitioned data, followed by global parameter averaging.
- **Relation to this work:** FedAvg is a **fork-join training DAG**: fan-out edges partition `D` into `{D_i}` per client, parallel chains of local gradient steps produce `{θ_i}`, fan-in edge applies weighted averaging to produce `θ_{t+1}`.

#### 6.7 "Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks" / MAML (Finn, Abbeel, Levine, ICML 2017)
- **arXiv:** [1703.03400](https://arxiv.org/abs/1703.03400)
- **Contribution:** Meta-learns an initialization `θ_0` such that a small number of gradient steps on a new task produces good performance. Differentiates through the inner-loop optimization trajectory.
- **Relation to this work:** The inner loop of MAML is a linear-chain training DAG over task-specific data subsets. The outer loop is a *meta-operation* that takes the sink `θ_*` of the inner DAG and computes a gradient on `θ_0`, suggesting training DAGs can themselves be composed into meta-training DAGs.

#### 6.8 "Optimizing Millions of Hyperparameters by Implicit Differentiation" (Lorraine, Vicol, Duvenaud, AISTATS 2020)
- **arXiv:** [1911.02590](https://arxiv.org/abs/1911.02590)
- **Contribution:** Casts hyperparameter optimization as bilevel optimization; uses implicit function theorem to compute hypergradients without unrolling the inner optimization.
- **Relation to this work:** The inner optimization is exactly a training DAG. Implicit differentiation is a way to compute gradients with respect to the structure of the training DAG without materializing the full unrolled graph.

#### 6.9 "GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism" (Huang et al., NeurIPS 2019)
- **arXiv:** [1811.06965](https://arxiv.org/abs/1811.06965)
- **Contribution:** Partitions model layers across accelerators; splits mini-batches into micro-batches; pipelines execution.
- **Relation to this work:** GPipe partitions the *architecture* (layer dimension) rather than the *data* (batch dimension). Our formalism partitions `D`. Pipeline parallelism and data parallelism compose: the full distributed training process is a DAG in both dimensions simultaneously.

#### 6.10 "Category Theory in Machine Learning" (Shiebler, Gavranović, Wilson, ACT 2021)
- **Cambridge:** [ACT 2021 paper](https://www.cl.cam.ac.uk/events/act2021/papers/ACT_2021_paper_15.pdf)
- **Contribution:** Survey of categorical ML, covering Para, lenses, gradient descent, and compositional approaches.
- **Relation to this work:** Accessible entry point into the categorical foundations underpinning edge function semantics.

---

### 7. Proposed Formalism: Key Properties

The training DAG formalism `G = (V, E, label)` with `V ⊆ Θ × 𝒫(D)` satisfies the following desiderata:

1. **Architecturally neutral.** `A` is fixed and does not appear in nodes; it constrains only the type of `Θ`. Any architecture expressible as a Para-morphism is compatible.

2. **Strategy-explicit.** Two training runs that differ only in data scheduling (e.g., SGD vs. curriculum vs. FedAvg) are represented by different DAG topologies over the same node type.

3. **Composable.** Two training DAGs `G_1 : (θ_0, D) → (θ_1, D_1)` and `G_2 : (θ_1, D_1) → (θ_*, D_*)` compose by identification of sink/source, yielding `G_1 ; G_2`. This models fine-tuning, continual learning, and staged training.

4. **Parallelism-aware.** Fan-out and fan-in nodes explicitly encode parallel training branches and their aggregation, making data-parallel and federated strategies first-class.

5. **Differentiable (in principle).** For differentiable edge functions, the DAG is an unrolled computation graph. Meta-gradients (as in MAML or Lorraine et al.) can be computed by backpropagation through the DAG's topological ordering.

6. **Observable.** Because nodes are concrete `(θ_t, D_t)` pairs, each node is a checkpointable, inspectable object. The DAG is a complete audit trail of the training process.

---

### 8. Open Problems and Future Directions

1. **Categorical semantics of the full DAG.** Define a (weak) 2-category `TrainDAG(A, D)` whose objects are training DAGs, 1-morphisms are DAG homomorphisms, and 2-morphisms are natural transformations between them. Characterize the universal properties of composition, fan-out, and fan-in.

2. **Sheaf-theoretic data component.** Model `D` as a sheaf over a site (e.g., a Grothendieck site of data partitions) so that restriction (sub-sampling), extension (data augmentation), and gluing (federated aggregation) are all sheaf operations.

3. **Generalization bounds from DAG structure.** Develop PAC-style generalization bounds that depend not only on model complexity and dataset size but also on the topology of the training DAG (number of paths, branching factor, depth).

4. **Tooling: training DAG logger.** Implement a lightweight Python library that wraps PyTorch/JAX training loops and emits a training DAG at every gradient step, with node payloads being `(checkpoint_hash, data_shard_id)`.

5. **Training DAG equivalences.** Define a notion of *training DAG equivalence*: two DAGs are equivalent if they produce the same distribution over terminal parameter states. Curriculum learning theory and FedAvg convergence theory are special cases of such equivalence results.

6. **Meta-training DAGs.** Formalize MAML, Reptile, and related algorithms as operations on training DAGs: the meta-objective is a functional `G ↦ ℓ(θ_*(G))`, and meta-gradient descent is optimization in the space of DAGs.

---

### 9. Summary

The problem statement identifies a gap that neither the categorical ML community nor the MLOps tooling community has filled: a first-class, graph-shaped formalism for the entire training trajectory of a parametric model, where each node is a semantically meaningful `(θ_t, D_t)` pair and the graph topology encodes the training strategy.

The existing mathematical machinery — Para construction, parametric lenses, reverse derivative categories — provides the right language for *edge functions*. Structural causal models provide the right precedent for *semantic DAGs*. Meta-learning provides the right motivation for *differentiating through the graph*. The novel contribution is the unification: treating the full training process as a diagram, not just a morphism.

This formalism opens new research directions in categorical ML theory, PAC learning theory, distributed training, and MLOps tooling, and provides a rigorous foundation for reasoning about training strategies that goes beyond the informal language currently used in the field.

---

## References

1. Fong, B., Spivak, D. I., & Tuyéras, R. (2019). **Backprop as Functor: A compositional perspective on supervised learning.** *LICS 2019.* [arXiv:1711.10455](https://arxiv.org/abs/1711.10455)

2. Cruttwell, G. S. H., Gavranović, B., Ghani, N., Wilson, P., & Zanasi, F. (2022). **Categorical Foundations of Gradient-Based Learning.** *ESOP 2022.* [arXiv:2103.01931](https://arxiv.org/abs/2103.01931)

3. Gavranović, B., Lessard, P., Dudzik, A., von Glehn, T., Araújo, J. G., & Veličković, P. (2024). **Position: Categorical Deep Learning is an Algebraic Theory of All Architectures.** *ICML 2024.* [arXiv:2402.15332](https://arxiv.org/abs/2402.15332)

4. Gavranović, B. (2024). **Fundamental Components of Deep Learning: A Category-Theoretic Approach.** *PhD Thesis, University of Strathclyde.* [arXiv:2403.13001](https://arxiv.org/abs/2403.13001)

5. Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). **Curriculum learning.** *ICML 2009.* [ACM DL](https://dl.acm.org/doi/10.1145/1553374.1553380)

6. McMahan, H. B., Moore, E., Ramage, D., Hampson, S., & y Arcas, B. A. (2017). **Communication-Efficient Learning of Deep Networks from Decentralized Data.** *AISTATS 2017.* [arXiv:1602.05629](https://arxiv.org/abs/1602.05629)

7. Finn, C., Abbeel, P., & Levine, S. (2017). **Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks.** *ICML 2017.* [arXiv:1703.03400](https://arxiv.org/abs/1703.03400)

8. Lorraine, J., Vicol, P., & Duvenaud, D. (2020). **Optimizing Millions of Hyperparameters by Implicit Differentiation.** *AISTATS 2020.* [arXiv:1911.02590](https://arxiv.org/abs/1911.02590)

9. Huang, Y., Cheng, Y., Bapna, A., Firat, O., Chen, D., Chen, M., ... & Wu, Y. (2019). **GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism.** *NeurIPS 2019.* [arXiv:1811.06965](https://arxiv.org/abs/1811.06965)

10. Shiebler, D., Gavranović, B., & Wilson, P. (2021). **Category Theory in Machine Learning.** *ACT 2021.* [PDF](https://www.cl.cam.ac.uk/events/act2021/papers/ACT_2021_paper_15.pdf)

11. nLab contributors. **Para construction.** *nLab.* [ncatlab.org/nlab/show/para+construction](https://ncatlab.org/nlab/show/para+construction)
