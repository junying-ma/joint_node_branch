# Research Task: Joint Node–Branch TD-JEPA for Learning-Enhanced MILP Solving

## 1. Research Objective

We aim to develop a new machine-learning framework for accelerating Mixed-Integer Linear Programming (MILP) solving by **jointly learning node selection and branching variable selection in Branch-and-Bound (B&B)**.

Existing Learning-to-Branch and Learning-to-Node methods are typically developed independently:

* Learning-to-Branch determines which fractional variable should be branched on after solving the LP relaxation of a selected node.
* Learning-to-Node determines which open B&B node should be processed next.

However, these two decisions are strongly interdependent:

1. Node selection determines the subproblem and LP state on which the branching policy will operate.
2. Branching determines the child nodes that will form the future search frontier.
3. Therefore, branching decisions affect future node-selection states, while node-selection decisions affect future branching states.

We want to explicitly model this interaction rather than simply training two independent policies.

The central idea is to introduce the **ICLR 2026 TD-JEPA framework** into B&B and learn a policy-conditioned latent predictive model of long-term search dynamics.

The intended framework can tentatively be called:

**Joint Node–Branch TD-JEPA**

or

**Tree-JEPA: Latent Predictive Learning for Joint Node and Branch Selection in Branch-and-Bound**

The core research question is:

> Can we learn a latent predictive representation of the future Branch-and-Bound search process, so that node selection anticipates future branching behavior and branching decisions anticipate future node-selection behavior?

---

# 2. First Task: Verify the Research Gap

Conduct a thorough literature review of ML-assisted MILP solving.

Focus specifically on:

* Learning-to-Branch
* Learning-to-Node
* Learning-to-Cut
* joint solver component learning
* Tree MDP / Branch-and-Bound MDP formulations
* reinforcement learning for branching
* reinforcement learning for node selection
* multi-agent or hierarchical learning in MILP solvers
* world models / latent predictive models for combinatorial optimization
* JEPA / TD-JEPA / successor representation methods applied to optimization
* joint branch-and-cut or other collaborative solver policies

Pay particular attention to works such as:

* Gasse et al. on Learning to Branch
* Tree MDP
* Branch-and-Bound MDP / BBMDP
* TRGNN or tree-based node-selection models
* recent collaborative solver frameworks such as joint Cut–Branch learning
* ICLR 2026 TD-JEPA

Determine whether anyone has already proposed:

1. jointly trained node-selection and branching policies;
2. node policies explicitly conditioned on expected downstream branching quality;
3. branching policies explicitly conditioned on future node-selection behavior;
4. TD / successor-feature representations of B&B search;
5. JEPA-style latent predictive models for MILP solver control.

Clearly distinguish:

* independent training;
* shared encoder multi-task learning;
* alternating training;
* centralized critic approaches;
* genuinely coupled long-horizon Node–Branch learning.

The goal is to identify the precise novelty boundary of our proposed approach.

Do not claim novelty unless it is supported by literature search.

---

# 3. Reformulate Branch-and-Bound as an Alternating Decision Process

Do not model node selection and branching as a single simultaneous action.

Instead formulate B&B as an alternating two-phase decision process:

[
S_t^N
\xrightarrow{n_t}
S_t^B
\xrightarrow{v_t}
S_{t+1}^N
]

where:

### Node state

[
S_t^N
]

represents the global B&B search state before selecting an open node.

It should include information such as:

* MILP structure;
* open-node frontier;
* current incumbent;
* global primal and dual bounds;
* search-tree topology;
* node depths;
* node LP bounds;
* branching paths;
* node age;
* pseudocost statistics;
* search history.

The node-selection policy is:

[
n_t\sim\pi_N(n\mid S_t^N,z)
]

where (z) is a latent task/search-intent representation.

After selecting (n_t), the solver performs node processing and LP relaxation:

[
S_t^N
\xrightarrow{n_t+\text{LP solve}}
S_t^B
]

### Branch state

[
S_t^B
]

contains the post-LP information of the selected node, including:

* LP solution;
* fractional candidate variables;
* reduced costs;
* dual information;
* pseudocosts;
* variable history;
* local bounds;
* inference statistics;
* node context.

The branching policy is:

[
v_t\sim\pi_B(v\mid S_t^B,z)
]

and branching creates children and updates the global search tree:

[
S_t^B
\xrightarrow{v_t}
S_{t+1}^N
]

Interpret the complete process as an **alternating semi-Markov decision process**, because node processing and LP solving have non-uniform computational costs.

---

# 4. Core Architecture: Bi-Phase TD-JEPA

Develop a TD-JEPA-style latent predictive architecture with two search phases.

Define:

[
\phi_N(S^N), \qquad \phi_B(S^B)
]

as state representations.

Also define task/search representations:

[
\psi_N(S^N), \qquad \psi_B(S^B)
]

The distinction should follow the TD-JEPA philosophy:

* (\phi): representation useful for control and state discrimination;
* (\psi): representation of future-relevant task/search progress.

Construct two policy-conditioned latent predictors:

[
F_N(\phi_N(S^N),n,z)
]

and

[
F_B(\phi_B(S^B),v,z)
]

These predictors should NOT merely predict the next solver state.

Instead, they should encode the discounted long-term latent future of the search process under the current joint Node–Branch policy.

---

# 5. Cross-Phase Temporal-Difference Learning

The key methodological contribution should be that the Node predictor bootstraps from the Branch predictor, and vice versa.

A candidate Node TD loss is:

[
\mathcal L_N =
\left|
F_N(S_t^N,n_t,z)
----------------

\operatorname{sg}
\left[
\psi_B(S_t^B)
+
\gamma_N
F_B^{-}(S_t^B,v'_t,z)
\right]
\right|^2
]

where

[
v'_t\sim\pi_B(\cdot\mid S_t^B,z)
]

and (F_B^{-}) is a target/EMA predictor.

Similarly, define the Branch TD loss:

[
\mathcal L_B =
\left|
F_B(S_t^B,v_t,z)
----------------

\operatorname{sg}
\left[
\psi_N(S_{t+1}^N)
+
\gamma_B
F_N^{-}(S_{t+1}^N,n'_{t+1},z)
\right]
\right|^2
]

where

[
n'*{t+1}\sim\pi_N(\cdot\mid S*{t+1}^N,z)
]

This creates the key coupling:

[
F_N
\leftrightarrow
F_B
]

so that Node decisions are evaluated according to their downstream Branch behavior, while Branch decisions are evaluated according to the future frontier encountered by the Node policy.

Analyze whether this formulation is theoretically valid and whether modifications are needed to make it consistent with TD-JEPA / successor-feature learning.

---

# 6. Cost-Aware Semi-MDP Extension

Because different B&B operations consume very different amounts of computation, investigate a continuous or cost-aware discount factor.

Instead of a fixed discount, consider:

[
\gamma_t
========

\exp(-\lambda c_t)
]

where (c_t) may include:

* wall-clock processing time;
* LP iterations;
* node-processing cost;
* path-switching cost;
* ML inference overhead.

For example:

[
c_t =
\alpha \Delta T_t
+
\beta \Delta\text{LPIt}*t
+
\delta d*{\text{switch}}
+
\eta c_{\text{ML}}.
]

Then the latent TD target becomes:

[
F(S_t,a_t)
\approx
\psi(S_{t+1})
+
e^{-\lambda c_t}
F(S_{t+1},a_{t+1}).
]

Determine whether this yields a principled **cost-aware TD-JEPA for Branch-and-Bound**.

Compare this to standard discrete-step discounting.

---

# 7. Search-Intent Latent Variable (z)

Investigate the use of TD-JEPA's latent task variable (z) as a representation of solver search intent.

Possible search objectives include:

* primal-oriented search;
* dual-bound-oriented search;
* minimum wall-clock runtime;
* minimum B&B tree size;
* minimum primal-dual integral;
* minimum LP iterations;
* memory-constrained search;
* balanced primal/dual search.

Conceptually:

[
z=
[
z_{\text{primal}},
z_{\text{dual}},
z_{\text{runtime}},
z_{\text{tree}},
z_{\text{memory}},
\dots
].
]

The same solver model could therefore represent an entire family of policies:

[
\pi_N(n\mid S,z)
]

and

[
\pi_B(v\mid S,z).
]

Explore whether (z) should be:

1. explicitly specified from the optimization objective;
2. learned from solver trajectories;
3. obtained through a task encoder;
4. sampled as in zero-shot RL;
5. hybrid supervised + latent.

Evaluate whether this part genuinely improves MILP solving or unnecessarily complicates the first version of the method.

---

# 8. State Representation Architecture

Design an efficient architecture that represents both the original MILP and the dynamic B&B tree.

Prefer a decomposition such as:

## Static MILP encoder

Represent the original MILP as a constraint-variable bipartite graph:

[
G=(C\cup V,E)
]

Use a:

* Bipartite GNN;
* Graph Transformer;
* heterogeneous GNN;

to obtain static embeddings for variables and constraints.

Since the original MILP structure is largely unchanged during B&B, investigate caching static embeddings.

## Dynamic tree/frontier encoder

Represent:

* open nodes;
* node-parent relationships;
* branching paths;
* local bound modifications;
* incumbent information;
* frontier structure.

Potential architectures:

* TRGNN-style constraint-variable-leaf graph;
* heterogeneous graph;
* tree transformer;
* set transformer over open nodes;
* hierarchical GNN.

Avoid constructing a complete copy of the MILP graph for every B&B node.

Design representations for:

[
h_n
]

for candidate nodes and

[
h_v
]

for candidate branching variables.

Then use appropriate cross-attention or message passing between:

* global MILP representation;
* search-tree representation;
* selected node;
* branching candidates.

---

# 9. Node Policy

Construct a node policy:

[
\pi_N(n\mid S^N,z)
]

which evaluates open nodes using their TD-JEPA predicted long-term search representations.

Possible scoring form:

[
Q_N(S^N,n,z)
============

F_N(S^N,n,z)^\top z
]

if the successor-feature interpretation is appropriate.

Otherwise construct a lightweight policy head on top of (F_N).

Because the number of open nodes can become extremely large, design scalable candidate reduction strategies.

Candidates may combine:

* best-bound nodes;
* best-estimate nodes;
* recent children;
* depth-first candidates;
* random/exploration nodes;
* top-K heuristic candidates.

The learned model then reranks this candidate set.

Avoid candidate generation that completely determines the final behavior and therefore makes the learned policy trivial.

---

# 10. Branch Policy

After the selected node LP has been solved, construct:

[
\pi_B(v\mid S^B,z)
]

over the fractional branching candidates.

Variable features may include:

* LP value;
* fractionality;
* reduced cost;
* pseudocost;
* conflict/inference history;
* locks;
* objective coefficient;
* root/static embeddings;
* node-specific context.

The branching policy should incorporate:

[
F_B(S^B,v,z)
]

so that the action is evaluated according to its long-term effect on future B&B search rather than only local strong-branching gain.

---

# 11. Offline Data Collection

One major advantage of TD-JEPA should be the ability to learn from heterogeneous off-policy solver trajectories.

Build a trajectory dataset using multiple combinations of node and branch heuristics.

Node policies may include:

* Best Bound;
* Best Estimate;
* DFS;
* Hybrid;
* randomized variants.

Branch policies may include:

* Strong Branching;
* Reliability Branching;
* Pseudocost Branching;
* inference branching;
* randomized branching.

Record alternating transitions:

[
(S_t^N,n_t,S_t^B)
]

and:

[
(S_t^B,v_t,S_{t+1}^N).
]

Also log:

* LP time;
* LP iterations;
* primal/dual bound changes;
* incumbent discovery;
* frontier size;
* child-node outcomes;
* eventual subtree size;
* pruning reason;
* solving time;
* memory;
* search depth;
* path-switching distance.

Investigate how much information can be collected directly through SCIP.

Prefer SCIP as the primary research platform because it allows relatively deep control over node and branching policies.

---

# 12. Training Strategy

Design a stable multi-stage training procedure.

Candidate procedure:

### Stage 1: Representation pretraining

Use offline trajectories to train auxiliary prediction tasks such as:

* node fathoming probability;
* LP objective;
* LP solving difficulty;
* subtree size;
* primal improvement;
* dual improvement;
* branching candidate quality;
* strong-branching score.

### Stage 2: TD-JEPA pretraining

Train:

[
F_N,\ F_B,\ \phi,\ \psi
]

using the alternating TD objective on heterogeneous offline trajectories.

### Stage 3: Policy initialization

Optionally initialize:

* Branch policy through imitation of strong/reliability branching;
* Node policy through imitation of strong classical node heuristics.

### Stage 4: Joint policy training

Train the policies using TD-JEPA representations.

Explore:

* actor-critic;
* advantage-weighted regression;
* offline RL;
* PPO;
* TD-based greedy policy improvement;
* successor-feature policy improvement.

### Stage 5: Online fine-tuning

Allow limited online solver interaction.

Use target networks / EMA encoders and possibly two-timescale updates to stabilize the joint policy.

Analyze whether the Branch policy should adapt faster than the Node policy.

---

# 13. Credit Assignment

One fundamental research question is:

> How can the model distinguish a bad node choice from a good node followed by a bad branch choice?

Develop explicit credit-assignment mechanisms.

Possible approaches include:

* phase-specific TD errors;
* counterfactual baselines;
* centralized value function;
* difference rewards;
* advantage decomposition;
* latent successor representation differences.

For example:

[
A_N(S,n)
]

should measure the quality of choosing node (n), marginalizing over subsequent branch behavior.

[
A_B(S,n,v)
]

should evaluate the additional contribution of branching variable (v) conditional on the selected node.

Investigate whether the cross-phase TD-JEPA structure itself provides sufficient decomposition, or whether an additional centralized critic is useful.

---

# 14. Main Hypothesis

The central hypothesis should be:

> Joint Node–Branch learning improves MILP solving not simply because both components are learned, but because each decision explicitly anticipates the downstream behavior of the other component through a shared long-horizon latent predictive model.

The paper must distinguish:

[
\text{Joint gain}
]

from:

[
\text{Node gain}+\text{Branch gain}.
]

---

# 15. Experimental Design

Include at least the following methods:

1. Default SCIP
2. Learned Node + default Branch
3. Default Node + Learned Branch
4. Independently trained Learned Node + Learned Branch
5. Shared-encoder multi-task Node + Branch
6. Joint Actor-Critic Node–Branch
7. Proposed Joint Node–Branch TD-JEPA

Perform a cross-play experiment:

[
N_i\times B_j
]

where independently and jointly learned node/branch policies are exchanged.

This is important for determining whether policies genuinely co-adapt.

Potential metrics:

* shifted geometric mean solving time;
* solved percentage;
* B&B node count;
* LP iterations;
* primal-dual integral;
* time to first incumbent;
* final optimality gap under timeout;
* peak frontier size;
* path switches;
* memory usage;
* neural inference overhead.

Evaluate:

### In-distribution

instances from the same problem family.

### Size generalization

larger MILPs than training instances.

### Cross-distribution generalization

different parameter distributions.

### Cross-family generalization

if computationally feasible.

Potential benchmark families:

* Set Covering
* Combinatorial Auction
* Maximum Independent Set
* Capacitated Facility Location
* Generalized Independent Set
* MIPLIB

Prioritize standard ML-for-MILP benchmarks to ensure comparability.

---

# 16. Synergy Evaluation

Explicitly quantify Node–Branch synergy.

For a performance metric (Y), compare:

[
Y =
\beta_0
+
\beta_N N
+
\beta_B B
+
\beta_{NB}(N\times B)
+
\epsilon.
]

The interaction coefficient:

[
\beta_{NB}
]

should test whether the jointly trained combination provides an improvement beyond independent additive gains.

Alternatively define:

[
\text{Synergy}
==============

## \Delta_{\text{Joint}}

## \Delta_{\text{Node}}

\Delta_{\text{Branch}}.
]

Carefully define the metric direction before interpreting this quantity.

---

# 17. Required Ablation Studies

At minimum test:

* no TD-JEPA;
* standard one-step prediction instead of TD-JEPA;
* single shared predictor instead of Bi-Phase predictor;
* fixed discount versus cost-aware discount;
* no cross-phase bootstrap;
* no search-intent (z);
* no static MILP encoder;
* no dynamic tree encoder;
* no joint fine-tuning;
* independent Node/Branch training;
* no auxiliary tasks;
* no target encoder;
* different candidate-node sampling schemes.

Especially test whether:

[
F_N\leftrightarrow F_B
]

is essential.

---

# 18. Critical Failure Modes

Actively investigate possible reasons why the approach might fail.

Important concerns include:

### Non-stationarity

Changing the Node policy changes the state distribution seen by Branch, and vice versa.

### Massive action space

Open-node sets can contain thousands of candidates.

### Long-horizon credit assignment

Runtime improvements may emerge only after many branch decisions.

### Sparse rewards

Optimal solution completion is an extremely delayed signal.

### Offline-policy mismatch

Logged solver trajectories may not cover states generated by the learned policy.

### Computational overhead

The ML policy must not cost more than the solver time it saves.

### TD instability

Bootstrapping between two learned predictors could amplify errors.

### Representation collapse

JEPA objectives need appropriate target-network / representation stabilization.

### Solver stochasticity

Different tie-breaking and solver internals may influence trajectories.

For each issue, propose concrete mitigation strategies.

---

# 19. Theoretical Questions

Explore whether any formal results can be established.

Possible directions:

1. Show that the alternating Node–Branch process is Markov when the full solver state is included.
2. Formalize it as an alternating MDP or semi-MDP.
3. Derive the corresponding Bellman equations.
4. Derive the Bi-Phase successor representation.
5. Show the relationship between:

[
F_N,\ F_B
]

and long-term solver value.

6. Analyze convergence under fixed policies.
7. Analyze how cost-aware discounting changes the Bellman operator.
8. Determine whether the alternating operator remains a contraction.
9. Derive policy-improvement rules using learned successor features.

Do not force a theorem if assumptions would be unrealistic.

---

# 20. Desired Final Methodological Story

The final paper should ideally tell the following story.

Traditional ML-assisted B&B methods optimize individual solver components:

[
\text{Learning-to-Branch}
]

or:

[
\text{Learning-to-Node}.
]

But Branch-and-Bound is a coupled sequential search process.

Node selection determines where branching occurs:

[
Node_t\rightarrow Branch_t
]

while branching determines the future node frontier:

[
Branch_t\rightarrow Node_{t+1}.
]

Therefore:

[
Node_t
\leftrightarrow
Branch_t
\leftrightarrow
Node_{t+1}
]

forms a recurrent dependency.

Instead of separately learning local heuristic scores, we propose to learn:

[
\boxed{
\text{the latent future of the B&B search process}
}
]

using TD-JEPA.

Our key mechanism is:

[
\boxed{
F_N
\overset{TD}{\longleftrightarrow}
F_B
}
]

where the Node predictor bootstraps from the future Branch predictor, and the Branch predictor bootstraps from the future Node predictor.

As a result:

* node selection anticipates downstream branching quality;
* branching anticipates future node-search behavior;
* both policies optimize a common long-term representation of search progress.

The high-level conceptual shift is:

[
\boxed{
\text{Learning solver heuristics}
\quad\rightarrow\quad
\text{Learning the future dynamics of Branch-and-Bound}
}
]

---

# 21. Expected Agent Deliverables

Produce the following outputs.

## A. Literature review

A structured table including:

* paper;
* year/venue;
* solver component;
* state representation;
* policy/action;
* training method;
* objective;
* whether long-term search is modeled;
* whether multiple solver components are jointly learned;
* limitation relative to our method.

All cited papers must be real and verifiable.

## B. Novelty analysis

Clearly state:

* what has already been done;
* what is partially related;
* what appears genuinely new;
* what claims would be unsafe to make.

## C. Formal problem formulation

Provide precise definitions of:

[
S^N,S^B,n,v,\pi_N,\pi_B,F_N,F_B,\phi,\psi,z.
]

Derive the alternating Bellman/TD equations.

## D. Architecture

Give a complete module-level architecture.

Specify:

* graph representations;
* neural layers;
* inputs;
* outputs;
* dimensions where reasonable;
* how static embeddings are cached;
* how dynamic states are updated.

## E. Training algorithm

Provide pseudocode for:

1. data collection;
2. TD-JEPA pretraining;
3. policy initialization;
4. joint training;
5. online solver execution.

## F. SCIP implementation plan

Explain which SCIP plugins/interfaces need to be modified or intercepted for:

* node selection;
* branching;
* state extraction;
* trajectory logging;
* inference.

Provide a practical implementation roadmap.

## G. Experimental plan

Specify:

* datasets;
* baselines;
* metrics;
* ablations;
* cross-play experiments;
* generalization tests;
* statistical testing.

## H. Risk assessment

Identify the 5–10 most likely reasons the project could fail and how to test them cheaply before committing to a full-scale implementation.

## I. Minimal Viable Experiment

Design a small experiment that can determine whether Joint Node–Branch TD-JEPA is promising before implementing the complete system.

The MVP should ideally answer:

> Does long-horizon cross-phase latent prediction contain useful information beyond independent Learning-to-Node and Learning-to-Branch?

## J. Final paper positioning

Propose:

* 3 candidate paper titles;
* one-sentence contribution statement;
* abstract-level story;
* 3–4 main contributions;
* suitable venues;
* strongest reviewer concerns.

---

# 22. Research Principle

Do not try to justify the proposed framework at all costs.

Act as a critical research collaborator.

If a component is unnecessary, say so.

If TD-JEPA does not offer a meaningful advantage over a simpler successor-feature or actor-critic formulation, explicitly identify this.

If an existing paper already substantially covers the proposed contribution, report it immediately.

The final goal is not merely to create a complicated architecture.

The goal is to determine whether there exists a **simple, defensible, genuinely novel mechanism** whereby latent long-horizon prediction enables Node and Branch decisions to coordinate better than independently trained solver policies.
