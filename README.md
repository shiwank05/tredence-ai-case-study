# Case Study Report: Building a Self-Pruning Neural Network

## 1. The Approach: Sparsity via Gated Weights
To solve the challenge of making a neural network prune itself dynamically, I designed the custom layers so that every standard weight is paired with a learnable "gate" parameter. 

The mechanism relies on an **L1 penalty** applied to the gate values after they pass through a Sigmoid function. By taking the L1 norm of these strictly positive values (which simplifies to just summing them up), the loss function heavily taxes the network for keeping connections "open." 

Since the L1 norm applies a constant pressure toward zero, the optimizer is forced into a trade-off. To minimize the overall loss, it aggressively pushes the unconstrained gate scores into negative territory. This locks the post-sigmoid gate at exactly 0, multiplying the corresponding weight by 0 and effectively pruning the connection entirely.

## 2. Results Summary
I trained the feed-forward network on the CIFAR-10 dataset for 10 epochs. To test the mechanism, I varied the hyperparameter lambda, controlling how heavily the network was penalized for keeping its gates open.

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
| :--- | :--- | :--- |
| **0.0** (Baseline) | 52.21 | 0.00 |
| **0.0001** (Medium) | 55.13 | 90.41 |
| **0.001** (High) | 53.81 | 99.71 |

**Analyzing the Trade-off:**
The self-pruning mechanism performed exactly as hoped, and the data highlights a really interesting dynamic:
* **The Baseline (Lambda = 0.0):** Without any penalty, the network kept all of its parameters, giving us a baseline test accuracy of 52.21%. 
* **The Sweet Spot (Lambda = 0.0001):** By applying a medium penalty, the network aggressively pruned away 90.41% of its connections. Interestingly, forcing the network to drop all that noise acted as a powerful regularizer, which actually *improved* the model's accuracy to 55.13%. 
* **The Extreme (Lambda = 0.001):** Cranking up the penalty forced the network into severe starvation, dropping a massive 99.71% of its weights. Yet, incredibly, with less than 1% of its connections left active, the model still managed to retain a 53.81% accuracy rate.

## 3. Visualizing the Pruning
Below is the histogram showing the distribution of the final gate values for the best-performing model (Lambda = 0.0001). 

![Gate Distribution](gate_distribution.png)

This plot perfectly illustrates the pruning in action via a distinct bimodal distribution. That massive spike on the far left at `0.0` represents the ~90% of the network's connections that were successfully identified as weak and shut down. The smaller, spread-out cluster moving toward `1.0` represents the sparse, critical pathways the network decided it absolutely needed to keep to solve the image classification task.
