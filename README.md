BatchNorm — Beyond Normalization

BatchNorm is usually taught as a normalization trick: compute a batch mean and variance, rescale. That's correct — and it's where most explanations stop, right before the part that actually matters: what changes for SGD once that normalization sits inside the network.

The chain, compressed:

Normalization → Reparameterization → Scale Invariance → Optimization Geometry → Gradient Dynamics → Minibatch Stochasticity → Training Trajectory → Generalization

Not every link is equally certain. Ioffe & Szegedy (2015) motivated BN via internal covariate shift. Santurkar, Tsipras, Ilyas & Madry (2018) showed the optimization benefit survives even when covariate shift is deliberately increased — and pointed instead to improved smoothness of the loss and gradients along the trajectory. That's the result that turns "BN normalizes activations" into a real open question.

The core claim: BN matters less because it tames activation statistics, and more because it's a reparameterization — it changes the parameter-to-function relationship optimization actually operates through. Weights immediately followed by BN are scale-invariant (f(cW,x) ≈ f(W,x) for c>0) to first order — a direct algebraic consequence, not an approximation. One result: under a fixed learning rate, effective step size shrinks as ‖W‖ grows (∝ η/‖W‖²) — a scoped theoretical result (van Laarhoven, 2017; Arora, Li & Lyu, 2019), not a universal law for every real network.

I mapped the full mechanism — geometry, stochasticity, systems effects — into a four-page visual brief, with every claim tagged by evidence type: established, empirical, interpretation, hypothesis, systems. No single mechanism fully explains BN's regularization effect; the literature points to interacting factors, and that's the honest answer.

Papers:
Ioffe & Szegedy (2015) — https://proceedings.mlr.press/v37/ioffe15.html
Santurkar et al. (2018) — https://arxiv.org/abs/1805.11604

If covariate shift was never sufficient to explain BN's benefit, how much of what we call "BN's regularization effect" is actually an optimization-trajectory effect wearing the wrong label?

#MachineLearning #DeepLearning #AIResearch #Optimization #BatchNormalization
