# Structural Loss

Use `from coalseg3d.losses import balanced_links` and call `balanced_links(logits, binary_float_target)` on B,1,Z,Y,X tensors with each spatial extent greater than four. Sigmoid operates on FP32 logits. Let $p=\sigma(z)$ and $y\in\{0,1\}$. For each positive shift $d$ of 1, 2 or 4 voxels along Z, Y or X, keep pairs inside the patch. Define $q=p_i p_j$, $a=y_i y_j$ and $b=|y_i-y_j|$.

$$L_{link}=\frac1{18}\sum_d\left[\frac{\sum(1-q)a}{\max(1,\sum a)}+\frac{\sum q b}{\max(1,\sum b)}\right].$$

Each sum pools all valid batch and spatial entries for one offset. Background pairs contribute nothing. Empty terms contribute zero without changing the divisor. This is a linear probability penalty.

$$L=\operatorname{meanBCEWithLogits}(z,y)+1-\frac{2TP+1}{2TP+FP+FN+1}+0.10 L_{link}.$$

Soft counts sum $py$, $p(1-y)$ and $(1-p)y$. Only final volume training adds links. Earlier planar stages use the equivalent denominator $\sum p+\sum y+1$ directly. Local interactions do not enforce global connectivity or physical transport.
