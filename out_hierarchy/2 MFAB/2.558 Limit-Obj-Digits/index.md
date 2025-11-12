## 2.558 Limit Obj Digits

LPOpt can formulate objectives such that they contain a large number of significant digits. In most cases, this increases the probability of numerically ill-conditioned problems. The option specifies the number of significant digits that are allowed in the objective formulation. In case of numerically ill-conditioned problems, set this value to 5, 6, or 7 for better stability.

Default: 8

