## 2.557 Limit Input Digits

The lpopt\_input.dat file can contain input data that has a large number of significant digits. In most cases, this is just noise and increases the probability of numerically ill-conditioned problems. The option specifies the number of significant digits that are allowed in the input data. In case of numerically illconditioned problems, set this value to 5 or 6, for better stability.

Default: 7

