## 2.426 Lotsize Ignore Small Opplans

An operation plan is considered to be small if it is less than the product of the lot-size (of the lotsized operation) and Lotsize Ignore Small Opplans Frac . You can enter one of the following values for the option:

- l 0: Small operation plans are not ignored.
- l 1: All small operation plans are deleted and lot-sizing resizes the operation plans if required.
- l 2: All small operation plans are hard fixed to zero and lot-sizing is not allowed to modify them. In some cases, this option value can cause Negative on-hand at end (NOHAE).
- l 3: All small operation plans are set to zero (before lot-sizing) and then regular lot-sizing is performed (so that lot-sizing does not try to round up small operation plans). After lot-sizing, any zero operation plans are hard fixed to zero before starting on reoptimization (if lotsize\_reopt is true). This option value can provide some reduction in the run time during the reoptimization phase (at the cost of some plan flexibility or plan quality).

Default: 0

