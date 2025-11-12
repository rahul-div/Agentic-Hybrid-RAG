## 0.1055 MAP

The global build ahead limit (at the demand level) is specified using CustOrder:MaxEarlyDur or FcstOrder:MaxEarlyDur. When the MAP solver is used to generate a plan, if there is a capacity constraint to meet a demand just-in-time (JIT), the solver builds ahead. If both the global and local build ahead limits are specified, the minimum of the two values is considered as the build ahead limit.

To specify a local build ahead limit, perform the following:

1. In SKUEffInventoryParam:MaxCovDur, enter a SKU based local build ahead limit.

