## 2.148 PeggingFlowPolicyThreshold

- l The property influences pegging by controlling the accuracy of the floating point. When generating the pegging records for a SKU, the unpegged quantities that are less than (PeggingFlowPolicyThreshold * Largest flow plan quantity) are ignored.
- l For example, in a plan output, if Largest flow plan quantity is 10000000, PeggingFlowPolicyThreshold is 1E-5, and Smallest flow quantity is 10, the Smallest flow quantity is ignored because it is less than (10000000*1E-5) which equals to 100. To export the pegging records associated with the Smallest flow quantity, the PeggingFlowPolicyThreshold value must be 1.0000000000000001E-7.

