## 2.285 Minimum Order Switch Off

When Minimum Order Switch Off if set as true, the demand lot size is not respected while planning. If demand is of 60 units and the lot size for the SKU is 100 in the production method, the supply is created for 60 units and not 100. However this is not applicable for residual demands. If the demand is of 150 units and supply of 100 units is created then the remaining 50 units has to step late and for the balance 50 units this is not applicable.

See Set the minimum split quantity.

