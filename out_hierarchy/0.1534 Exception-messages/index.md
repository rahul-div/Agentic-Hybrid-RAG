## 0.1534 Exception messages

Dynamic Deployment writes any exceptions it generates to the SKUException table. Dynamic Deployment generates the following exceptions:

- l 0048 SKUDeploymentParam:SurplusSSFactor &lt; SKUDeploymentParam:ShortageSSFactor
- l 0049 Neither the DynDepDur nor the SKUDeploymentParam:SAD is valid
- l 0050 SKUDeploymentParam:ShortageDur exceeds horizon (DynDepDur or SAD)
- l 0051 Shortage exists within Dynamic Deployment Horizon
- l 0053 Dynamic Deployment - Problem Infeasible
- l 0070 Shortage exists within Dynamic Deployment Horizon but is met with later shipment
- l 0071 Surplus exists at alternate location with no sourcing relationship
- l 0072 Invalid Item:DynDepQty; default to 1

For more information, see SKUException.

