## 0.1533 Respect Distribution Demands as demands when using Dynamic Deployment for Rebalancing

The system property useconstrprojoh can be enabled when using Dynamic Deployment to re-balance inventory between distribution centers. When this property is enabled, any outgoing planned shipments (PlanArriv records) on each location are considered as demands, and outgoing recommended shipments are not recognized as demands. When this option is used, there should be no DynDepSrc rows defined that link to the warehouse or store locations that are met by shipments from the distribution centers. The DynDepSrc rows are created only between the various distribution centers.

