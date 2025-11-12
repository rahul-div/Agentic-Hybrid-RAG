## 0.1522 Define sources

The DynDepSrc table defines the sources you want Dynamic Deployment to consider when it resolves shortages at destination SKUs. Dynamic Deployment builds a model of your distribution network using the sources for a particular destination that have DynDepSrc:EnableDynDepSw column set to Y. When a destination location has a shortage, Dynamic Deployment resolves it by moving inventory from sources with a surplus for the lowest cost.

