## 0.521 SPARQ

This solver is similar to other ESP solvers and supports the components that are supported by the other ESP solvers. The production methods are constrained using the location calendar in the SPARQ solver. However, in the other ESP solvers, only the sourcing lanes are constrained.

Limitation in the ROOTCAUSE algorithm : The location calendar is modeled with a resource constraint on the Closed days for the location. Due to this, if the JIT request comes on a Closed day during the rootcause of an exception demand, it will be reported on this dummy resource as SPARQ does not build ahead during the flexible request of the ROOTCAUSE run.

